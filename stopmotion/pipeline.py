"""The staged pipeline behind both the web UI and the CLI.

``Session.prepare`` does the expensive, once-per-clip work (alignment,
tracking, backdrop).  Everything after that — choosing poses, re-spacing,
changing opacity — reuses cached results, which is what makes interactive
refinement possible.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

from . import compose, segment, track
from .align import Alignment, Progress, align_frames
from .background import LocalBackground
from .compose import Layer
from .geometry import expand
from .panorama import Panorama, build_panorama
from .track import Pick
from .video import Clip

SEGMENT_METHODS = ("classical", "ai")
_MAX_CACHED_LAYERS = 200


@dataclass(frozen=True)
class SegmentOptions:
    """How the subject is cut out.  Hashable: used as a cache key."""

    method: str = "classical"       # "classical" (background subtraction) or "ai"
    ai_model: str = "u2netp"
    threshold: int = 30             # classical only: lower = more sensitive
    morph_size: int = 5             # gap-closing kernel
    dilate: int = 0
    erode: int = 0
    feather: int = 2                # edge softness in px
    min_object_pct: float = 0.02    # ignore pieces smaller than this % of the frame

    def __post_init__(self) -> None:
        if self.method not in SEGMENT_METHODS:
            raise ValueError(f"Unknown segmentation method: {self.method!r}")


DEFAULT_OPTIONS = SegmentOptions()


@dataclass
class _Prepared:
    """Everything ``prepare`` computes; replaced as a whole, never half-updated."""

    alignment: Alignment
    movers: track.Movers
    density: int
    background: LocalBackground
    track: track.Track
    panorama: Panorama
    positions: np.ndarray
    pick_problem: str | None = None


class Session:
    def __init__(self, clip: Clip):
        if len(clip) == 0:
            raise ValueError("Clip has no frames.")
        self.clip = clip
        self._prepared: _Prepared | None = None
        self._layers: OrderedDict[tuple[int, SegmentOptions], Layer | None] = OrderedDict()

    # ── Stage 1: once per clip ──────────────────────────────────────────
    def prepare(self, align_method: str = "orb", backdrop_density: int = 12,
                progress: Progress | None = None, pick: Pick | None = None) -> None:
        """Analyse the clip, following ``pick`` or else the most prominent mover.

        If nothing moves at ``pick``, the choice is automatic after all, and
        ``warnings()`` says so: the analysis is too slow to throw away.
        """
        report = progress or (lambda fraction, message: None)
        frames, fps = self.clip.frames, self.clip.fps
        report(0.0, "Aligning frames")
        alignment = align_frames(frames, method=align_method,
                                 progress=lambda f, m: report(0.5 * f, m))
        report(0.5, "Finding everyone who moves")
        movers = track.find_movers(frames, alignment, fps)
        report(0.8, "Building backdrop")
        try:
            self._prepared = self._follow(alignment, movers, backdrop_density, pick)
        except ValueError as exc:
            self._prepared = self._follow(alignment, movers, backdrop_density, None)
            self._prepared.pick_problem = f"{exc} Followed the most prominent mover instead."
        self._layers.clear()
        report(1.0, "Ready")

    def follow(self, pick: Pick | None) -> None:
        """Switch to another person (None: choose automatically).

        Reuses the slow analysis.  If nothing moves at ``pick``, raises
        ValueError and leaves the session as it was.
        """
        ready = self._ready
        self._prepared = self._follow(ready.alignment, ready.movers, ready.density, pick)
        self._layers.clear()

    def _follow(self, alignment: Alignment, movers: track.Movers, density: int,
                pick: Pick | None) -> _Prepared:
        frames = self.clip.frames
        subject = track.follow(movers, pick)
        panorama = build_panorama(
            frames, alignment.to_reference, density=density,
            exclude=[expand(b, 0.35, 12, self.clip.size) if b else None for b in subject.boxes])
        return _Prepared(
            alignment=alignment, movers=movers, density=density,
            background=LocalBackground(frames, alignment, self.clip.fps),
            track=subject, panorama=panorama,
            positions=track.canvas_positions(subject, panorama.transforms))

    @property
    def _ready(self) -> _Prepared:
        if self._prepared is None:
            raise RuntimeError("Call prepare() first.")
        return self._prepared

    @property
    def panorama(self) -> Panorama:
        return self._ready.panorama

    @property
    def track(self) -> track.Track:
        return self._ready.track

    @property
    def positions(self) -> np.ndarray:
        """Subject centre on the canvas per frame (NaN where not found)."""
        return self._ready.positions

    def warnings(self) -> list[str]:
        """Plain-language notes about anything that is likely to look wrong."""
        n, notes = len(self.clip), []
        lost, found = len(self._ready.alignment.lost), int(self.track.found.sum())
        if self._ready.pick_problem:
            notes.append(self._ready.pick_problem)
        if lost > 0.05 * n:
            notes.append(f"Camera motion could not be measured in {lost} of {n} frames; "
                         "the backdrop may be misaligned. Try the 'flow' alignment.")
        if found < 0.5 * n:
            notes.append(f"The subject was only found in {found} of {n} frames. "
                         "Try trimming to where it is clearly visible and moving.")
        return notes

    # ── Stage 2: cheap, repeatable ──────────────────────────────────────
    def auto_keyframes(self, count: int) -> list[int]:
        return track.select_keyframes(self.positions, count)

    def layer(self, index: int, options: SegmentOptions = DEFAULT_OPTIONS) -> Layer | None:
        """Cut-out for one frame, or None if no subject was found there."""
        key = (index, options)
        if key not in self._layers:
            self._layers[key] = self._extract(index, options)
            if len(self._layers) > _MAX_CACHED_LAYERS:
                self._layers.popitem(last=False)
        self._layers.move_to_end(key)
        return self._layers[key]

    def _extract(self, index: int, options: SegmentOptions) -> Layer | None:
        ready, (w, h) = self._ready, self.clip.size
        frame, hint = self.clip.frames[index], ready.track.boxes[index]
        # Work in a window around the tracked subject: faster, and it keeps
        # unrelated motion elsewhere in the frame out of the mask.
        region = expand(hint, 0.6, 32, (w, h)) if hint else (0, 0, w, h)
        x0, y0, x1, y1 = region
        crop = frame[y0:y1, x0:x1]

        if options.method == "ai":
            from .ai import load_segmenter  # optional dependency, loaded on demand
            soft = load_segmenter(options.ai_model).predict(crop)
            raw = cv2.threshold(soft, 127, 255, cv2.THRESH_BINARY)[1]
        else:
            background, known = ready.background.view(index, region, ready.track.boxes)
            raw = segment.hysteresis(segment.difference(crop, background, known), options.threshold)

        mask = segment.close_and_fill(raw, options.morph_size)
        near = expand(hint, 0.15, 4, (w, h)) if hint else None
        local = (near[0] - x0, near[1] - y0, near[2] - x0, near[3] - y0) if near else None
        mask = segment.pick_subject(mask, local, int(options.min_object_pct / 100 * w * h))
        mask = segment.grow(mask, options.dilate, options.erode)
        return compose.make_layer(frame, mask, region, ready.panorama.transforms[index],
                                  options.feather, ready.panorama.image)

    def render(self, keyframes: list[int], options: SegmentOptions = DEFAULT_OPTIONS,
               spacing: float = 1.0, opacity: float = 1.0, shadow: bool = True) -> np.ndarray:
        """Composite the chosen frames, earliest first, over the backdrop."""
        layers = [self.layer(i, options) for i in sorted(set(keyframes))]
        return compose.render(self.panorama.image, [x for x in layers if x is not None],
                              spacing=spacing, opacity=opacity, shadow=shadow)

    def thumbnail(self, index: int, height: int = 160) -> np.ndarray:
        """A square crop of frame ``index`` centred on the subject, for pose pickers."""
        frame, box = self.clip.frames[index], self.track.boxes[index]
        w, h = self.clip.size
        if box is not None:
            side = min(h, w, int(max(box[2] - box[0], box[3] - box[1]) * 1.6) + 16)
            x = max(0, min(w - side, (box[0] + box[2] - side) // 2))
            y = max(0, min(h - side, (box[1] + box[3] - side) // 2))
            frame = frame[y:y + side, x:x + side]
        width = max(1, round(frame.shape[1] * height / frame.shape[0]))
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
