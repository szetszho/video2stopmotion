"""The staged pipeline behind both the web UI and the CLI.

``Session.prepare`` does the expensive, once-per-clip work (alignment,
tracking, backdrop).  Everything after that — choosing poses, re-spacing,
changing opacity — reuses cached results and returns in well under a second,
which is what makes interactive refinement possible.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import compose, segment, track
from .align import Progress, align_frames
from .compose import Layer
from .panorama import Panorama, build_panorama
from .video import Clip


@dataclass(frozen=True)
class SegmentOptions:
    """How the subject is cut out.  Hashable: used as a cache key."""

    method: str = "classical"       # "classical" (background subtraction) or "ai"
    ai_model: str = "u2netp"
    threshold: int = 35             # classical only: lower = more sensitive
    morph_size: int = 7             # gap-closing kernel
    dilate: int = 0
    erode: int = 0
    feather: int = 3                # edge softness in px
    min_object_pct: float = 0.05    # ignore blobs smaller than this % of the frame


class Session:
    def __init__(self, clip: Clip):
        if len(clip) == 0:
            raise ValueError("Clip has no frames.")
        self.clip = clip
        self.panorama: Panorama | None = None
        self.track: track.Track | None = None
        self.positions: np.ndarray | None = None
        self._layers: dict[tuple[int, SegmentOptions], Layer | None] = {}
        self._segmenters: dict[str, object] = {}
        self._thumbnails: dict[tuple[int, int], np.ndarray] = {}

    # ── Stage 1: once per clip ──────────────────────────────────────────
    def prepare(self, align_method: str = "orb", backdrop_density: int = 12,
                progress: Progress | None = None) -> None:
        report = progress or (lambda fraction, message: None)
        frames = self.clip.frames
        report(0.0, "Aligning frames")
        transforms = align_frames(
            frames, method=align_method,
            progress=lambda f, m: report(0.6 * f, m))
        report(0.6, "Tracking subject")
        self.track = track.track_subject(frames, transforms, density=backdrop_density)
        report(0.8, "Building backdrop")
        size = (frames[0].shape[1], frames[0].shape[0])
        exclude = [segment.expand_box(b, 0.35, 12, size) if b else None for b in self.track.boxes]
        self.panorama = build_panorama(frames, transforms, density=backdrop_density, exclude=exclude)
        self.positions = track.canvas_positions(self.track, self.panorama)
        self._layers.clear()
        self._thumbnails.clear()
        report(1.0, "Ready")

    @property
    def ready(self) -> bool:
        return self.panorama is not None

    def _require_ready(self) -> None:
        if not self.ready:
            raise RuntimeError("Call prepare() first.")

    # ── Stage 2: cheap, repeatable ──────────────────────────────────────
    def auto_keyframes(self, count: int) -> list[int]:
        self._require_ready()
        return track.select_keyframes(self.positions, count)

    def layer(self, index: int, options: SegmentOptions = SegmentOptions()) -> Layer | None:
        """Cut-out for one frame, or None if no subject was found there."""
        self._require_ready()
        key = (index, options)
        if key not in self._layers:
            self._layers[key] = self._extract(index, options)
        return self._layers[key]

    def _extract(self, index: int, options: SegmentOptions) -> Layer | None:
        frame = self.clip.frames[index]
        h, w = frame.shape[:2]
        hint = self.track.boxes[index]
        # Work in a window around the tracked subject: faster, and it keeps
        # unrelated motion elsewhere in the frame out of the mask.
        region = segment.expand_box(hint, 0.6, 32, (w, h)) if hint else (0, 0, w, h)
        x0, y0, x1, y1 = region
        crop = frame[y0:y1, x0:x1]

        if options.method == "ai":
            _, raw = cv2.threshold(self._segmenter(options.ai_model).predict(crop),
                                   127, 255, cv2.THRESH_BINARY)
        elif options.method == "classical":
            background, covered = segment.backdrop_in_frame(self.panorama, index, region)
            raw = segment.classical_mask(crop, background, covered, options.threshold)
        else:
            raise ValueError(f"Unknown segmentation method: {options.method!r}")

        local_hint = (hint[0] - x0, hint[1] - y0, hint[2] - x0, hint[3] - y0) if hint else None
        min_area = int(options.min_object_pct / 100.0 * w * h)
        mask = segment.close_and_fill(raw, options.morph_size)
        mask = segment.pick_subject(mask, local_hint, min_area)
        mask = segment.grow(mask, options.dilate, options.erode)
        return compose.make_layer(frame, mask, region, self.panorama.transforms[index],
                                  options.feather)

    def _segmenter(self, model: str):
        if model not in self._segmenters:
            from .ai import Segmenter  # optional dependency, loaded on demand
            self._segmenters[model] = Segmenter(model)
        return self._segmenters[model]

    def render(self, keyframes: list[int], options: SegmentOptions = SegmentOptions(),
               spacing: float = 1.0, opacity: float = 1.0, shadow: bool = True) -> np.ndarray:
        """Composite the chosen frames, earliest first, over the backdrop."""
        self._require_ready()
        layers = [self.layer(i, options) for i in sorted(set(keyframes))]
        return compose.render(self.panorama.image, [l for l in layers if l is not None],
                              spacing=spacing, opacity=opacity, shadow=shadow)

    def thumbnail(self, index: int, height: int = 160) -> np.ndarray:
        """A crop of frame ``index`` centred on the subject, for pose pickers."""
        self._require_ready()
        key = (index, height)
        if key not in self._thumbnails:
            frame = self.clip.frames[index]
            h, w = frame.shape[:2]
            box = self.track.boxes[index]
            if box is not None:
                side = min(h, w, int(max(box[2] - box[0], box[3] - box[1]) * 1.6) + 16)
                cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
                x0 = max(0, min(w - side, cx - side // 2))
                y0 = max(0, min(h - side, cy - side // 2))
                frame = frame[y0:y0 + side, x0:x0 + side]
            scale = height / frame.shape[0]
            self._thumbnails[key] = cv2.resize(
                frame, (max(1, round(frame.shape[1] * scale)), height),
                interpolation=cv2.INTER_AREA)
        return self._thumbnails[key]
