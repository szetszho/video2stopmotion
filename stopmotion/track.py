"""Find where the subject is in every frame, and choose poses along its path.

Runs on heavily downscaled frames.  The track drives keyframe selection,
tells segmentation where to look, and lets the backdrop be built with the
subject masked out.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .align import Alignment
from .background import LocalBackground
from .geometry import Box, apply, rescaled, shrink_to
from .segment import Blob, difference, find_blobs

_TRACK_SIDE = 480
_TRACK_THRESHOLD = 30
_MIN_AREA = 0.0008       # of the frame
# Path scoring, in units of "one frame showing a full-strength blob".
_JUMP_COST = 8.0         # per frame-diagonal moved between linked blobs
_COLOUR_COST = 1.0       # for a complete change of colours
_SKIP_COST = 0.15        # per frame in which the subject is not seen
_MAX_SKIP = 12


@dataclass
class Track:
    boxes: list[Box | None]   # subject box per frame, full-resolution frame px
    centers: np.ndarray       # (n, 2) subject centre per frame, frame px (NaN if not found)

    @property
    def found(self) -> np.ndarray:
        return ~np.isnan(self.centers[:, 0])


def _best_path(candidates: list[list[Blob]], diagonal: float) -> dict[int, Blob]:
    """The most plausible single object through the clip (dynamic programming).

    Movement is judged in *frame* coordinates: whoever films a sport keeps
    the athlete in view, so the subject drifts slowly across the frame while
    trees, posts and other parallax sweep through it.  Frames may be skipped,
    so a subject passing behind something is picked up again afterwards.
    """
    top = max((b.strength for blobs in candidates for b in blobs), default=0)
    if top == 0:
        return {}
    centers = [np.array([b.center for b in blobs]).reshape(-1, 2) for blobs in candidates]
    colours = [np.array([b.colour for b in blobs]) for blobs in candidates]
    scores: list[np.ndarray] = []
    links: list[list[tuple[int, int] | None]] = []
    for i, blobs in enumerate(candidates):
        reward = np.array([np.sqrt(b.strength / top) for b in blobs])
        best, link = np.zeros(len(blobs)), [None] * len(blobs)
        for j in range(max(0, i - _MAX_SKIP - 1), i):
            if not blobs or not candidates[j]:
                continue
            jump = np.linalg.norm(centers[i][:, None] - centers[j][None], axis=2) / diagonal
            change = 1.0 - colours[i] @ colours[j].T
            total = (scores[j][None] - _JUMP_COST * jump - _COLOUR_COST * change
                     - _SKIP_COST * (i - j - 1))
            pick = total.argmax(axis=1)
            value = total[np.arange(len(blobs)), pick]
            for k in np.flatnonzero(value > best):
                best[k], link[k] = value[k], (j, int(pick[k]))
        scores.append(reward + best)
        links.append(link)

    i = max((i for i in range(len(scores)) if len(scores[i])), key=lambda i: scores[i].max())
    node: tuple[int, int] | None = (i, int(scores[i].argmax()))
    path = {}
    while node is not None:
        i, k = node
        path[i] = candidates[i][k]
        node = links[i][k]
    return path


def track_subject(frames: list[np.ndarray], alignment: Alignment, fps: float) -> Track:
    """Locate the moving subject in each frame of an aligned clip."""
    h, w = frames[0].shape[:2]
    small = [shrink_to(f, _TRACK_SIDE) for f in frames]
    sh, sw = small[0].shape[:2]
    scale = sw / w
    background = LocalBackground(
        small, Alignment(to_reference=alignment.to_reference, lost=alignment.lost,
                         steps=[rescaled(s, scale) for s in alignment.steps]), fps)
    candidates = []
    for i, frame in enumerate(small):
        diff = difference(frame, *background.view(i, (0, 0, sw, sh)), denoise=False)
        candidates.append(find_blobs(frame, diff, _TRACK_THRESHOLD, max(12, int(sw * sh * _MIN_AREA))))

    boxes: list[Box | None] = [None] * len(frames)
    centers = np.full((len(frames), 2), np.nan)
    for i, blob in _best_path(candidates, float(np.hypot(sw, sh))).items():
        x0, y0, x1, y1 = (v / scale for v in blob.box)
        boxes[i] = (int(x0), int(y0), min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1))))
        centers[i] = np.array(blob.center) / scale
    return Track(boxes=boxes, centers=centers)


def canvas_positions(track: Track, transforms: list[np.ndarray]) -> np.ndarray:
    """Subject centres in canvas coordinates (NaN rows where not found)."""
    out = np.full_like(track.centers, np.nan)
    for i in np.flatnonzero(track.found):
        out[i] = apply(transforms[i], track.centers[i])[0]
    return out


def select_keyframes(positions: np.ndarray, count: int) -> list[int]:
    """Pick ``count`` frames spaced evenly along the subject's path.

    Even spacing in *distance travelled* (not time) spreads the poses out on
    the canvas: fast sections are not left sparse and slow sections do not
    pile up on top of each other.
    """
    n = len(positions)
    found = np.flatnonzero(~np.isnan(positions[:, 0]))
    if len(found) < 2:
        # No usable track: fall back to even spacing in time.
        return sorted(set(np.linspace(0, n - 1, min(count, n)).round().astype(int).tolist()))
    if len(found) <= count:
        return found.tolist()

    # Light smoothing so jitter in the detected centre does not inflate distance.
    path = cv2.blur(positions[found], (1, 5), borderType=cv2.BORDER_REPLICATE)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    travelled = np.concatenate([[0.0], np.cumsum(steps + 1e-6)])
    targets = np.linspace(0, travelled[-1], count)
    picks = np.abs(travelled[None] - targets[:, None]).argmin(axis=1)
    return sorted(set(found[picks].tolist()))
