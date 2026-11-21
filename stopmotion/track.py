"""Find where the subject is in every frame.

Runs on heavily downscaled frames, so tracking a whole clip costs about as
much as segmenting one or two frames at full resolution.  The track drives
keyframe selection, tells segmentation where to look, and lets the backdrop
be rebuilt with the subject masked out.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .panorama import Box, Panorama, build_panorama
from .segment import Blob, backdrop_in_frame, difference, find_blobs

_TRACK_SIDE = 480
_TRACK_THRESHOLD = 28
# How strongly the path prefers staying close to its previous position over
# jumping to a bigger blob.  Units: blob-area fraction per frame-diagonal.
_JUMP_PENALTY = 6.0


@dataclass
class Track:
    boxes: list[Box | None]   # subject box per frame, full-resolution frame px
    centers: np.ndarray       # (n, 2) subject centre per frame, frame px (NaN if not found)

    @property
    def found(self) -> np.ndarray:
        return ~np.isnan(self.centers[:, 0])


def _best_path(candidates: list[list[Blob]], positions: list[np.ndarray], diag: float) -> list[int | None]:
    """Choose one blob per frame so the path is big *and* smooth (Viterbi).

    Picking the largest blob independently per frame makes the track jump to
    a second athlete, a shadow, or a misaligned tree whenever one happens to
    be larger for a frame.
    """
    frames = [i for i, c in enumerate(candidates) if c]
    choice: list[int | None] = [None] * len(candidates)
    if not frames:
        return choice
    top = max(b.area for i in frames for b in candidates[i])
    score, back = [], []
    for step, i in enumerate(frames):
        reward = np.array([min(1.0, b.area / top) for b in candidates[i]])
        if step == 0:
            score.append(reward)
            back.append(np.zeros(len(reward), int))
            continue
        prev = frames[step - 1]
        jump = np.linalg.norm(positions[i][:, None] - positions[prev][None], axis=2) / diag
        total = score[-1][None] - _JUMP_PENALTY * jump
        back.append(total.argmax(axis=1))
        score.append(reward + total.max(axis=1))
    k = int(score[-1].argmax())
    for step in range(len(frames) - 1, -1, -1):
        choice[frames[step]] = k
        k = int(back[step][k])
    return choice


def track_subject(frames: list[np.ndarray], transforms: list[np.ndarray],
                  density: int = 12) -> Track:
    """Locate the moving subject in each frame of an aligned clip."""
    h, w = frames[0].shape[:2]
    scale = min(1.0, _TRACK_SIDE / max(h, w))
    small = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
             for f in frames] if scale < 1.0 else frames
    down, up = np.diag([scale, scale, 1.0]), np.diag([1 / scale, 1 / scale, 1.0])
    backdrop = build_panorama(small, [down @ t @ up for t in transforms], density=density)

    sh, sw = small[0].shape[:2]
    min_area = max(12, int(sw * sh * 0.0004))
    candidates: list[list[Blob]] = []
    positions: list[np.ndarray] = []
    for i, frame in enumerate(small):
        background, covered = backdrop_in_frame(backdrop, i, (0, 0, sw, sh))
        diff = difference(frame, background, covered, denoise=False)
        blobs = find_blobs(diff, _TRACK_THRESHOLD, min_area)
        candidates.append(blobs)
        centers = np.float32([b.center for b in blobs]).reshape(-1, 1, 2)
        positions.append(cv2.perspectiveTransform(centers, backdrop.transforms[i]).reshape(-1, 2)
                         if blobs else np.zeros((0, 2), np.float32))

    choice = _best_path(candidates, positions, float(np.hypot(sw, sh)))
    boxes: list[Box | None] = []
    centers = np.full((len(frames), 2), np.nan)
    for i, k in enumerate(choice):
        if k is None:
            boxes.append(None)
            continue
        blob = candidates[i][k]
        x0, y0, x1, y1 = blob.box
        boxes.append((int(x0 / scale), int(y0 / scale),
                      min(w, int(np.ceil(x1 / scale))), min(h, int(np.ceil(y1 / scale)))))
        centers[i] = (blob.center[0] / scale, blob.center[1] / scale)
    return Track(boxes=boxes, centers=centers)


def canvas_positions(track: Track, panorama: Panorama) -> np.ndarray:
    """Subject centres in canvas coordinates (NaN rows where not found)."""
    out = np.full_like(track.centers, np.nan)
    for i in np.flatnonzero(track.found):
        point = track.centers[i].reshape(1, 1, 2).astype(np.float32)
        out[i] = cv2.perspectiveTransform(point, panorama.transforms[i]).reshape(2)
    return out


def select_keyframes(positions: np.ndarray, count: int) -> list[int]:
    """Pick ``count`` frames spaced evenly along the subject's path.

    Even spacing in *distance travelled* (not time) spreads the poses out on
    the canvas: fast sections are not left sparse and slow sections do not
    pile up on top of each other.
    """
    n = len(positions)
    found = np.flatnonzero(~np.isnan(positions[:, 0]))
    if len(found) < 2 or len(found) < min(count, n) // 2:
        # No usable track: fall back to even spacing in time.
        return sorted(set(np.linspace(0, n - 1, min(count, n)).round().astype(int).tolist()))
    if len(found) <= count:
        return found.tolist()

    path = positions[found].copy()
    # Light smoothing so jitter in the detected centre does not inflate distance.
    kernel = np.ones(5) / 5
    for axis in range(2):
        padded = np.pad(path[:, axis], 2, mode="edge")
        path[:, axis] = np.convolve(padded, kernel, mode="valid")
    travelled = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    if travelled[-1] <= 0:
        picks = np.linspace(0, len(found) - 1, count).round().astype(int)
    else:
        targets = np.linspace(0, travelled[-1], count)
        picks = np.abs(travelled[None] - targets[:, None]).argmin(axis=1)
    return sorted(set(found[picks].tolist()))
