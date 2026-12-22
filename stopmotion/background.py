"""What a frame would look like without the subject.

The backdrop on the canvas is good enough to look at but not to subtract:
over a long pan, perspective and parallax leave it several pixels off any
single frame.  Here the background for frame *i* is rebuilt from its own
neighbours in time, warped precisely onto it.
"""

from __future__ import annotations

import cv2
import numpy as np

from .align import Alignment
from .geometry import Box, apply, corners, expand, overlap, translation
from .panorama import masked_median

_SAMPLES = 9
_MIN_VIEW = 0.35        # a neighbour must cover this much of the region to be useful
_MAX_CLEAR_SAMPLES = 16
_VOTES_WANTED = 3       # unobstructed views to collect for every part of the region
_GRID = 24              # cells per side when counting them


def _match_exposure(image: np.ndarray, target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Scale each channel of ``image`` so that it agrees with ``target``."""
    step = max(1, max(valid.shape) // 160)
    sample = np.s_[::step, ::step]
    both = valid[sample]
    if both.sum() < 50:
        return image
    ratio = np.median((target[sample][both] + 4.0) / (image[sample][both] + 4.0), axis=0)
    # cv2.multiply saturates and is far faster than a float round trip.
    return cv2.multiply(image, (*np.clip(ratio, 0.6, 1.6), 1.0))


class LocalBackground:
    def __init__(self, frames: list[np.ndarray], alignment: Alignment, fps: float,
                 reach_seconds: float = 1.2):
        self.frames = frames
        self.alignment = alignment
        self.reach = max(8, round(fps * reach_seconds))

    def view(self, index: int, region: Box,
             subject: list[Box | None] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Background seen through ``region`` of frame ``index``, and where it is known.

        With ``subject`` boxes, only frames in which the subject is somewhere
        else vote on a given spot, however far away in time those are.
        """
        x0, y0, x1, y1 = region
        size = x1 - x0, y1 - y0
        chosen = (self._unobstructed(index, region, subject) if subject
                  else self._spread(index, region))
        if not chosen:
            return np.zeros((size[1], size[0], 3), np.uint8), np.zeros((size[1], size[0]), bool)

        target = self.frames[index][y0:y1, x0:x1]
        stack, clear, seen = [], [], []
        for j, onto in chosen:
            t = translation(-x0, -y0) @ onto
            visible = self._visible(None, t, size)
            unblocked = self._visible(subject[j], t, size) if subject else visible
            # Auto-exposure drifts within a second.  Matching every neighbour
            # to this frame first keeps the vote from changing brightness
            # wherever the set of voters changes.
            stack.append(_match_exposure(cv2.warpPerspective(self.frames[j], t, size), target, unblocked))
            clear.append(unblocked)
            seen.append(visible)
        votes, seen = np.stack(clear), np.stack(seen)
        # A box is much looser than the subject itself, so where every view is
        # nominally blocked, the median of all of them is still a good guess.
        votes |= seen & ~votes.any(axis=0)
        return masked_median(np.stack(stack), votes), votes.any(axis=0)

    def _visible(self, blocked: Box | None, transform: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Where a transformed frame shows background: inside it, outside ``blocked``."""
        h, w = self.frames[0].shape[:2]
        mask = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillConvexPoly(mask, _polygon(transform, (2, 2, w - 2, h - 2)), 1)
        if blocked is not None:
            cv2.fillConvexPoly(mask, _polygon(transform, expand(blocked, 0.1, 4, (w, h))), 0)
        return mask > 0

    def _spread(self, index: int, region: Box) -> list[tuple[int, np.ndarray]]:
        """Neighbours spread evenly over the reach that still see the region."""
        h, w = self.frames[index].shape[:2]
        area = (region[2] - region[0]) * (region[3] - region[1])
        pool = []
        for j, onto in sorted(self.alignment.neighbours(index, self.reach).items()):
            back = apply(np.linalg.inv(onto), corners(region))
            if overlap((*back.min(axis=0), *back.max(axis=0)), (0, 0, w, h)) >= _MIN_VIEW * area:
                pool.append((j, onto))
        picks = np.linspace(0, len(pool) - 1, min(_SAMPLES, len(pool))).round().astype(int)
        return [pool[k] for k in picks]

    def _unobstructed(self, index: int, region: Box,
                      subject: list[Box | None]) -> list[tuple[int, np.ndarray]]:
        """The nearest frames that together show every part of the region.

        A skier making short turns towards the camera covers the same patch
        of snow for seconds, so a fixed time window is not enough: the search
        widens until each cell of a coarse grid has been seen often enough.
        """
        near = self.alignment.neighbours(index, self.reach)
        x0, y0, x1, y1 = region
        to_grid = np.diag([_GRID / (x1 - x0), _GRID / (y1 - y0), 1.0]) @ translation(-x0, -y0)
        votes = np.zeros((_GRID, _GRID), int)
        chosen = []
        # Every other frame: adjacent ones show nearly the same thing.
        order = sorted(range(index % 2, len(self.frames), 2), key=lambda j: abs(j - index))
        for j in order:
            if j == index:
                continue
            onto = near[j] if j in near else self.alignment.onto(index, j)
            clear = self._visible(subject[j], to_grid @ onto, (_GRID, _GRID))
            if (clear & (votes < _VOTES_WANTED)).sum() < 0.02 * _GRID ** 2:
                continue
            chosen.append((j, onto))
            votes += clear
            if len(chosen) == _MAX_CLEAR_SAMPLES or votes.min() >= _VOTES_WANTED:
                break
        return chosen


def _polygon(transform: np.ndarray, box: Box) -> np.ndarray:
    return np.clip(apply(transform, corners(box)), -1e5, 1e5).round().astype(np.int32)
