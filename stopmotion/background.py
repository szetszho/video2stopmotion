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
_MIN_VIEW = 0.35  # a neighbour must cover this much of the region to be useful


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

        ``subject`` boxes, when available, keep neighbours in which the
        subject still covers the same spot from voting there.
        """
        h, w = self.frames[index].shape[:2]
        x0, y0, x1, y1 = region
        size = x1 - x0, y1 - y0
        target = self.frames[index][y0:y1, x0:x1]
        stack, valid = [], []
        for j, onto in self._choose(index, region, subject):
            t = translation(-x0, -y0) @ onto
            usable = np.full((h, w), 255, np.uint8)
            if subject and subject[j]:
                bx0, by0, bx1, by1 = expand(subject[j], 0.1, 4, (w, h))
                usable[by0:by1, bx0:bx1] = 0
            mask = cv2.warpPerspective(usable, t, size, flags=cv2.INTER_NEAREST)
            mask = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
            # Auto-exposure drifts within a second.  Matching every neighbour
            # to this frame first keeps the vote from changing brightness
            # wherever the set of voters changes.
            stack.append(_match_exposure(cv2.warpPerspective(self.frames[j], t, size), target, mask))
            valid.append(mask)
        if not stack:
            return np.zeros((size[1], size[0], 3), np.uint8), np.zeros((size[1], size[0]), bool)
        votes = np.stack(valid)
        return masked_median(np.stack(stack), votes), votes.any(axis=0)

    def _choose(self, index: int, region: Box, subject: list[Box | None] | None):
        """Neighbours to vote: all must see the region; prefer unobstructed views."""
        area = (region[2] - region[0]) * (region[3] - region[1])
        here = subject[index] if subject else None
        clear, blocked = [], []
        for j, onto in self.alignment.neighbours(index, self.reach).items():
            back = apply(np.linalg.inv(onto), corners(region))
            seen = (*np.floor(back.min(axis=0)).astype(int), *np.ceil(back.max(axis=0)).astype(int))
            h, w = self.frames[j].shape[:2]
            if overlap(seen, (0, 0, w, h)) < _MIN_VIEW * area:
                continue
            if here and subject[j]:
                there = apply(onto, corners(subject[j]))
                moved = (*there.min(axis=0), *there.max(axis=0))
                size = (here[2] - here[0]) * (here[3] - here[1])
                (blocked if overlap(moved, here) > 0.1 * size else clear).append((j, onto))
            else:
                clear.append((j, onto))
        pool = clear if len(clear) >= 3 else clear + blocked
        if here and subject:  # nearest unobstructed views align best
            pool.sort(key=lambda item: abs(item[0] - index))
            pool = pool[:_SAMPLES * 2]
        pool.sort(key=lambda item: item[0])
        picks = np.linspace(0, len(pool) - 1, min(_SAMPLES, len(pool))).round().astype(int)
        return [pool[k] for k in picks]
