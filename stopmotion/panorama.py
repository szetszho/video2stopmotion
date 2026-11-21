"""Panoramic backdrop: the clean, subject-free background on an expanded canvas."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive)

# Pixels per tile when computing the median.  Bounds peak memory to roughly
# density x 3 bytes x this, independent of canvas size.
_TILE_PIXELS = 1_500_000


@dataclass
class Panorama:
    image: np.ndarray               # BGR canvas
    coverage: np.ndarray            # uint8, 255 where at least one frame contributed
    transforms: list[np.ndarray]    # frame -> canvas, one per clip frame

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h


def _canvas_layout(frame_size: tuple[int, int], transforms: list[np.ndarray],
                   max_dim: int) -> tuple[int, int, np.ndarray]:
    w, h = frame_size
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    warped = np.concatenate([cv2.perspectiveTransform(corners, t) for t in transforms])
    min_x, min_y = np.floor(warped.min(axis=(0, 1))).astype(int)
    max_x, max_y = np.ceil(warped.max(axis=(0, 1))).astype(int)
    canvas_w, canvas_h = int(max_x - min_x), int(max_y - min_y)

    to_canvas = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float64)
    if max(canvas_w, canvas_h) > max_dim:
        scale = max_dim / max(canvas_w, canvas_h)
        to_canvas = np.diag([scale, scale, 1.0]) @ to_canvas
        canvas_w, canvas_h = max(1, int(canvas_w * scale)), max(1, int(canvas_h * scale))
    return canvas_w, canvas_h, to_canvas


def _masked_median(stack: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel median over axis 0, ignoring samples where ``valid`` is False.

    Works in uint8 by pushing invalid samples to the top of a sort — about
    4x less memory and much faster than a float NaN-median.
    """
    values = np.where(valid[..., None], stack, 255)
    values.sort(axis=0)
    count = valid.sum(axis=0)
    middle = np.clip((count - 1) // 2, 0, None)[None, ..., None]
    return np.take_along_axis(values, middle, axis=0)[0], count


def build_panorama(frames: list[np.ndarray], transforms: list[np.ndarray],
                   density: int = 12, max_dim: int = 6000,
                   exclude: list[Box | None] | None = None) -> Panorama:
    """Median-blend a sparse subset of aligned frames into a backdrop.

    ``transforms`` map each frame into a shared reference frame (see
    ``align.align_frames``).  ``exclude`` optionally gives, per frame, a box
    that should not contribute — pass the subject's location to keep it out
    of the backdrop even where only one or two frames cover the canvas.
    """
    h, w = frames[0].shape[:2]
    canvas_w, canvas_h, to_canvas = _canvas_layout((w, h), transforms, max_dim)
    canvas_transforms = [to_canvas @ t for t in transforms]

    n_used = max(1, min(max(3, density), len(frames)))
    used = sorted(set(np.linspace(0, len(frames) - 1, n_used).round().astype(int).tolist()))

    image = np.zeros((canvas_h, canvas_w, 3), np.uint8)
    coverage = np.zeros((canvas_h, canvas_w), np.uint8)
    edge_kernel = np.ones((3, 3), np.uint8)
    rows_per_tile = max(32, _TILE_PIXELS // max(1, canvas_w))

    for y0 in range(0, canvas_h, rows_per_tile):
        tile_h = min(rows_per_tile, canvas_h - y0)
        shift = np.array([[1, 0, 0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
        pixels, valid, keep = [], [], []
        for i in used:
            m = shift @ canvas_transforms[i]
            footprint = np.full((h, w), 255, np.uint8)
            mask = cv2.warpPerspective(footprint, m, (canvas_w, tile_h), flags=cv2.INTER_NEAREST)
            if not mask.any():
                continue
            # Shave the warp border, where interpolation blends in black.
            mask = cv2.erode(mask, edge_kernel)
            pixels.append(cv2.warpPerspective(frames[i], m, (canvas_w, tile_h)))
            valid.append(mask > 0)
            box = exclude[i] if exclude else None
            if box is not None:
                footprint[box[1]:box[3], box[0]:box[2]] = 0
                kept = cv2.warpPerspective(footprint, m, (canvas_w, tile_h), flags=cv2.INTER_NEAREST)
                keep.append(valid[-1] & (kept > 0))
            else:
                keep.append(valid[-1])
        if not pixels:
            continue

        stack, valid_arr, keep_arr = np.stack(pixels), np.stack(valid), np.stack(keep)
        median, count = _masked_median(stack, keep_arr)
        # Where excluding the subject left nothing, fall back to every frame.
        starved = (count == 0) & valid_arr.any(axis=0)
        if starved.any():
            fallback, _ = _masked_median(stack, valid_arr)
            median[starved] = fallback[starved]
        covered = valid_arr.any(axis=0)
        median[~covered] = 0
        image[y0:y0 + tile_h] = median
        coverage[y0:y0 + tile_h] = covered.astype(np.uint8) * 255

    return Panorama(image=image, coverage=coverage, transforms=canvas_transforms)
