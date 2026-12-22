"""Panoramic backdrop: the clean, subject-free background on an expanded canvas."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Box, Size, apply, corners, scaling, translation

# Pixels per tile when blending.  Bounds peak memory whatever the canvas size.
_TILE_PIXELS = 1_000_000
# Samples further than this from the median (0-255 levels) are rejected.
_INLIER_RANGE = 70.0
_MAX_LOG_GAIN = 0.12
# Largest camera movement between frames used, as a fraction of the short side.
_MAX_STRIDE = 0.2


@dataclass
class Panorama:
    image: np.ndarray               # BGR canvas
    transforms: list[np.ndarray]    # frame -> canvas, one per clip frame

    @property
    def size(self) -> Size:
        h, w = self.image.shape[:2]
        return w, h


def _canvas_layout(frame_size: Size, transforms: list[np.ndarray],
                   max_dim: int) -> tuple[Size, np.ndarray]:
    outline = np.concatenate([apply(t, corners((0, 0, *frame_size))) for t in transforms])
    low, high = np.floor(outline.min(axis=0)), np.ceil(outline.max(axis=0))
    extent = high - low
    scale = min(1.0, max_dim / extent.max())
    size = max(1, int(extent[0] * scale)), max(1, int(extent[1] * scale))
    return size, scaling(scale) @ translation(-low[0], -low[1])


def masked_median(stack: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-pixel (lower) median over axis 0 of a uint8 stack, ignoring invalid samples.

    Invalid samples are pushed to the top of a sort.  The sort is an odd-even
    transposition network: for a dozen images, vectorised min/max over whole
    images is many times faster than sorting each pixel's short column.
    """
    values = [np.where(v[..., None], s, np.uint8(255)) for s, v in zip(stack, valid, strict=True)]
    for step in range(len(values)):
        for k in range(step % 2, len(values) - 1, 2):
            values[k], values[k + 1] = (cv2.min(values[k], values[k + 1]),
                                        cv2.max(values[k], values[k + 1]))
    middle = np.maximum(valid.sum(axis=0) - 1, 0) // 2
    median = values[0]
    for k in range(1, int(middle.max(initial=0)) + 1):
        cv2.copyTo(values[k], (middle == k).astype(np.uint8), median)
    return median


def _exposure_gains(frames: list[np.ndarray], transforms: list[np.ndarray], size: Size) -> np.ndarray:
    """Per-frame, per-channel gains that make overlapping frames agree.

    Solved jointly over all overlapping pairs on a small canvas, with a weak
    pull towards 1 so the overall brightness of the clip is preserved.
    """
    shrink = min(1.0, 400 / max(size))
    small = max(1, int(size[0] * shrink)), max(1, int(size[1] * shrink))
    h, w = frames[0].shape[:2]
    views, masks = [], []
    for frame, t in zip(frames, transforms, strict=True):
        m = scaling(shrink) @ t
        views.append(cv2.warpPerspective(frame, m, small, flags=cv2.INTER_AREA).astype(np.float32))
        masks.append(cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, small,
                                         flags=cv2.INTER_NEAREST) > 0)
    n = len(frames)
    rows, targets = [np.eye(n) * 0.5], [np.zeros((n, 3))]
    for i in range(n):
        for j in range(i + 1, n):
            both = masks[i] & masks[j]
            if both.sum() < 0.1 * masks[i].sum():
                continue
            row = np.zeros((1, n))
            row[0, i], row[0, j] = 1, -1
            ratio = np.log((views[j][both] + 4) / (views[i][both] + 4))
            rows.append(row)
            targets.append(np.median(ratio, axis=0)[None])
    solution = np.linalg.lstsq(np.vstack(rows), np.vstack(targets), rcond=None)[0]
    # Exposure that ramps through a whole pan would otherwise push one end into
    # clipping.  Scaling, not clamping, shares the remainder over all seams.
    solution *= min(1.0, _MAX_LOG_GAIN / max(np.abs(solution).max(), 1e-9))
    return np.exp(solution)


def _edge_falloff(size: Size) -> np.ndarray:
    """Weight that peaks in the middle of a frame and falls to 0 at its border.

    It falls steeply, so that at any spot one frame dominates and the others
    only cross-fade near the hand-over.  Averaging all frames equally would
    blur detail wherever they are a pixel or two apart.
    """
    w, h = size
    x = 1 - np.abs(np.linspace(-1, 1, w))[None]
    y = np.minimum(1, 4 * (1 - np.abs(np.linspace(-1, 1, h))))[:, None]
    return ((x * y) ** 4).astype(np.float32)


def _soft_box(box: Box, size: Size) -> np.ndarray:
    """0 inside ``box``, rising smoothly to 1 around it, so it leaves no edge."""
    keep = np.ones((size[1], size[0]), np.float32)
    keep[box[1]:box[3], box[0]:box[2]] = 0
    k = max(size) // 30 | 1
    return np.minimum(cv2.blur(keep, (k, k)), keep)


def _choose_frames(transforms: list[np.ndarray], size: Size, density: int) -> list[int]:
    """At least ``density`` frames, evenly spaced in time, plus more during fast pans.

    Every spot needs several views, both to vote the subject out and to fade
    gradually between exposures, so consecutive picks must overlap well.
    """
    n = len(transforms)
    centers = np.concatenate([apply(t, np.array([[size[0] / 2, size[1] / 2]])) for t in transforms])
    span = min(size) * abs(transforms[n // 2][0, 0])
    moved = np.linalg.norm(np.diff(centers, axis=0), axis=1) / (_MAX_STRIDE * span)
    # Progress through the clip, measured in "picks due" by time or by motion.
    due = np.concatenate([[0.0], np.cumsum(np.maximum(moved, max(2, density - 1) / max(1, n - 1)))])
    picks = np.searchsorted(due, np.arange(0, due[-1] + 1e-6)).tolist()
    return sorted({min(p, n - 1) for p in picks} | {n - 1})


def build_panorama(frames: list[np.ndarray], transforms: list[np.ndarray],
                   density: int = 12, max_dim: int = 6000,
                   exclude: list[Box | None] | None = None) -> Panorama:
    """Blend a sparse subset of aligned frames into a backdrop.

    A median rejects anything that moves; the samples that agree with it are
    then averaged with weights that fade out towards each frame's border, so
    no seam shows where a frame begins or ends.  ``exclude`` gives, per
    frame, a box that should not contribute — the subject's location — which
    keeps it out even where only one or two frames cover the canvas.
    """
    h, w = frames[0].shape[:2]
    (canvas_w, canvas_h), to_canvas = _canvas_layout((w, h), transforms, max_dim)
    transforms = [to_canvas @ t for t in transforms]

    used = _choose_frames(transforms, (w, h), density)
    gains = _exposure_gains([frames[i] for i in used], [transforms[i] for i in used],
                            (canvas_w, canvas_h))
    falloff = _edge_falloff((w, h))
    sources = []
    for i, gain in zip(used, gains, strict=True):
        allowed = falloff + 1e-4
        box = exclude[i] if exclude else None
        if box is not None:
            allowed = allowed * _soft_box(box, (w, h))
        # Never quite zero: if nothing else covers a spot, the subject is
        # still better there than a hole.
        allowed = np.maximum(allowed, 1e-9)
        lit = np.clip(frames[i] * gain, 0, 255).astype(np.uint8)
        sources.append((lit, allowed, transforms[i]))

    image = np.zeros((canvas_h, canvas_w, 3), np.uint8)
    rows = max(32, _TILE_PIXELS // canvas_w)
    for y in range(0, canvas_h, rows):
        tile = image[y:y + rows]
        _blend_tile(tile, [(s, a, translation(0, -y) @ t) for s, a, t in sources])
    return Panorama(image=image, transforms=transforms)


def _blend_tile(tile: np.ndarray, sources: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    size = tile.shape[1], tile.shape[0]
    pixels, weights = [], []
    for image, allowed, t in sources:
        weight = cv2.warpPerspective(allowed, t, size)
        if weight.any():
            pixels.append(cv2.warpPerspective(image, t, size, borderMode=cv2.BORDER_REPLICATE))
            weights.append(weight)
    if not pixels:
        return
    stack, weight = np.stack(pixels), np.stack(weights)
    clear = weight > 5e-5
    voters = np.where(clear.any(axis=0), clear, weight > 0)
    median = masked_median(stack, voters)

    total = np.zeros(tile.shape, np.float32)
    norm = np.zeros((*tile.shape[:2], 1), np.float32)
    # Judge outliers on blurred images, so that fine detail a pixel out of
    # place is not mistaken for something that moved.
    smooth_median = cv2.blur(median, (7, 7))
    for sample, w, vote in zip(stack, weight, voters, strict=True):
        distance = cv2.absdiff(cv2.blur(sample, (7, 7)), smooth_median).max(axis=2).astype(np.float32)
        w = (w * vote * np.clip(1 - distance / _INLIER_RANGE, 0, 1))[..., None]
        total += sample * w
        norm += w
    covered = voters.any(axis=0)
    blended = np.where(norm > 1e-8, total / np.maximum(norm, 1e-8), median)
    tile[covered] = blended[covered].round().astype(np.uint8)
