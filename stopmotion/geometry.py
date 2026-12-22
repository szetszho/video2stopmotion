"""Small helpers for 3x3 transforms and pixel boxes."""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 (x1, y1 exclusive)
Size = tuple[int, int]           # width, height


def translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float64)


def scaling(factor: float) -> np.ndarray:
    return np.diag([factor, factor, 1.0])


def rescaled(transform: np.ndarray, factor: float) -> np.ndarray:
    """The same motion, for images whose pixels are ``factor`` times as many."""
    return scaling(factor) @ transform @ scaling(1 / factor)


def apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform an (n, 2) array of points."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, transform).reshape(-1, 2)


def corners(box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def expand(box: Box, fraction: float, pad: int, size: Size) -> Box:
    """Grow ``box`` by ``fraction`` of its size plus ``pad`` px, clamped to ``size``."""
    x0, y0, x1, y1 = box
    gx, gy = int((x1 - x0) * fraction) + pad, int((y1 - y0) * fraction) + pad
    return max(0, x0 - gx), max(0, y0 - gy), min(size[0], x1 + gx), min(size[1], y1 + gy)


def overlap(a: Box, b: Box) -> int:
    """Area shared by two boxes."""
    return (max(0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0, min(a[3], b[3]) - max(a[1], b[1])))


def shrink_to(image: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so the longer side is at most ``max_side`` (never upscales)."""
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image
    scale = max_side / max(h, w)
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
