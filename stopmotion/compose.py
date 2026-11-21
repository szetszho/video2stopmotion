"""Layers and final compositing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .panorama import Box

_SHADOW_STRENGTH = 0.15
_SHADOW_BLUR = 21


@dataclass
class Layer:
    """One cut-out pose: a small patch plus where it sits on the canvas."""

    image: np.ndarray               # BGR patch
    alpha: np.ndarray               # uint8 patch, 255 = subject
    origin: tuple[int, int]         # canvas x, y of the patch's top-left
    center: tuple[float, float]     # subject centroid on the canvas


def make_layer(frame: np.ndarray, mask: np.ndarray, region: Box,
               to_canvas: np.ndarray, feather: int) -> Layer | None:
    """Warp a frame-space cut-out (``mask`` covers ``region``) onto the canvas."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    pad = _SHADOW_BLUR + 2 * feather + 2
    x0, y0 = region[0], region[1]
    corners = np.float32([[xs.min() + x0, ys.min() + y0], [xs.max() + x0 + 1, ys.min() + y0],
                          [xs.max() + x0 + 1, ys.max() + y0 + 1], [xs.min() + x0, ys.max() + y0 + 1]])
    on_canvas = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), to_canvas).reshape(-1, 2)
    left, top = np.floor(on_canvas.min(axis=0)).astype(int) - pad
    right, bottom = np.ceil(on_canvas.max(axis=0)).astype(int) + pad
    size = (int(right - left), int(bottom - top))

    to_patch = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], dtype=np.float64) @ to_canvas
    image = cv2.warpPerspective(frame, to_patch, size, borderMode=cv2.BORDER_REPLICATE)
    from_region = to_patch @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
    alpha = cv2.warpPerspective(mask, from_region, size)
    if feather > 0:
        k = feather * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)

    moments = cv2.moments(alpha)
    if moments["m00"] == 0:
        return None
    center = (left + moments["m10"] / moments["m00"], top + moments["m01"] / moments["m00"])
    return Layer(image=image, alpha=alpha, origin=(int(left), int(top)), center=center)


def spread_offsets(layers: list[Layer], spacing: float) -> list[tuple[float, float]]:
    """Per-layer shifts that scale distances from the group's centre by ``spacing``."""
    if len(layers) < 2 or abs(spacing - 1.0) < 1e-3:
        return [(0.0, 0.0)] * len(layers)
    centers = np.array([layer.center for layer in layers])
    shifts = (centers - centers.mean(axis=0)) * (spacing - 1.0)
    return [tuple(s) for s in shifts]


def render(backdrop: np.ndarray, layers: list[Layer], spacing: float = 1.0,
           opacity: float = 1.0, shadow: bool = True) -> np.ndarray:
    """Composite layers over the backdrop, in order.

    Only each layer's own patch is blended, so this takes milliseconds and
    can be re-run on every slider change.  When ``spacing`` pushes poses
    past the edge of the backdrop the canvas grows (black) to fit them.
    """
    offsets = spread_offsets(layers, spacing)
    h, w = backdrop.shape[:2]
    placed = []
    left = top = 0
    right, bottom = w, h
    for layer, (dx, dy) in zip(layers, offsets):
        x, y = layer.origin[0] + int(round(dx)), layer.origin[1] + int(round(dy))
        ph, pw = layer.alpha.shape
        placed.append((layer, x, y))
        if abs(dx) > 0.5 or abs(dy) > 0.5:
            left, top = min(left, x), min(top, y)
            right, bottom = max(right, x + pw), max(bottom, y + ph)

    if (left, top, right, bottom) == (0, 0, w, h):
        canvas = backdrop.copy()
    else:
        canvas = np.zeros((bottom - top, right - left, 3), np.uint8)
        canvas[-top:-top + h, -left:-left + w] = backdrop
    ch, cw = canvas.shape[:2]

    for layer, x, y in placed:
        x, y = x - left, y - top
        ph, pw = layer.alpha.shape
        cx0, cy0, cx1, cy1 = max(0, x), max(0, y), min(cw, x + pw), min(ch, y + ph)
        if cx0 >= cx1 or cy0 >= cy1:
            continue
        window = (slice(cy0 - y, cy1 - y), slice(cx0 - x, cx1 - x))
        alpha = layer.alpha[window].astype(np.float32) / 255.0
        target = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
        if shadow:
            halo = cv2.GaussianBlur(layer.alpha, (_SHADOW_BLUR, _SHADOW_BLUR), 10)[window]
            target *= (1.0 - halo.astype(np.float32) / 255.0 * _SHADOW_STRENGTH)[..., None]
        a = (alpha * opacity)[..., None]
        target = target * (1.0 - a) + layer.image[window].astype(np.float32) * a
        canvas[cy0:cy1, cx0:cx1] = np.clip(target, 0, 255).astype(np.uint8)
    return canvas
