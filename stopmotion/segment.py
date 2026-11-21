"""Subject segmentation by background subtraction.

Everything here works in *frame* coordinates on a small region around the
subject: the backdrop is warped back into the frame, so the frame's own
pixels are never resampled before being compared or cut out.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .panorama import Box, Panorama


@dataclass(frozen=True)
class Blob:
    box: Box
    area: int
    center: tuple[float, float]


def expand_box(box: Box, frac: float, pad: int, size: tuple[int, int]) -> Box:
    """Grow ``box`` by ``frac`` of its size plus ``pad`` px, clamped to ``size`` (w, h)."""
    x0, y0, x1, y1 = box
    gx, gy = int((x1 - x0) * frac) + pad, int((y1 - y0) * frac) + pad
    return (max(0, x0 - gx), max(0, y0 - gy), min(size[0], x1 + gx), min(size[1], y1 + gy))


def backdrop_in_frame(panorama: Panorama, index: int, region: Box) -> tuple[np.ndarray, np.ndarray]:
    """The backdrop (and its coverage mask) as seen through ``region`` of frame ``index``."""
    x0, y0, x1, y1 = region
    to_region = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
    m = to_region @ np.linalg.inv(panorama.transforms[index])
    size = (x1 - x0, y1 - y0)
    background = cv2.warpPerspective(panorama.image, m, size)
    covered = cv2.warpPerspective(panorama.coverage, m, size, flags=cv2.INTER_NEAREST)
    return background, covered


def difference(frame: np.ndarray, background: np.ndarray, covered: np.ndarray,
               denoise: bool = True) -> np.ndarray:
    """Per-pixel distance between a frame region and the backdrop (uint8).

    * Edge-preserving denoise removes codec block noise that otherwise
      speckles the mask.
    * Exposure is matched on the overlapping pixels only — matching global
      means would be wrong whenever the pan changes what is in view.
    * Each pixel is compared with the *range* of backdrop values in its 3x3
      neighbourhood, so a one-pixel alignment error along a sharp background
      edge scores zero instead of drawing an outline that can fuse with the
      subject.
    * The maximum over colour channels keeps saturated differences (a red
      jacket on green) that a grayscale average would wash out.
    """
    if denoise:
        frame = cv2.bilateralFilter(frame, 7, 50, 50)
    valid = cv2.erode(covered, np.ones((5, 5), np.uint8)) > 0
    if not valid.any():
        return np.zeros(frame.shape[:2], np.uint8)

    frame_f = frame.astype(np.float32)
    frame_mean = frame_f[valid].mean(axis=0)
    back_mean = background[valid].astype(np.float32).mean(axis=0)
    gain = np.clip(back_mean / np.maximum(frame_mean, 1.0), 0.7, 1.4)
    matched = np.clip(frame_f * gain, 0, 255).astype(np.uint8)

    neighbourhood = np.ones((3, 3), np.uint8)
    below = cv2.subtract(cv2.erode(background, neighbourhood), matched)
    above = cv2.subtract(matched, cv2.dilate(background, neighbourhood))
    diff = cv2.max(below, above).max(axis=2)
    diff = cv2.GaussianBlur(diff, (3, 3), 0)
    diff[~valid] = 0
    return diff


def hysteresis(diff: np.ndarray, threshold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Threshold with hysteresis; return (labels, stats, kept label ids).

    Pixels well above the threshold seed regions, which then grow through
    connected pixels above half the threshold.  That keeps low-contrast
    parts of the subject attached without admitting isolated noise — the
    main cure for spotty, hole-ridden masks.
    """
    weak = (diff > threshold * 0.5).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    seeded = np.unique(labels[diff > threshold])
    return labels, stats, seeded[seeded != 0]


def find_blobs(diff: np.ndarray, threshold: int, min_area: int, limit: int = 5) -> list[Blob]:
    """Candidate moving objects, largest first."""
    weak = (diff > threshold * 0.5).astype(np.uint8)
    weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(weak, connectivity=8)
    seeded = np.unique(labels[diff > threshold])
    blobs = []
    for label in seeded[seeded != 0]:
        x, y, w, h, area = stats[label]
        if area >= min_area:
            blobs.append(Blob((int(x), int(y), int(x + w), int(y + h)), int(area),
                              (float(centers[label][0]), float(centers[label][1]))))
    blobs.sort(key=lambda b: -b.area)
    return blobs[:limit]


def _inside_fraction(stat: np.ndarray, box: Box) -> float:
    x, y, w, h = (int(v) for v in stat[:4])
    ix = max(0, min(x + w, box[2]) - max(x, box[0]))
    iy = max(0, min(y + h, box[3]) - max(y, box[1]))
    return ix * iy / max(1, w * h)


def pick_subject(candidates: np.ndarray, hint: Box | None, min_area: int) -> np.ndarray:
    """Keep the connected pieces of a binary mask that belong to the subject.

    With a ``hint`` box (from tracking) the piece overlapping it most is the
    subject, and smaller pieces lying mostly inside the box are kept too, so
    detached parts such as poles survive while background residue next to
    the subject does not.  Without a hint, only the largest piece is kept.
    """
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    ids = [i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not ids:
        return np.zeros_like(candidates)
    area = lambda i: int(stats[i, cv2.CC_STAT_AREA])
    if hint is None:
        chosen = [max(ids, key=area)]
    else:
        inside = {i: _inside_fraction(stats[i], hint) for i in ids}
        main = max(ids, key=lambda i: inside[i] * area(i))
        if inside[main] == 0:
            main = max(ids, key=area)
        chosen = [main] + [i for i in ids if i != main and inside[i] >= 0.5]
    return np.isin(labels, chosen).astype(np.uint8) * 255


def close_and_fill(mask: np.ndarray, morph_size: int) -> np.ndarray:
    """Bridge small gaps and fill interior holes."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    # Blurring the difference image fattens the outline by about a pixel;
    # take it back so no rim of the original background is carried along.
    return cv2.erode(filled, np.ones((3, 3), np.uint8))


def grow(mask: np.ndarray, dilate: int, erode: int) -> np.ndarray:
    """Apply the user's manual grow / shrink."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    if dilate > 0:
        mask = cv2.dilate(mask, kernel, iterations=dilate)
    if erode > 0:
        mask = cv2.erode(mask, kernel, iterations=erode)
    return mask


def classical_mask(frame_region: np.ndarray, background: np.ndarray, covered: np.ndarray,
                   threshold: int) -> np.ndarray:
    """Binary motion mask (uint8 0/255) for a frame region."""
    diff = difference(frame_region, background, covered)
    labels, _, kept = hysteresis(diff, threshold)
    return np.isin(labels, kept).astype(np.uint8) * 255
