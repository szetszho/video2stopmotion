"""Turning the difference between a frame and its background into a mask."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Box, overlap

_SQRT = np.sqrt(np.arange(256) * 255.0).round().astype(np.uint8)


@dataclass(frozen=True)
class Blob:
    box: Box
    strength: float  # area weighted by contrast with the background
    center: tuple[float, float]
    colour: np.ndarray  # see _colour_signature


def difference(frame: np.ndarray, background: np.ndarray, known: np.ndarray,
               denoise: bool = True) -> np.ndarray:
    """Per-pixel distance between a frame region and its background (uint8).

    * Edge-preserving denoise removes codec block noise that otherwise
      speckles the mask.
    * Values are compared on a square-root scale, close to how brightness is
      perceived: a black helmet against dark trees then counts for as much
      as a much larger step on bright snow, where spray and shadows vary.
    * Exposure is matched on the pixels both images cover.
    * Each pixel is compared with the *range* of background values in its 3x3
      neighbourhood, so a one-pixel alignment error along a sharp edge scores
      zero instead of drawing an outline that can fuse with the subject.
    * The maximum over colour channels keeps saturated differences (a red
      jacket on green) that a grayscale average would wash out.
    """
    if denoise:
        frame = cv2.bilateralFilter(frame, 7, 50, 50)
    known = cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if not known.any():
        return np.zeros(frame.shape[:2], np.uint8)
    gain = np.median((background[known] + 4.0) / (frame[known] + 4.0), axis=0)
    matched = cv2.LUT(np.clip(frame * np.clip(gain, 0.7, 1.4), 0, 255).astype(np.uint8), _SQRT)
    background = cv2.LUT(background, _SQRT)

    around = np.ones((3, 3), np.uint8)
    below = cv2.subtract(cv2.erode(background, around), matched)
    above = cv2.subtract(matched, cv2.dilate(background, around))
    diff = cv2.GaussianBlur(cv2.max(below, above).max(axis=2), (3, 3), 0)
    diff[~known] = 0
    return diff


def hysteresis(diff: np.ndarray, threshold: float) -> np.ndarray:
    """Binary mask of regions that somewhere exceed ``threshold``.

    Such regions extend through connected pixels above half the threshold,
    which keeps low-contrast parts of the subject attached without admitting
    isolated noise.
    """
    _, labels = cv2.connectedComponents((diff > threshold / 2).astype(np.uint8))
    keep = np.zeros(labels.max() + 1, np.uint8)
    keep[labels[diff > threshold]] = 255
    keep[0] = 0
    return keep[labels]


def _colour_signature(pixels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Smoothed colour histogram; the dot product of two is their likeness (0-1).

    Pixels count by how much they stand out, so snow caught between someone's
    legs hardly matters.  Smoothing lets a colour that shifts a little with
    the light still match, instead of falling into a different bin.
    """
    bins = 12
    index = (pixels.astype(np.int32) * bins) >> 8
    flat = (index[:, 0] * bins + index[:, 1]) * bins + index[:, 2]
    hist = np.bincount(flat, weights, minlength=bins ** 3).reshape(bins, bins, bins)
    for axis in (0, 1, 2, 0, 1, 2):
        padded = np.pad(hist, [(1, 1) if a == axis else (0, 0) for a in range(3)], mode="edge")
        padded = np.moveaxis(padded, axis, 0)
        hist = np.moveaxis((padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4, 0, axis)
    return np.sqrt(hist.ravel() / max(1e-9, hist.sum()))


def find_blobs(image: np.ndarray, diff: np.ndarray, threshold: float, min_area: int,
               limit: int = 8) -> list[Blob]:
    """Candidate moving objects: the ``limit`` largest."""
    size = max(3, max(diff.shape) // 100 | 1)
    mask = cv2.morphologyEx(hysteresis(diff, threshold), cv2.MORPH_CLOSE,
                            np.ones((size, size), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    order = [i for i in np.argsort(-stats[:, cv2.CC_STAT_AREA])
             if i != 0 and stats[i, cv2.CC_STAT_AREA] >= min_area][:limit]
    blobs = []
    for i in order:
        x, y, w, h = (int(v) for v in stats[i, :4])
        window = np.s_[y:y + h, x:x + w]
        inside = labels[window] == i
        contrast = np.minimum(diff[window][inside], 100) / 100
        strength = float(contrast.sum())
        # Things cut off by the frame's border are more often scenery passing
        # by; a tree trunk is cut off at the top *and* bottom.
        borders = (x == 0) + (y == 0) + (x + w == diff.shape[1]) + (y + h == diff.shape[0])
        strength /= 3 ** borders
        blobs.append(Blob((x, y, x + w, y + h), strength,
                          (float(centers[i][0]), float(centers[i][1])),
                          _colour_signature(image[window][inside], contrast)))
    return blobs


def pick_subject(mask: np.ndarray, hint: Box | None, min_area: int) -> np.ndarray:
    """Keep the connected pieces of a binary mask that belong to the subject.

    With a ``hint`` box (from tracking) the piece overlapping it most is the
    subject; without one, the largest.  Pieces within a hand's breadth of it
    are kept too, so a detached ski or pole survives while another person a
    few metres behind does not.
    """
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ids = [i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not ids:
        return np.zeros_like(mask)

    def score(i: int) -> tuple[float, int]:
        x, y, w, h, area = (int(v) for v in stats[i])
        inside = overlap((x, y, x + w, y + h), hint) / (w * h) if hint else 0.0
        return inside * area, area

    main = max(ids, key=score)
    apart = cv2.distanceTransform((labels != main).astype(np.uint8), cv2.DIST_L2, 3)
    reach = 0.06 * max(stats[main, cv2.CC_STAT_WIDTH], stats[main, cv2.CC_STAT_HEIGHT]) + 2
    keep = np.zeros(len(stats), np.uint8)
    for i in ids:
        if i == main or (stats[i, cv2.CC_STAT_AREA] < 0.5 * stats[main, cv2.CC_STAT_AREA]
                         and apart[labels == i].min() <= reach):
            keep[i] = 255
    return keep[labels]


def close_and_fill(mask: np.ndarray, morph_size: int) -> np.ndarray:
    """Bridge small gaps and fill small interior holes.

    Large holes are left open: they are usually real, like the gap between
    an arm and the body or inside a bicycle frame.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(mask), connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < max(4 * morph_size ** 2, 0.05 * cv2.countNonZero(mask))
    small[0] = False  # label 0 is the mask itself
    mask[small[labels]] = 255
    # Blurring the difference image fattens the outline by about a pixel;
    # take it back so no rim of the original background is carried along.
    return cv2.erode(mask, np.ones((3, 3), np.uint8))


def grow(mask: np.ndarray, dilate: int, erode: int) -> np.ndarray:
    """Apply the user's manual grow / shrink."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    if dilate > 0:
        mask = cv2.dilate(mask, kernel, iterations=dilate)
    if erode > 0:
        mask = cv2.erode(mask, kernel, iterations=erode)
    return mask
