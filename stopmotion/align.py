"""Camera-motion estimation.

Two kinds of transform come out of this module, because two different jobs
need them:

* ``steps`` — homographies between *consecutive* frames.  Neighbouring
  frames overlap almost completely, so these are accurate to a fraction of a
  pixel and compose well over a second or so.  They are used to compare a
  frame with its neighbours when looking for the moving subject.
* ``to_reference`` — one transform per frame into the middle frame's
  coordinates, used to lay frames out on the canvas.  Homographies are used
  if they stay well behaved for the whole clip, because they line up exactly
  for a turning camera.  Over a long pan they stretch the outer frames
  towards infinity; then similarities (shift, rotation, scale) are used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Size, apply, corners, rescaled, shrink_to

Progress = Callable[[float, str], None]
Match = tuple[np.ndarray, np.ndarray]  # corresponding (n, 2) points: source, destination
Fit = Callable[[Match], np.ndarray | None]

METHODS = ("orb", "flow")

# RANSAC support needed before a direct match to the reference is trusted.
_MIN_DIRECT_INLIERS = 30
_MIN_STEP_INLIERS = 12


@dataclass
class Alignment:
    to_reference: list[np.ndarray]
    steps: list[np.ndarray]     # steps[i] maps frame i onto frame i + 1
    lost: list[int]             # frames whose motion could not be measured

    def neighbours(self, index: int, reach: int) -> dict[int, np.ndarray]:
        """Transforms onto frame ``index`` from every frame within ``reach``."""
        found: dict[int, np.ndarray] = {}
        onto = np.eye(3)
        for j in range(index - 1, max(-1, index - reach - 1), -1):
            onto = onto @ self.steps[j]
            found[j] = onto
        onto = np.eye(3)
        for j in range(index + 1, min(len(self.to_reference), index + reach + 1)):
            onto = onto @ np.linalg.inv(self.steps[j - 1])
            found[j] = onto
        return found

    def onto(self, index: int, other: int) -> np.ndarray:
        """Transform from any frame onto ``index``; less exact than ``neighbours``
        over a short gap, but free of drift over a long one."""
        return np.linalg.inv(self.to_reference[index]) @ self.to_reference[other]


def _disagreement(a: np.ndarray, b: np.ndarray, size: Size) -> float:
    """How far apart two transforms put the corners of a frame, in pixels."""
    frame = corners((0, 0, *size))
    return float(np.abs(apply(a, frame) - apply(b, frame)).max())


def _similarity(match: Match | None) -> tuple[np.ndarray | None, int]:
    if match is None or len(match[0]) < 4:
        return None, 0
    matrix, inliers = cv2.estimateAffinePartial2D(*match, method=cv2.RANSAC,
                                                  ransacReprojThreshold=2.5)
    if matrix is None:
        return None, 0
    return np.vstack([matrix, [0, 0, 1]]), int(inliers.sum())


def _homography(match: Match | None, size: Size) -> np.ndarray | None:
    """Fit a homography, falling back to a similarity if the fit is implausible."""
    if match is None or len(match[0]) < _MIN_STEP_INLIERS:
        return None
    simple, inliers = _similarity(match)
    if simple is None or inliers < _MIN_STEP_INLIERS:
        return None
    full, _ = cv2.findHomography(*match, cv2.USAC_MAGSAC, 1.5)
    if full is None:
        return simple
    # Between neighbours the two models may differ by a few pixels at the
    # corners.  More than that means the homography was bent by outliers.
    return full if _disagreement(full, simple, size) < 0.05 * max(size) else simple


def _track_corners(a: np.ndarray, b: np.ndarray) -> Match | None:
    """Sub-pixel sparse tracking; the default for neighbouring frames."""
    points = cv2.goodFeaturesToTrack(a, 600, 0.005, max(6, max(a.shape) // 80))
    if points is None:
        return None
    window = {"winSize": (21, 21), "maxLevel": 4}
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **window)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, **window)
    drift = np.abs(back - points).reshape(-1, 2).max(axis=1)
    good = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (drift < 1.0)
    return points.reshape(-1, 2)[good], moved.reshape(-1, 2)[good]


def _dense_flow(a: np.ndarray, b: np.ndarray) -> Match:
    """Dense flow on a grid; for snow, water and sky, which have few corners."""
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None)
    h, w = a.shape
    step = max(8, min(h, w) // 40)
    ys, xs = (g.ravel() for g in np.mgrid[step // 2:h:step, step // 2:w:step])
    points = np.stack([xs, ys], axis=1).astype(np.float32)
    return points, points + flow[ys, xs]


class _ReferenceMatcher:
    """ORB matching of any frame straight to the reference, which avoids drift."""

    def __init__(self, reference: np.ndarray):
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.orb = cv2.ORB_create(nfeatures=2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.points, self.descriptors = self._describe(reference)

    def _describe(self, gray: np.ndarray):
        return self.orb.detectAndCompute(self.clahe.apply(gray), None)

    def __call__(self, gray: np.ndarray) -> Match | None:
        points, descriptors = self._describe(gray)
        if descriptors is None or self.descriptors is None or len(self.descriptors) < 2:
            return None
        pairs = self.matcher.knnMatch(descriptors, self.descriptors, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < _MIN_DIRECT_INLIERS:
            return None
        return (np.float32([points[m.queryIdx].pt for m in good]),
                np.float32([self.points[m.trainIdx].pt for m in good]))


def _direct_similarity(match: Match) -> np.ndarray | None:
    transform, inliers = _similarity(match)
    return transform if inliers >= _MIN_DIRECT_INLIERS else None


def _direct_homography(match: Match) -> np.ndarray | None:
    transform, inliers = cv2.findHomography(*match, cv2.USAC_MAGSAC, 2.0)
    return transform if transform is not None and inliers.sum() >= _MIN_DIRECT_INLIERS else None


def _lay_out(steps: list[np.ndarray], matches: list[Match | None], fit: Fit,
             size: Size) -> list[np.ndarray]:
    """Place every frame relative to the middle one, working outwards."""
    n, ref = len(matches), len(matches) // 2
    placed = [np.eye(3)] * n
    for i in [*range(ref + 1, n), *range(ref - 1, -1, -1)]:
        if i > ref:
            chained = placed[i - 1] @ np.linalg.inv(steps[i - 1])
        else:
            chained = placed[i + 1] @ steps[i]
        direct = fit(matches[i]) if matches[i] is not None else None
        # Repetitive scenery (fences, windows, gates) can produce a confident
        # match that is simply wrong; the camera cannot have jumped that far
        # in one frame.
        if direct is not None and _disagreement(direct, chained, size) < 0.06 * max(size):
            chained = direct
        placed[i] = chained / chained[2, 2]
    return placed


def _well_behaved(transforms: list[np.ndarray], size: Size) -> bool:
    """Whether no frame is flipped, or stretched much more on one side."""
    frame = corners((0, 0, *size))
    for t in transforms:
        depth = np.column_stack([frame, np.ones(4)]) @ t[2]
        if depth.min() <= 0:
            return False
        sides = np.linalg.norm(np.diff(apply(t, frame)[[0, 1, 2, 3, 0]], axis=0), axis=1)
        ratio = sides / np.array([size[0], size[1], size[0], size[1]])
        if ratio.min() < 0.6 or ratio.max() > 1.6:
            return False
    return True


def align_frames(frames: list[np.ndarray], method: str = "orb", work_side: int = 960,
                 progress: Progress | None = None) -> Alignment:
    """Estimate camera motion for a clip.

    ``method="flow"`` uses dense optical flow throughout, for footage with
    too little texture for corners.  Estimation runs at ``work_side``; the
    returned transforms are in full-resolution pixels.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown alignment method: {method!r}")
    n, ref = len(frames), len(frames) // 2
    grays = [cv2.cvtColor(shrink_to(f, work_side), cv2.COLOR_BGR2GRAY) for f in frames]
    h, w = grays[0].shape
    up = frames[0].shape[1] / w

    pair_match = _dense_flow if method == "flow" else _track_corners
    steps, step_similarities, lost = [], [], []
    for i in range(n - 1):
        match = pair_match(grays[i], grays[i + 1])
        step = _homography(match, (w, h))
        if step is None:
            lost.append(i + 1)
        # A frame whose motion is unknown is held in place.
        steps.append(np.eye(3) if step is None else step)
        step_similarities.append(np.eye(3) if step is None else _similarity(match)[0])
        if progress and i % 10 == 0:
            progress(i / n, "Aligning frames")

    matches: list[Match | None] = [None] * n
    if method == "orb":
        matcher = _ReferenceMatcher(grays[ref])
        matches = [None if i == ref else matcher(gray) for i, gray in enumerate(grays)]
    # Chained homographies accumulate perspective error, so they need direct
    # matches to hold them in place.
    anchored = sum(m is not None for m in matches) >= 0.7 * (n - 1)
    to_reference = _lay_out(steps, matches, _direct_homography, (w, h)) if anchored else []
    if not anchored or not _well_behaved(to_reference, (w, h)):
        to_reference = _lay_out(step_similarities, matches, _direct_similarity, (w, h))

    return Alignment(to_reference=[rescaled(t, up) for t in to_reference],
                     steps=[rescaled(t, up) for t in steps], lost=lost)
