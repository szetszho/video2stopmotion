"""Camera-motion estimation.

Every frame gets a 3x3 similarity transform (translation, rotation, uniform
scale) mapping it into the coordinate system of a reference frame.  A
similarity is deliberately less flexible than a homography: on panning
sports footage it is far more stable, and small perspective errors do not
matter for a backdrop.
"""

from __future__ import annotations

import logging
from typing import Callable

import cv2
import numpy as np

logger = logging.getLogger(__name__)

Progress = Callable[[float, str], None]

# Thresholds on RANSAC inliers.  Matching straight to the reference avoids
# drift but is only trusted with solid support; a neighbouring frame overlaps
# almost completely, so far fewer inliers are needed there.
_MIN_INLIERS_DIRECT = 30
_MIN_INLIERS_CHAIN = 8


def _to_gray_small(frame: np.ndarray, scale: float) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray


def _fit_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray | None, int]:
    if len(src) < 4:
        return None, 0
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if matrix is None:
        return None, 0
    transform = np.eye(3)
    transform[:2] = matrix
    return transform, int(inliers.sum())


def _outward_order(n: int, ref: int) -> list[tuple[int, int]]:
    """(frame, neighbour-closer-to-ref) pairs, nearest to the reference first."""
    order = [(i, i - 1) for i in range(ref + 1, n)]
    order += [(i, i + 1) for i in range(ref - 1, -1, -1)]
    return order


class _OrbMatcher:
    def __init__(self, grays: list[np.ndarray], max_features: int):
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        orb = cv2.ORB_create(nfeatures=max_features)
        # Features are computed once per frame and reused for every pairing.
        self.features = [orb.detectAndCompute(clahe.apply(g), None) for g in grays]
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def __call__(self, src: int, dst: int) -> tuple[np.ndarray | None, int]:
        kp_s, des_s = self.features[src]
        kp_d, des_d = self.features[dst]
        if des_s is None or des_d is None or len(des_s) < 8 or len(des_d) < 8:
            return None, 0
        pairs = self.matcher.knnMatch(des_s, des_d, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < 6:
            return None, 0
        pts_s = np.float32([kp_s[m.queryIdx].pt for m in good])
        pts_d = np.float32([kp_d[m.trainIdx].pt for m in good])
        return _fit_similarity(pts_s, pts_d)


class _FlowMatcher:
    """Dense optical flow between neighbours — for snow, water and sky,
    where there are too few corners for feature matching."""

    def __init__(self, grays: list[np.ndarray]):
        self.grays = grays
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def __call__(self, src: int, dst: int) -> tuple[np.ndarray | None, int]:
        flow = self.dis.calc(self.grays[src], self.grays[dst], None)
        h, w = flow.shape[:2]
        step = max(8, min(h, w) // 40)
        ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
        pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
        return _fit_similarity(pts, pts + flow[ys.ravel(), xs.ravel()])


def align_frames(frames: list[np.ndarray], method: str = "orb",
                 work_side: int = 960, max_features: int = 2000,
                 progress: Progress | None = None) -> list[np.ndarray]:
    """Return per-frame transforms into the middle frame's coordinates.

    ``method`` is ``"orb"`` (feature matching) or ``"flow"`` (dense optical
    flow, chained frame to frame).  Estimation runs on frames downscaled to
    ``work_side``; the returned transforms are in full-resolution pixels.
    """
    if method not in ("orb", "flow"):
        raise ValueError(f"Unknown alignment method: {method!r}")
    n = len(frames)
    ref = n // 2
    h, w = frames[0].shape[:2]
    scale = min(1.0, work_side / max(h, w))
    grays = [_to_gray_small(f, scale) for f in frames]

    match = _OrbMatcher(grays, max_features) if method == "orb" else _FlowMatcher(grays)
    transforms: list[np.ndarray | None] = [None] * n
    transforms[ref] = np.eye(3)
    lost = 0

    for done, (i, neighbour) in enumerate(_outward_order(n, ref), start=1):
        transform = None
        if method == "orb":
            transform, inliers = match(i, ref)
            if inliers < _MIN_INLIERS_DIRECT:
                transform = None
        if transform is None:
            local, inliers = match(i, neighbour)
            if local is not None and inliers >= _MIN_INLIERS_CHAIN:
                transform = transforms[neighbour] @ local
        if transform is None:
            # Holding the neighbour's pose keeps the frame roughly in place;
            # identity would throw it back to the reference position.
            transform = transforms[neighbour].copy()
            lost += 1
        transforms[i] = transform
        if progress and done % 10 == 0:
            progress(done / max(1, n - 1), "Aligning frames")

    if lost:
        logger.warning("Alignment failed for %d of %d frames; reused neighbouring poses.", lost, n)

    # Rescale from working resolution to full resolution.
    up, down = np.diag([1 / scale, 1 / scale, 1.0]), np.diag([scale, scale, 1.0])
    return [up @ t @ down for t in transforms]
