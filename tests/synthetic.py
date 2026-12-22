"""Synthetic panning-camera clip with known ground truth.

A camera pans across a textured world while a figure moves along a curved
path.  Because the camera offsets and the subject mask are known exactly for
every frame, tests can measure alignment error and mask quality instead of
only checking that the pipeline runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SyntheticClip:
    frames: list[np.ndarray]          # BGR frames as the camera saw them
    offsets: np.ndarray               # (n, 2) camera top-left corner in world px
    subject_masks: list[np.ndarray]   # per-frame uint8 mask in frame coords
    subject_centers: np.ndarray       # (n, 2) subject centre in world px
    world: np.ndarray                 # clean world background (no subject)
    fps: float = 30.0


def _make_world(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    world = np.zeros((height, width, 3), np.uint8)
    ys = np.linspace(0, 1, height)[:, None]
    world[:] = np.dstack([np.broadcast_to(c, (height, width)) for c in
                          (225 - 60 * ys, 200 - 50 * ys, 150 - 30 * ys)]).astype(np.uint8)
    horizon = int(height * 0.55)
    world[horizon:] = (232, 236, 238)
    # Scenery gives the aligner something to lock on to.
    for _ in range(260):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        r = int(rng.integers(6, 34))
        shade = int(rng.integers(40, 215))
        colour = (shade, int(shade * rng.uniform(0.7, 1.1)) % 255, int(shade * rng.uniform(0.5, 1.0)))
        if rng.random() < 0.5:
            cv2.circle(world, (x, y), r, colour, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(world, (x, y), (x + r * 2, y + r), colour, -1)
    for _ in range(40):  # "trees" on the horizon
        x = int(rng.integers(0, width))
        h = int(rng.integers(40, 120))
        pts = np.array([[x, horizon - h], [x - h // 3, horizon + 10], [x + h // 3, horizon + 10]])
        cv2.fillPoly(world, [pts], (40, int(rng.integers(70, 120)), 45), cv2.LINE_AA)
    grain = rng.normal(0, 6, world.shape[:2]).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 1.2)[..., None]
    return np.clip(world.astype(np.float32) + grain * 2, 0, 255).astype(np.uint8)


def _draw_figure(img: np.ndarray, mask: np.ndarray, cx: float, cy: float,
                 lean_deg: float, scale: float = 1.0) -> None:
    rad = np.radians(lean_deg)
    c, s = np.cos(rad), np.sin(rad)

    def p(dx: float, dy: float) -> tuple[int, int]:
        return (int(round(cx + (dx * c - dy * s) * scale)),
                int(round(cy + (dx * s + dy * c) * scale)))

    jacket, trousers, skin = (30, 40, 210), (60, 30, 30), (140, 170, 225)
    for canvas, colours in ((img, (jacket, trousers, skin)), (mask, (255, 255, 255))):
        j, t, k = colours
        cv2.line(canvas, p(0, -22), p(0, 14), j, int(16 * scale), cv2.LINE_AA)
        cv2.line(canvas, p(0, -18), p(-22, 2), j, int(7 * scale), cv2.LINE_AA)
        cv2.line(canvas, p(0, -18), p(22, -4), j, int(7 * scale), cv2.LINE_AA)
        cv2.line(canvas, p(-3, 14), p(-12, 46), t, int(9 * scale), cv2.LINE_AA)
        cv2.line(canvas, p(3, 14), p(12, 46), t, int(9 * scale), cv2.LINE_AA)
        cv2.circle(canvas, p(0, -36), int(10 * scale), k, -1, cv2.LINE_AA)


def make_clip(n_frames: int = 60, frame_size: tuple[int, int] = (640, 360),
              pan_px: float = 900.0, noise: float = 2.5, exposure_drift: float = 0.04,
              posts: int = 0, seed: int = 7) -> SyntheticClip:
    """Render a clip.  ``frame_size`` is (width, height).

    ``posts`` adds that many dark tree trunks near the camera.  They sweep
    through the frame faster than the scenery (parallax) and are bigger than
    the subject, which is what misleads a naive motion tracker.
    """
    rng = np.random.default_rng(seed)
    fw, fh = frame_size
    world_w, world_h = int(fw + pan_px + 80), int(fh + 120)
    world = _make_world(world_w, world_h, rng)

    t = np.linspace(0, 1, n_frames)
    # Camera pans right with a gentle vertical bob.
    offsets = np.stack([20 + pan_px * t, 40 + 25 * np.sin(t * np.pi * 1.5)], axis=1)
    # Subject carves two turns; it drifts inside the frame so the median
    # backdrop can see behind it.
    centers = np.stack([
        offsets[:, 0] + fw * (0.30 + 0.40 * t),
        offsets[:, 1] + fh * (0.55 + 0.18 * np.sin(t * np.pi * 2)),
    ], axis=1)

    frames, masks = [], []
    for i in range(n_frames):
        ox, oy = offsets[i]
        M = np.float32([[1, 0, -ox], [0, 1, -oy]])
        frame = cv2.warpAffine(world, M, (fw, fh), flags=cv2.INTER_LINEAR)
        mask = np.zeros((fh, fw), np.uint8)
        lean = 25 * np.cos(t[i] * np.pi * 2)
        _draw_figure(frame, mask, centers[i, 0] - ox, centers[i, 1] - oy, lean)
        for k in range(posts):
            x = int((k + 0.7) * (fw + 2 * pan_px) / posts - 2.0 * (ox - offsets[0, 0]))
            cv2.rectangle(frame, (x, 0), (x + 34, fh), (35, 50, 62), -1)
            cv2.rectangle(mask, (x, 0), (x + 34, fh), 0, -1)
        gain = 1.0 + exposure_drift * np.sin(t[i] * np.pi * 3)
        noisy = frame.astype(np.float32) * gain + rng.normal(0, noise, frame.shape)
        frames.append(np.clip(noisy, 0, 255).astype(np.uint8))
        masks.append(mask)

    return SyntheticClip(frames, offsets, masks, centers, world)


def write_video(clip: SyntheticClip, path: str) -> None:
    h, w = clip.frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), clip.fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {path}")
    for frame in clip.frames:
        writer.write(frame)
    writer.release()
