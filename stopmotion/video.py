"""Video decoding."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Size, shrink_to


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


@dataclass
class Clip:
    """A decoded section of a video.

    ``times[i]`` is the timestamp in seconds of ``frames[i]`` in the source
    video, so callers never have to reason about stride or start offsets.
    """

    frames: list[np.ndarray]
    times: list[float]
    fps: float

    def __len__(self) -> int:
        return len(self.frames)

    def index_at(self, time: float) -> int:
        """The frame shown at ``time`` seconds into the source video."""
        return int(np.abs(np.array(self.times) - time).argmin())

    @property
    def size(self) -> Size:
        h, w = self.frames[0].shape[:2]
        return w, h


def _open(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    return cap


def probe(path: str) -> VideoInfo:
    cap = _open(path)
    try:
        return VideoInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def load_clip(path: str, start: float = 0.0, end: float | None = None,
              max_side: int = 1920, max_frames: int = 300) -> Clip:
    """Decode the frames between ``start`` and ``end`` seconds.

    Frames are read sequentially after a single seek (seeking per frame is
    an order of magnitude slower on long-GOP codecs).  Frames larger than
    ``max_side`` are downscaled, and clips longer than ``max_frames`` are
    evenly subsampled, so memory stays bounded for 4K or long selections.
    """
    cap = _open(path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        first = max(0, round(start * fps))
        if end is not None and end < start:
            raise ValueError("End time must be after start time.")
        if total <= 0:
            # Some containers (WebM, streams) do not record a frame count.
            total = first + max_frames if end is None else int(end * fps) + 2
        last = total - 1 if end is None else min(total - 1, round(end * fps))
        if last < first:
            raise ValueError("Start time is past the end of the video.")

        stride = max(1, -(-(last - first + 1) // max_frames))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        frames: list[np.ndarray] = []
        times: list[float] = []
        for index in range(first, last + 1):
            if (index - first) % stride:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(shrink_to(frame, max_side))
            times.append(index / fps)
    finally:
        cap.release()

    if not frames:
        raise ValueError("No frames could be decoded in that range.")
    return Clip(frames=frames, times=times, fps=fps / stride)
