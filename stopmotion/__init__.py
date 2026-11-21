"""Stop-motion composites from video: one image showing a subject's whole movement."""

from .pipeline import SegmentOptions, Session
from .video import Clip, VideoInfo, load_clip, probe

__all__ = ["Clip", "SegmentOptions", "Session", "VideoInfo", "load_clip", "probe"]
