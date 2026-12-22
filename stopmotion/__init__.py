"""Stop-motion composites from video: one image showing a subject's whole movement."""

from .pipeline import SegmentOptions, Session
from .track import Pick
from .video import Clip, VideoInfo, load_clip, probe

__all__ = ["Clip", "Pick", "SegmentOptions", "Session", "VideoInfo", "load_clip", "probe"]
