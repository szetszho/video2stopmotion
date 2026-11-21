import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stopmotion import Clip, Session  # noqa: E402
from synthetic import make_clip  # noqa: E402


@pytest.fixture(scope="session")
def scene():
    return make_clip(n_frames=48, frame_size=(640, 360), pan_px=800)


@pytest.fixture(scope="session")
def session(scene):
    clip = Clip(scene.frames, [i / scene.fps for i in range(len(scene.frames))], scene.fps)
    s = Session(clip)
    s.prepare()
    return s
