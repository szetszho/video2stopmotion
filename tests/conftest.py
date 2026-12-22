import os
import sys

import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(ROOT), ROOT]

from synthetic import make_clip

from stopmotion import Clip, Session


@pytest.fixture(scope="session")
def scene():
    return make_clip(n_frames=48, frame_size=(640, 360), pan_px=800)


@pytest.fixture(scope="session")
def session(scene):
    return prepared(scene)


@pytest.fixture(scope="session")
def hard_scene():
    """Foreground trunks sweeping past plus strong auto-exposure drift."""
    return make_clip(n_frames=48, frame_size=(640, 360), pan_px=800, posts=5, exposure_drift=0.15)


@pytest.fixture(scope="session")
def hard_session(hard_scene):
    return prepared(hard_scene)


def prepared(scene):
    clip = Clip(scene.frames, [i / scene.fps for i in range(len(scene.frames))], scene.fps)
    session = Session(clip)
    session.prepare()
    return session
