"""Choosing whom to follow, on a clip with a big and a small mover."""

import cv2
import numpy as np
import pytest

from stopmotion import Clip, Pick, Session

BIG, SMALL = (30, 40, 210), (190, 90, 20)  # BGR


def _positions(i):
    # They approach, cross at the middle of the clip and part again.
    return (40 + 5 * i, 150), (360 - 5 * i, 70)


@pytest.fixture(scope="module")
def two_people():
    rng = np.random.default_rng(3)
    ground = cv2.GaussianBlur(rng.integers(0, 255, (240, 420, 3), np.uint8), (0, 0), 4)
    ground = cv2.normalize(ground, None, 130, 235, cv2.NORM_MINMAX)
    frames = []
    for i in range(60):
        frame = ground.copy()
        (bx, by), (sx, sy) = _positions(i)
        cv2.rectangle(frame, (bx, by - 25), (bx + 30, by + 35), BIG, -1)
        cv2.rectangle(frame, (sx, sy - 12), (sx + 14, sy + 16), SMALL, -1)
        frames.append(frame)
    session = Session(Clip(frames, [i / 30 for i in range(60)], 30.0))
    session.prepare()
    return session


def _share_followed(session, who):
    hits = [b is not None and b[0] - 6 <= _positions(i)[who][0] + 8 <= b[2] + 6
            and b[1] <= _positions(i)[who][1] <= b[3] for i, b in enumerate(session.track.boxes)]
    return np.mean(hits)


def test_the_most_prominent_mover_is_followed_by_default(two_people):
    two_people.follow(None)
    assert _share_followed(two_people, 0) > 0.95


def test_a_click_switches_to_a_smaller_person_and_back(two_people):
    x, y = _positions(10)[1]
    two_people.follow(Pick(10, x + 7, y))
    assert _share_followed(two_people, 1) > 0.9
    layer = two_people.layer(20)
    assert np.allclose(np.median(layer.image[layer.alpha > 200], axis=0), SMALL, atol=30)
    x, y = _positions(50)[0]
    two_people.follow(Pick(50, x + 15, y))
    assert _share_followed(two_people, 0) > 0.95


def test_a_near_miss_still_picks_the_person(two_people):
    x, y = _positions(10)[1]
    two_people.follow(Pick(10, x + 25, y + 5))
    assert _share_followed(two_people, 1) > 0.9


def test_a_click_on_nothing_changes_nothing(two_people):
    two_people.follow(None)
    before = two_people.track
    with pytest.raises(ValueError, match="Nothing is moving"):
        two_people.follow(Pick(10, 410, 230))
    assert two_people.track is before


def test_prepare_falls_back_and_says_so(two_people):
    session = Session(two_people.clip)
    session.prepare(pick=Pick(10, 410, 230))
    assert _share_followed(session, 0) > 0.95
    assert any("where you clicked" in note for note in session.warnings())
