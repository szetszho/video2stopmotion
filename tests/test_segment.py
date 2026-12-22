import cv2
import numpy as np

from stopmotion.align import Alignment
from stopmotion.background import LocalBackground
from stopmotion.segment import difference, hysteresis, pick_subject


def test_another_person_nearby_is_not_part_of_the_subject():
    mask = np.zeros((200, 200), np.uint8)
    mask[60:160, 80:120] = 255    # subject
    mask[163:168, 70:130] = 255   # a ski just below the feet
    mask[20:60, 140:160] = 255    # someone further back, inside the loose box
    picked = pick_subject(mask, (60, 10, 170, 170), min_area=10)
    assert picked[100, 100] and picked[165, 100]
    assert not picked[40, 150]


def test_dark_subject_on_dark_background_is_detected():
    background = np.full((80, 80, 3), 34, np.uint8)
    frame = background.copy()
    frame[20:60, 20:60] = 14      # black helmet in front of dark trees
    mask = hysteresis(difference(frame, background, np.ones((80, 80), bool)), 30)
    assert mask[40, 40] and not mask[5, 5]


def test_background_is_recovered_behind_a_lingering_subject():
    """Short turns towards the camera cover the same ground for seconds."""
    rng = np.random.default_rng(1)
    ground = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), np.uint8), (0, 0), 3)
    frames, boxes = [], []
    for i in range(100):
        frame = ground.copy()
        # Stays put far longer than the usual search window, then leaves.
        x = 150 + max(0, i - 80) * 6
        boxes.append((x, 90, x + 37, 171))
        cv2.rectangle(frame, (x, 90), (x + 36, 170), (20, 60, 200), -1)
        frames.append(frame)
    still = Alignment(to_reference=[np.eye(3)] * 100, steps=[np.eye(3)] * 99, lost=[])
    region = (120, 60, 220, 200)
    seen, known = LocalBackground(frames, still, fps=30.0).view(5, region, boxes)
    assert known.all()
    assert cv2.absdiff(seen, ground[60:200, 120:220]).max() <= 3
