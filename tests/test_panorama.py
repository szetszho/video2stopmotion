import numpy as np

from stopmotion.panorama import build_panorama, masked_median


def test_masked_median_matches_a_plain_sort():
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 12):
        stack = rng.integers(0, 256, (n, 20, 30, 3), np.uint8)
        valid = rng.random((n, 20, 30)) > 0.3
        got = masked_median(stack, valid)
        for y, x in np.argwhere(valid.any(axis=0))[::17]:
            column = np.sort(stack[valid[:, y, x], y, x], axis=0)
            assert (got[y, x] == column[(len(column) - 1) // 2]).all()


def test_exposure_steps_between_frames_are_evened_out():
    base = np.full((60, 100, 3), 120, np.uint8)
    frames = [base, (base * 1.1).astype(np.uint8), base]
    shifts = [np.array([[1, 0, 50.0 * i], [0, 1, 0], [0, 0, 1]]) for i in range(3)]
    image = build_panorama(frames, shifts).image[30, 5:-5, 0].astype(int)
    assert np.abs(np.diff(image)).max() <= 2


def test_excluded_region_is_filled_from_other_frames():
    frames = [np.full((60, 100, 3), 100, np.uint8) for _ in range(3)]
    for f in frames:
        f[20:40, 40:60] = 255  # a subject that never moves
    frames[2][:] = 100
    box = (38, 18, 62, 42)
    image = build_panorama(frames, [np.eye(3)] * 3, exclude=[box, box, None]).image
    assert image.max() <= 105
