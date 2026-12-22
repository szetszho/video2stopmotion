"""End-to-end quality checks against a synthetic clip with known ground truth."""

import cv2
import numpy as np
import pytest

from stopmotion import Clip, SegmentOptions, Session
from stopmotion.align import align_frames


def _layer_mask(session, index, options=None):
    """Boolean canvas-sized mask of a layer."""
    w, h = session.panorama.size
    mask = np.zeros((h, w), bool)
    layer = session.layer(index, options or SegmentOptions())
    if layer is None:
        return mask
    x, y = layer.origin
    ph, pw = layer.alpha.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + pw), min(h, y + ph)
    mask[y0:y1, x0:x1] = layer.alpha[y0 - y:y1 - y, x0 - x:x1 - x] > 127
    return mask


def _truth_mask(session, scene, index):
    return cv2.warpPerspective(scene.subject_masks[index], session.panorama.transforms[index],
                               session.panorama.size) > 127


@pytest.mark.parametrize("method", ["orb", "flow"])
def test_alignment_recovers_camera_motion(scene, method):
    transforms = align_frames(scene.frames, method=method).to_reference
    ref = len(scene.frames) // 2
    errors = [np.linalg.norm(t[:2, 2] - (scene.offsets[i] - scene.offsets[ref]))
              for i, t in enumerate(transforms)]
    assert max(errors) < 4.0
    assert np.mean(errors) < 1.5


def test_subject_is_tracked_in_every_frame(session, scene):
    assert session.track.found.all()
    truth = scene.subject_centers - scene.offsets
    errors = np.linalg.norm(session.track.centers - truth, axis=1)
    assert np.median(errors) < 12


def test_backdrop_does_not_contain_the_subject(session, scene):
    """Where the subject passed, the backdrop must show the empty world."""
    ref = len(scene.frames) // 2
    shift = session.panorama.transforms[ref][:2, 2] - scene.offsets[ref]
    w, h = session.panorama.size
    world = cv2.warpAffine(scene.world, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (w, h))
    error = cv2.absdiff(world, session.panorama.image).max(axis=2)
    for i in range(len(scene.frames)):
        footprint = _truth_mask(session, scene, i) & session.panorama.image.any(axis=2)
        assert np.mean(error[footprint] > 60) < 0.1, f"subject ghost left at frame {i}"


def test_cutouts_match_ground_truth(session, scene):
    keyframes = session.auto_keyframes(7)
    assert len(keyframes) == 7
    for i in keyframes:
        mask, truth = _layer_mask(session, i), _truth_mask(session, scene, i)
        iou = (mask & truth).sum() / (mask | truth).sum()
        assert iou > 0.8, f"frame {i}: IoU {iou:.2f}"


def test_keyframes_are_evenly_spread_along_the_path(session):
    keyframes = session.auto_keyframes(6)
    assert keyframes == sorted(keyframes)
    assert keyframes[0] == 0 and keyframes[-1] == len(session.clip) - 1
    gaps = np.linalg.norm(np.diff(session.positions[keyframes], axis=0), axis=1)
    assert gaps.max() / gaps.min() < 1.6


def test_render_places_every_pose(session, scene):
    keyframes = session.auto_keyframes(5)
    image = session.render(keyframes, shadow=False)
    assert image.shape[:2] == session.panorama.image.shape[:2]
    changed = cv2.absdiff(image, session.panorama.image).max(axis=2) > 40
    for i in keyframes:
        truth = _truth_mask(session, scene, i)
        assert changed[truth].mean() > 0.7


def test_layers_are_cached_and_keyed_by_options(session):
    assert session.layer(3) is session.layer(3)
    assert session.layer(3, SegmentOptions(feather=0)) is not session.layer(3)


def test_segmentation_options_change_the_mask(session):
    base = _layer_mask(session, 10).sum()
    assert _layer_mask(session, 10, SegmentOptions(dilate=3)).sum() > base
    assert _layer_mask(session, 10, SegmentOptions(erode=2)).sum() < base
    assert session.layer(10, SegmentOptions(min_object_pct=50)) is None


def test_methods_require_prepare(scene):
    fresh = Session(Clip(scene.frames[:3], [0, 1, 2], 30.0))
    with pytest.raises(RuntimeError):
        fresh.render([0])


def test_tracks_the_subject_not_foreground_parallax(hard_session, hard_scene):
    """Trunks near the camera are bigger and move more than the subject."""
    truth = hard_scene.subject_centers - hard_scene.offsets
    errors = np.linalg.norm(hard_session.track.centers - truth, axis=1)
    visible = np.array([m.sum() > 0.8 * hard_scene.subject_masks[0].sum() for m in hard_scene.subject_masks])
    assert np.mean(errors[visible] < 30) > 0.9


def test_neighbour_transforms_are_subpixel(scene):
    alignment = align_frames(scene.frames)
    for j, t in alignment.neighbours(24, 15).items():
        expected = scene.offsets[j] - scene.offsets[24]
        assert np.linalg.norm(t[:2, 2] / t[2, 2] - expected) < 1.5


def test_warnings_explain_untrackable_footage(session):
    assert session.warnings() == []
    rng = np.random.default_rng(0)
    still = np.full((180, 320, 3), 128, np.uint8)
    frames = [cv2.add(still, rng.integers(0, 3, still.shape, np.uint8)) for _ in range(12)]
    blank = Session(Clip(frames, [i / 30 for i in range(12)], 30.0))
    blank.prepare()
    assert any("subject" in note for note in blank.warnings())
    assert blank.render(blank.auto_keyframes(4)).shape[2] == 3


def test_unknown_methods_are_rejected(scene):
    with pytest.raises(ValueError):
        SegmentOptions(method="magic")
    with pytest.raises(ValueError):
        align_frames(scene.frames[:3], method="magic")
