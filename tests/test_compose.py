import numpy as np

from stopmotion.compose import Layer, render, spread_offsets
from stopmotion.track import select_keyframes


def _square(x, y, size=20, value=200):
    return Layer(image=np.full((size, size, 3), value, np.uint8),
                 alpha=np.full((size, size), 255, np.uint8),
                 origin=(x, y), center=(x + size / 2, y + size / 2))


def test_spacing_scales_distances_about_the_group_centre():
    layers = [_square(100, 50), _square(140, 50), _square(180, 50)]
    offsets = spread_offsets(layers, 2.0)
    assert offsets[1] == (0.0, 0.0)
    assert offsets[0] == (-40.0, 0.0) and offsets[2] == (40.0, 0.0)
    assert spread_offsets(layers, 1.0) == [(0.0, 0.0)] * 3


def test_render_grows_canvas_only_when_spacing_needs_it():
    backdrop = np.zeros((100, 200, 3), np.uint8)
    layers = [_square(10, 40), _square(170, 40)]
    assert render(backdrop, layers, shadow=False).shape == backdrop.shape
    wide = render(backdrop, layers, spacing=2.0, shadow=False)
    assert wide.shape[1] > 200 and wide.shape[0] == 100
    # Both squares are still fully drawn after being pushed outwards.
    assert (wide[..., 0] == 200).sum() == 2 * 20 * 20


def test_render_clips_layers_that_overhang_the_canvas():
    backdrop = np.zeros((50, 50, 3), np.uint8)
    image = render(backdrop, [_square(-10, -10), _square(40, 40)], shadow=False)
    assert image.shape == backdrop.shape
    assert (image[..., 0] == 200).sum() == 2 * 10 * 10


def test_opacity_blends_with_backdrop():
    backdrop = np.full((40, 40, 3), 100, np.uint8)
    image = render(backdrop, [_square(10, 10)], opacity=0.5, shadow=False)
    assert image[20, 20, 0] == 150


def test_keyframe_selection_without_a_track_falls_back_to_even_time():
    positions = np.full((30, 2), np.nan)
    assert select_keyframes(positions, 4) == [0, 10, 19, 29]


def test_keyframe_selection_skips_frames_without_a_subject():
    positions = np.stack([np.arange(20.0) * 10, np.zeros(20)], axis=1)
    positions[[0, 1, 7]] = np.nan
    picks = select_keyframes(positions, 5)
    assert len(picks) == 5 and not {0, 1, 7} & set(picks)
