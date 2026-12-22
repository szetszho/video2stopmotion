import cv2
import pytest
from synthetic import write_video

from stopmotion import load_clip, probe
from stopmotion.cli import main


@pytest.fixture(scope="module")
def video_path(scene, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("video") / "clip.mp4")
    write_video(scene, path)
    return path


def test_probe(video_path, scene):
    info = probe(video_path)
    assert (info.width, info.height) == (640, 360)
    assert info.frame_count == len(scene.frames)


def test_load_clip_range_and_times(video_path):
    clip = load_clip(video_path, start=0.5, end=1.0)
    assert len(clip) == 16
    assert clip.times[0] == pytest.approx(0.5) and clip.times[-1] == pytest.approx(1.0)


def test_load_clip_bounds_memory(video_path):
    clip = load_clip(video_path, max_side=320, max_frames=10)
    assert len(clip) <= 10
    assert clip.frames[0].shape[:2] == (180, 320)
    assert clip.times[1] - clip.times[0] == pytest.approx(1 / clip.fps)


def test_load_clip_rejects_bad_range(video_path):
    with pytest.raises(ValueError):
        load_clip(video_path, start=1.0, end=0.5)
    with pytest.raises(ValueError):
        load_clip("does-not-exist.mp4")


def test_cli_writes_a_composite_from_compressed_video(video_path, tmp_path, capsys):
    out = str(tmp_path / "out.png")
    assert main([video_path, "-o", out, "--poses", "5", "--spacing", "1.3"]) == 0
    assert cv2.imread(out) is not None
    assert "5 poses" in capsys.readouterr().out


def test_cli_rejects_out_of_range_frames(video_path, tmp_path):
    assert main([video_path, "-o", str(tmp_path / "x.png"), "--frames", "0,999"]) == 1


def test_cli_follows_a_point(video_path, scene, tmp_path, capsys):
    x, y = (scene.subject_centers[24] - scene.offsets[24]) / (640, 360)
    follow = f"{24 / scene.fps},{x},{y}"
    assert main([video_path, "-o", str(tmp_path / "f.png"), "--follow", follow]) == 0
    assert "warning" not in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([video_path, "--follow", "1,500,300"])
