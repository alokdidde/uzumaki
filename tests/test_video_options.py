"""Video size and rate options (no simulator or ffmpeg needed)."""

from __future__ import annotations

import argparse

import pytest

from uzumaki.sim.video import add_video_options, parse_size, recorder_for


def test_parse_size_accepts_names_and_dimensions() -> None:
    assert parse_size("1080p") == (1920, 1080)
    assert parse_size("4K") == (3840, 2160)
    assert parse_size("1280x720") == (1280, 720)


@pytest.mark.parametrize("text", ["1080", "axb", "1921x1080", "0x480", "-640x480"])
def test_parse_size_rejects_bad_sizes(text: str) -> None:
    with pytest.raises(ValueError):
        parse_size(text)


def test_defaults_keep_the_readme_size() -> None:
    parser = argparse.ArgumentParser()
    add_video_options(parser)
    recorder = recorder_for(parser.parse_args([]), None)
    assert (recorder.width, recorder.height, recorder.fps, recorder.crf) == (640, 480, 20, 23)


def test_hd_options_set_size_rate_quality_and_camera() -> None:
    parser = argparse.ArgumentParser()
    add_video_options(parser)
    options = parser.parse_args(["--video-size", "1080p", "--video-fps", "30"])
    camera = (0.0, 0.0, 0.1, 1.0, -90.0, -30.0)
    recorder = recorder_for(options, camera)
    assert (recorder.width, recorder.height, recorder.fps) == (1920, 1080, 30)
    assert recorder.crf == 18
    assert recorder.view == camera


def test_bad_size_is_a_usage_error() -> None:
    parser = argparse.ArgumentParser()
    add_video_options(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--video-size", "big"])
