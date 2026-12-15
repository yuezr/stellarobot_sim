# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

from deploy.reorient.scripts.cube_world_observer import (
    _format_fps_status,
    _resolve_expected_camera_fps,
)


def test_realsense_expected_fps_uses_requested_stream_rate():
    config = {"capture": {"frame_rate": 90}}

    expected = _resolve_expected_camera_fps("realsense", 60, config)

    assert expected == 60.0


def test_mvs_expected_fps_uses_camera_config_rate():
    config = {"capture": {"frame_rate": 90}}

    expected = _resolve_expected_camera_fps("mvs", 60, config)

    assert expected == 90.0


def test_mvs_expected_fps_falls_back_to_requested_rate():
    expected = _resolve_expected_camera_fps("mvs", 60, {})

    assert expected == 60.0


def test_fps_status_contains_measured_and_expected_values():
    assert _format_fps_status(32.6, 60.0) == (
        "FPS:  32.6 | Expected FPS: 60"
    )
