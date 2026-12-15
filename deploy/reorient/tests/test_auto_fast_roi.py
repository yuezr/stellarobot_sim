# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

import numpy as np
import pytest
from deploy.reorient.lib.camera_config import compute_fast_roi
from deploy.reorient.scripts import cube_world_observer as observer_module


def test_compute_fast_roi_uses_padded_union_and_alignment():
    roi = compute_fast_roi(
        [(100.0, 120.0, 180.0, 200.0), (90.0, 110.0, 190.0, 210.0)],
        frame_width=640,
        frame_height=480,
        padding=55,
    )

    assert roi == {
        "offset_x": 40,
        "offset_y": 56,
        "width": 200,
        "height": 208,
    }


def test_compute_fast_roi_clamps_to_frame_edges():
    roi = compute_fast_roi(
        [(2.0, 3.0, 20.0, 25.0)],
        frame_width=640,
        frame_height=480,
        padding=55,
    )

    assert roi == {
        "offset_x": 0,
        "offset_y": 0,
        "width": 72,
        "height": 80,
    }


def test_compute_fast_roi_clamps_fully_outside_bounds():
    roi = compute_fast_roi(
        [(700.0, -100.0, 800.0, -20.0)],
        frame_width=640,
        frame_height=480,
        padding=0,
    )

    assert roi == {
        "offset_x": 576,
        "offset_y": 0,
        "width": 64,
        "height": 64,
    }


def test_compute_fast_roi_returns_none_without_detections():
    assert compute_fast_roi([], frame_width=640, frame_height=480) is None


def test_compute_fast_roi_rejects_negative_padding():
    with pytest.raises(ValueError, match="padding must be non-negative"):
        compute_fast_roi(
            [(10.0, 10.0, 20.0, 20.0)],
            frame_width=640,
            frame_height=480,
            padding=-1,
        )


def make_auto_roi_observer(configured_fast_roi):
    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    observer._auto_fast_roi = True
    observer._fast_roi_padding = 55
    observer._configured_fast_roi = configured_fast_roi
    observer._auto_roi_bounds = []
    observer._auto_roi_frame_size = None
    observer._world_fixed = False
    observer.world_tag_id = 1
    return observer


def test_observer_freezes_roi_from_startup_marker_bounds(monkeypatch):
    configured = {"offset_x": 328, "offset_y": 128, "width": 304, "height": 240}
    observer = make_auto_roi_observer(configured)
    runtime_config = {"fast_roi": dict(configured)}
    monkeypatch.setattr(observer_module, "_cam_cfg", runtime_config)
    corners = [
        np.array([[[100.0, 120.0], [180.0, 120.0], [180.0, 200.0], [100.0, 200.0]]])
    ]

    observer._record_auto_fast_roi(corners, np.array([[4]]), (480, 640))
    observer._finalize_auto_fast_roi()

    assert runtime_config["fast_roi"] == {
        "offset_x": 48,
        "offset_y": 72,
        "width": 184,
        "height": 176,
    }


def test_observer_restores_configured_roi_when_startup_sees_no_cube(monkeypatch):
    configured = {"offset_x": 328, "offset_y": 128, "width": 304, "height": 240}
    observer = make_auto_roi_observer(configured)
    runtime_config = {
        "fast_roi": {"offset_x": 40, "offset_y": 40, "width": 160, "height": 160}
    }
    monkeypatch.setattr(observer_module, "_cam_cfg", runtime_config)

    observer._finalize_auto_fast_roi()

    assert runtime_config["fast_roi"] == configured


def test_observer_does_not_treat_overlapping_world_tag_as_cube():
    configured = {"offset_x": 328, "offset_y": 128, "width": 304, "height": 240}
    observer = make_auto_roi_observer(configured)
    world_corners = np.array(
        [[100.0, 100.0], [220.0, 100.0], [220.0, 220.0], [100.0, 220.0]]
    )
    cube_detector_corners = [world_corners.reshape(1, 4, 2).copy()]

    observer._record_auto_fast_roi(
        cube_detector_corners,
        np.array([[observer.world_tag_id]]),
        (480, 640),
        world_corners=world_corners,
    )

    assert observer._auto_roi_bounds == []
    assert observer._auto_roi_frame_size is None
