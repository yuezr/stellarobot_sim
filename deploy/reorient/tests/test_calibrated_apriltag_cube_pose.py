# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from deploy.cube_detect.apriltag_cube_pose import (
    estimate_center,
    fuse_centers,
    load_yaml,
    solve_cube_orientation,
    validate_cube_axes,
)
from deploy.reorient.scripts import cube_world_observer as observer_module

CALIBRATION_PATH = (
    Path(__file__).resolve().parents[2] / "cube_detect" / "apriltag_cube.yaml"
)


def rotation_with_tag_normal(normal):
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, normal))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(reference, normal)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    return np.column_stack((x_axis, y_axis, normal))


def make_detection(face_id, config, cube_rotation, cube_center, margin=80.0):
    outward = np.asarray(config["faces"][face_id]["cube_axis"], dtype=float)
    tag_rotation = rotation_with_tag_normal(-(cube_rotation @ outward))
    offset = np.asarray(
        config["faces"][face_id]["center_offset_tag_m"], dtype=float
    )
    tag_translation = cube_center - tag_rotation @ offset
    return SimpleNamespace(
        tag_id=face_id,
        pose_R=tag_rotation,
        pose_t=tag_translation.reshape(3, 1),
        decision_margin=margin,
    )


def test_calibrated_center_and_orientation_recover_camera_pose():
    config = load_yaml(CALIBRATION_PATH)
    cube_rotation, _ = cv2.Rodrigues(np.array([0.25, -0.18, 0.31]))
    cube_center = np.array([0.04, -0.03, 0.42])
    detections = [
        make_detection(0, config, cube_rotation, cube_center),
        make_detection(2, config, cube_rotation, cube_center),
    ]

    centers_by_face = {
        detection.tag_id: [
            estimate_center(
                detection,
                np.asarray(
                    config["faces"][detection.tag_id]["center_offset_tag_m"]
                ),
            )
        ]
        for detection in detections
    }
    center, center_faces = fuse_centers(
        centers_by_face, float(config["cube_size_m"])
    )
    rotation, orientation_faces = solve_cube_orientation(
        config,
        {detection.tag_id: [detection] for detection in detections},
    )

    assert center_faces == [0, 2]
    assert orientation_faces == [0, 2]
    assert np.allclose(center, cube_center, atol=1e-10)
    assert np.allclose(rotation, cube_rotation, atol=1e-10)
    assert np.isclose(np.linalg.det(rotation), 1.0)


def test_orientation_requires_two_nonparallel_faces():
    config = load_yaml(CALIBRATION_PATH)
    detection = make_detection(0, config, np.eye(3), np.array([0.0, 0.0, 0.4]))

    rotation, used_faces = solve_cube_orientation(config, {0: [detection]})

    assert rotation is None
    assert used_faces == [0]


def test_project_axis_validation_rejects_standalone_frame_mismatch():
    config = load_yaml(CALIBRATION_PATH)
    mismatched = deepcopy(config)
    mismatched["faces"][2]["cube_axis"] = [1.0, 0.0, 0.0]
    expected = {
        face_id: np.asarray(config["faces"][face_id]["cube_axis"])
        for face_id in range(6)
    }

    with pytest.raises(ValueError, match="face ID 2"):
        validate_cube_axes(mismatched, expected)


def test_observer_calibrated_solver_updates_existing_filters():
    config = load_yaml(CALIBRATION_PATH)
    cube_rotation, _ = cv2.Rodrigues(np.array([-0.12, 0.22, 0.17]))
    cube_center = np.array([-0.02, 0.01, 0.36])
    detections = [
        make_detection(0, config, cube_rotation, cube_center),
        make_detection(4, config, cube_rotation, cube_center),
    ]
    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    observer._cube_pose_method = "calibrated-offsets"
    observer._cube_calibration = config
    observer._cube_size = float(config["cube_size_m"])
    observer._last_cube_apriltag_detections = detections
    observer._tag_to_face = {
        0: "TOP", 1: "BOTTOM", 2: "FRONT", 3: "BACK", 4: "RIGHT", 5: "LEFT"
    }
    observer._lost_frames = 0
    observer._dominant_face = None
    observer._prev_dominant_face = None
    observer._active_faces = set()
    observer._reproj_err = 0.0
    observer._solution_gate_rad = 0.0
    observer._solution_gate_reset_after = 10
    observer._gate_rejects = 0
    observer._calibrated_last_rotation = None
    observer._calibrated_orientation_from_history = False
    observer.filter_R = observer_module.SO3KalmanFilter()
    observer.filter_t = observer_module.VectorLowPassFilter(alpha=0.3)
    observer.corner_filter = SimpleNamespace(reset=lambda: None)
    observer.prev_quat = None
    observer.filt_R = np.eye(3)
    observer.filt_t = np.zeros(3)

    rotation, center, tag_count = observer.detect_cube_pose(
        [], np.array([[0], [4]], dtype=np.int32)
    )

    assert tag_count == 2
    assert np.allclose(rotation, cube_rotation, atol=1e-10)
    assert np.allclose(center, cube_center, atol=1e-10)
    assert observer._active_faces == {"TOP", "RIGHT"}
    assert observer._calibrated_orientation_from_history is False

    moved_center = cube_center + np.array([0.03, -0.01, 0.02])
    observer._last_cube_apriltag_detections = [
        make_detection(0, config, cube_rotation, moved_center)
    ]
    cached_rotation, moved_filtered_center, tag_count = observer.detect_cube_pose(
        [], np.array([[0]], dtype=np.int32)
    )

    expected_center = 0.3 * moved_center + 0.7 * cube_center
    assert tag_count == 1
    assert np.allclose(cached_rotation, cube_rotation, atol=1e-10)
    assert np.allclose(moved_filtered_center, expected_center, atol=1e-10)
    assert not np.allclose(moved_filtered_center, cube_center)
    assert observer._calibrated_orientation_from_history is True

    reacquired_center = moved_center + np.array([-0.01, 0.04, -0.01])
    observer._lost_frames = 3
    observer._last_cube_apriltag_detections = [
        make_detection(0, config, cube_rotation, reacquired_center)
    ]
    cached_rotation, reacquired_filtered_center, tag_count = (
        observer.detect_cube_pose([], np.array([[0]], dtype=np.int32))
    )

    assert tag_count == 1
    assert np.allclose(cached_rotation, cube_rotation, atol=1e-10)
    assert np.allclose(reacquired_filtered_center, reacquired_center, atol=1e-10)
    assert observer._calibrated_orientation_from_history is True


def test_observer_single_face_needs_an_orientation_history():
    config = load_yaml(CALIBRATION_PATH)
    cube_center = np.array([0.01, -0.02, 0.38])
    detection = make_detection(0, config, np.eye(3), cube_center)
    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    observer._cube_pose_method = "calibrated-offsets"
    observer._cube_calibration = config
    observer._cube_size = float(config["cube_size_m"])
    observer._last_cube_apriltag_detections = [detection]
    observer._tag_to_face = {0: "TOP"}
    observer._lost_frames = 0
    observer._dominant_face = None
    observer._prev_dominant_face = None
    observer._active_faces = set()
    observer._reproj_err = 0.0
    observer._solution_gate_rad = 0.0
    observer._solution_gate_reset_after = 10
    observer._gate_rejects = 0
    observer._calibrated_last_rotation = None
    observer._calibrated_orientation_from_history = False
    observer.filter_R = observer_module.SO3KalmanFilter()
    observer.filter_t = observer_module.VectorLowPassFilter(alpha=0.3)
    observer.corner_filter = SimpleNamespace(reset=lambda: None)
    observer.prev_quat = None
    observer.filt_R = np.eye(3)
    observer.filt_t = np.zeros(3)

    rotation, center, tag_count = observer.detect_cube_pose(
        [], np.array([[0]], dtype=np.int32)
    )

    assert rotation is None
    assert center is None
    assert tag_count == 0


def test_observer_confirms_two_faces_before_fast_rotation_switch():
    config = load_yaml(CALIBRATION_PATH)
    first_rotation, _ = cv2.Rodrigues(np.array([0.05, -0.04, 0.08]))
    reacquired_rotation, _ = cv2.Rodrigues(np.array([0.22, -0.12, 0.18]))
    cube_center = np.array([0.01, -0.02, 0.38])
    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    observer._cube_pose_method = "calibrated-offsets"
    observer._cube_calibration = config
    observer._cube_size = float(config["cube_size_m"])
    observer._tag_to_face = {
        0: "TOP", 1: "BOTTOM", 2: "FRONT", 3: "BACK", 4: "RIGHT", 5: "LEFT"
    }
    observer._lost_frames = 0
    observer._dominant_face = None
    observer._prev_dominant_face = None
    observer._active_faces = set()
    observer._reproj_err = 0.0
    observer._solution_gate_rad = 0.0
    observer._solution_gate_reset_after = 10
    observer._gate_rejects = 0
    observer._calibrated_last_rotation = None
    observer._calibrated_orientation_from_history = False
    observer._calibrated_two_face_streak = 0
    observer.filter_R = observer_module.SO3KalmanFilter()
    observer.filter_t = observer_module.VectorLowPassFilter(alpha=1.0)
    observer.corner_filter = SimpleNamespace(reset=lambda: None)
    observer.prev_quat = None
    observer.filt_R = np.eye(3)
    observer.filt_t = np.zeros(3)

    observer._last_cube_apriltag_detections = [
        make_detection(0, config, first_rotation, cube_center),
        make_detection(2, config, first_rotation, cube_center),
    ]
    rotation, _, tag_count = observer.detect_cube_pose(
        [], np.array([[0], [2]], dtype=np.int32)
    )
    assert tag_count == 2
    assert np.allclose(rotation, first_rotation, atol=1e-10)

    observer._last_cube_apriltag_detections = [
        make_detection(0, config, reacquired_rotation, cube_center),
    ]
    history_rotation, _, tag_count = observer.detect_cube_pose(
        [], np.array([[0]], dtype=np.int32)
    )
    assert tag_count == 1
    assert np.allclose(history_rotation, first_rotation, atol=1e-10)

    observer._last_cube_apriltag_detections = [
        make_detection(0, config, reacquired_rotation, cube_center),
        make_detection(2, config, reacquired_rotation, cube_center),
    ]
    pending_rotation, _, tag_count = observer.detect_cube_pose(
        [], np.array([[0], [2]], dtype=np.int32)
    )
    assert tag_count == 2
    assert np.allclose(pending_rotation, first_rotation, atol=1e-10)
    assert observer._calibrated_two_face_streak == 1

    observer._last_cube_apriltag_detections = [
        make_detection(0, config, reacquired_rotation, cube_center),
        make_detection(2, config, reacquired_rotation, cube_center),
    ]
    switched_rotation, _, tag_count = observer.detect_cube_pose(
        [], np.array([[0], [2]], dtype=np.int32)
    )
    assert tag_count == 2
    assert np.allclose(switched_rotation, reacquired_rotation, atol=1e-10)
    assert observer._calibrated_two_face_streak == 0
    assert observer._calibrated_orientation_from_history is False


def test_calibrated_detection_uses_roi_adjusted_intrinsics(monkeypatch):
    captured = {}
    result = SimpleNamespace(
        hamming=0,
        decision_margin=50.0,
        corners=np.array(
            [[10.0, 20.0], [30.0, 20.0], [30.0, 40.0], [10.0, 40.0]]
        ),
        tag_id=2,
    )

    class FakeDetector:
        def detect(self, gray, **kwargs):
            captured.update(gray_shape=gray.shape, **kwargs)
            return [result]

    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    observer.cube_apriltag_detector = FakeDetector()
    observer._cube_pose_method = "calibrated-offsets"
    observer._tag_size = 0.02
    observer._apriltag_corner_order = "pupil_to_aruco"
    observer._last_cube_apriltag_detections = []
    monkeypatch.setattr(
        observer_module,
        "K",
        np.array([[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]),
    )

    corners, ids = observer._detect_cube_markers(
        np.zeros((120, 160), dtype=np.uint8), roi_offset=(80, 40)
    )

    assert captured["estimate_tag_pose"] is True
    assert captured["camera_params"] == (600.0, 610.0, 240.0, 200.0)
    assert captured["tag_size"] == 0.02
    assert ids.tolist() == [[2]]
    assert len(corners) == 1
    assert observer._last_cube_apriltag_detections == [result]


def test_shared_world_tag_filter_keeps_pose_cache_aligned():
    large_world = SimpleNamespace(tag_id=1)
    small_cube_bottom = SimpleNamespace(tag_id=1)
    small_cube_front = SimpleNamespace(tag_id=2)
    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    observer._cube_marker_family = "tag16h5"
    observer.world_tag_family = "tag16h5"
    observer.world_tag_id = 1
    observer._last_cube_apriltag_detections = [
        large_world,
        small_cube_bottom,
        small_cube_front,
    ]

    def square(left, top, size):
        return np.array(
            [[
                [left, top],
                [left + size, top],
                [left + size, top + size],
                [left, top + size],
            ]],
            dtype=np.float32,
        )

    corners = [square(10, 10, 120), square(200, 100, 20), square(240, 100, 20)]
    ids = np.array([[1], [1], [2]], dtype=np.int32)

    filtered_corners, filtered_ids = (
        observer._filter_world_tag_from_cube_detections(corners, ids)
    )

    assert len(filtered_corners) == 2
    assert filtered_ids.tolist() == [[1], [2]]
    assert observer._last_cube_apriltag_detections == [
        small_cube_bottom,
        small_cube_front,
    ]
