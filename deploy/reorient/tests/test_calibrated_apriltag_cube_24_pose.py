# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from deploy.cube_detect import (
    detect_apriltag_cube_24 as detector_24_module,
)
from deploy.cube_detect import (
    detect_apriltag_cube_24_apriltag3 as apriltag3_detector_module,
)
from deploy.cube_detect import (
    detect_apriltag_cube_24_color as color_detector_24_module,
)
from deploy.cube_detect.apriltag_cube_24_pose import (
    candidate_from_detection,
    detect_apriltags_color_robust,
    fuse_candidates,
    load_runtime_geometry,
    roi_camera_matrix,
)
from deploy.reorient.scripts import cube_world_observer as observer_module

CUBE_CONFIG_PATH = Path("deploy/reorient/config/cube_tags_face_ids.json")
CALIBRATION_PATH = Path("deploy/cube_detect/apriltag_cube_24.yaml")
DEX_CUBE_TEXTURE_PATH = Path(
    "src/stella_reorientation/assets/objects/inhand_object/textures/dex_cube.png"
)
FACE_COLOR_CONTRACT = {
    "TOP": {
        "signed_face": "+z",
        "tag_ids": set(range(0, 4)),
        "rgb": (94, 67, 183),
        "texture_panel": (2, 1),
    },
    "RIGHT": {
        "signed_face": "+x",
        "tag_ids": set(range(4, 8)),
        "rgb": (244, 238, 42),
        "texture_panel": (1, 0),
    },
    "BOTTOM": {
        "signed_face": "-z",
        "tag_ids": set(range(8, 12)),
        "rgb": (0, 134, 214),
        "texture_panel": (0, 0),
    },
    "LEFT": {
        "signed_face": "-x",
        "tag_ids": set(range(12, 16)),
        "rgb": (0, 174, 66),
        "texture_panel": (1, 1),
    },
    "FRONT": {
        "signed_face": "-y",
        "tag_ids": set(range(16, 20)),
        "rgb": (193, 46, 31),
        "texture_panel": (2, 0),
    },
    "BACK": {
        "signed_face": "+y",
        "tag_ids": set(range(20, 24)),
        "rgb": (255, 255, 255),
        "texture_panel": (0, 1),
    },
}


def project_face_axes():
    with CUBE_CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    return {
        face_name: axes["center"]
        for face_name, axes in config["face_axes"].items()
    }


def make_detection(tag_id, geometry, cube_rotation, cube_translation, margin=40.0):
    tag_geometry = geometry[tag_id]
    rotation_camera_tag = cube_rotation @ tag_geometry.rotation_cube_tag
    translation_camera_tag = (
        cube_translation + cube_rotation @ tag_geometry.position_cube
    )
    return SimpleNamespace(
        tag_id=tag_id,
        corners=np.array(
            [[10.0, 30.0], [30.0, 30.0], [30.0, 10.0], [10.0, 10.0]],
            dtype=np.float64,
        ),
        center=np.array([20.0, 20.0]),
        decision_margin=margin,
        hamming=0,
        side_px=20.0,
        color_score=1.0,
        pose_R=rotation_camera_tag,
        pose_t=translation_camera_tag.reshape(3, 1),
        pose_err=0.2,
    )


def test_runtime_geometry_maps_all_tags_to_project_faces():
    config, geometry, tag_to_face = load_runtime_geometry(
        CALIBRATION_PATH, project_face_axes()
    )

    assert config["model"] == "fixed_24_tag_cube"
    assert set(geometry) == set(range(24))
    assert set(tag_to_face) == set(range(24))
    assert set(tag_to_face.values()) == {
        "TOP",
        "BOTTOM",
        "FRONT",
        "BACK",
        "LEFT",
        "RIGHT",
    }


def test_all_face_colors_match_tag_ids_vision_overlay_and_mujoco_texture():
    config, _, tag_to_face = load_runtime_geometry(
        CALIBRATION_PATH, project_face_axes()
    )
    texture = cv2.imread(str(DEX_CUBE_TEXTURE_PATH), cv2.IMREAD_UNCHANGED)

    assert texture is not None
    assert texture.shape == (1800, 1200, 4)

    for project_face, expected in FACE_COLOR_CONTRACT.items():
        signed_face = expected["signed_face"]
        tag_ids = expected["tag_ids"]
        rgb = expected["rgb"]
        row, column = expected["texture_panel"]
        bgr = rgb[::-1]

        assert set(config["faces"][signed_face]["tag_ids"]) == tag_ids
        assert tuple(config["faces"][signed_face]["color_rgb"]) == rgb
        for detector_module in (detector_24_module, color_detector_24_module):
            default_matches = [
                face
                for face in detector_module.DEFAULT_FACES.values()
                if set(face["tag_ids"]) == tag_ids
            ]
            assert len(default_matches) == 1
            assert tuple(default_matches[0]["color_rgb"]) == rgb
        assert {tag_to_face[tag_id] for tag_id in tag_ids} == {project_face}
        assert observer_module.FACE_COLORS[project_face][1] == bgr

        panel = texture[row * 600 : (row + 1) * 600, column * 600 : (column + 1) * 600]
        assert np.all(panel[10, 10, :3] == bgr)
        assert np.mean(np.all(panel[:, :, :3] == bgr, axis=2)) > 0.8
        assert np.any(np.all(panel[:, :, :3] == (0, 0, 0), axis=2))


def test_runtime_geometry_rejects_project_axis_mismatch():
    mismatched_axes = project_face_axes()
    mismatched_axes["TOP"] = mismatched_axes["BOTTOM"]

    with pytest.raises(ValueError, match="must match exactly one project face axis"):
        load_runtime_geometry(CALIBRATION_PATH, mismatched_axes)


def test_one_calibrated_tag_recovers_complete_camera_cube_pose():
    _, geometry, _ = load_runtime_geometry(CALIBRATION_PATH, project_face_axes())
    cube_rotation, _ = cv2.Rodrigues(np.array([0.21, -0.16, 0.28]))
    cube_translation = np.array([0.03, -0.02, 0.41])
    detection = make_detection(0, geometry, cube_rotation, cube_translation)

    candidate = candidate_from_detection(detection, geometry[0])
    rotation, translation, accepted = fuse_candidates(
        [candidate], translation_threshold=0.02, rotation_threshold=25.0
    )

    assert [item.tag_id for item in accepted] == [0]
    assert np.allclose(rotation, cube_rotation, atol=1e-10)
    assert np.allclose(translation, cube_translation, atol=1e-10)


def test_multiple_tags_reject_inconsistent_pose_candidate():
    _, geometry, _ = load_runtime_geometry(CALIBRATION_PATH, project_face_axes())
    cube_rotation, _ = cv2.Rodrigues(np.array([-0.12, 0.18, 0.24]))
    cube_translation = np.array([-0.01, 0.02, 0.38])
    detections = [
        make_detection(tag_id, geometry, cube_rotation, cube_translation)
        for tag_id in (0, 4, 8)
    ]
    outlier_rotation = cube_rotation @ cv2.Rodrigues(
        np.array([0.0, 0.0, np.deg2rad(60.0)])
    )[0]
    detections.append(
        make_detection(
            12,
            geometry,
            outlier_rotation,
            cube_translation + np.array([0.04, 0.0, 0.0]),
        )
    )
    candidates = [
        candidate_from_detection(detection, geometry[detection.tag_id])
        for detection in detections
    ]

    rotation, translation, accepted = fuse_candidates(
        candidates, translation_threshold=0.02, rotation_threshold=25.0
    )

    assert {item.tag_id for item in accepted} == {0, 4, 8}
    assert np.allclose(rotation, cube_rotation, atol=1e-10)
    assert np.allclose(translation, cube_translation, atol=1e-10)


def test_roi_camera_matrix_adjusts_principal_point_without_mutation():
    camera_matrix = np.array(
        [[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]
    )

    adjusted = roi_camera_matrix(camera_matrix, (80, 40))

    assert adjusted[0, 2] == 240.0
    assert adjusted[1, 2] == 200.0
    assert camera_matrix[0, 2] == 320.0
    assert camera_matrix[1, 2] == 240.0


def test_color_robust_detection_keeps_best_channel_result(monkeypatch):
    calls = []
    low_margin = SimpleNamespace(
        tag_id=3,
        corners=np.zeros((4, 2), dtype=np.float64),
        center=np.zeros(2, dtype=np.float64),
        decision_margin=12.0,
        hamming=0,
    )
    high_margin = SimpleNamespace(
        tag_id=3,
        corners=np.ones((4, 2), dtype=np.float64),
        center=np.ones(2, dtype=np.float64),
        decision_margin=30.0,
        hamming=0,
    )

    def fake_detect(channel, detector, corner_scale):
        del detector
        calls.append((channel.copy(), corner_scale))
        return [low_margin] if len(calls) == 1 else [high_margin]

    monkeypatch.setattr(
        detector_24_module, "detect_apriltags_opencv", fake_detect
    )

    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :] = (0, 0, 180)
    detections = detect_apriltags_color_robust(
        image, object(), channel_mode="gray+value", decimate=2.0
    )

    assert len(calls) == 2
    assert all(corner_scale == 2.0 for _, corner_scale in calls)
    assert detections == [high_margin]


def test_native_apriltag3_selection_applies_quality_color_and_reprojection(
    monkeypatch,
):
    def detection(
        tag_id,
        *,
        hamming=0,
        side_px=20.0,
        decision_margin=30.0,
        color_score=0.8,
        pose_err=0.5,
    ):
        return SimpleNamespace(
            tag_id=tag_id,
            hamming=hamming,
            side_px=side_px,
            decision_margin=decision_margin,
            color_score=color_score,
            pose_err=pose_err,
        )

    candidates = [
        detection(0),
        detection(1, hamming=1),
        detection(2, side_px=9.0),
        detection(3, decision_margin=19.0),
        detection(4, color_score=0.04),
        detection(5, pose_err=3.0),
        detection(99),
    ]

    def fake_estimate(item, camera_matrix, tag_size):
        assert camera_matrix.shape == (3, 3)
        assert tag_size == 0.02
        return item.pose_err is not None

    monkeypatch.setattr(
        detector_24_module, "estimate_tag_pose_opencv", fake_estimate
    )

    selected = apriltag3_detector_module.select_pose_detections(
        candidates,
        set(range(24)),
        np.eye(3),
        0.02,
        min_tag_side=10.0,
        min_decision_margin=20.0,
        min_color_score=0.05,
        max_reprojection_error=2.0,
    )

    assert selected == [candidates[0]]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cube_min_tag_side": 0.0}, "cube_min_tag_side"),
        ({"cube_min_decision_margin": 0.0}, "cube_min_decision_margin"),
        ({"cube_min_color_score": 1.1}, "cube_min_color_score"),
        ({"cube_color_weight_floor": 0.0}, "cube_color_weight_floor"),
    ],
)
def test_observer_rejects_invalid_native_apriltag3_thresholds(kwargs, message):
    with pytest.raises(ValueError, match=message):
        observer_module.CubeWorldObserver(**kwargs)


def test_native_apriltag3_dual_channel_reorders_corners_and_keeps_best(
    monkeypatch,
):
    native_corners = np.array(
        [[30.0, 10.0], [10.0, 10.0], [10.0, 30.0], [30.0, 30.0]]
    )
    margins = iter((30.0, 40.0))

    class FakeDetector:
        def detect(self, channel, estimate_tag_pose):
            assert channel.flags.c_contiguous
            assert channel.dtype == np.uint8
            assert estimate_tag_pose is False
            return [
                SimpleNamespace(
                    tag_id=3,
                    corners=native_corners,
                    center=np.array([20.0, 20.0]),
                    decision_margin=next(margins),
                    hamming=0,
                )
            ]

    monkeypatch.setattr(
        apriltag3_detector_module,
        "quiet_zone_color_score",
        lambda *args, **kwargs: (0.8, (94, 67, 183), 20.0),
    )

    detections = apriltag3_detector_module.detect_dual_channel(
        np.zeros((40, 40, 3), dtype=np.uint8),
        FakeDetector(),
        {3: (94, 67, 183)},
        quiet_inner_scale=1.06,
        quiet_outer_scale=1.32,
    )

    assert len(detections) == 1
    assert detections[0].source_channel == "value"
    assert detections[0].decision_margin == 40.0
    assert np.array_equal(detections[0].corners, native_corners[[2, 3, 0, 1]])


def test_observer_24_tag_detection_uses_native_apriltag3_and_roi_intrinsics(
    monkeypatch,
):
    captured = {}
    detection = SimpleNamespace(
        tag_id=0,
        corners=np.array(
            [[10.0, 30.0], [30.0, 30.0], [30.0, 10.0], [10.0, 10.0]]
        ),
        decision_margin=30.0,
        hamming=0,
        side_px=20.0,
        color_score=0.8,
        pose_err=None,
    )

    def fake_select(
        results,
        calibrated_ids,
        camera_matrix,
        tag_size,
        **thresholds,
    ):
        assert results == [detection]
        captured["calibrated_ids"] = calibrated_ids
        captured["camera_matrix"] = camera_matrix.copy()
        captured["tag_size"] = tag_size
        captured["thresholds"] = thresholds
        detection.pose_R = np.eye(3)
        detection.pose_t = np.array([[0.0], [0.0], [0.4]])
        detection.pose_err = 0.5
        return [detection]

    def fake_detect(image, detector, expected_colors, **quiet_scales):
        captured["detect_shape"] = image.shape
        captured["detector"] = detector
        captured["expected_colors"] = expected_colors
        captured["quiet_scales"] = quiet_scales
        return [detection]

    monkeypatch.setattr(observer_module, "detect_24_tags_apriltag3", fake_detect)
    monkeypatch.setattr(observer_module, "select_24_pose_detections", fake_select)
    monkeypatch.setattr(
        observer_module,
        "K",
        np.array([[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]),
    )
    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    observer._cube_pose_method = "calibrated-24"
    observer._cube_24_detector = object()
    observer._cube_24_geometry = {0: object()}
    observer._cube_24_calibrated_ids = {0}
    observer._cube_24_expected_colors = {0: (94, 67, 183)}
    observer._cube_24_min_tag_side = 10.0
    observer._cube_24_min_decision_margin = 20.0
    observer._cube_24_min_color_score = 0.05
    observer._cube_24_max_reprojection_error = 2.0
    observer._tag_size = 0.02
    observer._last_cube_apriltag_detections = []
    bgr_roi = np.zeros((120, 160, 3), dtype=np.uint8)

    corners, ids = observer._detect_cube_markers(
        np.zeros((120, 160), dtype=np.uint8),
        roi_offset=(80, 40),
        bgr_roi=bgr_roi,
    )

    assert captured["camera_matrix"][0, 2] == 240.0
    assert captured["camera_matrix"][1, 2] == 200.0
    assert captured["tag_size"] == 0.02
    assert captured["detect_shape"] == (120, 160, 3)
    assert captured["expected_colors"] == {0: (94, 67, 183)}
    assert captured["quiet_scales"] == {
        "quiet_inner_scale": apriltag3_detector_module.DEFAULT_QUIET_INNER_SCALE,
        "quiet_outer_scale": apriltag3_detector_module.DEFAULT_QUIET_OUTER_SCALE,
    }
    assert captured["thresholds"] == {
        "min_tag_side": 10.0,
        "min_decision_margin": 20.0,
        "min_color_score": 0.05,
        "max_reprojection_error": 2.0,
    }
    assert ids.tolist() == [[0]]
    assert len(corners) == 1
    assert observer._last_cube_apriltag_detections == [detection]


def test_pixi_vision_enables_native_apriltag3_detection():
    import tomllib

    with Path("pixi.toml").open("rb") as pixi_file:
        pixi = tomllib.load(pixi_file)

    vision_cmd = pixi["feature"]["deploy"]["tasks"]["vision"]["cmd"]
    vision_description = pixi["feature"]["deploy"]["tasks"]["vision"][
        "description"
    ]

    assert "--cube-pose-method calibrated-24" in vision_cmd
    assert "--cube-min-tag-side 10" in vision_cmd
    assert "--cube-min-decision-margin 20" in vision_cmd
    assert "--cube-min-color-score 0.05" in vision_cmd
    assert "--cube-color-weight-floor 0.2" in vision_cmd
    assert "--cube-detection-channels" not in vision_cmd
    assert "native AprilTag3" in vision_description


def test_observer_24_tag_solver_reuses_history_across_one_lost_frame(monkeypatch):
    _, geometry, tag_to_face = load_runtime_geometry(
        CALIBRATION_PATH, project_face_axes()
    )
    cube_rotation, _ = cv2.Rodrigues(np.array([0.08, -0.17, 0.22]))
    cube_translation = np.array([0.01, -0.03, 0.39])
    detection = make_detection(0, geometry, cube_rotation, cube_translation)
    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    observer._cube_24_geometry = geometry
    observer._cube_24_calibrated_ids = set(geometry)
    observer._cube_24_translation_outlier = 0.02
    observer._cube_24_filter_alpha = 0.25
    observer._cube_24_max_reprojection_error = 2.0
    observer._cube_24_color_weight_floor = 0.2
    observer._cube_24_filtered_rotation = None
    observer._cube_24_filtered_translation = None
    observer._cube_24_camera_matrix = np.eye(3)
    observer._tag_size = 0.02
    observer._last_cube_apriltag_detections = [detection]
    observer._tag_to_face = tag_to_face
    observer._lost_frames = 0
    observer._dominant_face = None
    observer._prev_dominant_face = None
    observer._active_faces = set()
    observer._reproj_err = 0.0
    observer._solution_gate_rad = 0.0
    observer._solution_gate_reset_after = 10
    observer._gate_rejects = 0
    observer.filter_R = observer_module.SO3KalmanFilter()
    observer.filter_t = observer_module.VectorLowPassFilter(alpha=1.0)
    observer.corner_filter = SimpleNamespace(reset=lambda: None)
    observer.prev_quat = None
    observer.filt_R = np.eye(3)
    observer.filt_t = np.zeros(3)

    rotation, translation, tag_count = observer._detect_calibrated_24_cube_pose(
        np.array([[0]], dtype=np.int32)
    )

    assert tag_count == 1
    assert np.allclose(rotation, cube_rotation, atol=1e-10)
    assert np.allclose(translation, cube_translation, atol=1e-10)
    assert observer._dominant_face == tag_to_face[0]

    refined = {}

    def fake_refine(result, camera_matrix, tag_size, rotation_hint):
        refined["tag_id"] = result.tag_id
        refined["camera_matrix"] = camera_matrix.copy()
        refined["tag_size"] = tag_size
        refined["rotation_hint"] = rotation_hint.copy()
        return True

    monkeypatch.setattr(
        detector_24_module, "refine_tag_pose_with_rotation_hint", fake_refine
    )
    missing_rotation, missing_translation, missing_count = (
        observer._detect_calibrated_24_cube_pose(None)
    )
    assert missing_rotation is None
    assert missing_translation is None
    assert missing_count == 0
    assert np.allclose(observer._cube_24_filtered_rotation, cube_rotation)
    assert np.allclose(observer._cube_24_filtered_translation, cube_translation)

    next_rotation, _ = cv2.Rodrigues(np.array([0.12, -0.11, 0.27]))
    next_translation = cube_translation + np.array([0.02, -0.01, 0.01])
    next_detection = make_detection(
        4, geometry, next_rotation, next_translation
    )
    observer._last_cube_apriltag_detections = [next_detection]

    filtered_rotation, filtered_translation, tag_count = (
        observer._detect_calibrated_24_cube_pose(
            np.array([[4]], dtype=np.int32)
        )
    )

    expected_rotation = detector_24_module.filter_rotation(
        cube_rotation, next_rotation, 0.25
    )
    expected_translation = 0.25 * next_translation + 0.75 * cube_translation
    expected_hint = cube_rotation @ geometry[4].rotation_cube_tag
    assert tag_count == 1
    assert refined["tag_id"] == 4
    assert np.allclose(refined["rotation_hint"], expected_hint)
    assert np.allclose(filtered_rotation, expected_rotation, atol=1e-10)
    assert np.allclose(filtered_translation, expected_translation, atol=1e-10)


def test_shared_world_tag_is_removed_without_other_cube_tags():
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

    world_detection = SimpleNamespace(tag_id=1)
    world_corners = square(10, 10, 120)
    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    observer._cube_marker_family = "tag16h5"
    observer.world_tag_family = "tag16h5"
    observer.world_tag_id = 1
    observer._world_tag_image_corners = world_corners
    observer._last_cube_apriltag_detections = [world_detection]

    filtered_corners, filtered_ids = (
        observer._filter_world_tag_from_cube_detections(
            [world_corners.copy()], np.array([[1]], dtype=np.int32)
        )
    )

    assert filtered_corners == []
    assert filtered_ids.shape == (0, 1)
    assert observer._last_cube_apriltag_detections == []
