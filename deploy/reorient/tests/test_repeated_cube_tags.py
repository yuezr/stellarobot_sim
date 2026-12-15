# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

from types import SimpleNamespace

import cv2
import numpy as np
from deploy.reorient.scripts import cube_world_observer as observer_module


def make_repeated_observer(monkeypatch):
    observer = observer_module.CubeWorldObserver.__new__(
        observer_module.CubeWorldObserver
    )
    half = 0.027
    tag_half = 0.0075
    offset = 0.018
    face_center = np.array([0.0, 0.0, half])
    u_axis = np.array([1.0, 0.0, 0.0])
    v_axis = np.array([0.0, 1.0, 0.0])
    centers = {
        "TL": face_center - offset * u_axis + offset * v_axis,
        "TR": face_center + offset * u_axis + offset * v_axis,
        "BR": face_center + offset * u_axis - offset * v_axis,
        "BL": face_center - offset * u_axis - offset * v_axis,
    }
    observer._repeated_face_obj_points = {
        "TOP": {
            position: np.array(
                [
                    center - tag_half * u_axis + tag_half * v_axis,
                    center + tag_half * u_axis + tag_half * v_axis,
                    center + tag_half * u_axis - tag_half * v_axis,
                    center - tag_half * u_axis - tag_half * v_axis,
                ],
                dtype=np.float32,
            )
            for position, center in centers.items()
        }
    }
    observer._position_rotations = {"TL": 0, "TR": 90, "BR": 180, "BL": 270}
    observer._tag_to_face = {7: "TOP"}
    observer.filter_R = SimpleNamespace(is_initialized=False)
    observer.filt_R = np.eye(3)
    observer.filt_t = np.zeros(3)
    observer._lost_frames = 0
    observer._last_repeated_match = None

    camera_matrix = np.array(
        [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]
    )
    monkeypatch.setattr(observer_module, "K", camera_matrix)
    monkeypatch.setattr(observer_module, "DIST_COEFFS", np.zeros(5))
    return observer


def configured_object_points(observer, position):
    return observer._rotate_marker_corners(
        observer._repeated_face_obj_points["TOP"][position],
        -observer._position_rotations[position],
    )


def project_markers(observer, positions, rotation_vector, translation_vector):
    corners = []
    for position in positions:
        image_points, _ = cv2.projectPoints(
            configured_object_points(observer, position),
            rotation_vector,
            translation_vector,
            observer_module.K,
            observer_module.DIST_COEFFS,
        )
        corners.append(image_points.reshape(1, 4, 2).astype(np.float32))
    return corners, np.full((len(positions), 1), 7, dtype=np.int32)


def solve_matched_pose(observer, corners, ids):
    object_points, image_points = observer._match_repeated_face_points(corners, ids)
    if object_points is None:
        return None, None
    success, rotation_vector, translation_vector = observer._solve_assignment_for_score(
        object_points, image_points
    )
    assert success
    return rotation_vector, translation_vector.flatten()


def test_one_and_two_marker_transitions_keep_cube_center(monkeypatch):
    observer = make_repeated_observer(monkeypatch)
    true_rotation = np.array([[0.25], [-0.15], [0.4]])
    true_translation = np.array([[0.03], [-0.01], [0.42]])

    two_corners, two_ids = project_markers(
        observer, ("TL", "TR"), true_rotation, true_translation
    )
    matched_rotation, two_marker_translation = solve_matched_pose(
        observer, two_corners, two_ids
    )
    assert np.allclose(two_marker_translation, true_translation.flatten(), atol=1e-5)

    observer.filter_R.is_initialized = True
    observer.filt_R, _ = cv2.Rodrigues(matched_rotation)
    observer.filt_t = two_marker_translation
    one_corners, one_ids = project_markers(
        observer, ("TL",), true_rotation, true_translation
    )
    one_marker_rotation, one_marker_translation = solve_matched_pose(
        observer, one_corners, one_ids
    )

    assert np.allclose(one_marker_translation, two_marker_translation, atol=1e-5)

    observer.filt_R, _ = cv2.Rodrigues(one_marker_rotation)
    observer.filt_t = one_marker_translation
    _, two_marker_translation_again = solve_matched_pose(
        observer, two_corners, two_ids
    )

    assert np.allclose(
        two_marker_translation_again, one_marker_translation, atol=1e-5
    )


def test_single_marker_requires_an_existing_pose_lock(monkeypatch):
    observer = make_repeated_observer(monkeypatch)
    corners, ids = project_markers(
        observer,
        ("TL",),
        np.array([[0.1], [0.2], [-0.1]]),
        np.array([[0.02], [0.01], [0.4]]),
    )

    object_points, image_points = observer._match_repeated_face_points(corners, ids)

    assert object_points is None
    assert image_points is None
    assert observer._last_repeated_match["reason"] == "single_marker_without_lock"


def test_single_marker_is_rejected_after_tracking_loss(monkeypatch):
    observer = make_repeated_observer(monkeypatch)
    observer.filter_R.is_initialized = True
    observer._lost_frames = 1
    corners, ids = project_markers(
        observer,
        ("BR",),
        np.array([[0.1], [0.2], [-0.1]]),
        np.array([[0.02], [0.01], [0.4]]),
    )

    object_points, image_points = observer._match_repeated_face_points(corners, ids)

    assert object_points is None
    assert image_points is None
    assert observer._last_repeated_match["reason"] == "single_marker_without_lock"
