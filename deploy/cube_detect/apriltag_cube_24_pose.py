# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Project adapter for the calibrated fixed-layout 24-AprilTag cube."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from deploy.cube_detect.detect_apriltag_cube_24 import (
    DEFAULT_DETECTION_CHANNELS,
    DEFAULT_FILTER_ALPHA,
    DEFAULT_MAX_REPROJECTION_ERROR_PX,
    DEFAULT_MIN_MARGIN_PX,
    DEFAULT_ROTATION_OUTLIER_DEG,
    PoseCandidate,
    TagGeometry,
    build_tag_geometry,
    calibrated_tag_ids,
    candidate_from_detection,
    create_apriltag_detector,
    detect_apriltags_color_robust,
    detect_apriltags_opencv,
    estimate_tag_pose_opencv,
    fuse_candidates,
    load_config,
    update_filtered_cube_pose,
)


def load_runtime_geometry(
    path: Path,
    project_face_axes: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[int, TagGeometry], dict[int, str]]:
    """Load complete calibrated geometry and map its tags to project faces."""
    config = load_config(path)
    coordinate_system = config.get("coordinate_system")
    if not isinstance(coordinate_system, dict) or coordinate_system.get("pose") != (
        "T_camera_cube"
    ):
        raise ValueError(
            "24-tag calibration coordinate_system.pose must be 'T_camera_cube'."
        )

    calibrated_ids = calibrated_tag_ids(config)
    if calibrated_ids != set(range(24)):
        raise ValueError(
            "calibrated-24 requires calibrated geometry for every tag ID 0 through "
            f"23, got {sorted(calibrated_ids)}."
        )

    normalized_project_axes: dict[str, np.ndarray] = {}
    for face_name, axis in project_face_axes.items():
        vector = np.asarray(axis, dtype=float)
        norm = np.linalg.norm(vector)
        if vector.shape != (3,) or not np.isfinite(vector).all() or norm <= 0.0:
            raise ValueError(
                f"Project cube face {face_name!r} must have a finite nonzero axis, "
                f"got {vector.tolist()}."
            )
        normalized_project_axes[face_name] = vector / norm
    if len(normalized_project_axes) != 6:
        raise ValueError(
            "calibrated-24 requires six project cube face axes, got "
            f"{sorted(normalized_project_axes)}."
        )

    tag_to_face: dict[int, str] = {}
    matched_project_faces: set[str] = set()
    for calibration_face, face_data in config["faces"].items():
        normal = np.asarray(face_data["normal_cube"], dtype=float)
        matches = [
            face_name
            for face_name, project_axis in normalized_project_axes.items()
            if np.allclose(normal, project_axis, atol=1e-6)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"24-tag calibration face {calibration_face!r} normal "
                f"{normal.tolist()} must match exactly one project face axis; "
                f"matched {matches}."
            )
        project_face = matches[0]
        if project_face in matched_project_faces:
            raise ValueError(
                f"Multiple 24-tag calibration faces map to project face "
                f"{project_face!r}."
            )
        matched_project_faces.add(project_face)
        for tag_id in face_data["tag_ids"]:
            tag_to_face[int(tag_id)] = project_face

    if matched_project_faces != set(normalized_project_axes):
        missing = sorted(set(normalized_project_axes) - matched_project_faces)
        raise ValueError(
            f"24-tag calibration does not cover project cube faces {missing}."
        )
    if set(tag_to_face) != set(range(24)):
        raise ValueError(
            "24-tag calibration must map every tag ID 0 through 23 exactly once."
        )
    return config, build_tag_geometry(config), tag_to_face


def roi_camera_matrix(
    camera_matrix: np.ndarray,
    roi_offset: tuple[int, int],
) -> np.ndarray:
    """Return intrinsics for a cropped image without mutating the live matrix."""
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(
            f"camera_matrix must be a finite (3, 3) matrix, got {matrix.shape}."
        )
    offset_x, offset_y = roi_offset
    adjusted = matrix.copy()
    adjusted[0, 2] -= float(offset_x)
    adjusted[1, 2] -= float(offset_y)
    return adjusted


__all__ = [
    "DEFAULT_FILTER_ALPHA",
    "DEFAULT_DETECTION_CHANNELS",
    "DEFAULT_MAX_REPROJECTION_ERROR_PX",
    "DEFAULT_MIN_MARGIN_PX",
    "DEFAULT_ROTATION_OUTLIER_DEG",
    "PoseCandidate",
    "TagGeometry",
    "candidate_from_detection",
    "create_apriltag_detector",
    "detect_apriltags_color_robust",
    "detect_apriltags_opencv",
    "estimate_tag_pose_opencv",
    "fuse_candidates",
    "load_runtime_geometry",
    "roi_camera_matrix",
    "update_filtered_cube_pose",
]
