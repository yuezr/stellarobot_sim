# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Reusable calibrated AprilTag-cube pose estimation helpers.

The functions in this module operate only on decoded AprilTag detections and
calibration data. Camera capture, wrist/world-frame transforms, filtering, and
publishing remain the caller's responsibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import yaml

DEFAULT_CUBE_AXES = {
    0: [0, 0, 1],
    1: [0, 0, -1],
    2: [0, -1, 0],
    3: [0, 1, 0],
    4: [1, 0, 0],
    5: [-1, 0, 0],
}


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one calibrated-cube YAML document."""
    required = {"family", "tag_size_m", "cube_size_m", "faces"}
    if not isinstance(config, dict) or not required.issubset(config):
        raise ValueError("Calibration YAML is missing required fields")

    tag_size = float(config["tag_size_m"])
    cube_size = float(config["cube_size_m"])
    if not np.isfinite(tag_size) or tag_size <= 0.0:
        raise ValueError(f"tag_size_m must be positive and finite, got {tag_size}.")
    if not np.isfinite(cube_size) or cube_size <= 0.0:
        raise ValueError(f"cube_size_m must be positive and finite, got {cube_size}.")
    config["tag_size_m"] = tag_size
    config["cube_size_m"] = cube_size

    config["faces"] = {
        int(face_id): face_data for face_id, face_data in config["faces"].items()
    }
    if set(config["faces"]) != set(range(6)):
        raise ValueError("Calibration YAML must define face IDs 0 through 5")

    for face_id, face_data in config["faces"].items():
        color = face_data.get("color_rgb")
        if not isinstance(color, list) or len(color) != 3:
            raise ValueError(f"Face {face_id} color_rgb must have three values")
        face_data["color_rgb"] = [int(np.clip(value, 0, 255)) for value in color]

        axis = face_data.setdefault("cube_axis", DEFAULT_CUBE_AXES[face_id])
        axis_array = np.asarray(axis, dtype=float)
        if (
            axis_array.shape != (3,)
            or not np.isfinite(axis_array).all()
            or not np.isclose(np.linalg.norm(axis_array), 1.0)
        ):
            raise ValueError(f"Face {face_id} cube_axis must be a finite unit axis")
        face_data["cube_axis"] = [float(value) for value in axis_array]

        if face_data.get("calibrated"):
            offset = np.asarray(face_data.get("center_offset_tag_m"), dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError(
                    f"Face {face_id} center_offset_tag_m must have three finite values"
                )
            face_data["center_offset_tag_m"] = [float(value) for value in offset]
    return config


def load_yaml(path: Path) -> dict[str, Any]:
    """Load and validate calibrated cube geometry from YAML."""
    with path.open("r", encoding="utf-8") as config_file:
        return normalize_config(yaml.safe_load(config_file))


def validate_cube_axes(
    config: Mapping[str, Any],
    expected_axes_by_face_id: Mapping[int, np.ndarray],
) -> None:
    """Require calibration axes to use the caller's cube-frame convention."""
    calibrated_ids = set(config["faces"])
    expected_ids = set(expected_axes_by_face_id)
    if calibrated_ids != expected_ids:
        raise ValueError(
            "Calibration/project face IDs differ: "
            f"calibration={sorted(calibrated_ids)}, project={sorted(expected_ids)}."
        )

    for face_id, expected_axis in expected_axes_by_face_id.items():
        expected = np.asarray(expected_axis, dtype=float)
        expected_norm = np.linalg.norm(expected)
        if expected.shape != (3,) or not np.isfinite(expected).all() or expected_norm == 0:
            raise ValueError(
                f"Project cube axis for face ID {face_id} must be a finite nonzero vector."
            )
        expected /= expected_norm
        calibrated = np.asarray(config["faces"][face_id]["cube_axis"], dtype=float)
        if not np.allclose(calibrated, expected, atol=1e-6):
            raise ValueError(
                f"Calibration cube_axis for face ID {face_id} is "
                f"{calibrated.tolist()}, but the project cube frame expects "
                f"{expected.tolist()}."
            )


def estimate_center(detection: Any, local_offset: np.ndarray) -> np.ndarray:
    """Transform one calibrated tag-to-center offset into camera coordinates."""
    rotation = np.asarray(detection.pose_R, dtype=float)
    tag_center = np.asarray(detection.pose_t, dtype=float).reshape(3)
    offset = np.asarray(local_offset, dtype=float)
    if rotation.shape != (3, 3) or offset.shape != (3,):
        raise ValueError(
            f"Expected pose_R (3, 3) and local_offset (3,), got "
            f"{rotation.shape} and {offset.shape}."
        )
    return tag_center + rotation @ offset


def fuse_centers(
    centers_by_face: Mapping[int, list[np.ndarray]],
    cube_size: float,
) -> tuple[np.ndarray | None, list[int]]:
    """Fuse per-face center estimates after rejecting inconsistent faces."""
    if not centers_by_face:
        return None, []
    face_centers = {
        face_id: np.mean(estimates, axis=0)
        for face_id, estimates in centers_by_face.items()
        if estimates
    }
    if not face_centers:
        return None, []
    values = np.asarray(list(face_centers.values()), dtype=float)
    median = np.median(values, axis=0)
    distances = np.linalg.norm(values - median, axis=1)
    threshold = max(0.02, float(cube_size) * 0.35)
    keep = distances <= threshold
    if not np.any(keep):
        return None, []
    kept_ids = [
        face_id
        for face_id, accepted in zip(face_centers, keep, strict=True)
        if accepted
    ]
    return np.mean(values[keep], axis=0), kept_ids


def solve_cube_orientation(
    config: Mapping[str, Any],
    detections_by_face: Mapping[int, list[Any]],
) -> tuple[np.ndarray | None, list[int]]:
    """Estimate camera-from-cube rotation from the best two face normals."""
    face_candidates = []
    for face_id, detections in detections_by_face.items():
        if not detections:
            continue
        outward = np.asarray(config["faces"][face_id]["cube_axis"], dtype=float)
        outward /= np.linalg.norm(outward)
        normals = []
        for detection in detections:
            rotation = np.asarray(detection.pose_R, dtype=float)
            if rotation.shape != (3, 3):
                continue
            normal = rotation[:, 2]
            normal_norm = np.linalg.norm(normal)
            if normal_norm > 0.0 and np.isfinite(normal).all():
                normals.append(normal / normal_norm)
        if not normals:
            continue
        observed = np.mean(normals, axis=0)
        observed_norm = np.linalg.norm(observed)
        if observed_norm <= 1e-8:
            continue
        observed /= observed_norm
        quality = float(np.mean([detection.decision_margin for detection in detections]))
        # pupil_apriltags pose +Z points into the printed tag. The cube's
        # configured axis points outward, hence source = -outward.
        face_candidates.append((quality, face_id, -outward, observed))

    face_candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    selected = []
    for candidate in face_candidates:
        if not selected or abs(np.dot(selected[0][2], candidate[2])) < 1e-4:
            selected.append(candidate)
        if len(selected) == 2:
            break

    used_faces = [candidate[1] for candidate in selected]
    if len(selected) < 2:
        return None, used_faces
    source = np.asarray([candidate[2] for candidate in selected])
    target = np.asarray([candidate[3] for candidate in selected])
    if np.linalg.matrix_rank(target, tol=1e-4) < 2:
        return None, used_faces
    covariance = source.T @ target
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    return rotation, used_faces


def detection_area(detection: Any) -> float:
    """Return one detection's image-space quadrilateral area."""
    corners = np.asarray(detection.corners, dtype=np.float32)
    return float(abs(cv2.contourArea(corners)))
