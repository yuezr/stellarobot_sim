#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Track a cube carrying 24 fixed AprilTags using an Intel RealSense camera.

The six faces and their four clockwise IDs are stored in YAML.  A complete
camera-to-cube pose can be recovered from any one visible tag.  When multiple
tags are visible, their pose estimates are filtered and fused.

On first use, provide --tag-size and --cube-size to create the YAML.  Camera
calibration then observes three perpendicular faces at a time and stores every
tag's measured cube-coordinate position.  Press q or Esc to quit.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs
import yaml

DEFAULT_FACES: dict[str, dict[str, Any]] = {
    "+z": {
        "normal_cube": [0, 0, 1],
        "right_cube": [1, 0, 0],
        "down_cube": [0, -1, 0],
        "tag_ids": [0, 1, 2, 3],
        "color_rgb": [94, 67, 183],
    },
    "-z": {
        "normal_cube": [0, 0, -1],
        "right_cube": [-1, 0, 0],
        "down_cube": [0, -1, 0],
        "tag_ids": [8, 9, 10, 11],
        "color_rgb": [0, 134, 214],
    },
    "+x": {
        "normal_cube": [1, 0, 0],
        "right_cube": [0, 0, -1],
        "down_cube": [0, -1, 0],
        "tag_ids": [20, 21, 22, 23],
        "color_rgb": [255, 255, 255],
    },
    "-x": {
        "normal_cube": [-1, 0, 0],
        "right_cube": [0, 0, 1],
        "down_cube": [0, -1, 0],
        "tag_ids": [18, 19, 16, 17],
        "color_rgb": [193, 46, 31],
    },
    "+y": {
        "normal_cube": [0, 1, 0],
        "right_cube": [1, 0, 0],
        "down_cube": [0, 0, 1],
        "tag_ids": [12, 13, 14, 15],
        "color_rgb": [0, 174, 66],
    },
    "-y": {
        "normal_cube": [0, -1, 0],
        "right_cube": [1, 0, 0],
        "down_cube": [0, 0, -1],
        "tag_ids": [4, 5, 6, 7],
        "color_rgb": [244, 238, 42],
    },
}

TAG_POSITION_SIGNS = (
    (-1.0, -1.0),  # top-left
    (1.0, -1.0),   # top-right
    (1.0, 1.0),    # bottom-right
    (-1.0, 1.0),   # bottom-left
)

CUBE_VERTICES = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ],
    dtype=np.float64,
)

CUBE_FACE_VERTICES = {
    "+z": [5, 4, 7, 6],
    "-z": [0, 1, 2, 3],
    "+x": [1, 5, 6, 2],
    "-x": [4, 0, 3, 7],
    "+y": [3, 2, 6, 7],
    "-y": [4, 5, 1, 0],
}

DEFAULT_MIN_MARGIN_PX = 10.0
DEFAULT_FILTER_ALPHA = 0.25
DEFAULT_ROTATION_OUTLIER_DEG = 25.0
DEFAULT_MAX_REPROJECTION_ERROR_PX = 2.0
DEFAULT_DETECTION_CHANNELS = "gray+value"


@dataclass(frozen=True)
class TagGeometry:
    face_name: str
    color_bgr: tuple[int, int, int]
    position_cube: np.ndarray
    rotation_cube_tag: np.ndarray


@dataclass(frozen=True)
class PoseCandidate:
    tag_id: int
    face_name: str
    rotation_camera_cube: np.ndarray
    translation_camera_cube: np.ndarray
    weight: float


@dataclass
class AprilTagDetection:
    tag_id: int
    corners: np.ndarray
    center: np.ndarray
    decision_margin: float
    hamming: int = 0
    pose_R: np.ndarray | None = None
    pose_t: np.ndarray | None = None
    pose_err: float | None = None


class CompactListDumper(yaml.SafeDumper):
    """Keep short geometry arrays readable in the calibration YAML."""


def represent_compact_list(
    dumper: yaml.SafeDumper, values: list[Any]
) -> yaml.nodes.SequenceNode:
    return dumper.represent_sequence(
        "tag:yaml.org,2002:seq", values, flow_style=True
    )


CompactListDumper.add_representer(list, represent_compact_list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track a fixed-layout 24-AprilTag cube from any visible tag"
    )
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=Path("apriltag_cube_24.yaml"),
        help="Geometry/color YAML (default: apriltag_cube_24.yaml)",
    )
    parser.add_argument(
        "--family",
        default=None,
        help="Tag family for a new YAML (default: tag16h5)",
    )
    parser.add_argument(
        "--tag-size",
        type=float,
        default=None,
        help="AprilTag black-square side length in meters",
    )
    parser.add_argument(
        "--cube-size", type=float, default=None, help="Cube edge length in meters"
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Regenerate YAML geometry using the supplied dimensions",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--min-margin",
        type=float,
        default=DEFAULT_MIN_MARGIN_PX,
        help=("Minimum detected tag side length in pixels "
              f"(default: {DEFAULT_MIN_MARGIN_PX:g})"),
    )
    parser.add_argument(
        "--decimate",
        type=float,
        default=1.0,
        help="Detection image downsampling factor (default: 1.0)",
    )
    parser.add_argument(
        "--detection-channels",
        choices=("gray", "value", "gray+value"),
        default=DEFAULT_DETECTION_CHANNELS,
        help=(
            "Detection input: grayscale, HSV value, or both merged "
            f"(default: {DEFAULT_DETECTION_CHANNELS})"
        ),
    )
    parser.add_argument(
        "--calibration-frames",
        type=int,
        default=30,
        help="Valid three-face frames required per tag (default: 30)",
    )
    parser.add_argument(
        "--threads", type=int, default=min(8, os.cpu_count() or 4)
    )
    parser.add_argument(
        "--filter-alpha",
        type=float,
        default=DEFAULT_FILTER_ALPHA,
        help=f"Pose EMA alpha in (0, 1] (default: {DEFAULT_FILTER_ALPHA:g})",
    )
    parser.add_argument(
        "--translation-outlier",
        type=float,
        default=None,
        help="Translation rejection threshold in meters (default: 0.35*cube size)",
    )
    parser.add_argument(
        "--rotation-outlier",
        type=float,
        default=DEFAULT_ROTATION_OUTLIER_DEG,
        help=("Rotation rejection threshold in degrees "
              f"(default: {DEFAULT_ROTATION_OUTLIER_DEG:g})"),
    )
    parser.add_argument(
        "--max-reprojection-error",
        type=float,
        default=DEFAULT_MAX_REPROJECTION_ERROR_PX,
        help=("Maximum tag pose reprojection error in pixels "
              f"(default: {DEFAULT_MAX_REPROJECTION_ERROR_PX:g})"),
    )
    return parser.parse_args()


def create_config(family: str, tag_size: float, cube_size: float) -> dict[str, Any]:
    center_offset = round((cube_size - tag_size) * 0.5, 12)
    return {
        "version": 3,
        "model": "fixed_24_tag_cube",
        "family": family,
        "tag_size_m": float(tag_size),
        "cube_size_m": float(cube_size),
        "tag_center_offset_m": float(center_offset),
        "layout": "nominal_flush_2x2_before_camera_calibration",
        "calibration_method": "three_orthogonal_face_planes",
        "coordinate_system": {
            "handedness": "right",
            "pose": "T_camera_cube",
            "tag_axes": "x right, y down, z into printed face",
        },
        "faces": {
            name: {
                **face,
                "tag_rotations_deg": [0.0, 0.0, 0.0, 0.0],
                "calibrated": False,
            }
            for name, face in DEFAULT_FACES.items()
        },
    }


def save_config(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        yaml.dump(config, output, Dumper=CompactListDumper, sort_keys=False)


def vector3(value: Any, field: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{field} must contain three finite numbers")
    return result


def normalize_config(config: Any) -> dict[str, Any]:
    required = {
        "version", "model", "family", "tag_size_m", "cube_size_m",
        "tag_center_offset_m", "faces",
    }
    if not isinstance(config, dict) or not required.issubset(config):
        raise ValueError("YAML is missing required 24-tag cube fields")
    if config["model"] != "fixed_24_tag_cube":
        raise ValueError("YAML model must be fixed_24_tag_cube")
    if config.get("layout") == "flush_2x2_clockwise_from_top_left":
        config["layout"] = "nominal_flush_2x2_before_camera_calibration"
    config["calibration_method"] = "three_orthogonal_face_planes"

    for field in ("tag_size_m", "cube_size_m", "tag_center_offset_m"):
        config[field] = float(config[field])
    if config["tag_size_m"] <= 0 or config["cube_size_m"] <= 0:
        raise ValueError("tag_size_m and cube_size_m must be positive")
    if config["tag_center_offset_m"] < 0:
        raise ValueError("tag_center_offset_m cannot be negative")
    if config["tag_size_m"] > config["cube_size_m"]:
        raise ValueError("tag_size_m cannot exceed cube_size_m")

    faces = config["faces"]
    if not isinstance(faces, dict) or set(faces) != set(DEFAULT_FACES):
        raise ValueError("faces must define +z, -z, +x, -x, +y, and -y")

    all_ids: list[int] = []
    for face_name, face in faces.items():
        if not isinstance(face, dict):
            raise ValueError(f"Face {face_name} must be a mapping")
        normal = vector3(face.get("normal_cube"), f"{face_name}.normal_cube")
        right = vector3(face.get("right_cube"), f"{face_name}.right_cube")
        down = vector3(face.get("down_cube"), f"{face_name}.down_cube")
        for field, vector in (("normal", normal), ("right", right), ("down", down)):
            if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-6):
                raise ValueError(f"{face_name}.{field} must be a unit vector")
        if not (
            np.isclose(np.dot(normal, right), 0.0, atol=1e-6)
            and np.isclose(np.dot(normal, down), 0.0, atol=1e-6)
            and np.allclose(np.cross(right, down), -normal, atol=1e-6)
        ):
            raise ValueError(
                f"Face {face_name} basis must satisfy right x down = -normal"
            )

        tag_ids = face.get("tag_ids")
        if not isinstance(tag_ids, list) or len(tag_ids) != 4:
            raise ValueError(f"{face_name}.tag_ids must contain four IDs")
        face["tag_ids"] = [int(tag_id) for tag_id in tag_ids]
        all_ids.extend(face["tag_ids"])

        rotations = face.get("tag_rotations_deg", [0.0] * 4)
        if not isinstance(rotations, list) or len(rotations) != 4:
            raise ValueError(f"{face_name}.tag_rotations_deg must contain four values")
        face["tag_rotations_deg"] = [float(angle) for angle in rotations]

        color = face.get("color_rgb")
        if not isinstance(color, list) or len(color) != 3:
            raise ValueError(f"{face_name}.color_rgb must contain three values")
        face["color_rgb"] = [int(np.clip(value, 0, 255)) for value in color]

        face["calibrated"] = bool(face.get("calibrated", False))
        positions = face.get("tag_positions_cube_m")
        if face["calibrated"]:
            if not isinstance(positions, list) or len(positions) != 4:
                raise ValueError(
                    f"{face_name}.tag_positions_cube_m must contain four vectors"
                )
            face["tag_positions_cube_m"] = [
                vector3(position, f"{face_name}.tag_positions_cube_m")
                .astype(float).tolist()
                for position in positions
            ]
            calibrated_rotations = face.get("tag_rotations_cube")
            if not isinstance(calibrated_rotations, list) or len(calibrated_rotations) != 4:
                raise ValueError(
                    f"{face_name}.tag_rotations_cube must contain four matrices"
                )
            normalized_rotations = []
            for rotation in calibrated_rotations:
                matrix = np.asarray(rotation, dtype=float)
                if matrix.shape != (3, 3) or not np.allclose(
                    matrix.T @ matrix, np.eye(3), atol=1e-3
                ) or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-3):
                    raise ValueError(
                        f"{face_name}.tag_rotations_cube contains an invalid rotation"
                    )
                normalized_rotations.append(matrix.tolist())
            face["tag_rotations_cube"] = normalized_rotations
        else:
            face.pop("tag_positions_cube_m", None)
            face.pop("tag_rotations_cube", None)
            face.pop("group_center_offset_m", None)
            face.pop("calibration_frames", None)

    if sorted(all_ids) != list(range(24)):
        raise ValueError("The six face ID groups must contain every ID 0 through 23 once")
    config["version"] = 3
    return config


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as source:
        return normalize_config(yaml.safe_load(source))


def prepare_config(args: argparse.Namespace) -> dict[str, Any] | None:
    existing: dict[str, Any] | None = None
    if args.calibration_file.exists():
        try:
            existing = load_config(args.calibration_file)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print(f"Calibration error: {exc}", file=sys.stderr)
            return None

    if existing is not None and not args.recalibrate:
        conflicts = []
        if args.family is not None and args.family != existing["family"]:
            conflicts.append("family")
        if args.tag_size is not None and not np.isclose(
            args.tag_size, existing["tag_size_m"]
        ):
            conflicts.append("tag-size")
        if args.cube_size is not None and not np.isclose(
            args.cube_size, existing["cube_size_m"]
        ):
            conflicts.append("cube-size")
        if conflicts:
            print(
                "Command-line values conflict with YAML: " + ", ".join(conflicts)
                + ". Use --recalibrate to replace its geometry.",
                file=sys.stderr,
            )
            return None
        save_config(args.calibration_file, existing)
        calibrated_faces = [
            name for name, face in existing["faces"].items()
            if face["calibrated"]
        ]
        print(f"Loaded calibration: {args.calibration_file}")
        print(f"Calibrated faces: {calibrated_faces or 'none'}")
        return existing

    family = args.family or (str(existing["family"]) if existing else "tag16h5")
    tag_size = args.tag_size
    cube_size = args.cube_size
    if tag_size is None and existing is not None:
        tag_size = float(existing["tag_size_m"])
    if cube_size is None and existing is not None:
        cube_size = float(existing["cube_size_m"])
    if tag_size is None or tag_size <= 0:
        print("Initial calibration requires --tag-size in meters.", file=sys.stderr)
        return None
    if cube_size is None or cube_size <= 0:
        print("Initial calibration requires --cube-size in meters.", file=sys.stderr)
        return None
    if tag_size > cube_size:
        print("--tag-size cannot exceed --cube-size.", file=sys.stderr)
        return None

    config = create_config(family, tag_size, cube_size)
    if existing is not None:
        for face_name in DEFAULT_FACES:
            config["faces"][face_name]["color_rgb"] = existing["faces"][face_name][
                "color_rgb"
            ]
    save_config(args.calibration_file, config)
    print(f"Calibration geometry saved: {args.calibration_file}")
    print("Review face directions, ID order, rotations, and colors in the YAML.")
    return normalize_config(config)


def rotation_z(angle_radians: float) -> np.ndarray:
    c, s = np.cos(angle_radians), np.sin(angle_radians)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


APRILTAG_DICTIONARIES = {
    "tag16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "tag25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "tag36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "tag36h11": cv2.aruco.DICT_APRILTAG_36h11,
}


def create_apriltag_detector(family: str) -> cv2.aruco.ArucoDetector:
    dictionary_id = APRILTAG_DICTIONARIES.get(family)
    if dictionary_id is None:
        supported = ", ".join(APRILTAG_DICTIONARIES)
        raise ValueError(f"Unsupported family {family!r}; choose one of: {supported}")
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    return cv2.aruco.ArucoDetector(dictionary, parameters)


def detect_apriltags_opencv(
    gray: np.ndarray,
    detector: cv2.aruco.ArucoDetector,
    corner_scale: float = 1.0,
) -> list[AprilTagDetection]:
    marker_corners, marker_ids, _ = detector.detectMarkers(gray)
    if marker_ids is None:
        return []
    detections = []
    for corners, marker_id in zip(
        marker_corners, marker_ids.reshape(-1), strict=True
    ):
        # ArUco returns canonical TL,TR,BR,BL. IPPE square expects BL,BR,TR,TL.
        ordered = (
            np.asarray(corners, dtype=np.float64).reshape(4, 2)[[3, 2, 1, 0]]
            * corner_scale
        )
        area = abs(cv2.contourArea(ordered.astype(np.float32)))
        detections.append(
            AprilTagDetection(
                tag_id=int(marker_id),
                corners=ordered,
                center=np.mean(ordered, axis=0),
                decision_margin=float(np.sqrt(max(area, 0.0))),
            )
        )
    return detections


def detect_apriltags_color_robust(
    image: np.ndarray,
    detector: cv2.aruco.ArucoDetector,
    channel_mode: str = DEFAULT_DETECTION_CHANNELS,
    decimate: float = 1.0,
) -> list[AprilTagDetection]:
    """Detect in luminance and/or HSV value, retaining one result per ID."""
    if channel_mode not in ("gray", "value", "gray+value"):
        raise ValueError(
            f"Unsupported detection channel mode {channel_mode!r}; expected "
            "'gray', 'value', or 'gray+value'."
        )
    if decimate <= 0.0:
        raise ValueError(f"decimate must be positive, got {decimate}.")

    if image.ndim == 2:
        gray = image
        value = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Saturated red and blue are dark after standard grayscale conversion.
        # HSV value keeps strong colored paper bright while black borders stay dark.
        value = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
    else:
        raise ValueError(
            "image must be a grayscale or BGR array, got shape "
            f"{image.shape}."
        )

    channels = []
    if channel_mode in ("gray", "gray+value"):
        channels.append(gray)
    if channel_mode in ("value", "gray+value"):
        channels.append(value)

    detections_by_id: dict[int, AprilTagDetection] = {}
    for channel in channels:
        if not np.isclose(decimate, 1.0):
            detection_image = cv2.resize(
                channel,
                None,
                fx=1.0 / decimate,
                fy=1.0 / decimate,
                interpolation=cv2.INTER_AREA,
            )
        else:
            detection_image = channel
        for detection in detect_apriltags_opencv(
            detection_image, detector, corner_scale=decimate
        ):
            previous = detections_by_id.get(detection.tag_id)
            if previous is None or detection.decision_margin > previous.decision_margin:
                detections_by_id[detection.tag_id] = detection
    return list(detections_by_id.values())


def estimate_tag_pose_opencv(
    detection: Any,
    camera_matrix: np.ndarray,
    tag_size: float,
) -> bool:
    """Attach a checked SQPnP pose to a corner-only AprilTag detection."""
    half = tag_size * 0.5
    object_points = np.asarray(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )
    image_points = np.asarray(detection.corners, dtype=np.float64).reshape(4, 2)
    try:
        success, rotation_vector, translation_vector = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            np.zeros((5, 1), dtype=np.float64),
            flags=cv2.SOLVEPNP_SQPNP,
        )
    except cv2.error:
        return False
    translation = np.asarray(translation_vector, dtype=float).reshape(3)
    if (
        not success
        or not np.all(np.isfinite(translation))
        or translation[2] <= 0
    ):
        return False
    projected, _ = cv2.projectPoints(
        object_points,
        rotation_vector,
        translation.reshape(3, 1),
        camera_matrix,
        np.zeros((5, 1), dtype=np.float64),
    )
    residuals = projected.reshape(4, 2) - image_points
    error = float(np.sqrt(np.mean(np.sum(residuals * residuals, axis=1))))
    rotation, _ = cv2.Rodrigues(np.asarray(rotation_vector, dtype=float))
    detection.pose_R = rotation
    detection.pose_t = translation.reshape(3, 1)
    detection.pose_err = error
    return True


def refine_tag_pose_with_rotation_hint(
    detection: Any,
    camera_matrix: np.ndarray,
    tag_size: float,
    rotation_hint: np.ndarray,
) -> bool:
    """Refine planar pose on the branch nearest a known cube orientation."""
    half = tag_size * 0.5
    object_points = np.asarray(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )
    rotation_vector, _ = cv2.Rodrigues(rotation_hint)
    translation_vector = np.asarray(detection.pose_t, dtype=float).reshape(3, 1)
    try:
        success, rotation_vector, translation_vector = cv2.solvePnP(
            object_points,
            np.asarray(detection.corners, dtype=float).reshape(4, 2),
            camera_matrix,
            np.zeros((5, 1), dtype=float),
            rotation_vector,
            translation_vector,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        return False
    if not success or float(translation_vector[2, 0]) <= 0:
        return False
    projected, _ = cv2.projectPoints(
        object_points,
        rotation_vector,
        translation_vector,
        camera_matrix,
        np.zeros((5, 1), dtype=float),
    )
    residuals = projected.reshape(4, 2) - np.asarray(detection.corners).reshape(4, 2)
    detection.pose_err = float(
        np.sqrt(np.mean(np.sum(residuals * residuals, axis=1)))
    )
    detection.pose_R = cv2.Rodrigues(rotation_vector)[0]
    detection.pose_t = translation_vector
    return True


def build_tag_geometry(config: dict[str, Any]) -> dict[int, TagGeometry]:
    cube_size = float(config["cube_size_m"])
    offset = float(config["tag_center_offset_m"])
    result: dict[int, TagGeometry] = {}
    for face_name, face in config["faces"].items():
        normal = vector3(face["normal_cube"], f"{face_name}.normal_cube")
        right = vector3(face["right_cube"], f"{face_name}.right_cube")
        down = vector3(face["down_cube"], f"{face_name}.down_cube")
        base_rotation = np.column_stack((right, down, -normal))
        color_bgr = tuple(int(value) for value in reversed(face["color_rgb"]))
        calibrated_positions = face.get("tag_positions_cube_m")
        calibrated_rotations = face.get("tag_rotations_cube")
        for index, (tag_id, (right_sign, down_sign), angle_deg) in enumerate(
            zip(
                face["tag_ids"],
                TAG_POSITION_SIGNS,
                face["tag_rotations_deg"],
                strict=True,
            )
        ):
            if face["calibrated"] and calibrated_positions is not None:
                position = vector3(
                    calibrated_positions[index],
                    f"{face_name}.tag_positions_cube_m",
                )
            else:
                position = (
                    normal * cube_size * 0.5
                    + right * right_sign * offset
                    + down * down_sign * offset
                )
            if face["calibrated"] and calibrated_rotations is not None:
                rotation_cube_tag = np.asarray(
                    calibrated_rotations[index], dtype=float
                )
            else:
                rotation_cube_tag = base_rotation @ rotation_z(
                    np.radians(angle_deg)
                )
            result[tag_id] = TagGeometry(
                face_name=face_name,
                color_bgr=color_bgr,
                position_cube=position,
                rotation_cube_tag=rotation_cube_tag,
            )
    return result


def candidate_from_detection(
    detection: Any, geometry: TagGeometry
) -> PoseCandidate:
    rotation_camera_tag = np.asarray(detection.pose_R, dtype=np.float64)
    translation_camera_tag = np.asarray(detection.pose_t, dtype=np.float64).reshape(3)
    rotation_camera_cube = rotation_camera_tag @ geometry.rotation_cube_tag.T
    translation_camera_cube = (
        translation_camera_tag
        - rotation_camera_cube @ geometry.position_cube
    )
    area = max(1.0, abs(cv2.contourArea(np.asarray(detection.corners, np.float32))))
    weight = max(1.0, float(detection.decision_margin)) * np.sqrt(area)
    return PoseCandidate(
        tag_id=int(detection.tag_id),
        face_name=geometry.face_name,
        rotation_camera_cube=rotation_camera_cube,
        translation_camera_cube=translation_camera_cube,
        weight=weight,
    )


def average_rotations(rotations: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    matrix = sum(
        weight * rotation
        for weight, rotation in zip(weights, rotations, strict=True)
    )
    u, _, vt = np.linalg.svd(matrix)
    result = u @ vt
    if np.linalg.det(result) < 0:
        u[:, -1] *= -1
        result = u @ vt
    return result


def rotation_distance_degrees(first: np.ndarray, second: np.ndarray) -> float:
    cosine = (np.trace(first.T @ second) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def complete_face_detections(
    detections: list[Any],
    config: dict[str, Any],
) -> dict[str, list[Any]]:
    by_id = {int(detection.tag_id): detection for detection in detections}
    return {
        face_name: [by_id[int(tag_id)] for tag_id in face["tag_ids"]]
        for face_name, face in config["faces"].items()
        if all(int(tag_id) in by_id for tag_id in face["tag_ids"])
    }


def solve_calibration_frame(
    detections: list[Any],
    cube_size: float,
    rotation_threshold: float,
    config: dict[str, Any],
) -> tuple[np.ndarray | None, np.ndarray | None, list[Any], float]:
    """Solve cube pose from complete four-tag layouts on three faces."""
    complete_faces = complete_face_detections(detections, config)
    if len(complete_faces) < 3:
        return None, None, [], float("inf")

    face_candidates = []
    for face_name, face_detections in complete_faces.items():
        centers = np.asarray([
            np.asarray(detection.pose_t, dtype=float).reshape(3)
            for detection in face_detections
        ])
        observed_right = (centers[1] + centers[2]) - (centers[0] + centers[3])
        observed_down = (centers[2] + centers[3]) - (centers[0] + centers[1])
        right_norm = np.linalg.norm(observed_right)
        if right_norm <= 1e-6:
            continue
        observed_right /= right_norm
        observed_down -= observed_right * np.dot(observed_right, observed_down)
        down_norm = np.linalg.norm(observed_down)
        if down_norm <= 1e-6:
            continue
        observed_down /= down_norm
        observed_inward = np.cross(observed_right, observed_down)
        observed_inward /= np.linalg.norm(observed_inward)

        face = config["faces"][face_name]
        right_cube = vector3(face["right_cube"], f"{face_name}.right_cube")
        down_cube = vector3(face["down_cube"], f"{face_name}.down_cube")
        normal_cube = vector3(face["normal_cube"], f"{face_name}.normal_cube")
        cube_basis = np.column_stack((right_cube, down_cube, -normal_cube))
        observed_basis = np.column_stack(
            (observed_right, observed_down, observed_inward)
        )
        rotation = observed_basis @ cube_basis.T
        weight = float(np.mean([
            detection.decision_margin ** 2 for detection in face_detections
        ]))
        face_candidates.append(
            (face_name, rotation, weight, centers, face_detections)
        )

    if len(face_candidates) < 3:
        return None, None, [], float("inf")
    weights = np.asarray([candidate[2] for candidate in face_candidates], dtype=float)
    weights /= np.sum(weights)
    preliminary_rotation = average_rotations(
        [candidate[1] for candidate in face_candidates], weights
    )
    accepted = [
        candidate for candidate in face_candidates
        if rotation_distance_degrees(candidate[1], preliminary_rotation)
        <= rotation_threshold
    ]
    if len(accepted) < 3:
        return None, None, [], float("inf")
    accepted_weights = np.asarray([candidate[2] for candidate in accepted], dtype=float)
    accepted_weights /= np.sum(accepted_weights)
    cube_rotation = average_rotations(
        [candidate[1] for candidate in accepted], accepted_weights
    )

    rows = []
    values = []
    accepted_detections = []
    half_size = cube_size * 0.5
    for face_name, _, _, centers, face_detections in accepted:
        normal_cube = vector3(
            config["faces"][face_name]["normal_cube"],
            f"{face_name}.normal_cube",
        )
        normal_camera = cube_rotation @ normal_cube
        face_point = np.mean(centers, axis=0)
        rows.append(normal_camera)
        values.append(float(np.dot(normal_camera, face_point) - half_size))
        accepted_detections.extend(face_detections)

    matrix = np.asarray(rows, dtype=float)
    if np.linalg.matrix_rank(matrix, tol=1e-4) < 3:
        return None, None, [], float("inf")
    cube_center, _, _, _ = np.linalg.lstsq(
        matrix, np.asarray(values), rcond=None
    )
    residual = float(np.sqrt(np.mean((matrix @ cube_center - values) ** 2)))
    return cube_rotation, cube_center, accepted_detections, residual


def calibrated_tag_ids(config: dict[str, Any]) -> set[int]:
    return {
        int(tag_id)
        for face in config["faces"].values()
        if face["calibrated"]
        for tag_id in face["tag_ids"]
    }


def update_calibration(
    config: dict[str, Any],
    samples: dict[int, list[np.ndarray]],
    required_frames: int,
    rotation_samples: dict[int, list[np.ndarray]] | None = None,
) -> list[str]:
    """Commit complete face samples and return newly calibrated face names."""
    completed = []
    for face_name, face in config["faces"].items():
        if face["calibrated"]:
            continue
        tag_ids = [int(tag_id) for tag_id in face["tag_ids"]]
        if not all(len(samples[tag_id]) >= required_frames for tag_id in tag_ids):
            continue
        if rotation_samples is not None and not all(
            len(rotation_samples[tag_id]) >= required_frames for tag_id in tag_ids
        ):
            continue
        positions = np.asarray(
            [np.median(samples[tag_id], axis=0) for tag_id in tag_ids]
        )
        normal = vector3(face["normal_cube"], f"{face_name}.normal_cube")
        right = vector3(face["right_cube"], f"{face_name}.right_cube")
        down = vector3(face["down_cube"], f"{face_name}.down_cube")
        group_center = np.mean(positions, axis=0)
        face["calibrated"] = True
        face["tag_positions_cube_m"] = [
            [round(float(value), 8) for value in position]
            for position in positions
        ]
        if rotation_samples is not None:
            face["tag_rotations_cube"] = [
                [
                    [round(float(value), 8) for value in row]
                    for row in average_rotations(
                        rotation_samples[tag_id],
                        np.ones(len(rotation_samples[tag_id]))
                        / len(rotation_samples[tag_id]),
                    )
                ]
                for tag_id in tag_ids
            ]
        else:
            base_rotation = np.column_stack((right, down, -normal))
            face["tag_rotations_cube"] = [
                (
                    base_rotation @ rotation_z(np.radians(angle))
                ).round(8).tolist()
                for angle in face["tag_rotations_deg"]
            ]
        face["group_center_offset_m"] = [
            round(float(np.dot(group_center, right)), 8),
            round(float(np.dot(group_center, down)), 8),
        ]
        face["calibration_frames"] = required_frames
        # Keep every calibrated tag exactly on its known physical face plane.
        for position in face["tag_positions_cube_m"]:
            correction = float(config["cube_size_m"]) * 0.5 - np.dot(
                normal, position
            )
            corrected = np.asarray(position) + normal * correction
            position[:] = [round(float(value), 8) for value in corrected]
        completed.append(face_name)
    return completed


def fuse_candidates(
    candidates: list[PoseCandidate],
    translation_threshold: float,
    rotation_threshold: float,
) -> tuple[np.ndarray | None, np.ndarray | None, list[PoseCandidate]]:
    if not candidates:
        return None, None, []
    weights = np.asarray([candidate.weight for candidate in candidates], dtype=float)
    weights /= np.sum(weights)
    preliminary_translation = np.sum(
        np.asarray([candidate.translation_camera_cube for candidate in candidates])
        * weights[:, None],
        axis=0,
    )
    preliminary_rotation = average_rotations(
        [candidate.rotation_camera_cube for candidate in candidates], weights
    )
    accepted = [
        candidate
        for candidate in candidates
        if np.linalg.norm(
            candidate.translation_camera_cube - preliminary_translation
        ) <= translation_threshold
        and rotation_distance_degrees(
            candidate.rotation_camera_cube, preliminary_rotation
        ) <= rotation_threshold
    ]
    if not accepted:
        accepted = [max(candidates, key=lambda candidate: candidate.weight)]

    accepted_weights = np.asarray(
        [candidate.weight for candidate in accepted], dtype=float
    )
    accepted_weights /= np.sum(accepted_weights)
    translation = np.sum(
        np.asarray([candidate.translation_camera_cube for candidate in accepted])
        * accepted_weights[:, None],
        axis=0,
    )
    rotation = average_rotations(
        [candidate.rotation_camera_cube for candidate in accepted], accepted_weights
    )
    return rotation, translation, accepted


def filter_rotation(
    previous: np.ndarray | None, current: np.ndarray, alpha: float
) -> np.ndarray:
    if previous is None:
        return current.copy()
    return average_rotations([previous, current], np.asarray([1.0 - alpha, alpha]))


def update_filtered_cube_pose(
    detections: list[Any],
    geometry_by_id: dict[int, TagGeometry],
    calibrated_ids: set[int],
    camera_matrix: np.ndarray,
    tag_size: float,
    *,
    previous_rotation: np.ndarray | None,
    previous_translation: np.ndarray | None,
    filter_alpha: float = DEFAULT_FILTER_ALPHA,
    translation_threshold: float,
    rotation_threshold: float = DEFAULT_ROTATION_OUTLIER_DEG,
    max_reprojection_error: float = DEFAULT_MAX_REPROJECTION_ERROR_PX,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    list[PoseCandidate],
    np.ndarray | None,
    np.ndarray | None,
]:
    """Run history-guided PnP, robust fusion, and the shared pose EMA."""
    if not 0.0 < filter_alpha <= 1.0:
        raise ValueError(f"filter_alpha must be in (0, 1], got {filter_alpha}.")
    if translation_threshold <= 0.0:
        raise ValueError(
            f"translation_threshold must be positive, got {translation_threshold}."
        )
    if rotation_threshold <= 0.0:
        raise ValueError(
            f"rotation_threshold must be positive, got {rotation_threshold}."
        )
    if max_reprojection_error <= 0.0:
        raise ValueError(
            "max_reprojection_error must be positive, got "
            f"{max_reprojection_error}."
        )

    if previous_rotation is not None:
        for detection in detections:
            tag_id = int(detection.tag_id)
            if tag_id not in calibrated_ids or tag_id not in geometry_by_id:
                continue
            geometry = geometry_by_id[tag_id]
            refine_tag_pose_with_rotation_hint(
                detection,
                camera_matrix,
                tag_size,
                previous_rotation @ geometry.rotation_cube_tag,
            )

    candidates = [
        candidate_from_detection(detection, geometry_by_id[int(detection.tag_id)])
        for detection in detections
        if int(detection.tag_id) in calibrated_ids
        and int(detection.tag_id) in geometry_by_id
        and detection.pose_err is not None
        and detection.pose_err <= max_reprojection_error
    ]
    rotation, translation, accepted = fuse_candidates(
        candidates, translation_threshold, rotation_threshold
    )
    if rotation is None or translation is None:
        return (
            None,
            None,
            accepted,
            previous_rotation,
            previous_translation,
        )

    filtered_rotation = filter_rotation(previous_rotation, rotation, filter_alpha)
    if previous_translation is None:
        filtered_translation = translation.copy()
    else:
        filtered_translation = (
            filter_alpha * translation
            + (1.0 - filter_alpha) * previous_translation
        )
    return (
        rotation,
        translation,
        accepted,
        filtered_rotation,
        filtered_translation,
    )


def rotation_to_rpy_degrees(rotation: np.ndarray) -> np.ndarray:
    pitch = np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-6:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1])
        yaw = 0.0
    return np.degrees([roll, pitch, yaw])


def draw_detection(
    image: np.ndarray, detection: Any, geometry: TagGeometry, accepted: bool
) -> None:
    corners = np.rint(detection.corners).astype(np.int32).reshape(-1, 1, 2)
    center = tuple(np.rint(detection.center).astype(np.int32))
    color = geometry.color_bgr if accepted else (128, 128, 128)
    cv2.polylines(image, [corners], True, color, 3 if accepted else 1, cv2.LINE_AA)
    cv2.circle(image, center, 4, color, -1, cv2.LINE_AA)
    cv2.circle(image, tuple(corners[0, 0]), 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(
        image,
        f"ID {detection.tag_id} {geometry.face_name}",
        (center[0] + 7, center[1] - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_tag_pose_table(
    image: np.ndarray,
    detections: list[Any],
    geometry_by_id: dict[int, TagGeometry],
) -> None:
    """Show every detected tag position and RPY in the camera window."""
    ordered = sorted(detections, key=lambda detection: int(detection.tag_id))
    if not ordered:
        return
    start_y = 94
    row_height = max(13, min(16, (image.shape[0] - start_y - 8) // len(ordered)))
    table_height = 20 + row_height * len(ordered)
    overlay = image.copy()
    cv2.rectangle(
        overlay,
        (8, start_y - 16),
        (min(image.shape[1] - 8, 500), min(image.shape[0] - 5, start_y + table_height)),
        (15, 15, 15),
        -1,
    )
    cv2.addWeighted(overlay, 0.62, image, 0.38, 0.0, image)
    cv2.putText(
        image, "TAG POSE IN CAMERA: position(m) / RPY(deg)", (14, start_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA
    )
    for index, detection in enumerate(ordered):
        tag_id = int(detection.tag_id)
        translation = np.asarray(detection.pose_t, dtype=float).reshape(3)
        rpy = rotation_to_rpy_degrees(
            np.asarray(detection.pose_R, dtype=float)
        )
        text = (
            f"{tag_id:02d} {geometry_by_id[tag_id].face_name:>2}  "
            f"P {translation[0]:+.3f} {translation[1]:+.3f} {translation[2]:+.3f}  "
            f"R {rpy[0]:+.0f} {rpy[1]:+.0f} {rpy[2]:+.0f}"
        )
        color = geometry_by_id[tag_id].color_bgr
        cv2.putText(
            image, text, (14, start_y + 17 + index * row_height),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA
        )


def draw_axes(
    image: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    camera_matrix: np.ndarray,
    length: float,
) -> None:
    rotation_vector, _ = cv2.Rodrigues(rotation)
    points_3d = np.float32(
        [[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]]
    )
    projected, _ = cv2.projectPoints(
        points_3d,
        rotation_vector,
        translation.reshape(3, 1),
        camera_matrix,
        np.zeros((5, 1)),
    )
    points = np.rint(projected.reshape(-1, 2)).astype(np.int32)
    origin = tuple(points[0])
    cv2.line(image, origin, tuple(points[1]), (0, 0, 255), 3, cv2.LINE_AA)
    cv2.line(image, origin, tuple(points[2]), (0, 255, 0), 3, cv2.LINE_AA)
    cv2.line(image, origin, tuple(points[3]), (255, 0, 0), 3, cv2.LINE_AA)


def render_cube_3d(
    config: dict[str, Any],
    rotation: np.ndarray | None,
    translation: np.ndarray | None,
    camera_matrix: np.ndarray,
    cube_size: float,
    observed_faces: set[str],
    pose_from_history: bool,
) -> np.ndarray:
    """Render the colored cube in a separate camera-coordinate view."""
    canvas = np.full((600, 640, 3), (245, 245, 245), dtype=np.uint8)
    cv2.putText(
        canvas, "APRILTAG CUBE - CAMERA VIEW", (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (35, 35, 35), 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas, "camera X right / Y down / Z forward", (14, 50),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (60, 60, 60), 1, cv2.LINE_AA
    )
    if pose_from_history and rotation is not None and translation is not None:
        cv2.putText(
            canvas, "POSE FROM HISTORY", (445, 27),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 120, 180), 1, cv2.LINE_AA
        )

    if rotation is not None and translation is not None:
        vertices_camera = (
            translation + (CUBE_VERTICES * (cube_size * 0.5)) @ rotation.T
        )
        if np.all(vertices_camera[:, 2] > 0.01):
            projected = np.column_stack(
                (
                    camera_matrix[0, 0] * vertices_camera[:, 0]
                    / vertices_camera[:, 2] + camera_matrix[0, 2],
                    camera_matrix[1, 1] * vertices_camera[:, 1]
                    / vertices_camera[:, 2] + camera_matrix[1, 2],
                )
            )
            points = np.rint(projected).astype(np.int32)
            draw_order = sorted(
                CUBE_FACE_VERTICES,
                key=lambda face_name: np.mean(
                    vertices_camera[CUBE_FACE_VERTICES[face_name], 2]
                ),
                reverse=True,
            )
            for face_name in draw_order:
                polygon = points[CUBE_FACE_VERTICES[face_name]]
                color_rgb = config["faces"][face_name]["color_rgb"]
                color_bgr = tuple(int(value) for value in reversed(color_rgb))
                cv2.fillConvexPoly(canvas, polygon, color_bgr, cv2.LINE_AA)
                observed = face_name in observed_faces
                border = (255, 255, 255) if observed else (40, 40, 40)
                cv2.polylines(
                    canvas, [polygon], True, border,
                    5 if observed else 2, cv2.LINE_AA
                )
                label = tuple(np.mean(polygon, axis=0).astype(np.int32))
                cv2.putText(
                    canvas, face_name, (label[0] - 13, label[1] + 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2,
                    cv2.LINE_AA
                )
            draw_axes(
                canvas, rotation, translation, camera_matrix, cube_size * 0.65
            )

        rpy = rotation_to_rpy_degrees(rotation)
        position_text = (
            f"XYZ camera: {translation[0]:+.4f}  {translation[1]:+.4f}  "
            f"{translation[2]:+.4f} m"
        )
        angle_text = (
            f"RPY: {rpy[0]:+.1f}  {rpy[1]:+.1f}  {rpy[2]:+.1f} deg"
        )
    else:
        position_text = "XYZ camera: waiting for a cube tag"
        angle_text = "RPY: --"

    observed_text = "OBSERVED FACES: " + (
        ", ".join(sorted(observed_faces)) if observed_faces else "--"
    )
    cv2.putText(
        canvas, position_text, (14, 530), cv2.FONT_HERSHEY_SIMPLEX,
        0.52, (30, 90, 30), 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas, angle_text, (14, 557), cv2.FONT_HERSHEY_SIMPLEX,
        0.52, (30, 90, 30), 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas, observed_text, (14, 584), cv2.FONT_HERSHEY_SIMPLEX,
        0.46, (45, 45, 45), 1, cv2.LINE_AA
    )
    return canvas


def validate_args(args: argparse.Namespace) -> bool:
    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        print("Width, height, and FPS must be positive.", file=sys.stderr)
        return False
    if args.decimate <= 0 or args.threads <= 0:
        print("Decimate and threads must be positive.", file=sys.stderr)
        return False
    if args.calibration_frames <= 0:
        print("--calibration-frames must be positive.", file=sys.stderr)
        return False
    if not 0 < args.filter_alpha <= 1:
        print("--filter-alpha must be in (0, 1].", file=sys.stderr)
        return False
    if args.rotation_outlier <= 0:
        print("--rotation-outlier must be positive.", file=sys.stderr)
        return False
    if args.max_reprojection_error <= 0:
        print("--max-reprojection-error must be positive.", file=sys.stderr)
        return False
    if args.translation_outlier is not None and args.translation_outlier <= 0:
        print("--translation-outlier must be positive.", file=sys.stderr)
        return False
    return True


def main() -> int:
    args = parse_args()
    if not validate_args(args):
        return 2
    config = prepare_config(args)
    if config is None:
        return 2

    family = str(config["family"])
    tag_size = float(config["tag_size_m"])
    cube_size = float(config["cube_size_m"])
    translation_threshold = args.translation_outlier or cube_size * 0.35
    geometry_by_id = build_tag_geometry(config)
    calibrated_ids = calibrated_tag_ids(config)
    calibration_samples: dict[int, list[np.ndarray]] = {
        tag_id: [] for tag_id in range(24)
    }
    calibration_rotation_samples: dict[int, list[np.ndarray]] = {
        tag_id: [] for tag_id in range(24)
    }

    try:
        cv2.setNumThreads(args.threads)
        detector = create_apriltag_detector(family)
    except (AttributeError, ValueError) as exc:
        print(f"AprilTag detector error: {exc}", file=sys.stderr)
        return 2

    pipeline = rs.pipeline()
    camera_config = rs.config()
    camera_config.enable_stream(
        rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps
    )
    started = False
    filtered_rotation: np.ndarray | None = None
    filtered_translation: np.ndarray | None = None
    last_output = 0.0
    fps_started = time.monotonic()
    camera_frame_deltas = 0
    camera_time_deltas_ms = 0.0
    previous_frame_number: int | None = None
    previous_frame_timestamp_ms: float | None = None
    detection_frames = 0
    detection_time = 0.0
    camera_fps = 0.0
    detection_fps = 0.0
    last_calibration_hint = ""

    try:
        profile = pipeline.start(camera_config)
        started = True
        intrinsics = profile.get_stream(
            rs.stream.color
        ).as_video_stream_profile().get_intrinsics()
        camera_matrix = np.array(
            [
                [intrinsics.fx, 0.0, intrinsics.ppx],
                [0.0, intrinsics.fy, intrinsics.ppy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        print(
            f"Family: {family}, tag size: {tag_size:.4f} m, "
            f"cube size: {cube_size:.4f} m"
        )
        print(
            f"Detector: OpenCV AprilTag, channels: {args.detection_channels}, "
            f"minimum side: {args.min_margin:.1f} px"
        )
        print(f"Geometry: {args.calibration_file}")
        if len(calibrated_ids) < 24:
            print(
                "Calibration mode: show three mutually perpendicular faces; "
                "use the opposite corner afterward to cover all faces."
            )
        print("Press q or Esc to quit.")

        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            frame_number = color_frame.get_frame_number()
            frame_timestamp_ms = color_frame.get_timestamp()
            if (
                previous_frame_number is not None
                and previous_frame_timestamp_ms is not None
                and frame_number > previous_frame_number
                and frame_timestamp_ms > previous_frame_timestamp_ms
            ):
                camera_frame_deltas += frame_number - previous_frame_number
                camera_time_deltas_ms += (
                    frame_timestamp_ms - previous_frame_timestamp_ms
                )
            previous_frame_number = frame_number
            previous_frame_timestamp_ms = frame_timestamp_ms

            image = np.asanyarray(color_frame.get_data())
            detection_started = time.perf_counter()
            raw_detections = detect_apriltags_color_robust(
                image,
                detector,
                channel_mode=args.detection_channels,
                decimate=args.decimate,
            )
            detections = [
                detection
                for detection in raw_detections
                if detection.tag_id in geometry_by_id
                and detection.hamming == 0
                and detection.decision_margin >= args.min_margin
                and estimate_tag_pose_opencv(
                    detection, camera_matrix, tag_size
                )
                and detection.pose_err <= args.max_reprojection_error
            ]
            detection_time += time.perf_counter() - detection_started
            detection_frames += 1
            calibration_rotation: np.ndarray | None = None
            calibration_center: np.ndarray | None = None
            calibration_detections: list[Any] = []
            calibration_residual = float("inf")
            calibration_hint = ""
            if len(calibrated_ids) < 24:
                (
                    calibration_rotation,
                    calibration_center,
                    calibration_detections,
                    calibration_residual,
                ) = solve_calibration_frame(
                    detections,
                    cube_size,
                    args.rotation_outlier,
                    config,
                )
                max_calibration_error = max(0.002, cube_size * 0.08)
                complete_faces = complete_face_detections(detections, config)
                complete_normals = np.asarray([
                    config["faces"][face_name]["normal_cube"]
                    for face_name in complete_faces
                ], dtype=float)
                complete_rank = (
                    np.linalg.matrix_rank(complete_normals, tol=1e-4)
                    if len(complete_normals) else 0
                )
                if not detections:
                    calibration_hint = "no valid tags"
                elif complete_rank < 3:
                    calibration_hint = (
                        f"need 3 complete faces ({len(complete_faces)} seen)"
                    )
                elif calibration_rotation is None:
                    calibration_hint = "face layout mismatch: check ID order"
                elif calibration_residual > max_calibration_error:
                    calibration_hint = (
                        f"plane error {calibration_residual * 1000:.1f} mm"
                    )
                else:
                    calibration_hint = "collecting"
                if calibration_hint != last_calibration_hint:
                    print(f"Calibration status: {calibration_hint}")
                    last_calibration_hint = calibration_hint
                if (
                    calibration_rotation is not None
                    and calibration_center is not None
                    and calibration_residual <= max_calibration_error
                ):
                    for detection in calibration_detections:
                        tag_id = int(detection.tag_id)
                        if tag_id in calibrated_ids:
                            continue
                        geometry = geometry_by_id[tag_id]
                        refine_tag_pose_with_rotation_hint(
                            detection,
                            camera_matrix,
                            tag_size,
                            calibration_rotation @ geometry.rotation_cube_tag,
                        )
                        position_cube = calibration_rotation.T @ (
                            np.asarray(detection.pose_t, dtype=float).reshape(3)
                            - calibration_center
                        )
                        normal_cube = -geometry.rotation_cube_tag[:, 2]
                        position_cube += normal_cube * (
                            cube_size * 0.5
                            - float(np.dot(normal_cube, position_cube))
                        )
                        if len(calibration_samples[tag_id]) < args.calibration_frames:
                            calibration_samples[tag_id].append(position_cube)
                        measured_rotation = calibration_rotation.T @ np.asarray(
                            detection.pose_R, dtype=float
                        )
                        inward_cube = -vector3(
                            config["faces"][geometry.face_name]["normal_cube"],
                            f"{geometry.face_name}.normal_cube",
                        )
                        if (
                            np.dot(measured_rotation[:, 2], inward_cube) > 0.7
                            and len(calibration_rotation_samples[tag_id])
                            < args.calibration_frames
                        ):
                            calibration_rotation_samples[tag_id].append(
                                measured_rotation
                            )

                    completed_faces = update_calibration(
                        config,
                        calibration_samples,
                        args.calibration_frames,
                        calibration_rotation_samples,
                    )
                    if completed_faces:
                        save_config(args.calibration_file, config)
                        geometry_by_id = build_tag_geometry(config)
                        calibrated_ids = calibrated_tag_ids(config)
                        print(
                            "Calibrated and saved faces: "
                            + ", ".join(completed_faces)
                        )

            (
                rotation,
                translation,
                accepted,
                filtered_rotation,
                filtered_translation,
            ) = update_filtered_cube_pose(
                detections,
                geometry_by_id,
                calibrated_ids,
                camera_matrix,
                tag_size,
                previous_rotation=filtered_rotation,
                previous_translation=filtered_translation,
                filter_alpha=args.filter_alpha,
                translation_threshold=translation_threshold,
                rotation_threshold=args.rotation_outlier,
                max_reprojection_error=args.max_reprojection_error,
            )
            accepted_ids = {candidate.tag_id for candidate in accepted}
            if (
                rotation is None
                and calibration_rotation is not None
                and calibration_center is not None
                and calibration_residual <= max(0.002, cube_size * 0.08)
            ):
                rotation = calibration_rotation
                translation = calibration_center
                accepted_ids = {
                    int(detection.tag_id)
                    for detection in calibration_detections
                }
                filtered_rotation = filter_rotation(
                    filtered_rotation, rotation, args.filter_alpha
                )
                if filtered_translation is None:
                    filtered_translation = translation.copy()
                else:
                    filtered_translation = (
                        args.filter_alpha * translation
                        + (1.0 - args.filter_alpha) * filtered_translation
                    )
            for detection in detections:
                tag_id = int(detection.tag_id)
                draw_detection(
                    image,
                    detection,
                    geometry_by_id[tag_id],
                    tag_id in accepted_ids,
                )

            if rotation is not None and translation is not None:
                rpy = rotation_to_rpy_degrees(filtered_rotation)
                now = time.monotonic()
                if now - last_output >= 0.2:
                    print(
                        f"cube_pose: x={filtered_translation[0]:+.4f} m, "
                        f"y={filtered_translation[1]:+.4f} m, "
                        f"z={filtered_translation[2]:+.4f} m, "
                        f"roll={rpy[0]:+.1f}, pitch={rpy[1]:+.1f}, "
                        f"yaw={rpy[2]:+.1f} deg, "
                        f"tags={sorted(accepted_ids)}"
                    )
                    last_output = now
                pose_text = (
                    f"XYZ {filtered_translation[0]:+.3f} "
                    f"{filtered_translation[1]:+.3f} "
                    f"{filtered_translation[2]:+.3f} m"
                )
                angle_text = (
                    f"RPY {rpy[0]:+.1f} {rpy[1]:+.1f} {rpy[2]:+.1f} deg"
                )
            else:
                pose_text = "XYZ --"
                angle_text = "RPY --"

            faces = sorted({
                geometry_by_id[tag_id].face_name for tag_id in accepted_ids
            })
            calibrated_face_count = sum(
                bool(face["calibrated"]) for face in config["faces"].values()
            )
            if calibrated_face_count < 6:
                pending_progress = max(
                    (
                        min(
                            min(
                                len(calibration_samples[int(tag_id)]),
                                len(calibration_rotation_samples[int(tag_id)]),
                            )
                            for tag_id in face["tag_ids"]
                        )
                        for face in config["faces"].values()
                        if not face["calibrated"]
                    ),
                    default=0,
                )
                status = (
                    f"CAL {calibrated_face_count}/6  "
                    f"S {pending_progress}/{args.calibration_frames}  "
                    f"{calibration_hint}"
                )
            else:
                status = (
                    f"Tags {len(accepted_ids)}/{len(detections)}  "
                    f"Faces {','.join(faces) if faces else '--'}"
                )
            cv2.putText(
                image, status, (14, 27), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, (0, 255, 0), 2, cv2.LINE_AA
            )
            cv2.putText(
                image, pose_text, (14, 52), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 255, 255), 2, cv2.LINE_AA
            )
            cv2.putText(
                image, angle_text, (14, 75), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 255, 255), 2, cv2.LINE_AA
            )

            fps_now = time.monotonic()
            if fps_now - fps_started >= 0.5:
                if camera_time_deltas_ms > 0:
                    camera_fps = (
                        camera_frame_deltas * 1000.0 / camera_time_deltas_ms
                    )
                if detection_time > 0:
                    detection_fps = detection_frames / detection_time
                camera_frame_deltas = 0
                camera_time_deltas_ms = 0.0
                detection_frames = 0
                detection_time = 0.0
                fps_started = fps_now

            fps_lines = (
                f"Camera FPS {camera_fps:.1f}",
                f"Detect FPS {detection_fps:.1f}",
            )
            for line_index, fps_text in enumerate(fps_lines):
                text_width = cv2.getTextSize(
                    fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
                )[0][0]
                cv2.putText(
                    image,
                    fps_text,
                    (image.shape[1] - text_width - 12, 27 + line_index * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (80, 255, 80),
                    2,
                    cv2.LINE_AA,
                )

            draw_tag_pose_table(image, detections, geometry_by_id)
            observed_faces = {
                geometry_by_id[tag_id].face_name for tag_id in accepted_ids
            }
            cube_view = render_cube_3d(
                config,
                filtered_rotation,
                filtered_translation,
                camera_matrix,
                cube_size,
                observed_faces,
                pose_from_history=rotation is None or translation is None,
            )
            cv2.imshow("RealSense - 24 Tag Cube Pose", image)
            cv2.imshow("Cube 3D Visualization", cube_view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except RuntimeError as exc:
        print(f"RealSense error: {exc}", file=sys.stderr)
        return 1
    finally:
        if started:
            pipeline.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
