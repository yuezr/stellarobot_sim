#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Calibrate and track a six-face AprilTag cube with an Intel RealSense camera.

Each cube face contains four tags with the same ID, rotated by 90 degrees around
that face. Face IDs are 0 through 5. The first run calibrates each face and
stores its geometry and display color in YAML. Later runs can estimate the cube
center from any one calibrated tag.

Press q or Esc to quit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs
import yaml
from pupil_apriltags import Detector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy.cube_detect.apriltag_cube_pose import (
    DEFAULT_CUBE_AXES,
    detection_area,
    estimate_center,
    fuse_centers,
    load_yaml,
    solve_cube_orientation,
)

DEFAULT_FACE_COLORS_RGB = {
    0: [229, 57, 53],    # red
    1: [67, 160, 71],    # green
    2: [30, 136, 229],   # blue
    3: [253, 216, 53],   # yellow
    4: [142, 36, 170],   # magenta
    5: [0, 172, 193],    # cyan
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate and track a six-face AprilTag cube"
    )
    parser.add_argument("--family", default=None,
                        help="Tag family; defaults to tag36h11 for a new YAML")
    parser.add_argument("--tag-size", type=float, default=None,
                        help="Tag black-square side length in meters")
    parser.add_argument("--cube-size", type=float, default=None,
                        help="Cube edge length in meters")
    parser.add_argument("--reference-tag-size", type=float, default=0.12,
                        help="Reference ID 1 black-square side length in meters")
    parser.add_argument("--calibration-file", type=Path,
                        default=Path("apriltag_cube.yaml"))
    parser.add_argument("--calibration-frames", type=int, default=30)
    parser.add_argument("--recalibrate", action="store_true")
    parser.add_argument("--inward-normal-sign", type=int, choices=(-1, 1),
                        default=None,
                        help="Cube interior direction along tag Z; new YAML defaults to -1")
    parser.add_argument("--filter-alpha", type=float, default=0.2,
                        help="Pose EMA filter alpha, 0.05-1.0 (default: 0.2)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--min-margin", type=float, default=20.0)
    parser.add_argument("--decimate", type=float, default=1.0)
    return parser.parse_args()


def new_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "version": 1,
        "family": args.family,
        "tag_size_m": float(args.tag_size),
        "cube_size_m": float(args.cube_size),
        "inward_normal_sign": int(args.inward_normal_sign),
        "faces": {
            face_id: {
                "color_rgb": color,
                "cube_axis": DEFAULT_CUBE_AXES[face_id],
                "calibrated": False,
            }
            for face_id, color in DEFAULT_FACE_COLORS_RGB.items()
        },
    }


def save_yaml(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as config_file:
        yaml.safe_dump(config, config_file, sort_keys=False)


def prepare_config(args: argparse.Namespace) -> dict[str, Any] | None:
    existing: dict[str, Any] | None = None
    if args.calibration_file.exists():
        try:
            existing = load_yaml(args.calibration_file)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print(f"Calibration error: {exc}", file=sys.stderr)
            return None

    if existing is not None and not args.recalibrate:
        requested_updates: dict[str, Any] = {}
        if args.family is not None and args.family != existing["family"]:
            requested_updates["family"] = args.family
        if args.tag_size is not None and not np.isclose(
            args.tag_size, float(existing["tag_size_m"])
        ):
            requested_updates["tag_size_m"] = args.tag_size
        if args.cube_size is not None and not np.isclose(
            args.cube_size, float(existing["cube_size_m"])
        ):
            requested_updates["cube_size_m"] = args.cube_size
        if (
            args.inward_normal_sign is not None
            and args.inward_normal_sign != existing.get("inward_normal_sign", 1)
        ):
            requested_updates["inward_normal_sign"] = args.inward_normal_sign

        if requested_updates:
            has_calibrated_faces = any(
                face_data.get("calibrated", False)
                for face_data in existing["faces"].values()
            )
            if has_calibrated_faces:
                changed = ", ".join(requested_updates)
                print(
                    f"Command-line settings conflict with calibrated YAML fields: "
                    f"{changed}. Use --recalibrate to change geometry.",
                    file=sys.stderr,
                )
                return None
            existing.update(requested_updates)
            save_yaml(args.calibration_file, existing)
            print(
                f"Updated uncalibrated YAML settings: "
                f"{', '.join(requested_updates)}"
            )

        print(f"Loaded cube calibration: {args.calibration_file}")
        return existing

    if existing is not None:
        if args.tag_size is None:
            args.tag_size = float(existing["tag_size_m"])
        if args.cube_size is None:
            args.cube_size = float(existing["cube_size_m"])
        if args.family is None:
            args.family = str(existing["family"])
        if args.inward_normal_sign is None:
            args.inward_normal_sign = int(existing.get("inward_normal_sign", -1))
    else:
        if args.family is None:
            args.family = "tag36h11"
        if args.inward_normal_sign is None:
            args.inward_normal_sign = -1

    if args.tag_size is None or args.tag_size <= 0:
        print("Initial calibration requires --tag-size in meters.", file=sys.stderr)
        return None
    if args.cube_size is None or args.cube_size <= 0:
        print("Initial calibration requires --cube-size in meters.", file=sys.stderr)
        return None

    config = new_config(args)
    if existing is not None:
        for face_id in range(6):
            config["faces"][face_id]["color_rgb"] = existing["faces"][face_id][
                "color_rgb"
            ]
    save_yaml(args.calibration_file, config)
    print(f"Created calibration YAML: {args.calibration_file}")
    return config


def draw_detection(image: np.ndarray, detection: Any,
                   color_bgr: tuple[int, int, int]) -> None:
    corners = np.asarray(detection.corners, dtype=np.int32).reshape(-1, 1, 2)
    center = tuple(np.int32(np.rint(detection.center)))
    cv2.polylines(image, [corners], True, color_bgr, 2, cv2.LINE_AA)
    cv2.circle(image, center, 4, color_bgr, -1, cv2.LINE_AA)
    cv2.putText(image, f"ID {detection.tag_id}", (center[0] + 8, center[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bgr, 2,
                cv2.LINE_AA)


def draw_axes(image: np.ndarray, rotation: np.ndarray,
              translation: np.ndarray, camera_matrix: np.ndarray,
              length: float) -> None:
    rotation_vector, _ = cv2.Rodrigues(rotation)
    axis = np.float32([[0, 0, 0], [length, 0, 0],
                       [0, length, 0], [0, 0, length]])
    projected, _ = cv2.projectPoints(
        axis, rotation_vector, translation.reshape(3, 1),
        camera_matrix, np.zeros((5, 1))
    )
    points = np.int32(projected.reshape(-1, 2))
    origin = tuple(points[0])
    cv2.line(image, origin, tuple(points[1]), (0, 0, 255), 2, cv2.LINE_AA)
    cv2.line(image, origin, tuple(points[2]), (0, 255, 0), 2, cv2.LINE_AA)
    cv2.line(image, origin, tuple(points[3]), (255, 0, 0), 2, cv2.LINE_AA)


def draw_pose_axes(image: np.ndarray, detection: Any,
                   camera_matrix: np.ndarray, tag_size: float) -> None:
    rotation = np.asarray(detection.pose_R, dtype=np.float64)
    translation = np.asarray(detection.pose_t, dtype=np.float64).reshape(3)
    draw_axes(image, rotation, translation, camera_matrix, tag_size * 0.45)


def draw_reference_detection(image: np.ndarray, detection: Any,
                             rotation: np.ndarray, translation: np.ndarray,
                             camera_matrix: np.ndarray,
                             tag_size: float) -> None:
    corners = np.asarray(detection.corners, dtype=np.int32).reshape(-1, 1, 2)
    center = tuple(np.int32(np.rint(detection.center)))
    color = (0, 140, 255)
    cv2.polylines(image, [corners], True, color, 4, cv2.LINE_AA)
    cv2.circle(image, center, 6, color, -1, cv2.LINE_AA)
    cv2.putText(image, "REFERENCE ID 1", (center[0] + 10, center[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    draw_axes(image, rotation, translation, camera_matrix, tag_size * 0.35)


def rotation_to_rpy_degrees(rotation: np.ndarray) -> np.ndarray:
    pitch = np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-6:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1])
        yaw = 0.0
    return np.degrees([roll, pitch, yaw])


def project_camera_point(point: np.ndarray,
                         camera_matrix: np.ndarray) -> tuple[int, int] | None:
    if point[2] <= 0:
        return None
    u = camera_matrix[0, 0] * point[0] / point[2] + camera_matrix[0, 2]
    v = camera_matrix[1, 1] * point[1] / point[2] + camera_matrix[1, 2]
    return int(round(u)), int(round(v))


def measure_face_frame(detections: list[Any], cube_size: float,
                       inward_sign: int) -> tuple[np.ndarray, float, float]:
    strongest = sorted(detections, key=lambda item: item.decision_margin,
                       reverse=True)[:4]
    tag_centers = np.array([
        np.asarray(detection.pose_t, dtype=float).reshape(3)
        for detection in strongest
    ])
    face_center = np.mean(tag_centers, axis=0)
    face_offsets = np.array([
        np.asarray(detection.pose_R, dtype=float).T
        @ (face_center - np.asarray(detection.pose_t, dtype=float).reshape(3))
        for detection in strongest
    ])
    mean_face_offset = np.mean(face_offsets, axis=0)
    consistency = float(np.sqrt(np.mean(np.sum(
        (face_offsets - mean_face_offset) ** 2, axis=1
    ))))

    distances = sorted(
        float(np.linalg.norm(tag_centers[i] - tag_centers[j]))
        for i in range(4) for j in range(i + 1, 4)
    )
    tag_square_side = float(np.median(distances[:4]))
    cube_offset = mean_face_offset.copy()
    cube_offset[2] += inward_sign * cube_size * 0.5
    return cube_offset, tag_square_side, consistency


def rotation_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rotation_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def render_cube_3d(config: dict[str, Any], center: np.ndarray | None,
                   observed_faces: set[int], angle: float) -> np.ndarray:
    canvas = np.full((640, 640, 3), (245, 245, 245), dtype=np.uint8)
    cv2.putText(canvas, "APRILTAG CUBE", (24, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (35, 35, 35), 2, cv2.LINE_AA)

    vertices = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=float)
    face_vertices = get_cube_face_vertices(config)

    rotation = rotation_x(np.radians(24)) @ rotation_y(angle)
    transformed = vertices @ rotation.T
    transformed[:, 2] += 5.0
    focal = 470.0
    projected = np.column_stack((
        320 + focal * transformed[:, 0] / transformed[:, 2],
        320 + focal * transformed[:, 1] / transformed[:, 2],
    )).astype(np.int32)

    draw_order = sorted(
        face_vertices,
        key=lambda face_id: np.mean(transformed[face_vertices[face_id], 2]),
        reverse=True,
    )
    for face_id in draw_order:
        polygon = projected[face_vertices[face_id]]
        rgb = config["faces"][face_id]["color_rgb"]
        bgr = tuple(int(value) for value in reversed(rgb))
        cv2.fillConvexPoly(canvas, polygon, bgr, cv2.LINE_AA)
        border = (255, 255, 255) if face_id in observed_faces else (45, 45, 45)
        thickness = 5 if face_id in observed_faces else 2
        cv2.polylines(canvas, [polygon], True, border, thickness, cv2.LINE_AA)
        label_point = tuple(np.mean(polygon, axis=0).astype(int))
        cv2.putText(canvas, str(face_id), (label_point[0] - 8, label_point[1] + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2,
                    cv2.LINE_AA)

    if center is None:
        position_text = "CENTER: waiting for a calibrated face"
        position_color = (40, 40, 180)
    else:
        position_text = (
            f"CENTER  X {center[0]:+.3f}  Y {center[1]:+.3f}  "
            f"Z {center[2]:+.3f} m"
        )
        position_color = (30, 110, 30)
    cv2.putText(canvas, position_text, (24, 596),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, position_color, 2,
                cv2.LINE_AA)
    visible_text = "OBSERVED FACES: " + (
        ", ".join(map(str, sorted(observed_faces))) if observed_faces else "--"
    )
    cv2.putText(canvas, visible_text, (24, 624),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (45, 45, 45), 1,
                cv2.LINE_AA)
    return canvas


FACE_VERTICES_BY_AXIS = {
    (0, 0, -1): [0, 1, 2, 3],
    (0, 0, 1): [5, 4, 7, 6],
    (-1, 0, 0): [4, 0, 3, 7],
    (1, 0, 0): [1, 5, 6, 2],
    (0, -1, 0): [4, 5, 1, 0],
    (0, 1, 0): [3, 2, 6, 7],
}


def get_cube_face_vertices(config: dict[str, Any]) -> dict[int, list[int]]:
    return {
        face_id: FACE_VERTICES_BY_AXIS[tuple(face_data["cube_axis"])]
        for face_id, face_data in config["faces"].items()
    }


def render_camera_cube_3d_oblique_legacy(
    config: dict[str, Any],
    center: np.ndarray | None,
    cube_rotation: np.ndarray | None,
    observed_faces: set[int],
    cube_size: float,
    camera_matrix: np.ndarray,
    pose_from_history: bool = False,
) -> np.ndarray:
    """Legacy renderer kept only as a reference."""
    image_height, image_width = 480, 640
    canvas = np.full((image_height, image_width, 3), (245, 245, 245), dtype=np.uint8)

    def project(points: np.ndarray) -> np.ndarray | None:
        if np.any(points[:, 2] <= 0.01):
            return None
        return np.column_stack((
            camera_matrix[0, 0] * points[:, 0] / points[:, 2] + camera_matrix[0, 2],
            camera_matrix[1, 1] * points[:, 1] / points[:, 2] + camera_matrix[1, 2],
        )).astype(np.int32)

    cv2.putText(canvas, "CUBE IN COLOR CAMERA VIEW", (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.putText(canvas, "camera X right / Y down / Z forward", (12, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 50, 50), 1, cv2.LINE_AA)
    if pose_from_history:
        cv2.putText(canvas, "POSE FROM HISTORY", (430, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 180), 1, cv2.LINE_AA)

    if center is not None and cube_rotation is not None:
        half = cube_size * 0.5
        local_vertices = np.array([
            [-half, -half, -half], [half, -half, -half],
            [half, half, -half], [-half, half, -half],
            [-half, -half, half], [half, -half, half],
            [half, half, half], [-half, half, half],
        ])
        vertices = center + local_vertices @ cube_rotation.T
        projected_cube = project(vertices)
        if projected_cube is not None:
            face_vertices = get_cube_face_vertices(config)
            draw_order = sorted(
                face_vertices,
                key=lambda face_id: np.mean(vertices[face_vertices[face_id], 2]),
                reverse=True,
            )
            for face_id in draw_order:
                polygon = projected_cube[face_vertices[face_id]]
                rgb = config["faces"][face_id]["color_rgb"]
                bgr = tuple(int(value) for value in reversed(rgb))
                cv2.fillConvexPoly(canvas, polygon, bgr, cv2.LINE_AA)
                border = (255, 255, 255) if face_id in observed_faces else (40, 40, 40)
                thickness = 4 if face_id in observed_faces else 2
                cv2.polylines(canvas, [polygon], True, border, thickness, cv2.LINE_AA)
                label = tuple(np.mean(polygon, axis=0).astype(int))
                cv2.putText(canvas, str(face_id), (label[0] - 7, label[1] + 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2,
                            cv2.LINE_AA)

    if center is None and cube_rotation is not None:
        pose_text = "POSE: orientation valid, center unavailable"
    elif center is None:
        pose_text = "POSE: waiting for calibrated faces"
    elif cube_rotation is None:
        pose_text = "POSE: center valid, orientation unavailable"
    else:
        pose_text = (
            f"POSE camera: x={center[0]:+.3f} y={center[1]:+.3f} "
            f"z={center[2]:+.3f} m"
        )
    cv2.putText(canvas, pose_text, (12, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 90, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, "OBSERVED: " + (", ".join(map(str, sorted(observed_faces)))
                if observed_faces else "--"), (12, 472),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (45, 45, 45), 1, cv2.LINE_AA)
    return canvas


def render_camera_cube_3d(
    config: dict[str, Any],
    center: np.ndarray | None,
    cube_rotation: np.ndarray | None,
    reference_translation: np.ndarray | None,
    reference_rotation: np.ndarray | None,
    observed_faces: set[int],
    cube_size: float,
    reference_tag_size: float,
    camera_matrix: np.ndarray,
    pose_from_history: bool = False,
    reference_from_history: bool = False,
) -> np.ndarray:
    """Render the reference tag and cube in the color camera coordinates."""
    canvas = np.full((600, 640, 3), (245, 245, 245), dtype=np.uint8)

    def project(points: np.ndarray) -> np.ndarray | None:
        if np.any(points[:, 2] <= 0.01):
            return None
        return np.column_stack((
            camera_matrix[0, 0] * points[:, 0] / points[:, 2] + camera_matrix[0, 2],
            camera_matrix[1, 1] * points[:, 1] / points[:, 2] + camera_matrix[1, 2],
        )).astype(np.int32)

    cv2.putText(canvas, "REFERENCE TAG + CUBE - CAMERA VIEW", (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 35), 2, cv2.LINE_AA)
    history_parts = []
    if pose_from_history:
        history_parts.append("CUBE HISTORY")
    if reference_from_history:
        history_parts.append("REF HISTORY")
    if history_parts:
        cv2.putText(canvas, " / ".join(history_parts), (410, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 120, 180), 1, cv2.LINE_AA)

    if reference_translation is not None and reference_rotation is not None:
        half = reference_tag_size * 0.5
        local_tag = np.array([
            [-half, -half, 0.0], [half, -half, 0.0],
            [half, half, 0.0], [-half, half, 0.0],
        ])
        tag_points = reference_translation + local_tag @ reference_rotation.T
        projected_tag = project(tag_points)
        if projected_tag is not None:
            cv2.fillConvexPoly(canvas, projected_tag, (225, 225, 225), cv2.LINE_AA)
            cv2.polylines(canvas, [projected_tag], True, (0, 140, 255), 4,
                          cv2.LINE_AA)
            tag_center = tuple(np.mean(projected_tag, axis=0).astype(int))
            cv2.putText(canvas, "REF 1", (tag_center[0] + 8, tag_center[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 220), 2,
                        cv2.LINE_AA)
        axis_length = reference_tag_size * 0.35
        local_axes = np.array([
            [0.0, 0.0, 0.0], [axis_length, 0.0, 0.0],
            [0.0, axis_length, 0.0], [0.0, 0.0, axis_length],
        ])
        axis_points = reference_translation + local_axes @ reference_rotation.T
        projected_axes = project(axis_points)
        if projected_axes is not None:
            origin = tuple(projected_axes[0])
            cv2.line(canvas, origin, tuple(projected_axes[1]), (0, 0, 255), 3,
                     cv2.LINE_AA)
            cv2.line(canvas, origin, tuple(projected_axes[2]), (0, 255, 0), 3,
                     cv2.LINE_AA)
            cv2.line(canvas, origin, tuple(projected_axes[3]), (255, 0, 0), 3,
                     cv2.LINE_AA)

    if center is not None and cube_rotation is not None:
        half = cube_size * 0.5
        local_vertices = np.array([
            [-half, -half, -half], [half, -half, -half],
            [half, half, -half], [-half, half, -half],
            [-half, -half, half], [half, -half, half],
            [half, half, half], [-half, half, half],
        ])
        vertices = center + local_vertices @ cube_rotation.T
        projected = project(vertices)
        if projected is not None:
            face_vertices = get_cube_face_vertices(config)
            order = sorted(
                face_vertices,
                key=lambda face_id: np.mean(vertices[face_vertices[face_id], 2]),
                reverse=True,
            )
            for face_id in order:
                polygon = projected[face_vertices[face_id]]
                rgb = config["faces"][face_id]["color_rgb"]
                bgr = tuple(int(value) for value in reversed(rgb))
                cv2.fillConvexPoly(canvas, polygon, bgr, cv2.LINE_AA)
                border = (255, 255, 255) if face_id in observed_faces else (40, 40, 40)
                thickness = 4 if face_id in observed_faces else 2
                cv2.polylines(canvas, [polygon], True, border, thickness, cv2.LINE_AA)
                label = tuple(np.mean(polygon, axis=0).astype(int))
                cv2.putText(canvas, str(face_id), (label[0] - 7, label[1] + 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2,
                            cv2.LINE_AA)

    if center is not None and reference_translation is not None:
        endpoints = project(np.asarray([reference_translation, center]))
        if endpoints is not None:
            cv2.line(canvas, tuple(endpoints[0]), tuple(endpoints[1]),
                     (0, 180, 180), 2, cv2.LINE_AA)

    if reference_translation is None:
        reference_text = "REF/CAM: waiting for reference ID 1"
    else:
        reference_text = (
            f"REF/CAM: x={reference_translation[0]:+.3f} "
            f"y={reference_translation[1]:+.3f} "
            f"z={reference_translation[2]:+.3f} m"
        )
    cv2.putText(canvas, reference_text, (12, 505), cv2.FONT_HERSHEY_SIMPLEX,
                0.47, (0, 100, 200), 2, cv2.LINE_AA)

    if (center is not None and cube_rotation is not None
            and reference_translation is not None and reference_rotation is not None):
        relative_translation = reference_rotation.T @ (center - reference_translation)
        relative_rotation = reference_rotation.T @ cube_rotation
        roll, pitch, yaw = rotation_to_rpy_degrees(relative_rotation)
        relative_text = (
            f"CUBE/REF: x={relative_translation[0]:+.3f} "
            f"y={relative_translation[1]:+.3f} "
            f"z={relative_translation[2]:+.3f} m"
        )
        angle_text = f"CUBE/REF RPY: {roll:+.1f} {pitch:+.1f} {yaw:+.1f} deg"
    else:
        relative_text = "CUBE/REF: waiting for complete reference and cube poses"
        angle_text = "CUBE/REF RPY: --"
    cv2.putText(canvas, relative_text, (12, 532), cv2.FONT_HERSHEY_SIMPLEX,
                0.47, (30, 90, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, angle_text, (12, 559), cv2.FONT_HERSHEY_SIMPLEX,
                0.47, (30, 90, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, "OBSERVED CUBE FACES: " + (
                ", ".join(map(str, sorted(observed_faces)))
                if observed_faces else "--"), (12, 586),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (45, 45, 45), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    args = parse_args()
    if args.calibration_frames <= 0:
        print("--calibration-frames must be positive", file=sys.stderr)
        return 2
    if args.reference_tag_size <= 0:
        print("--reference-tag-size must be positive", file=sys.stderr)
        return 2

    config_data = prepare_config(args)
    if config_data is None:
        return 2

    family = str(config_data["family"])
    tag_size = float(config_data["tag_size_m"])
    cube_size = float(config_data["cube_size_m"])
    inward_sign = int(config_data.get("inward_normal_sign", -1))
    if not 0.0 < args.filter_alpha <= 1.0:
        print("--filter-alpha must be in the range (0, 1]", file=sys.stderr)
        return 2
    calibration_samples: dict[int, list[np.ndarray]] = {
        face_id: [] for face_id in range(6)
    }
    side_samples: dict[int, list[float]] = {face_id: [] for face_id in range(6)}

    detector = Detector(
        families=family,
        nthreads=4,
        quad_decimate=args.decimate,
        quad_sigma=0.0,
        refine_edges=True,
        decode_sharpening=0.25,
    )

    pipeline = rs.pipeline()
    rs_config = rs.config()
    rs_config.enable_stream(rs.stream.color, args.width, args.height,
                            rs.format.bgr8, args.fps)
    started = False
    last_console_output = 0.0
    filtered_center: np.ndarray | None = None
    filtered_rotation: np.ndarray | None = None
    filtered_reference_translation: np.ndarray | None = None
    filtered_reference_rotation: np.ndarray | None = None
    last_center: np.ndarray | None = None
    last_rotation: np.ndarray | None = None
    last_reference_translation: np.ndarray | None = None
    last_reference_rotation: np.ndarray | None = None

    try:
        profile = pipeline.start(rs_config)
        started = True
        color_profile = profile.get_stream(
            rs.stream.color
        ).as_video_stream_profile()
        intrinsics = color_profile.get_intrinsics()
        camera_params = (intrinsics.fx, intrinsics.fy,
                         intrinsics.ppx, intrinsics.ppy)
        camera_matrix = np.array([
            [intrinsics.fx, 0, intrinsics.ppx],
            [0, intrinsics.fy, intrinsics.ppy],
            [0, 0, 1],
        ], dtype=float)

        calibrated_ids = [
            face_id for face_id in range(6)
            if config_data["faces"][face_id].get("calibrated", False)
        ]
        print(f"Family: {family}, tag size: {tag_size:.4f} m, "
              f"cube size: {cube_size:.4f} m")
        print(f"Reference: ID 1, tag size: {args.reference_tag_size:.4f} m")
        print(f"Calibrated faces: {calibrated_ids or 'none'}")
        print("Press q or Esc to quit.")

        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            color_image = np.asanyarray(color_frame.get_data())
            gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
            raw_detections = detector.detect(
                gray,
                estimate_tag_pose=True,
                camera_params=camera_params,
                tag_size=tag_size,
            )
            valid_detections = [
                detection for detection in raw_detections
                if detection.hamming == 0
                and detection.decision_margin >= args.min_margin
            ]
            reference_candidates = [
                detection for detection in valid_detections
                if detection.tag_id == 1
            ]
            reference_detection = max(
                reference_candidates, key=detection_area, default=None
            )
            reference_rotation: np.ndarray | None = None
            reference_translation: np.ndarray | None = None
            if reference_detection is not None:
                reference_rotation = np.asarray(
                    reference_detection.pose_R, dtype=float
                )
                reference_translation = np.asarray(
                    reference_detection.pose_t, dtype=float
                ).reshape(3) * (args.reference_tag_size / tag_size)
                draw_reference_detection(
                    color_image, reference_detection, reference_rotation,
                    reference_translation, camera_matrix, args.reference_tag_size
                )
            detections = [
                detection for detection in valid_detections
                if detection.tag_id in range(6)
                and detection is not reference_detection
            ]
            grouped: dict[int, list[Any]] = {face_id: [] for face_id in range(6)}
            for detection in detections:
                grouped[detection.tag_id].append(detection)

            for face_id in range(6):
                face_data = config_data["faces"][face_id]
                if face_data.get("calibrated") or len(grouped[face_id]) < 4:
                    continue
                offset, tag_square_side, error = measure_face_frame(
                    grouped[face_id], cube_size, inward_sign
                )
                max_error = max(0.01, tag_square_side * 0.15)
                if error > max_error:
                    continue
                calibration_samples[face_id].append(offset)
                side_samples[face_id].append(tag_square_side)
                if len(calibration_samples[face_id]) >= args.calibration_frames:
                    calibrated_offset = np.median(
                        calibration_samples[face_id], axis=0
                    )
                    face_data.update({
                        "calibrated": True,
                        "center_offset_tag_m": [
                            float(value) for value in calibrated_offset
                        ],
                        "tag_square_side_m": float(np.median(side_samples[face_id])),
                        "calibration_frames": len(calibration_samples[face_id]),
                    })
                    save_yaml(args.calibration_file, config_data)
                    print(f"Face {face_id} calibrated and saved.")

            centers_by_face: dict[int, list[np.ndarray]] = {}
            plane_detections_by_face: dict[int, list[Any]] = {}
            for detection in detections:
                face_data = config_data["faces"][detection.tag_id]
                color_bgr = tuple(reversed(face_data["color_rgb"]))
                draw_detection(color_image, detection, color_bgr)
                draw_pose_axes(color_image, detection, camera_matrix, tag_size)
                if not face_data.get("calibrated"):
                    continue
                plane_detections_by_face.setdefault(detection.tag_id, []).append(
                    detection
                )
                local_offset = np.asarray(
                    face_data.get("center_offset_tag_m", [0.0, 0.0, 0.0]),
                    dtype=float,
                )
                center_estimate = estimate_center(detection, local_offset)
                centers_by_face.setdefault(detection.tag_id, []).append(
                    center_estimate
                )
                center_pixel = project_camera_point(center_estimate, camera_matrix)
                if center_pixel is not None:
                    tag_pixel = tuple(np.int32(np.rint(detection.center)))
                    cv2.line(color_image, tag_pixel, center_pixel,
                             (0, 255, 255), 1, cv2.LINE_AA)

            # Always use the calibrated tag-to-cube-center offsets. Additional
            # faces update orientation only; they must not change the center model.
            cube_center, used_faces = fuse_centers(centers_by_face, cube_size)
            cube_rotation, pose_faces = solve_cube_orientation(
                config_data, plane_detections_by_face
            )
            center_method = "calibrated face offset"
            if cube_center is not None:
                center_pixel = project_camera_point(cube_center, camera_matrix)
                if center_pixel is not None:
                    cv2.drawMarker(color_image, center_pixel, (0, 255, 255),
                                   cv2.MARKER_CROSS, 28, 3, cv2.LINE_AA)
                    cv2.putText(color_image, "CUBE CENTER",
                                (center_pixel[0] + 10, center_pixel[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255),
                                2, cv2.LINE_AA)

            calibrated_count = sum(
                bool(config_data["faces"][face_id].get("calibrated"))
                for face_id in range(6)
            )
            pending_parts = [
                f"{face_id}:{len(calibration_samples[face_id])}/"
                f"{args.calibration_frames}"
                for face_id in range(6)
                if not config_data["faces"][face_id].get("calibrated")
            ]
            status = f"CALIBRATED {calibrated_count}/6"
            if pending_parts:
                status += "  SHOW FACE " + " ".join(pending_parts)
            cv2.putText(color_image, status, (16, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2,
                        cv2.LINE_AA)

            now = time.monotonic()
            if cube_center is not None and now - last_console_output >= 0.2:
                relative_text = ""
                if reference_translation is not None and reference_rotation is not None:
                    relative = reference_rotation.T @ (
                        cube_center - reference_translation
                    )
                    relative_text = (
                        f", cube_ref=({relative[0]:.3f}, "
                        f"{relative[1]:.3f}, {relative[2]:.3f}) m"
                    )
                print(
                    f"cube_center: x={cube_center[0]:.3f} m, "
                    f"y={cube_center[1]:.3f} m, z={cube_center[2]:.3f} m, "
                    f"faces={used_faces}, method={center_method}, "
                    f"pose_faces={pose_faces}{relative_text}"
                )
                last_console_output = now

            render_center = cube_center
            render_rotation = cube_rotation
            render_reference_translation = reference_translation
            render_reference_rotation = reference_rotation
            if cube_center is not None:
                if filtered_center is None:
                    filtered_center = cube_center.copy()
                else:
                    alpha = args.filter_alpha
                    filtered_center = alpha * cube_center + (1.0 - alpha) * filtered_center
                render_center = filtered_center
            if cube_rotation is not None:
                if filtered_rotation is None:
                    filtered_rotation = cube_rotation.copy()
                else:
                    alpha = args.filter_alpha
                    blended = alpha * cube_rotation + (1.0 - alpha) * filtered_rotation
                    u, _, vt = np.linalg.svd(blended)
                    filtered_rotation = u @ vt
                    if np.linalg.det(filtered_rotation) < 0:
                        u[:, -1] *= -1
                        filtered_rotation = u @ vt
                render_rotation = filtered_rotation
            if reference_translation is not None:
                if filtered_reference_translation is None:
                    filtered_reference_translation = reference_translation.copy()
                else:
                    alpha = args.filter_alpha
                    filtered_reference_translation = (
                        alpha * reference_translation
                        + (1.0 - alpha) * filtered_reference_translation
                    )
                render_reference_translation = filtered_reference_translation
            if reference_rotation is not None:
                if filtered_reference_rotation is None:
                    filtered_reference_rotation = reference_rotation.copy()
                else:
                    alpha = args.filter_alpha
                    blended = (
                        alpha * reference_rotation
                        + (1.0 - alpha) * filtered_reference_rotation
                    )
                    u, _, vt = np.linalg.svd(blended)
                    filtered_reference_rotation = u @ vt
                    if np.linalg.det(filtered_reference_rotation) < 0:
                        u[:, -1] *= -1
                        filtered_reference_rotation = u @ vt
                render_reference_rotation = filtered_reference_rotation

            if cube_center is not None:
                last_center = render_center.copy()
            if cube_rotation is not None:
                last_rotation = render_rotation.copy()
            if reference_translation is not None:
                last_reference_translation = render_reference_translation.copy()
            if reference_rotation is not None:
                last_reference_rotation = render_reference_rotation.copy()

            display_center = render_center if render_center is not None else last_center
            display_rotation = (
                render_rotation if render_rotation is not None else last_rotation
            )
            display_reference_translation = (
                render_reference_translation
                if render_reference_translation is not None
                else last_reference_translation
            )
            display_reference_rotation = (
                render_reference_rotation
                if render_reference_rotation is not None
                else last_reference_rotation
            )
            pose_from_history = not (
                cube_center is not None and cube_rotation is not None
            )
            reference_from_history = not (
                reference_translation is not None and reference_rotation is not None
            )
            cube_view = render_camera_cube_3d(
                config_data,
                display_center,
                display_rotation,
                display_reference_translation,
                display_reference_rotation,
                set(centers_by_face),
                cube_size,
                args.reference_tag_size,
                camera_matrix,
                pose_from_history,
                reference_from_history,
            )
            cv2.imshow("RealSense AprilTag Cube", color_image)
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
