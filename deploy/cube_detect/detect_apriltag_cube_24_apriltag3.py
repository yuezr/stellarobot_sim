#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Track the calibrated 24-tag cube with native AprilTag3.

This detector keeps the calibrated geometry and pose-fusion implementation in
``detect_apriltag_cube_24.py`` while replacing its OpenCV ArUco front end with
``pupil_apriltags`` (AprilTag3).  Every frame is searched in both conventional
grayscale and HSV Value.  A perspective-aware ring outside each decoded tag is
then compared with the face color declared in ``apriltag_cube_24.yaml``.

The YAML must already contain calibrated tag positions and rotations.  Color
scores influence candidate selection and multi-tag pose fusion; the default
color threshold is deliberately permissive because YAML colors are nominal RGB
values rather than camera-measured colors.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs
from pupil_apriltags import Detector

try:
    from deploy.cube_detect import detect_apriltag_cube_24 as cube
except ModuleNotFoundError:  # Direct execution from deploy/cube_detect.
    import detect_apriltag_cube_24 as cube


DEFAULT_MIN_TAG_SIDE_PX = 10.0
DEFAULT_MIN_DECISION_MARGIN = 20.0
DEFAULT_MIN_COLOR_SCORE = 0.05
DEFAULT_COLOR_WEIGHT_FLOOR = 0.20
DEFAULT_QUIET_INNER_SCALE = 1.06
DEFAULT_QUIET_OUTER_SCALE = 1.32


def create_apriltag3_detector(
    family: str,
    *,
    threads: int = min(8, os.cpu_count() or 4),
    decimate: float = 1.0,
) -> Detector:
    """Create the native AprilTag3 detector used by standalone and observer."""
    if threads <= 0:
        raise ValueError(f"threads must be positive, got {threads}.")
    if decimate <= 0.0:
        raise ValueError(f"decimate must be positive, got {decimate}.")
    return Detector(
        families=family,
        nthreads=threads,
        quad_decimate=decimate,
        quad_sigma=0.0,
        refine_edges=True,
        decode_sharpening=0.25,
    )


@dataclass
class AprilTag3Detection:
    tag_id: int
    corners: np.ndarray
    center: np.ndarray
    decision_margin: float
    hamming: int
    source_channel: str
    side_px: float
    color_score: float
    observed_rgb: tuple[int, int, int] | None
    quiet_contrast: float
    pose_R: np.ndarray | None = None
    pose_t: np.ndarray | None = None
    pose_err: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Track a calibrated 24-AprilTag cube with native AprilTag3, "
            "Gray/HSV-V detection, and quiet-zone color scoring"
        )
    )
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=Path("apriltag_cube_24.yaml"),
        help="Calibrated geometry/color YAML (default: apriltag_cube_24.yaml)",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without OpenCV display windows",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after this many camera frames; 0 runs until q/Esc",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="AprilTag3 worker threads",
    )
    parser.add_argument(
        "--decimate",
        type=float,
        default=1.0,
        help="AprilTag3 quad downsampling factor (default: 1.0)",
    )
    parser.add_argument(
        "--min-tag-side",
        type=float,
        default=DEFAULT_MIN_TAG_SIDE_PX,
        help=f"Minimum mean tag side in pixels (default: {DEFAULT_MIN_TAG_SIDE_PX:g})",
    )
    parser.add_argument(
        "--min-decision-margin",
        type=float,
        default=DEFAULT_MIN_DECISION_MARGIN,
        help=(
            "Minimum native AprilTag3 decoding margin "
            f"(default: {DEFAULT_MIN_DECISION_MARGIN:g})"
        ),
    )
    parser.add_argument(
        "--min-color-score",
        type=float,
        default=DEFAULT_MIN_COLOR_SCORE,
        help=(
            "Minimum YAML quiet-zone color score in [0,1]; use 0 to disable "
            f"hard color rejection (default: {DEFAULT_MIN_COLOR_SCORE:g})"
        ),
    )
    parser.add_argument(
        "--color-weight-floor",
        type=float,
        default=DEFAULT_COLOR_WEIGHT_FLOOR,
        help=(
            "Minimum multiplier applied to pose weight before color scoring "
            f"(default: {DEFAULT_COLOR_WEIGHT_FLOOR:g})"
        ),
    )
    parser.add_argument(
        "--quiet-inner-scale",
        type=float,
        default=DEFAULT_QUIET_INNER_SCALE,
        help="Inner quiet-zone sampling scale relative to tag corners",
    )
    parser.add_argument(
        "--quiet-outer-scale",
        type=float,
        default=DEFAULT_QUIET_OUTER_SCALE,
        help="Outer quiet-zone sampling scale relative to tag corners",
    )
    parser.add_argument(
        "--filter-alpha",
        type=float,
        default=cube.DEFAULT_FILTER_ALPHA,
        help="Cube-pose EMA alpha in (0,1]",
    )
    parser.add_argument(
        "--translation-outlier",
        type=float,
        default=None,
        help="Translation rejection threshold in metres (default: 0.35*cube size)",
    )
    parser.add_argument(
        "--rotation-outlier",
        type=float,
        default=cube.DEFAULT_ROTATION_OUTLIER_DEG,
        help="Rotation rejection threshold in degrees",
    )
    parser.add_argument(
        "--max-reprojection-error",
        type=float,
        default=cube.DEFAULT_MAX_REPROJECTION_ERROR_PX,
        help="Maximum per-tag SQPnP reprojection error in pixels",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> bool:
    positive = (
        args.width,
        args.height,
        args.fps,
        args.threads,
        args.decimate,
        args.min_tag_side,
        args.min_decision_margin,
        args.rotation_outlier,
        args.max_reprojection_error,
    )
    if any(value <= 0 for value in positive):
        print("Image, detector, and pose thresholds must be positive.", file=sys.stderr)
        return False
    if not 0.0 <= args.min_color_score <= 1.0:
        print("--min-color-score must be in [0,1].", file=sys.stderr)
        return False
    if not 0.0 < args.color_weight_floor <= 1.0:
        print("--color-weight-floor must be in (0,1].", file=sys.stderr)
        return False
    if not 0.0 < args.filter_alpha <= 1.0:
        print("--filter-alpha must be in (0,1].", file=sys.stderr)
        return False
    if not 1.0 <= args.quiet_inner_scale < args.quiet_outer_scale:
        print(
            "Quiet-zone scales must satisfy 1 <= inner < outer.",
            file=sys.stderr,
        )
        return False
    if args.translation_outlier is not None and args.translation_outlier <= 0:
        print("--translation-outlier must be positive.", file=sys.stderr)
        return False
    if args.max_frames < 0:
        print("--max-frames cannot be negative.", file=sys.stderr)
        return False
    return True


def expected_colors_by_id(
    config: dict[str, Any],
) -> dict[int, tuple[int, int, int]]:
    """Return expected RGB quiet-zone colors indexed by tag ID."""
    result: dict[int, tuple[int, int, int]] = {}
    for face in config["faces"].values():
        rgb = tuple(int(value) for value in face["color_rgb"])
        for tag_id in face["tag_ids"]:
            result[int(tag_id)] = rgb
    return result


def scaled_polygon(corners: np.ndarray, scale: float) -> np.ndarray:
    points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    center = np.mean(points, axis=0)
    return center + scale * (points - center)


def polygon_ring_pixels(
    image: np.ndarray,
    corners: np.ndarray,
    inner_scale: float,
    outer_scale: float,
) -> np.ndarray:
    """Extract BGR pixels between two perspective-scaled tag polygons."""
    outer = scaled_polygon(corners, outer_scale)
    inner = scaled_polygon(corners, inner_scale)
    height, width = image.shape[:2]
    x0 = max(0, int(np.floor(np.min(outer[:, 0]))))
    y0 = max(0, int(np.floor(np.min(outer[:, 1]))))
    x1 = min(width, int(np.ceil(np.max(outer[:, 0]))) + 1)
    y1 = min(height, int(np.ceil(np.max(outer[:, 1]))) + 1)
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 3), dtype=np.uint8)

    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shift = np.array([x0, y0], dtype=np.float32)
    outer_local = np.rint(outer - shift).astype(np.int32)
    inner_local = np.rint(inner - shift).astype(np.int32)
    cv2.fillConvexPoly(mask, outer_local, 255, cv2.LINE_8)
    cv2.fillConvexPoly(mask, inner_local, 0, cv2.LINE_8)
    return image[y0:y1, x0:x1][mask != 0]


def polygon_band_value(
    image: np.ndarray,
    corners: np.ndarray,
    inner_scale: float,
    outer_scale: float,
) -> float | None:
    pixels = polygon_ring_pixels(image, corners, inner_scale, outer_scale)
    if len(pixels) < 12:
        return None
    return float(np.median(np.max(pixels.astype(np.float32), axis=1)))


def quiet_zone_color_score(
    image: np.ndarray,
    corners: np.ndarray,
    expected_rgb: tuple[int, int, int],
    *,
    inner_scale: float = DEFAULT_QUIET_INNER_SCALE,
    outer_scale: float = DEFAULT_QUIET_OUTER_SCALE,
) -> tuple[float, tuple[int, int, int] | None, float]:
    """Score nominal YAML color, ring uniformity, and black-border contrast.

    Chromaticity is used instead of raw RGB distance so exposure changes have
    limited influence.  The score remains intentionally soft because automatic
    white balance can move the captured color away from nominal YAML RGB.
    """
    quiet_pixels = polygon_ring_pixels(
        image, corners, inner_scale, outer_scale
    )
    if len(quiet_pixels) < 20:
        return 0.0, None, 0.0

    pixels = quiet_pixels.astype(np.float32)
    observed_bgr = np.median(pixels, axis=0)
    observed_rgb_array = observed_bgr[::-1]
    observed_rgb = tuple(int(round(value)) for value in observed_rgb_array)
    expected = np.asarray(expected_rgb, dtype=np.float32)

    observed_sum = max(float(np.sum(observed_rgb_array)), 1.0)
    expected_sum = max(float(np.sum(expected)), 1.0)
    observed_chroma = observed_rgb_array / observed_sum
    expected_chroma = expected / expected_sum
    chroma_distance = float(np.linalg.norm(observed_chroma - expected_chroma))
    chroma_score = float(np.exp(-0.5 * (chroma_distance / 0.16) ** 2))

    observed_value = float(np.max(observed_bgr))
    brightness_score = float(
        1.0 / (1.0 + np.exp(-(observed_value - 45.0) / 14.0))
    )

    channel_mad = float(
        np.mean(np.median(np.abs(pixels - observed_bgr), axis=0))
    )
    uniformity_score = float(np.exp(-0.5 * (channel_mad / 48.0) ** 2))

    border_value = polygon_band_value(image, corners, 0.82, 0.98)
    contrast = (
        max(0.0, observed_value - border_value)
        if border_value is not None
        else 0.0
    )
    contrast_score = float(1.0 / (1.0 + np.exp(-(contrast - 8.0) / 8.0)))

    score = (
        chroma_score
        * brightness_score
        * np.sqrt(uniformity_score)
        * np.sqrt(contrast_score)
    )
    return float(np.clip(score, 0.0, 1.0)), observed_rgb, contrast


def mean_tag_side(corners: np.ndarray) -> float:
    points = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    return float(
        np.mean(np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1))
    )


def detect_dual_channel(
    image: np.ndarray,
    detector: Detector,
    expected_colors: dict[int, tuple[int, int, int]],
    *,
    quiet_inner_scale: float,
    quiet_outer_scale: float,
) -> list[AprilTag3Detection]:
    """Run native AprilTag3 on Gray and HSV-V and retain the best result per ID."""
    channels = {
        "gray": cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        "value": cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2],
    }
    best_by_id: dict[int, AprilTag3Detection] = {}
    for channel_name, channel in channels.items():
        native_detections = detector.detect(
            np.ascontiguousarray(channel, dtype=np.uint8),
            estimate_tag_pose=False,
        )
        for native in native_detections:
            tag_id = int(native.tag_id)
            expected_rgb = expected_colors.get(tag_id)
            if expected_rgb is None:
                continue
            # pupil-apriltags uses canonical TR,TL,BL,BR corners.  The
            # calibrated cube geometry and shared SQPnP code use BL,BR,TR,TL,
            # matching the reordered OpenCV corners used during calibration.
            # Keeping this conversion is essential: without it each native tag
            # frame is rotated 180 degrees and different IDs predict different
            # cube centers.
            corners = np.asarray(native.corners, dtype=np.float64).reshape(4, 2)[
                [2, 3, 0, 1]
            ]
            color_score, observed_rgb, contrast = quiet_zone_color_score(
                image,
                corners,
                expected_rgb,
                inner_scale=quiet_inner_scale,
                outer_scale=quiet_outer_scale,
            )
            detection = AprilTag3Detection(
                tag_id=tag_id,
                corners=corners,
                center=np.asarray(native.center, dtype=np.float64).reshape(2),
                decision_margin=float(native.decision_margin),
                hamming=int(native.hamming),
                source_channel=channel_name,
                side_px=mean_tag_side(corners),
                color_score=color_score,
                observed_rgb=observed_rgb,
                quiet_contrast=contrast,
            )
            previous = best_by_id.get(tag_id)
            rank = detection.decision_margin * (0.25 + 0.75 * color_score)
            previous_rank = (
                previous.decision_margin * (0.25 + 0.75 * previous.color_score)
                if previous is not None
                else -1.0
            )
            if rank > previous_rank:
                best_by_id[tag_id] = detection
    return list(best_by_id.values())


def select_pose_detections(
    detections: list[AprilTag3Detection],
    calibrated_ids: set[int],
    camera_matrix: np.ndarray,
    tag_size: float,
    *,
    min_tag_side: float = DEFAULT_MIN_TAG_SIDE_PX,
    min_decision_margin: float = DEFAULT_MIN_DECISION_MARGIN,
    min_color_score: float = DEFAULT_MIN_COLOR_SCORE,
    max_reprojection_error: float = cube.DEFAULT_MAX_REPROJECTION_ERROR_PX,
) -> list[AprilTag3Detection]:
    """Validate native detections and attach checked OpenCV SQPnP poses."""
    if min_tag_side <= 0.0:
        raise ValueError(f"min_tag_side must be positive, got {min_tag_side}.")
    if min_decision_margin <= 0.0:
        raise ValueError(
            "min_decision_margin must be positive, got "
            f"{min_decision_margin}."
        )
    if not 0.0 <= min_color_score <= 1.0:
        raise ValueError(
            f"min_color_score must be in [0, 1], got {min_color_score}."
        )
    if max_reprojection_error <= 0.0:
        raise ValueError(
            "max_reprojection_error must be positive, got "
            f"{max_reprojection_error}."
        )

    accepted: list[AprilTag3Detection] = []
    for detection in detections:
        if (
            detection.tag_id not in calibrated_ids
            or detection.hamming != 0
            or detection.side_px < min_tag_side
            or detection.decision_margin < min_decision_margin
            or detection.color_score < min_color_score
            or not cube.estimate_tag_pose_opencv(
                detection, camera_matrix, tag_size
            )
            or detection.pose_err is None
            or detection.pose_err > max_reprojection_error
        ):
            continue
        accepted.append(detection)
    return accepted


def update_color_weighted_cube_pose(
    detections: list[AprilTag3Detection],
    geometry_by_id: dict[int, cube.TagGeometry],
    calibrated_ids: set[int],
    camera_matrix: np.ndarray,
    tag_size: float,
    *,
    previous_rotation: np.ndarray | None,
    previous_translation: np.ndarray | None,
    filter_alpha: float,
    translation_threshold: float,
    rotation_threshold: float,
    max_reprojection_error: float,
    color_weight_floor: float,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    list[cube.PoseCandidate],
    np.ndarray | None,
    np.ndarray | None,
]:
    """Use quiet-zone scores in addition to geometric pose quality."""
    if previous_rotation is not None:
        for detection in detections:
            if detection.tag_id not in calibrated_ids:
                continue
            geometry = geometry_by_id[detection.tag_id]
            cube.refine_tag_pose_with_rotation_hint(
                detection,
                camera_matrix,
                tag_size,
                previous_rotation @ geometry.rotation_cube_tag,
            )

    candidates: list[cube.PoseCandidate] = []
    for detection in detections:
        if (
            detection.tag_id not in calibrated_ids
            or detection.pose_err is None
            or detection.pose_err > max_reprojection_error
        ):
            continue
        candidate = cube.candidate_from_detection(
            detection, geometry_by_id[detection.tag_id]
        )
        color_multiplier = color_weight_floor + (
            1.0 - color_weight_floor
        ) * detection.color_score
        candidates.append(
            replace(candidate, weight=candidate.weight * color_multiplier)
        )

    rotation, translation, accepted = cube.fuse_candidates(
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

    filtered_rotation = cube.filter_rotation(
        previous_rotation, rotation, filter_alpha
    )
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


def draw_scored_detection(
    image: np.ndarray,
    detection: AprilTag3Detection,
    geometry: cube.TagGeometry,
    accepted: bool,
) -> None:
    cube.draw_detection(image, detection, geometry, accepted)
    center = np.rint(detection.center).astype(np.int32)
    color = geometry.color_bgr if accepted else (160, 160, 160)
    text = (
        f"{detection.source_channel[0].upper()} "
        f"DM {detection.decision_margin:.0f} C {detection.color_score:.2f}"
    )
    cv2.putText(
        image,
        text,
        (int(center[0]) + 7, int(center[1]) + 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        color,
        1,
        cv2.LINE_AA,
    )


def load_calibrated_config(path: Path) -> dict[str, Any] | None:
    try:
        config = cube.load_config(path)
    except (OSError, ValueError) as exc:
        print(f"Calibration error: {exc}", file=sys.stderr)
        return None
    calibrated = cube.calibrated_tag_ids(config)
    if not calibrated:
        print(
            "The YAML contains no calibrated tag poses. Run "
            "detect_apriltag_cube_24.py calibration first.",
            file=sys.stderr,
        )
        return None
    if len(calibrated) < 24:
        print(
            f"Warning: only {len(calibrated)}/24 tag poses are calibrated.",
            file=sys.stderr,
        )
    return config


def main() -> int:
    args = parse_args()
    if not validate_args(args):
        return 2
    config = load_calibrated_config(args.calibration_file)
    if config is None:
        return 2

    family = str(config["family"])
    tag_size = float(config["tag_size_m"])
    cube_size = float(config["cube_size_m"])
    translation_threshold = args.translation_outlier or cube_size * 0.35
    expected_colors = expected_colors_by_id(config)
    geometry_by_id = cube.build_tag_geometry(config)
    calibrated_ids = cube.calibrated_tag_ids(config)

    try:
        detector = create_apriltag3_detector(
            family,
            threads=args.threads,
            decimate=args.decimate,
        )
    except Exception as exc:
        print(f"AprilTag3 detector error: {exc}", file=sys.stderr)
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
    detection_frames = 0
    detection_time = 0.0
    detection_fps = 0.0
    processed_frames = 0
    total_raw_detections = 0
    total_valid_detections = 0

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
            "Detector: native AprilTag3, channels: Gray + HSV-V, "
            f"threads: {args.threads}, decimate: {args.decimate:g}"
        )
        print(
            f"Thresholds: side>={args.min_tag_side:g}px, "
            f"decision>={args.min_decision_margin:g}, "
            f"color>={args.min_color_score:g}"
        )
        print(f"Geometry/colors: {args.calibration_file}")
        print("Press q or Esc to quit.")

        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            image = np.asanyarray(color_frame.get_data())

            detection_started = time.perf_counter()
            raw_detections = detect_dual_channel(
                image,
                detector,
                expected_colors,
                quiet_inner_scale=args.quiet_inner_scale,
                quiet_outer_scale=args.quiet_outer_scale,
            )
            detections = select_pose_detections(
                raw_detections,
                calibrated_ids,
                camera_matrix,
                tag_size,
                min_tag_side=args.min_tag_side,
                min_decision_margin=args.min_decision_margin,
                min_color_score=args.min_color_score,
                max_reprojection_error=args.max_reprojection_error,
            )
            processed_frames += 1
            total_raw_detections += len(raw_detections)
            total_valid_detections += len(detections)
            detection_time += time.perf_counter() - detection_started
            detection_frames += 1

            (
                rotation,
                translation,
                accepted,
                filtered_rotation,
                filtered_translation,
            ) = update_color_weighted_cube_pose(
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
                color_weight_floor=args.color_weight_floor,
            )
            accepted_ids = {candidate.tag_id for candidate in accepted}

            for detection in detections:
                draw_scored_detection(
                    image,
                    detection,
                    geometry_by_id[detection.tag_id],
                    detection.tag_id in accepted_ids,
                )

            if rotation is not None and translation is not None:
                rpy = cube.rotation_to_rpy_degrees(filtered_rotation)
                pose_text = (
                    f"XYZ {filtered_translation[0]:+.3f} "
                    f"{filtered_translation[1]:+.3f} "
                    f"{filtered_translation[2]:+.3f} m"
                )
                angle_text = (
                    f"RPY {rpy[0]:+.1f} {rpy[1]:+.1f} {rpy[2]:+.1f} deg"
                )
                now = time.monotonic()
                if now - last_output >= 0.2:
                    color_summary = {
                        detection.tag_id: round(detection.color_score, 2)
                        for detection in detections
                        if detection.tag_id in accepted_ids
                    }
                    print(
                        f"cube_pose: x={filtered_translation[0]:+.4f} m, "
                        f"y={filtered_translation[1]:+.4f} m, "
                        f"z={filtered_translation[2]:+.4f} m, "
                        f"roll={rpy[0]:+.1f}, pitch={rpy[1]:+.1f}, "
                        f"yaw={rpy[2]:+.1f} deg, tags={sorted(accepted_ids)}, "
                        f"color={color_summary}"
                    )
                    last_output = now
            else:
                pose_text = "XYZ --"
                angle_text = "RPY --"

            observed_faces = {
                geometry_by_id[tag_id].face_name for tag_id in accepted_ids
            }
            status = (
                f"Tags {len(accepted_ids)}/{len(detections)}/{len(raw_detections)}  "
                f"Faces {','.join(sorted(observed_faces)) if observed_faces else '--'}"
            )
            cv2.putText(
                image,
                status,
                (14, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                pose_text,
                (14, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                angle_text,
                (14, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            fps_now = time.monotonic()
            if fps_now - fps_started >= 0.5:
                detection_fps = (
                    detection_frames / detection_time if detection_time > 0 else 0.0
                )
                detection_frames = 0
                detection_time = 0.0
                fps_started = fps_now
            fps_text = f"Detect FPS {detection_fps:.1f}"
            text_width = cv2.getTextSize(
                fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )[0][0]
            cv2.putText(
                image,
                fps_text,
                (image.shape[1] - text_width - 12, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (80, 255, 80),
                2,
                cv2.LINE_AA,
            )

            if not args.headless:
                cube.draw_tag_pose_table(image, detections, geometry_by_id)
                cube_view = cube.render_cube_3d(
                    config,
                    filtered_rotation,
                    filtered_translation,
                    camera_matrix,
                    cube_size,
                    observed_faces,
                    pose_from_history=rotation is None or translation is None,
                )
                cv2.imshow("RealSense - AprilTag3 24 Tag Cube", image)
                cv2.imshow("Cube 3D Visualization", cube_view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            if args.max_frames and processed_frames >= args.max_frames:
                break
    except RuntimeError as exc:
        print(f"RealSense error: {exc}", file=sys.stderr)
        return 1
    finally:
        if started:
            pipeline.stop()
        cv2.destroyAllWindows()
    if processed_frames:
        print(
            f"Finished: frames={processed_frames}, "
            f"raw_detections={total_raw_detections}, "
            f"valid_detections={total_valid_detections}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
