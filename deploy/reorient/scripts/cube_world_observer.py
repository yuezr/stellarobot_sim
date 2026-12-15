#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""
Cube World Observer

Detects cube pose relative to world coordinate system defined by AprilTag.
Publishes pose via ZMQ for use by play_real.py.

Features:
- World frame defined by AprilTag ID 0
- Cube detection using ArUco 4x4 tags with dominant face strategy
- SO3 Kalman Filter for rotation smoothing
- ZMQ publishing on port 5555

Usage:
    python cube_world_observer.py --preview  # With visualization
    python cube_world_observer.py            # Headless mode

On startup, the world coordinate system is auto-sampled (100 frames by default),
then a fixed world frame is used. Press 'w' to resample the world frame.
"""
import sys
import os
import time
import json
import yaml
from itertools import permutations
from pathlib import Path
import numpy as np
import cv2
from ctypes import *
from scipy.spatial.transform import Rotation
from scipy.linalg import inv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)  # deploy/reorient
DEPLOY_REPO_ROOT = os.path.dirname(os.path.dirname(ROOT_DIR))  # worktree root
# Make deploy.reorient.* imports work when script is run directly.
sys.path.insert(0, DEPLOY_REPO_ROOT)

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

from deploy.reorient.lib.camera_config import (
    compute_fast_roi, load_camera_config, get_camera_matrix, get_dist_coeffs,
    setup_camera_roi, setup_camera_capture
)
from deploy.reorient.lib.config_loader import cube_port
from deploy.cube_detect.apriltag_cube_pose import (
    estimate_center,
    fuse_centers,
    load_yaml as load_apriltag_cube_calibration,
    solve_cube_orientation,
    validate_cube_axes,
)
from deploy.cube_detect.apriltag_cube_24_pose import (
    DEFAULT_FILTER_ALPHA as DEFAULT_24_FILTER_ALPHA,
    DEFAULT_MAX_REPROJECTION_ERROR_PX as DEFAULT_24_MAX_REPROJECTION_ERROR_PX,
    DEFAULT_ROTATION_OUTLIER_DEG as DEFAULT_24_ROTATION_OUTLIER_DEG,
    load_runtime_geometry as load_24_tag_runtime_geometry,
    roi_camera_matrix,
)
from deploy.cube_detect.detect_apriltag_cube_24_apriltag3 import (
    DEFAULT_COLOR_WEIGHT_FLOOR as DEFAULT_24_COLOR_WEIGHT_FLOOR,
    DEFAULT_MIN_COLOR_SCORE as DEFAULT_24_MIN_COLOR_SCORE,
    DEFAULT_MIN_DECISION_MARGIN as DEFAULT_24_MIN_DECISION_MARGIN,
    DEFAULT_MIN_TAG_SIDE_PX as DEFAULT_24_MIN_TAG_SIDE_PX,
    DEFAULT_QUIET_INNER_SCALE as DEFAULT_24_QUIET_INNER_SCALE,
    DEFAULT_QUIET_OUTER_SCALE as DEFAULT_24_QUIET_OUTER_SCALE,
    create_apriltag3_detector as create_24_tag_detector,
    detect_dual_channel as detect_24_tags_apriltag3,
    expected_colors_by_id as expected_24_colors_by_id,
    select_pose_detections as select_24_pose_detections,
    update_color_weighted_cube_pose as update_color_weighted_24_cube_pose,
)

try:
    from pupil_apriltags import Detector as AprilTagDetector
except ImportError:
    print("ERROR: pupil_apriltags not installed. Run: pip install pupil-apriltags")
    sys.exit(1)

import zmq

# Load camera config
_cam_cfg = load_camera_config()
K = get_camera_matrix(_cam_cfg)
DIST_COEFFS = get_dist_coeffs(_cam_cfg)

# Config files
OBSERVER_CONFIG_FILE = os.path.join(ROOT_DIR, "config", "observer.yaml")

from deploy.reorient.lib.cube_geom import (
    resolve_cube_config_path,
    DEFAULT_CUBE_CONFIG_FILE as CUBE_CONFIG_FILE,
)

# World origin = AprilTag ID 0 on the wrist.
WORLD_TAG_ID = 0
WORLD_TAG_SIZE = 0.096  # 96mm base AprilTag
WORLD_SAMPLE_FRAMES = 100  # Number of frames to sample for world frame averaging
APRILTAG_MIN_DECISION_MARGIN = 10.0
CALIBRATED_CUBE_MIN_DECISION_MARGIN = 20.0
# Require two consecutive non-parallel-face solutions before switching away
# from a history rotation. This rejects one-frame face reacquisition glitches
# while keeping the confirmed transition responsive.
CALIBRATED_TWO_FACE_CONFIRM_FRAMES = 2


def _resolve_expected_camera_fps(
    camera_backend: str,
    requested_fps: int | float,
    camera_config: dict,
) -> float:
    """Return the configured FPS target for observer diagnostics."""
    if camera_backend == "mvs":
        return float(
            camera_config.get("capture", {}).get("frame_rate", requested_fps)
        )
    return float(requested_fps)


def _format_fps_status(measured_fps: float, expected_fps: float) -> str:
    """Format the shared measured/expected FPS status prefix."""
    return f"FPS: {measured_fps:5.1f} | Expected FPS: {expected_fps:g}"

# AprilTag detector frame -> training/MuJoCo wrist-tag frame.  On the physical
# wrist tag, -Y points toward the fingers; the training frame expects -X.
# This right-handed remap includes both the detector-axis flip and that 90deg yaw.
WORLD_FRAME_CORRECTION = "-y -x -z"
# WORLD_FRAME_CORRECTION = "+x +z -y"  # Example: remap axes
# WORLD_FRAME_CORRECTION = np.array([[1,0,0], [0,0,1], [0,-1,0]])  # Same as above


def parse_axis_remap(remap_str):
    """Parse axis remapping string to rotation matrix.

    Args:
        remap_str: String like "+x +z -y" specifying how AprilTag axes map to new world axes
                   Format: "new_X new_Y new_Z" where each is ±x, ±y, or ±z

    Returns:
        3x3 rotation matrix R such that new_point = R @ apriltag_point
    """
    axis_map = {
        '+x': np.array([1, 0, 0]),
        '-x': np.array([-1, 0, 0]),
        '+y': np.array([0, 1, 0]),
        '-y': np.array([0, -1, 0]),
        '+z': np.array([0, 0, 1]),
        '-z': np.array([0, 0, -1]),
    }

    parts = remap_str.lower().split()
    if len(parts) != 3:
        raise ValueError(f"Axis remap must have 3 parts, got: {remap_str}")

    # Build rotation matrix: columns are where AprilTag axes go
    # But we want rows to be where new axes come from
    R = np.zeros((3, 3))
    for i, part in enumerate(parts):
        if part not in axis_map:
            raise ValueError(f"Invalid axis: {part}. Use +x,-x,+y,-y,+z,-z")
        R[i, :] = axis_map[part]

    # Verify it's a valid rotation (det = +1 for right-handed)
    det = np.linalg.det(R)
    if not np.isclose(abs(det), 1.0):
        raise ValueError(f"Invalid axis remap: axes not orthogonal (det={det:.3f})")
    if det < 0:
        raise ValueError(f"Invalid axis remap: forms left-handed system (det={det:.3f}). "
                        "Hint: flip one axis sign to make it right-handed.")

    return R

# No silent default — pass --cube to override config/cube_tags.json.

# Cube frame correction rotation matrix
# Corrects the difference between ArUco board coordinate system and MuJoCo mesh coordinate system
# Format: same as WORLD_FRAME_CORRECTION (matrix or axis remap string)
# Cube face axes already match the MuJoCo mesh; wrist-frame alignment happens above.
CUBE_FRAME_CORRECTION = None
# Example: if ArUco X,Y,Z maps to MuJoCo Y,Z,X: CUBE_FRAME_CORRECTION = "+y +z +x"

# Face colors (matching MuJoCo dex_cube)
FACE_COLORS = {
    'TOP':    ('Purple', (183, 67, 94)),   # BGR
    'BOTTOM': ('Blue',   (214, 134, 0)),
    'FRONT':  ('Red',    (31, 46, 193)),
    'BACK':   ('White',  (255, 255, 255)),
    'LEFT':   ('Green',  (66, 174, 0)),
    'RIGHT':  ('Yellow', (42, 238, 244)),
}


class CameraBackend:
    """Small frame-grabber abstraction for MVS, RealSense and OpenCV cameras."""

    def read(self) -> np.ndarray | None:
        raise NotImplementedError

    def switch_fast_roi(self, fast_roi: dict) -> bool:
        del fast_roi
        return False

    def close(self) -> None:
        pass


class MvsCameraBackend(CameraBackend):
    """Hikvision MVS camera backend, preserving the original implementation."""

    def __init__(self, cam_cfg: dict):
        _mvs_python_path = os.environ.get("MVS_PYTHON_PATH", "/opt/MVS/Samples/64/Python")
        if not os.path.isdir(os.path.join(_mvs_python_path, "MvImport")):
            raise RuntimeError(
                f"MvImport not found at {_mvs_python_path}/MvImport. "
                "Install Hikvision MVS SDK or use --camera-backend realsense/opencv."
            )
        sys.path.insert(0, _mvs_python_path)
        from MvImport.MvCameraControl_class import (  # noqa: PLC0415
            MV_ACCESS_Exclusive,
            MV_CC_DEVICE_INFO,
            MV_CC_DEVICE_INFO_LIST,
            MV_FRAME_OUT,
            MV_GIGE_DEVICE,
            MV_TRIGGER_MODE_OFF,
            MV_USB_DEVICE,
            PixelType_Gvsp_BayerGB8,
            MvCamera,
        )

        self._MvCamera = MvCamera
        self._MV_ACCESS_Exclusive = MV_ACCESS_Exclusive
        self._MV_TRIGGER_MODE_OFF = MV_TRIGGER_MODE_OFF
        self._PixelType_Gvsp_BayerGB8 = PixelType_Gvsp_BayerGB8
        self._MV_FRAME_OUT = MV_FRAME_OUT

        MvCamera.MV_CC_Initialize()
        device_list = MV_CC_DEVICE_INFO_LIST()
        MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, device_list)
        if device_list.nDeviceNum == 0:
            raise RuntimeError("No MVS camera found")

        self.cam = MvCamera()
        st_device = cast(device_list.pDeviceInfo[0], POINTER(MV_CC_DEVICE_INFO)).contents
        self.cam.MV_CC_CreateHandle(st_device)
        self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        self.cam.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_BayerGB8)
        setup_camera_capture(self.cam, cam_cfg)
        setup_camera_roi(self.cam, cam_cfg)
        self.cam.MV_CC_StartGrabbing()
        self.st_out_frame = MV_FRAME_OUT()

    def read(self) -> np.ndarray | None:
        ret = self.cam.MV_CC_GetImageBuffer(self.st_out_frame, 100)
        if ret != 0:
            return None
        try:
            height = self.st_out_frame.stFrameInfo.nHeight
            width = self.st_out_frame.stFrameInfo.nWidth
            data = string_at(
                self.st_out_frame.pBufAddr,
                self.st_out_frame.stFrameInfo.nFrameLen,
            )
            bayer = np.frombuffer(data, dtype=np.uint8).reshape(height, width)
            return cv2.cvtColor(bayer, cv2.COLOR_BayerGB2BGR)
        finally:
            self.cam.MV_CC_FreeImageBuffer(self.st_out_frame)

    def switch_fast_roi(self, fast_roi: dict) -> bool:
        self.cam.MV_CC_StopGrabbing()
        self.cam.MV_CC_SetIntValueEx("OffsetX", 0)
        self.cam.MV_CC_SetIntValueEx("OffsetY", 0)
        self.cam.MV_CC_SetIntValueEx("Width", fast_roi["width"])
        self.cam.MV_CC_SetIntValueEx("Height", fast_roi["height"])
        self.cam.MV_CC_SetIntValueEx("OffsetX", fast_roi["offset_x"])
        self.cam.MV_CC_SetIntValueEx("OffsetY", fast_roi["offset_y"])
        self.cam.MV_CC_StartGrabbing()
        return True

    def close(self) -> None:
        self.cam.MV_CC_StopGrabbing()
        self.cam.MV_CC_CloseDevice()
        self.cam.MV_CC_DestroyHandle()
        self._MvCamera.MV_CC_Finalize()


class OpenCVCameraBackend(CameraBackend):
    """Generic V4L2 backend, useful for RealSense color streams without librealsense."""

    def __init__(self, device: int, width: int, height: int, fps: int):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open V4L2 camera index {device}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"OpenCV camera ready: index={device}, requested={width}x{height}@{fps}")

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        self.cap.release()


def _disable_realsense_auto_exposure_priority(rs_module, profile) -> bool:
    """Keep RGB auto exposure from reducing the negotiated stream FPS."""
    color_sensor = profile.get_device().first_color_sensor()
    option = rs_module.option.auto_exposure_priority
    if not color_sensor.supports(option):
        return False
    color_sensor.set_option(option, 0.0)
    actual = float(color_sensor.get_option(option))
    if not np.isclose(actual, 0.0):
        raise RuntimeError(
            "RealSense RGB auto_exposure_priority readback must be 0 for "
            f"constant FPS, got {actual:g}."
        )
    return True


class RealSenseCameraBackend(CameraBackend):
    """Intel RealSense color-stream backend. Reads calibrated intrinsics live."""

    def __init__(self, width: int, height: int, fps: int):
        import pyrealsense2 as rs  # noqa: PLC0415

        self.rs = rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = self.pipeline.start(cfg)
        try:
            fixed_fps = _disable_realsense_auto_exposure_priority(rs, profile)
        except Exception:
            self.pipeline.stop()
            raise
        if fixed_fps:
            print(
                "RealSense RGB auto_exposure_priority=0 "
                "(auto exposure keeps constant FPS)"
            )
        else:
            print(
                "[WARN] RealSense RGB auto_exposure_priority is unsupported; "
                "auto exposure may reduce FPS"
            )
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_profile.get_intrinsics()
        _set_camera_intrinsics_from_values(
            fx=intr.fx,
            fy=intr.fy,
            cx=intr.ppx,
            cy=intr.ppy,
            coeffs=list(intr.coeffs[:5]),
        )
        print(
            "RealSense color camera ready: "
            f"{intr.width}x{intr.height}@{fps}, "
            f"fx={intr.fx:.2f}, fy={intr.fy:.2f}, cx={intr.ppx:.2f}, cy={intr.ppy:.2f}"
        )

    def read(self) -> np.ndarray | None:
        try:
            frames = self.pipeline.wait_for_frames(1000)
        except RuntimeError:
            return None
        color_frame = frames.get_color_frame()
        if not color_frame:
            return None
        return np.asanyarray(color_frame.get_data())

    def close(self) -> None:
        self.pipeline.stop()


def _set_camera_intrinsics_from_values(
    *, fx: float, fy: float, cx: float, cy: float, coeffs: list[float]
) -> None:
    global K, DIST_COEFFS
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    padded = list(coeffs) + [0.0] * (5 - len(coeffs))
    DIST_COEFFS = np.asarray(padded[:5], dtype=np.float64)


def create_camera_backend(
    backend: str,
    *,
    device: int,
    width: int,
    height: int,
    fps: int,
) -> CameraBackend:
    if backend == "mvs":
        return MvsCameraBackend(_cam_cfg)
    if backend == "opencv":
        return OpenCVCameraBackend(device=device, width=width, height=height, fps=fps)
    if backend == "realsense":
        return RealSenseCameraBackend(width=width, height=height, fps=fps)
    raise ValueError(f"Unsupported camera backend: {backend}")


def load_observer_config():
    """Load observer configuration from YAML file."""
    defaults = {
        'rotation_filter': {
            'process_noise': 0.1,
            'measurement_noise': 0.3,
        },
        'position_filter': {
            'alpha': 0.6,
        },
        'pnp': {
            'reproj_threshold': 10.0,
        },
        'preprocess': {
            'enable_clahe': True,
            'clahe_clip': 2.0,
            'clahe_tile': [8, 8],
        },
    }

    if os.path.exists(OBSERVER_CONFIG_FILE):
        try:
            with open(OBSERVER_CONFIG_FILE, 'r') as f:
                cfg = yaml.safe_load(f)
            # Merge with defaults
            for key in defaults:
                if key in cfg:
                    defaults[key].update(cfg[key])
            print(f"Loaded observer config from {OBSERVER_CONFIG_FILE}")
        except Exception as e:
            print(f"Warning: Failed to load observer config: {e}, using defaults")

    return defaults


class SO3KalmanFilter:
    """SO(3) rotation Kalman filter in tangent space."""

    def __init__(self, process_noise=0.01, measurement_noise=0.1):
        self.state = np.zeros(3)
        self.covariance = np.eye(3) * 0.1
        self.Q = np.eye(3) * process_noise
        self.R_noise = np.eye(3) * measurement_noise
        self.is_initialized = False
        self.reference_rot = np.eye(3)
        self.filtered_rot = np.eye(3)

    def _rotation_to_axis_angle(self, R):
        """Convert rotation matrix to axis-angle (more stable than logm near 180°)."""
        # Use Rodrigues formula for stability
        rvec, _ = cv2.Rodrigues(R)
        return rvec.flatten()

    def _axis_angle_to_rotation(self, rvec):
        """Convert axis-angle to rotation matrix."""
        R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
        return R

    def update(self, rotation_matrix):
        if not self.is_initialized:
            self.reference_rot = rotation_matrix.copy()
            self.filtered_rot = rotation_matrix.copy()
            self.is_initialized = True
            return rotation_matrix

        # Compute relative rotation
        R_relative = rotation_matrix @ self.reference_rot.T

        # Use axis-angle instead of logm for stability near 180°
        z_local = self._rotation_to_axis_angle(R_relative)

        # Kalman update
        self.covariance = self.covariance + self.Q
        S = self.covariance + self.R_noise
        K_gain = self.covariance @ inv(S)
        self.state = self.state + K_gain @ (z_local - self.state)
        self.covariance = (np.eye(3) - K_gain) @ self.covariance

        # Convert back to rotation matrix
        R_filtered_local = self._axis_angle_to_rotation(self.state)
        R_filtered_global = R_filtered_local @ self.reference_rot

        # Re-center reference when state gets too large
        if np.linalg.norm(self.state) > 1.5:
            self.reference_rot = R_filtered_global.copy()
            self.state = np.zeros(3)

        self.filtered_rot = R_filtered_global
        return self.filtered_rot

    def reset(self):
        self.state = np.zeros(3)
        self.covariance = np.eye(3) * 0.1
        self.is_initialized = False
        self.reference_rot = np.eye(3)


class VectorLowPassFilter:
    """Simple low-pass filter for position."""

    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.filtered_val = None

    def update(self, val):
        if self.filtered_val is None:
            self.filtered_val = val.copy()
            return self.filtered_val
        self.filtered_val = self.alpha * val + (1 - self.alpha) * self.filtered_val
        return self.filtered_val

    def reset(self):
        self.filtered_val = None


# Corner EMA filter alpha (1.0 = no smoothing, acts as per-ID state cache for reset)
CORNER_FILTER_ALPHA = 1.0


class CornerEMAFilter:
    """Per-marker-ID corner EMA filter.

    Maintains a dict {marker_id: (4,2) filtered corners}.
    Each frame, for every detected marker, the 4 corner positions are
    exponentially-smoothed with the previous frame's value.
    Markers not seen for >max_age frames are evicted.
    """

    def __init__(self, alpha=CORNER_FILTER_ALPHA, max_age=5):
        self.alpha = alpha
        self.max_age = max_age
        self._state = {}
        self._age = {}

    def update(self, corners, ids):
        """Filter corners in-place and return (filtered_corners, ids)."""
        if ids is None or len(ids) == 0:
            for mid in list(self._age):
                self._age[mid] += 1
                if self._age[mid] > self.max_age:
                    del self._state[mid]
                    del self._age[mid]
            return corners, ids

        seen = set()
        filtered = []
        for i, mid in enumerate(ids.flatten()):
            mid = int(mid)
            seen.add(mid)
            pts = corners[i].reshape(4, 2).astype(np.float32)
            if mid in self._state:
                pts = self.alpha * pts + (1 - self.alpha) * self._state[mid]
            self._state[mid] = pts.copy()
            self._age[mid] = 0
            filtered.append(pts.reshape(1, 4, 2).astype(np.float32))

        for mid in list(self._age):
            if mid not in seen:
                self._age[mid] += 1
                if self._age[mid] > self.max_age:
                    del self._state[mid]
                    del self._age[mid]

        return filtered, ids

    def reset(self):
        self._state.clear()
        self._age.clear()


# --- Buffer backlog detection constants ---
BACKLOG_LATENCY_S = 30.0e-3     # 30ms; headless grab ≈ 20ms (waiting for camera frame)
BACKLOG_COUNT = 5                # consecutive slow grabs before flush
BACKLOG_MAX_FLUSH = 20           # safety cap on flush loop


class CubeWorldObserver:
    """Detects cube pose relative to world coordinate system defined by AprilTag."""

    def __init__(self, visualize=False, zmq_port=5555,
                 process_noise=0.01, measurement_noise=1.0, alpha=0.3,
                 world_sample_frames=WORLD_SAMPLE_FRAMES,
                 cube_config_path: str | None = None,
                 camera_backend: str = "mvs",
                 camera_device: int = 0,
                 camera_width: int = 1280,
                 camera_height: int = 720,
                 camera_fps: int = 60,
                 world_tag_family: str = "tag36h11",
                 world_tag_id: int = WORLD_TAG_ID,
                 world_tag_size: float = WORLD_TAG_SIZE,
                 debug_image_port: int | None = None,
                 debug_image_every: int = 3,
                 solution_gate_deg: float = 0.0,
                 solution_gate_reset_after: int = 10,
                 debug_face_colors: bool = False,
                 auto_fast_roi: bool = False,
                 fast_roi_padding: int = 55,
                 cube_pose_method: str = "board-pnp",
                 cube_calibration_path: str | None = None,
                 cube_min_tag_side: float = DEFAULT_24_MIN_TAG_SIDE_PX,
                 cube_min_decision_margin: float = DEFAULT_24_MIN_DECISION_MARGIN,
                 cube_min_color_score: float = DEFAULT_24_MIN_COLOR_SCORE,
                 cube_color_weight_floor: float = DEFAULT_24_COLOR_WEIGHT_FLOOR,
                 cube_filter_alpha: float = DEFAULT_24_FILTER_ALPHA,
                 cube_max_reprojection_error: float = (
                     DEFAULT_24_MAX_REPROJECTION_ERROR_PX)):
        if cube_pose_method not in (
            "board-pnp",
            "calibrated-offsets",
            "calibrated-24",
        ):
            raise ValueError(
                f"Unsupported cube_pose_method {cube_pose_method!r}; expected "
                "'board-pnp', 'calibrated-offsets', or 'calibrated-24'."
            )
        self.visualize = visualize
        self._expected_fps = _resolve_expected_camera_fps(
            camera_backend, camera_fps, _cam_cfg
        )
        self._cube_config_path = cube_config_path or CUBE_CONFIG_FILE
        self._cube_pose_method = cube_pose_method
        self._cube_calibration_path = cube_calibration_path
        self._cube_calibration = None
        self._cube_24_detector = None
        self._cube_24_geometry = None
        if cube_min_tag_side <= 0.0:
            raise ValueError(
                "cube_min_tag_side must be positive, got "
                f"{cube_min_tag_side}."
            )
        if cube_min_decision_margin <= 0.0:
            raise ValueError(
                "cube_min_decision_margin must be positive, got "
                f"{cube_min_decision_margin}."
            )
        if not 0.0 <= cube_min_color_score <= 1.0:
            raise ValueError(
                "cube_min_color_score must be in [0, 1], got "
                f"{cube_min_color_score}."
            )
        if not 0.0 < cube_color_weight_floor <= 1.0:
            raise ValueError(
                "cube_color_weight_floor must be in (0, 1], got "
                f"{cube_color_weight_floor}."
            )
        if not 0.0 < cube_filter_alpha <= 1.0:
            raise ValueError(
                "cube_filter_alpha must be in (0, 1], got "
                f"{cube_filter_alpha}."
            )
        if cube_max_reprojection_error <= 0.0:
            raise ValueError(
                "cube_max_reprojection_error must be positive, got "
                f"{cube_max_reprojection_error}."
            )
        self._cube_24_min_tag_side = float(cube_min_tag_side)
        self._cube_24_min_decision_margin = float(cube_min_decision_margin)
        self._cube_24_min_color_score = float(cube_min_color_score)
        self._cube_24_color_weight_floor = float(cube_color_weight_floor)
        self._cube_24_filter_alpha = float(cube_filter_alpha)
        self._cube_24_max_reprojection_error = float(
            cube_max_reprojection_error
        )
        self._cube_24_filtered_rotation = None
        self._cube_24_filtered_translation = None
        self._cube_24_camera_matrix = None
        self._last_cube_apriltag_detections = []
        self.world_tag_family = world_tag_family
        self.world_tag_id = int(world_tag_id)
        self.world_tag_size = float(world_tag_size)

        # Initialize camera
        print("Initializing camera...")
        self.camera = create_camera_backend(
            camera_backend,
            device=camera_device,
            width=camera_width,
            height=camera_height,
            fps=camera_fps,
        )
        print(f"Camera ready! backend={camera_backend}")

        # AprilTag detector for world frame
        self.apriltag_detector = AprilTagDetector(
            families=self.world_tag_family, nthreads=4, quad_decimate=1.0,
            quad_sigma=0.0, decode_sharpening=0.25,
        )
        print(
            f"World tag: family={self.world_tag_family}, "
            f"id={self.world_tag_id}, size={self.world_tag_size*1000:.1f}mm"
        )

        # ArUco detector for cube
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        # Support both old and new OpenCV API
        if hasattr(cv2.aruco, 'DetectorParameters_create'):
            # Old API (OpenCV < 4.7)
            self.aruco_params = cv2.aruco.DetectorParameters_create()
            self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.aruco_detector = None  # Use old-style detectMarkers
        else:
            # New API (OpenCV >= 4.7)
            aruco_params = cv2.aruco.DetectorParameters()
            aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.aruco_detector = cv2.aruco.ArucoDetector(self.aruco_dict, aruco_params)

        # Load cube config and build board
        self._load_config()
        if self._cube_pose_method == "calibrated-offsets":
            self._load_calibrated_cube_pose_config()
        elif self._cube_pose_method == "calibrated-24":
            self._load_calibrated_24_cube_pose_config()
        self._warn_if_world_tag_overlaps_cube_tags()
        self._build_aruco_board()

        # Filters
        self.filter_R = SO3KalmanFilter(process_noise=process_noise, measurement_noise=measurement_noise)
        self.filter_t = VectorLowPassFilter(alpha=alpha)

        # ZMQ publisher
        self.zmq_context = zmq.Context()
        self.zmq_socket = self.zmq_context.socket(zmq.PUB)
        self.zmq_socket.bind(f"tcp://*:{zmq_port}")
        print(f"ZMQ publisher on port {zmq_port}")

        # Optional debug JPEG republisher (autoresearch deploy tooling).
        # Default off; PUB fan-out is invisible to the pose consumers.
        self._debug_image_every = max(1, int(debug_image_every))
        self._debug_img_socket = None
        if debug_image_port is not None:
            self._debug_img_socket = self.zmq_context.socket(zmq.PUB)
            self._debug_img_socket.bind(f"tcp://*:{debug_image_port}")
            print(
                f"Debug image publisher on port {debug_image_port} "
                f"(every {self._debug_image_every} frames)"
            )

        # State
        self.world_pose = None
        self.frame_count = 0
        self.last_print_time = 0
        self.last_frame_count = 0
        self._display_fps = 0.0
        self.filt_R = np.eye(3)
        self.filt_t = np.zeros(3)
        self.prev_quat = None  # For quaternion sign continuity
        self._R_cube_world = None  # Cube rotation in world frame (for visualization)
        self._t_cube_world = None  # Cube position in world frame (for visualization)
        self._dominant_face = None  # Currently visible face

        # World frame sampling state
        self._world_samples_R = []  # Collected rotation samples
        self._world_samples_t = []  # Collected translation samples
        self._world_tag_image_corners = None
        self._world_fixed = False   # Whether world frame is fixed
        self._world_sample_target = world_sample_frames  # Target sample count

        # --- New observer state for IPPE+ITERATIVE migration ---
        _cfg = load_observer_config()
        self._reproj_threshold = float(_cfg['pnp']['reproj_threshold'])

        self._enable_clahe = bool(_cfg['preprocess']['enable_clahe'])
        _clip = float(_cfg['preprocess']['clahe_clip'])
        _tile = tuple(int(x) for x in _cfg['preprocess']['clahe_tile'])
        self._clahe = cv2.createCLAHE(clipLimit=_clip, tileGridSize=_tile) if self._enable_clahe else None

        self.corner_filter = CornerEMAFilter(alpha=CORNER_FILTER_ALPHA)

        # IPPE disambiguation state
        self._ippe_locked_idx = 0
        self._lost_frames = 0
        self._prev_dominant_face = None
        self._active_faces = set()
        self._reproj_err = 0.0
        self._last_repeated_match = None
        self._calibrated_last_rotation = None
        self._calibrated_orientation_from_history = False
        self._calibrated_two_face_streak = 0

        # Backlog detection state
        self._grab_slow_count = 0

        # Physical solution gate (autoresearch; default off). Rejects
        # per-frame PnP solution flips beyond a physically-possible rotation.
        self._solution_gate_rad = float(np.deg2rad(solution_gate_deg))
        self._solution_gate_reset_after = int(solution_gate_reset_after)
        self._gate_rejects = 0
        if solution_gate_deg > 0:
            print(
                f"Solution gate: reject >{solution_gate_deg:.1f}°/frame jumps "
                f"(release after {self._solution_gate_reset_after} rejects)"
            )

        # Face-color preview mask (autoresearch debug; default off)
        self._debug_face_colors = bool(debug_face_colors)

        # Optional per-run fast ROI derived from cube tags observed while the
        # world frame is sampled. Keep the YAML value as a no-detection fallback.
        if fast_roi_padding < 0:
            raise ValueError(
                f"fast_roi_padding must be non-negative, got {fast_roi_padding}."
            )
        self._auto_fast_roi = bool(auto_fast_roi)
        self._fast_roi_padding = int(fast_roi_padding)
        configured_fast_roi = _cam_cfg.get('fast_roi')
        self._configured_fast_roi = (
            dict(configured_fast_roi) if configured_fast_roi is not None else None
        )
        self._auto_roi_bounds = []
        self._auto_roi_frame_size = None

    def _load_config(self):
        """Load cube configuration from file.

        Raises:
            FileNotFoundError: if the cube_tags*.json path does not exist —
                cube geometry must be specified explicitly (no silent defaults).
            KeyError: if the JSON is missing required cube_size/tag_size keys.
        """
        self._tag_map = None
        self._face_axes_cfg = None
        self._face_id_map = None
        self._face_id_layout = None
        self._position_rotations = {'TL': 0, 'TR': 90, 'BR': 180, 'BL': 270}
        self._repeated_face_obj_points = None
        self._cube_marker_family = 'aruco_4x4_50'
        self._apriltag_corner_order = 'pupil_to_aruco'
        self.cube_apriltag_detector = None
        self._face_rotations = {'TOP': 0, 'BOTTOM': 0, 'FRONT': 0, 'BACK': 0, 'LEFT': 0, 'RIGHT': 0}

        if not os.path.exists(self._cube_config_path):
            raise FileNotFoundError(
                f"cube tags JSON not found: {self._cube_config_path}. "
                "Specify with --cube (e.g. --cube 36 / --cube 40_5 / default 54mm)."
            )

        try:
            with open(self._cube_config_path, 'r') as f:
                cfg = json.load(f)
            # Required: cube_size + tag_size + tag_center_offset. No silent defaults.
            try:
                self._cube_size = float(cfg['cube_size'])
                self._tag_size = float(cfg['tag_size'])
                self._tag_offset = float(cfg['tag_center_offset'])
            except KeyError as e:
                raise KeyError(
                    f"{self._cube_config_path} is missing required key {e}; "
                    "cube_size, tag_size and tag_center_offset are not allowed to be defaulted."
                ) from None
            self._cube_marker_family = cfg.get('marker_family', 'aruco_4x4_50')
            self._apriltag_corner_order = cfg.get('apriltag_corner_order', 'pupil_to_aruco')
            faces_cfg = cfg.get('faces_config', {})
            self._tag_map = {face: {int(k): v for k, v in tags.items()} for face, tags in faces_cfg.items()}
            face_ids_cfg = cfg.get('face_ids', {})
            if face_ids_cfg:
                self._face_id_map = {face: int(tid) for face, tid in face_ids_cfg.items()}
                self._face_id_layout = cfg.get('layout', 'face_id_rotation_2x2')
                self._position_rotations = {
                    pos: int(rot)
                    for pos, rot in cfg.get('position_rotations', self._position_rotations).items()
                }
            self._face_axes_cfg = cfg.get('face_axes', None)
            for face, rot in cfg.get('face_rotations', {}).items():
                self._face_rotations[face] = rot
            print(f"Loaded cube config from {self._cube_config_path}")
            print(f"  cube_size={self._cube_size*1000:.1f}mm  "
                  f"tag_size={self._tag_size*1000:.2f}mm  "
                  f"tag_center_offset={self._tag_offset*1000:.2f}mm")
            print(f"  marker_family={self._cube_marker_family}")
            if self._face_id_map:
                print("  layout=face_id_rotation_2x2 "
                      f"face_ids={self._face_id_map} "
                      f"position_rotations={self._position_rotations}")
        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse config JSON: {e}")

        # Build tag to face mapping
        self._tag_to_face = {}
        if self._face_id_map:
            for face, tid in self._face_id_map.items():
                if tid in self._tag_to_face:
                    raise ValueError(
                        f"face_ids must be unique; marker ID {tid} is assigned "
                        f"to both {self._tag_to_face[tid]} and {face}."
                    )
                self._tag_to_face[tid] = face
        elif self._tag_map:
            for face, tags in self._tag_map.items():
                for tid in tags.keys():
                    self._tag_to_face[tid] = face

        if self._cube_marker_family.startswith('tag'):
            self.cube_apriltag_detector = AprilTagDetector(
                families=self._cube_marker_family, nthreads=4, quad_decimate=1.0,
                quad_sigma=0.0, decode_sharpening=0.25,
            )
        elif self._cube_marker_family != 'aruco_4x4_50':
            raise ValueError(
                f"Unsupported cube marker_family {self._cube_marker_family!r}; "
                "expected 'aruco_4x4_50' or an AprilTag family such as 'tag16h5'."
            )

    def _load_calibrated_cube_pose_config(self):
        """Load calibrated tag offsets and validate the project cube frame."""
        if self.cube_apriltag_detector is None:
            raise ValueError(
                "calibrated-offsets requires an AprilTag cube marker_family, got "
                f"{self._cube_marker_family!r}."
            )
        if self._cube_calibration_path is None:
            raise ValueError(
                "cube_calibration_path is required when cube_pose_method is "
                "'calibrated-offsets'."
            )
        if not self._face_id_map or not self._face_axes_cfg:
            raise ValueError(
                "calibrated-offsets requires face_ids and face_axes in the cube JSON."
            )

        calibration = load_apriltag_cube_calibration(
            Path(self._cube_calibration_path)
        )
        if calibration["family"] != self._cube_marker_family:
            raise ValueError(
                f"Cube calibration family {calibration['family']!r} does not match "
                f"project marker_family {self._cube_marker_family!r}."
            )

        project_axes_by_id = {
            int(self._face_id_map[face_name]): np.asarray(axes["center"], dtype=float)
            for face_name, axes in self._face_axes_cfg.items()
        }
        validate_cube_axes(calibration, project_axes_by_id)
        calibrated_ids = {
            face_id
            for face_id, face_data in calibration["faces"].items()
            if face_data.get("calibrated", False)
        }
        if len(calibrated_ids) < 2:
            raise ValueError(
                "calibrated-offsets requires at least two calibrated cube faces, "
                f"got {sorted(calibrated_ids)}."
            )
        calibrated_axes = [
            np.asarray(calibration["faces"][face_id]["cube_axis"], dtype=float)
            for face_id in calibrated_ids
        ]
        has_nonparallel_pair = any(
            abs(float(np.dot(calibrated_axes[i], calibrated_axes[j]))) < 1e-4
            for i in range(len(calibrated_axes))
            for j in range(i + 1, len(calibrated_axes))
        )
        if not has_nonparallel_pair:
            raise ValueError(
                "calibrated-offsets requires two non-parallel calibrated cube faces, "
                f"got {sorted(calibrated_ids)}."
            )

        self._cube_calibration = calibration
        self._cube_size = float(calibration["cube_size_m"])
        self._tag_size = float(calibration["tag_size_m"])
        print(
            "[INFO]: Calibrated cube pose: "
            f"file={self._cube_calibration_path}, "
            f"tag_size={self._tag_size*1000:.2f}mm, "
            f"cube_size={self._cube_size*1000:.1f}mm, "
            f"faces={sorted(calibrated_ids)}"
        )

    def _load_calibrated_24_cube_pose_config(self):
        """Load complete 24-tag geometry using the standalone pose convention."""
        if self._cube_calibration_path is None:
            raise ValueError(
                "cube_calibration_path is required when cube_pose_method is "
                "'calibrated-24'."
            )
        if not self._face_axes_cfg:
            raise ValueError(
                "calibrated-24 requires face_axes in the project cube JSON."
            )

        project_face_axes = {
            face_name: axes["center"]
            for face_name, axes in self._face_axes_cfg.items()
        }
        calibration, geometry, tag_to_face = load_24_tag_runtime_geometry(
            Path(self._cube_calibration_path), project_face_axes
        )
        if calibration["family"] != self._cube_marker_family:
            raise ValueError(
                f"Cube calibration family {calibration['family']!r} does not match "
                f"project marker_family {self._cube_marker_family!r}."
            )

        self._cube_24_detector = create_24_tag_detector(calibration["family"])
        self._cube_24_geometry = geometry
        self._cube_24_calibrated_ids = set(geometry)
        self._cube_calibration = calibration
        self._cube_24_expected_colors = expected_24_colors_by_id(calibration)
        self._tag_to_face = tag_to_face
        self._cube_size = float(calibration["cube_size_m"])
        self._tag_size = float(calibration["tag_size_m"])
        self._cube_24_translation_outlier = self._cube_size * 0.35
        print(
            "[INFO]: Calibrated 24-tag cube pose: "
            f"file={self._cube_calibration_path}, "
            f"family={calibration['family']}, "
            f"tag_size={self._tag_size*1000:.2f}mm, "
            f"cube_size={self._cube_size*1000:.1f}mm, tags=24, "
            "detector=native-apriltag3, channels=gray+value, "
            f"min_side={self._cube_24_min_tag_side:g}px, "
            f"min_decision={self._cube_24_min_decision_margin:g}, "
            f"min_color={self._cube_24_min_color_score:g}, "
            f"color_weight_floor={self._cube_24_color_weight_floor:g}, "
            f"filter_alpha={self._cube_24_filter_alpha:g}, "
            f"max_reproj={self._cube_24_max_reprojection_error:g}px"
        )

    @staticmethod
    def _rotate_marker_corners(corners, rotation):
        n = (int(rotation) // 90) % 4
        if n == 0:
            return np.asarray(corners, dtype=np.float32)
        corners = np.asarray(corners, dtype=np.float32)
        if n == 1:
            return np.array([corners[3], corners[0], corners[1], corners[2]], dtype=np.float32)
        if n == 2:
            return np.array([corners[2], corners[3], corners[0], corners[1]], dtype=np.float32)
        return np.array([corners[1], corners[2], corners[3], corners[0]], dtype=np.float32)

    def _build_aruco_board(self):
        """Build ArUco Board with all cube tags' 3D positions."""
        half = self._cube_size / 2
        ht = self._tag_size / 2
        off = self._tag_offset

        def rotate_corners(corners, rotation):
            return self._rotate_marker_corners(corners, rotation)

        def face_tags(face_center, u_axis, v_axis, rotation=0):
            tags = {}
            for pos, center in [('T', face_center + off * v_axis), ('B', face_center - off * v_axis),
                               ('L', face_center - off * u_axis), ('R', face_center + off * u_axis)]:
                corners = np.array([
                    center - ht * u_axis + ht * v_axis, center + ht * u_axis + ht * v_axis,
                    center + ht * u_axis - ht * v_axis, center - ht * u_axis - ht * v_axis,
                ], dtype=np.float32)
                tags[pos] = rotate_corners(corners, rotation)
            return tags

        def face_tags_2x2(face_center, u_axis, v_axis, face_rotation=0):
            tags = {}
            position_centers = {
                'TL': face_center - off * u_axis + off * v_axis,
                'TR': face_center + off * u_axis + off * v_axis,
                'BR': face_center + off * u_axis - off * v_axis,
                'BL': face_center - off * u_axis - off * v_axis,
            }
            for pos, center in position_centers.items():
                corners = np.array([
                    center - ht * u_axis + ht * v_axis, center + ht * u_axis + ht * v_axis,
                    center + ht * u_axis - ht * v_axis, center - ht * u_axis - ht * v_axis,
                ], dtype=np.float32)
                tags[pos] = rotate_corners(corners, face_rotation)
            return tags

        if self._face_axes_cfg:
            faces = {name: (np.array(axes['center'], dtype=np.float64) * half,
                           np.array(axes['u'], dtype=np.float64),
                           np.array(axes['v'], dtype=np.float64))
                    for name, axes in self._face_axes_cfg.items()}
        else:
            X, Y, Z = np.array([1,0,0]), np.array([0,1,0]), np.array([0,0,1])
            faces = {'TOP': (half*Z, X, Y), 'BOTTOM': (-half*Z, X, -Y), 'FRONT': (-half*Y, X, Z),
                    'BACK': (half*Y, -X, Z), 'LEFT': (-half*X, -Y, Z), 'RIGHT': (half*X, Y, Z)}

        if self._face_id_map:
            if self._face_id_layout != 'face_id_rotation_2x2':
                raise ValueError(
                    f"Unsupported face_id layout {self._face_id_layout!r}; "
                    "expected 'face_id_rotation_2x2'."
                )
            self._repeated_face_obj_points = {}
            for face_name, (center, u, v) in faces.items():
                if face_name not in self._face_id_map:
                    raise KeyError(f"face_ids is missing required face {face_name!r}")
                self._repeated_face_obj_points[face_name] = face_tags_2x2(
                    center, u, v, self._face_rotations.get(face_name, 0)
                )
            self.cube_board = None
            print("ArUco Board: repeated face IDs (6 IDs x 4 rotated positions)")
            return

        tag_map = self._tag_map or {
            'TOP': {0:'L',1:'B',2:'T',3:'R'}, 'BOTTOM': {8:'R',9:'T',10:'B',11:'L'},
            'FRONT': {16:'R',17:'T',18:'B',19:'L'}, 'BACK': {20:'B',21:'R',22:'L',23:'T'},
            'LEFT': {4:'R',5:'T',6:'B',7:'L'}, 'RIGHT': {12:'B',13:'R',14:'L',15:'T'},
        }

        board_corners, board_ids = [], []
        for face_name, (center, u, v) in faces.items():
            tags = face_tags(center, u, v, self._face_rotations.get(face_name, 0))
            for tid, pos in tag_map[face_name].items():
                board_corners.append(tags[pos])
                board_ids.append([tid])

        sorted_idx = np.argsort([b[0] for b in board_ids])
        board_corners = [board_corners[i] for i in sorted_idx]
        board_ids = np.array([board_ids[i] for i in sorted_idx], dtype=np.int32)

        # Support both old and new OpenCV API
        if hasattr(cv2.aruco, 'Board_create'):
            # Old API (OpenCV < 4.7)
            self.cube_board = cv2.aruco.Board_create(board_corners, self.aruco_dict, board_ids)
        else:
            # New API (OpenCV >= 4.7)
            self.cube_board = cv2.aruco.Board(board_corners, self.aruco_dict, board_ids)
        print(f"ArUco Board: {len(board_ids)} tags")

    def _match_image_points(self, corners, ids):
        """Match detected corners/ids to board - compatibility wrapper for old/new API."""
        if self._repeated_face_obj_points is not None:
            return self._match_repeated_face_points(corners, ids)

        if hasattr(self.cube_board, 'matchImagePoints'):
            # New API (OpenCV >= 4.7)
            return self.cube_board.matchImagePoints(corners, ids)
        else:
            # Old API (OpenCV < 4.7) - manually match
            obj_pts = []
            img_pts = []
            if ids is None or len(ids) == 0:
                return None, None

            board_ids_flat = self.cube_board.ids.flatten()
            for i, marker_id in enumerate(ids.flatten()):
                # Find this marker in the board
                board_idx = np.where(board_ids_flat == marker_id)[0]
                if len(board_idx) > 0:
                    board_idx = board_idx[0]
                    # Add all 4 corners of this marker
                    obj_pts.extend(self.cube_board.objPoints[board_idx])
                    img_pts.extend(corners[i][0])

            if len(obj_pts) == 0:
                return None, None

            return np.array(obj_pts, dtype=np.float32), np.array(img_pts, dtype=np.float32)

    def _match_repeated_face_points(self, corners, ids):
        """Match repeated face-ID markers to 2x2 face positions.

        In this layout marker ID identifies the cube face. The four markers on
        that face share the same ID, and their printed rotations encode
        TL/TR/BR/BL. The configured clockwise print rotation is the inverse of
        the object-corner permutation used by PnP. Enumerate only the possible
        positions while preserving that fixed physical mapping.
        """
        if ids is None or len(ids) == 0:
            return None, None

        faces = {self._tag_to_face.get(int(tid)) for tid in ids.flatten()}
        faces.discard(None)
        if len(faces) != 1:
            return None, None
        face = next(iter(faces))

        face_obj_points = self._repeated_face_obj_points[face]
        positions = tuple(face_obj_points.keys())
        detected_count = len(corners)
        if detected_count > len(positions):
            return None, None
        if detected_count == 1 and (
                not self.filter_R.is_initialized or self._lost_frames > 0):
            self._last_repeated_match = {
                'face': face,
                'detected': detected_count,
                'assignment': None,
                'rotation_sense': -1,
                'global_offset': 0,
                'reproj_err': None,
                'score': None,
                'reason': 'single_marker_without_lock',
            }
            return None, None

        img_pts = np.array(
            [pt for marker_corners in corners for pt in marker_corners[0]],
            dtype=np.float32,
        )

        best_score = None
        best_obj_pts = None
        best_debug = None
        rotated_face_obj_points = {
            pos: self._rotate_marker_corners(
                face_obj_points[pos],
                -int(self._position_rotations.get(pos, 0)),
            )
            for pos in positions
        }

        for assignment in permutations(positions, detected_count):
            obj_pts = np.array(
                [pt for pos in assignment for pt in rotated_face_obj_points[pos]],
                dtype=np.float32,
            )
            ok, rvec, tvec = self._solve_assignment_for_score(obj_pts, img_pts)
            if not ok:
                continue
            reproj_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, DIST_COEFFS)
            reproj_err = float(np.mean(np.linalg.norm(
                img_pts.reshape(-1, 2) - reproj_pts.reshape(-1, 2), axis=1)))

            continuity = 0.0
            if self.filter_R.is_initialized:
                R_i, _ = cv2.Rodrigues(rvec)
                rot_diff = cv2.Rodrigues(self.filt_R.T @ R_i)[0]
                continuity += float(np.linalg.norm(rot_diff)) * 0.25
                continuity += float(np.linalg.norm(self.filt_t - tvec.flatten())) * 5.0
            score = reproj_err + continuity
            if best_score is None or score < best_score:
                best_score = score
                best_obj_pts = obj_pts
                best_debug = {
                    'face': face,
                    'detected': detected_count,
                    'assignment': assignment,
                    'rotation_sense': -1,
                    'global_offset': 0,
                    'reproj_err': reproj_err,
                    'score': score,
                    'reason': None,
                }

        if best_obj_pts is None:
            self._last_repeated_match = {
                'face': face,
                'detected': detected_count,
                'assignment': None,
                'rotation_sense': None,
                'global_offset': None,
                'reproj_err': None,
                'score': None,
            }
            return None, None
        self._last_repeated_match = best_debug
        return best_obj_pts, img_pts

    def _solve_assignment_for_score(self, obj_pts, img_pts):
        """Solve a candidate repeated-ID assignment for reprojection scoring."""
        try:
            n_sol, rvecs_ippe, tvecs_ippe, reproj_errors = cv2.solvePnPGeneric(
                obj_pts, img_pts, K, DIST_COEFFS, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return False, None, None

        if n_sol == 0:
            return False, None, None

        best_idx = int(np.argmin([err.item() for err in reproj_errors]))
        pick_rvec, pick_tvec = rvecs_ippe[best_idx], tvecs_ippe[best_idx]
        success, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, K, DIST_COEFFS,
            rvec=pick_rvec.copy(), tvec=pick_tvec.copy(),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        return success, rvec, tvec

    def _detect_cube_markers(self, gray_roi, roi_offset=(0, 0), bgr_roi=None):
        """Detect cube markers using the configured marker family."""
        self._last_cube_apriltag_detections = []
        if getattr(self, "_cube_pose_method", "board-pnp") == "calibrated-24":
            if self._cube_24_detector is None or self._cube_24_geometry is None:
                raise RuntimeError("calibrated-24 runtime geometry is not initialized.")
            camera_matrix = roi_camera_matrix(K, roi_offset)
            self._cube_24_camera_matrix = camera_matrix
            detection_image = (
                cv2.cvtColor(gray_roi, cv2.COLOR_GRAY2BGR)
                if bgr_roi is None
                else bgr_roi
            )
            raw_detections = detect_24_tags_apriltag3(
                detection_image,
                self._cube_24_detector,
                self._cube_24_expected_colors,
                quiet_inner_scale=DEFAULT_24_QUIET_INNER_SCALE,
                quiet_outer_scale=DEFAULT_24_QUIET_OUTER_SCALE,
            )
            pose_detections = select_24_pose_detections(
                raw_detections,
                self._cube_24_calibrated_ids,
                camera_matrix,
                self._tag_size,
                min_tag_side=self._cube_24_min_tag_side,
                min_decision_margin=self._cube_24_min_decision_margin,
                min_color_score=self._cube_24_min_color_score,
                max_reprojection_error=self._cube_24_max_reprojection_error,
            )
            corners = []
            ids = []
            for detection in pose_detections:
                corners.append(
                    np.asarray(detection.corners, dtype=np.float32).reshape(1, 4, 2)
                )
                ids.append([int(detection.tag_id)])
                self._last_cube_apriltag_detections.append(detection)
            if not ids:
                return [], None
            return corners, np.asarray(ids, dtype=np.int32)

        if self.cube_apriltag_detector is not None:
            estimate_pose = (
                getattr(self, "_cube_pose_method", "board-pnp")
                == "calibrated-offsets"
            )
            detect_kwargs = {"estimate_tag_pose": estimate_pose}
            if estimate_pose:
                offset_x, offset_y = roi_offset
                detect_kwargs.update(
                    camera_params=(
                        K[0, 0], K[1, 1],
                        K[0, 2] - offset_x, K[1, 2] - offset_y,
                    ),
                    tag_size=self._tag_size,
                )
            results = self.cube_apriltag_detector.detect(
                gray_roi, **detect_kwargs,
            )
            if not results:
                return [], None

            corners = []
            ids = []
            min_margin = (
                CALIBRATED_CUBE_MIN_DECISION_MARGIN
                if estimate_pose
                else APRILTAG_MIN_DECISION_MARGIN
            )
            for result in results:
                if (
                    result.hamming != 0
                    or result.decision_margin < min_margin
                ):
                    continue
                pts = np.asarray(result.corners, dtype=np.float32)
                if self._apriltag_corner_order == 'pupil_to_aruco':
                    # pupil_apriltags exposes corners in AprilTag order
                    # (lower-left, lower-right, upper-right, upper-left).
                    # The rest of this observer expects OpenCV ArUco order:
                    # upper-left, upper-right, lower-right, lower-left.
                    pts = pts[[3, 2, 1, 0]]
                elif self._apriltag_corner_order != 'as_is':
                    raise ValueError(
                        f"Unsupported apriltag_corner_order "
                        f"{self._apriltag_corner_order!r}; expected "
                        "'pupil_to_aruco' or 'as_is'."
                    )
                corners.append(pts.reshape(1, 4, 2))
                ids.append([int(result.tag_id)])
                self._last_cube_apriltag_detections.append(result)
            if not ids:
                return [], None
            return corners, np.asarray(ids, dtype=np.int32)

        if self.aruco_detector is None:
            return cv2.aruco.detectMarkers(
                gray_roi, self.aruco_dict, parameters=self.aruco_params,
            )[:2]
        return self.aruco_detector.detectMarkers(gray_roi)[:2]

    def _filter_cached_apriltag_detections(self, keep):
        """Apply one image-detection mask to the aligned pose cache."""
        cached = self._last_cube_apriltag_detections
        if len(cached) != len(keep):
            return
        self._last_cube_apriltag_detections = [
            detection
            for detection, accepted in zip(cached, keep, strict=True)
            if accepted
        ]

    def _warn_if_world_tag_overlaps_cube_tags(self):
        if (
            self._cube_marker_family.startswith("tag")
            and self._cube_marker_family == self.world_tag_family
            and self.world_tag_id in self._tag_to_face
        ):
            print(
                f"[WARN] world tag {self.world_tag_family}-{self.world_tag_id} "
                "overlaps a cube face ID. This setup is supported by area "
                "gating, but a unique base tag ID is more robust."
            )

    @staticmethod
    def _tag_area(corners) -> float:
        pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        return float(cv2.contourArea(pts))

    def _filter_world_tag_from_cube_detections(self, corners, ids):
        """Drop the large base tag if it shares family/id with a cube tag.

        Current hardware uses a 96mm base tag and smaller cube tags. When both
        are tag16h5-1, remove the fixed image-space world-tag match first, then
        retain the area-ratio gate as a fallback.
        """
        if ids is None or len(ids) == 0:
            return corners, ids
        if not self._cube_marker_family.startswith("tag"):
            return corners, ids
        if self._cube_marker_family != self.world_tag_family:
            return corners, ids

        flat_ids = ids.flatten()
        candidate_indices = [
            i for i, tag_id in enumerate(flat_ids) if int(tag_id) == self.world_tag_id
        ]
        if not candidate_indices:
            return corners, ids

        areas = np.asarray([self._tag_area(c) for c in corners], dtype=np.float64)
        world_corners = getattr(self, "_world_tag_image_corners", None)
        if world_corners is not None:
            world_points = np.asarray(world_corners, dtype=np.float64).reshape(4, 2)
            world_bounds = (
                world_points[:, 0].min(),
                world_points[:, 1].min(),
                world_points[:, 0].max(),
                world_points[:, 1].max(),
            )
            keep = np.ones(len(corners), dtype=bool)
            for index in candidate_indices:
                marker_points = np.asarray(
                    corners[index], dtype=np.float64
                ).reshape(4, 2)
                marker_bounds = (
                    marker_points[:, 0].min(),
                    marker_points[:, 1].min(),
                    marker_points[:, 0].max(),
                    marker_points[:, 1].max(),
                )
                intersection_width = max(
                    0.0,
                    min(marker_bounds[2], world_bounds[2])
                    - max(marker_bounds[0], world_bounds[0]),
                )
                intersection_height = max(
                    0.0,
                    min(marker_bounds[3], world_bounds[3])
                    - max(marker_bounds[1], world_bounds[1]),
                )
                marker_bounds_area = max(
                    1.0,
                    (marker_bounds[2] - marker_bounds[0])
                    * (marker_bounds[3] - marker_bounds[1]),
                )
                if (
                    intersection_width * intersection_height
                    >= 0.5 * marker_bounds_area
                ):
                    keep[index] = False
            if not np.all(keep):
                self._filter_cached_apriltag_detections(keep)
                corners = [corner for i, corner in enumerate(corners) if keep[i]]
                ids = ids[keep]
                if len(ids) == 0:
                    return corners, ids
                flat_ids = ids.flatten()
                candidate_indices = [
                    i
                    for i, tag_id in enumerate(flat_ids)
                    if int(tag_id) == self.world_tag_id
                ]
                if not candidate_indices:
                    return corners, ids
                areas = areas[keep]

        reference = areas[flat_ids != self.world_tag_id]
        if reference.size == 0 and len(candidate_indices) > 1:
            reference = np.delete(areas[candidate_indices], np.argmax(areas[candidate_indices]))
        if reference.size == 0:
            return corners, ids

        max_idx = max(candidate_indices, key=lambda i: areas[i])
        # 96mm vs cube tags is a large area ratio at similar depth. A 6x gate leaves room
        # for perspective and depth differences while avoiding removal of a
        # normal cube tag when the base tag is not in view.
        if areas[max_idx] <= 6.0 * float(np.median(reference)):
            return corners, ids

        keep = np.ones(len(corners), dtype=bool)
        keep[max_idx] = False
        self._filter_cached_apriltag_detections(keep)
        filtered_corners = [c for i, c in enumerate(corners) if keep[i]]
        filtered_ids = ids[keep]
        return filtered_corners, filtered_ids

    def detect_world_tag(self, gray):
        """Detect world AprilTag and return its pose in camera frame."""
        results = self.apriltag_detector.detect(
            gray, estimate_tag_pose=True,
            camera_params=(K[0, 0], K[1, 1], K[0, 2], K[1, 2]),
            tag_size=self.world_tag_size
        )
        matches = [r for r in results if r.tag_id == self.world_tag_id]
        if matches:
            best = max(matches, key=lambda r: self._tag_area(r.corners))
            return best.pose_R, best.pose_t.flatten(), best.corners
        return None, None, None

    def _average_rotations(self, rotations):
        """Average multiple rotation matrices using quaternion averaging."""
        if len(rotations) == 0:
            return np.eye(3)

        # Convert to quaternions
        quats = []
        for R in rotations:
            rot = Rotation.from_matrix(R)
            q = rot.as_quat()  # (x, y, z, w)
            quats.append(q)

        quats = np.array(quats)

        # Ensure quaternion sign consistency (all pointing same hemisphere)
        for i in range(1, len(quats)):
            if np.dot(quats[i], quats[0]) < 0:
                quats[i] = -quats[i]

        # Average quaternions and normalize
        avg_quat = quats.mean(axis=0)
        avg_quat /= np.linalg.norm(avg_quat)

        return Rotation.from_quat(avg_quat).as_matrix()

    def start_world_sampling(self):
        """Start/restart world frame sampling."""
        self._world_samples_R = []
        self._world_samples_t = []
        self._world_tag_image_corners = None
        self._auto_roi_bounds = []
        self._auto_roi_frame_size = None
        self._world_fixed = False
        self.world_pose = None
        print(f"\n[World Sampling] Starting... (collecting {self._world_sample_target} frames)")

    def _record_auto_fast_roi(self, corners, ids, frame_shape, world_corners=None):
        """Record the full-frame marker bounds seen during startup sampling."""
        if not self._auto_fast_roi or self._world_fixed:
            return
        if ids is None or len(ids) == 0 or not corners:
            return

        startup_markers = []
        world_bounds = None
        if world_corners is not None:
            world_points = np.asarray(world_corners, dtype=np.float64).reshape(-1, 2)
            world_bounds = (
                world_points[:, 0].min(), world_points[:, 1].min(),
                world_points[:, 0].max(), world_points[:, 1].max(),
            )
        for marker, marker_id in zip(corners, ids.flatten(), strict=True):
            marker_points = np.asarray(marker, dtype=np.float64).reshape(-1, 2)
            if int(marker_id) == self.world_tag_id and world_bounds is not None:
                marker_bounds = (
                    marker_points[:, 0].min(), marker_points[:, 1].min(),
                    marker_points[:, 0].max(), marker_points[:, 1].max(),
                )
                intersection_width = max(
                    0.0, min(marker_bounds[2], world_bounds[2])
                    - max(marker_bounds[0], world_bounds[0])
                )
                intersection_height = max(
                    0.0, min(marker_bounds[3], world_bounds[3])
                    - max(marker_bounds[1], world_bounds[1])
                )
                marker_area = max(
                    1.0,
                    (marker_bounds[2] - marker_bounds[0])
                    * (marker_bounds[3] - marker_bounds[1]),
                )
                if intersection_width * intersection_height >= 0.5 * marker_area:
                    continue
            startup_markers.append(marker_points)

        if not startup_markers:
            return
        points = np.concatenate(
            startup_markers,
            axis=0,
        )
        self._auto_roi_bounds.append((
            float(points[:, 0].min()),
            float(points[:, 1].min()),
            float(points[:, 0].max()),
            float(points[:, 1].max()),
        ))
        height, width = frame_shape[:2]
        self._auto_roi_frame_size = (int(width), int(height))

    def _finalize_auto_fast_roi(self):
        """Freeze the startup cube bounds as this process's fast ROI."""
        if not self._auto_fast_roi:
            return

        if self._auto_roi_frame_size is None:
            if self._configured_fast_roi is not None:
                _cam_cfg['fast_roi'] = dict(self._configured_fast_roi)
                print("[Fast ROI] No cube detected during startup; using configured ROI.")
            else:
                _cam_cfg.pop('fast_roi', None)
                print("[Fast ROI] No cube detected during startup; ROI remains disabled.")
            return

        frame_width, frame_height = self._auto_roi_frame_size
        fast_roi = compute_fast_roi(
            self._auto_roi_bounds,
            frame_width=frame_width,
            frame_height=frame_height,
            padding=self._fast_roi_padding,
        )
        if fast_roi is None:
            return
        _cam_cfg['fast_roi'] = fast_roi
        print(
            f"[Fast ROI] Auto-frozen from {len(self._auto_roi_bounds)} startup frames: "
            f"{fast_roi['width']}x{fast_roi['height']} @ "
            f"({fast_roi['offset_x']}, {fast_roi['offset_y']}), "
            f"padding={self._fast_roi_padding}px"
        )

    def _finalize_world_frame(self):
        """Finalize world frame from collected samples."""
        if len(self._world_samples_R) < 10:
            print(f"[World Sampling] Failed: only {len(self._world_samples_R)} samples collected")
            return False

        # Average rotation matrices
        avg_R = self._average_rotations(self._world_samples_R)

        # Average translations
        avg_t = np.mean(self._world_samples_t, axis=0)

        # Apply world frame correction if specified
        if WORLD_FRAME_CORRECTION is not None:
            # Parse string format or use matrix directly
            if isinstance(WORLD_FRAME_CORRECTION, str):
                correction_R = parse_axis_remap(WORLD_FRAME_CORRECTION)
                print(f"[World Sampling] Axis remap: {WORLD_FRAME_CORRECTION}")
            else:
                correction_R = np.array(WORLD_FRAME_CORRECTION)

            # R_corrected transforms points from corrected world frame to camera frame
            # If R_apriltag transforms from AprilTag frame to camera frame,
            # and correction_R transforms from AprilTag frame to new world frame,
            # then: R_new_to_cam = R_apriltag @ correction_R.T
            avg_R = avg_R @ correction_R.T
            print(f"[World Sampling] Applied world frame correction (det={np.linalg.det(correction_R):.1f})")

        self.world_pose = (avg_R, avg_t)
        self._finalize_auto_fast_roi()
        self._world_fixed = True

        print(f"[World Sampling] Complete! Averaged {len(self._world_samples_R)} samples")
        print(f"[World Sampling] World frame is now FIXED. Press 'w' to resample.")

        # Switch to hardware fast ROI (headless only; preview keeps full frame)
        if not self.visualize:
            self._switch_to_fast_roi()

        return True

    def _switch_to_fast_roi(self):
        """Switch camera to hardware fast_roi for high-speed cube tracking (headless)."""
        global K
        fast_roi = _cam_cfg.get('fast_roi')
        if fast_roi is None:
            return
        cur_roi = _cam_cfg['roi']
        if (fast_roi['width'] == cur_roi['width']
                and fast_roi['height'] == cur_roi['height']
                and fast_roi['offset_x'] == cur_roi['offset_x']
                and fast_roi['offset_y'] == cur_roi['offset_y']):
            return  # already at fast ROI

        print(f"[Fast ROI] Switching to {fast_roi['width']}x{fast_roi['height']} "
              f"@ ({fast_roi['offset_x']}, {fast_roi['offset_y']}) ...")
        if not self.camera.switch_fast_roi(fast_roi):
            print("[Fast ROI] Active as software ROI only for this camera backend.")
            return

        # Update global K for new ROI offset
        intr = _cam_cfg['intrinsics']
        K[0, 2] = intr['cx'] - fast_roi['offset_x']
        K[1, 2] = intr['cy'] - fast_roi['offset_y']
        print(f"[Fast ROI] Active. K updated: cx={K[0,2]:.1f}, cy={K[1,2]:.1f}")

    def detect_cube_pose(self, corners, ids):
        """Detect cube pose via IPPE + ITERATIVE hybrid with dominant-face strategy.

        Pipeline:
          1. Dominant-face selection with hysteresis.
          2. IPPE (coplanar analytical) returns two candidate solutions.
          3. Disambiguate with locked-index hysteresis: switch only if other
             solution is strictly better on BOTH reproj and geodesic distance.
          4. ITERATIVE refinement using the chosen IPPE solution as guess.
          5. Reprojection-error gate; filter reset on reacquire.
        """
        if getattr(self, "_cube_pose_method", "board-pnp") == "calibrated-offsets":
            return self._detect_calibrated_cube_pose(ids)
        if getattr(self, "_cube_pose_method", "board-pnp") == "calibrated-24":
            return self._detect_calibrated_24_cube_pose(ids)

        if ids is None or len(ids) == 0:
            self._dominant_face = None
            self._lost_frames += 1
            return None, None, 0

        # --- Count markers per face ---
        face_counts = {}
        for tid in ids.flatten():
            if int(tid) in self._tag_to_face:
                face = self._tag_to_face[int(tid)]
                face_counts[face] = face_counts.get(face, 0) + 1

        if not face_counts:
            self._dominant_face = None
            self._lost_frames += 1
            return None, None, 0

        # --- Dominant face with hysteresis ---
        best_face = max(face_counts, key=face_counts.get)
        if (self._prev_dominant_face is not None
                and self._prev_dominant_face in face_counts
                and face_counts.get(self._prev_dominant_face, 0) >= face_counts[best_face]):
            best_face = self._prev_dominant_face
        self._dominant_face = best_face
        self._prev_dominant_face = best_face
        self._active_faces = {best_face}

        valid_indices = [i for i, tid in enumerate(ids.flatten())
                         if int(tid) in self._tag_to_face and self._tag_to_face[int(tid)] == best_face]
        if valid_indices:
            corners = [corners[i] for i in valid_indices]
            ids = ids[valid_indices]

        obj_pts, img_pts = self._match_image_points(corners, ids)
        if obj_pts is None or len(obj_pts) < 4:
            self._lost_frames += 1
            return None, None, 0

        # --- Step 1: IPPE returns both coplanar solutions (sol 0 has lower reproj) ---
        n_sol, rvecs_ippe, tvecs_ippe, reproj_errors = cv2.solvePnPGeneric(
            obj_pts, img_pts, K, DIST_COEFFS, flags=cv2.SOLVEPNP_IPPE)

        if n_sol == 0:
            self._lost_frames += 1
            return None, None, 0

        # --- Step 2: Disambiguate IPPE solutions ---
        # Lock onto current pick; switch only if other is clearly better
        # on BOTH reproj (<80%) AND geodesic distance (<33%).
        if n_sol == 1:
            best_idx = 0
        elif not self.filter_R.is_initialized or self._lost_frames > 0:
            best_idx = 0
        else:
            R_prev = self.filt_R
            dists = []
            for i in range(n_sol):
                R_i, _ = cv2.Rodrigues(rvecs_ippe[i])
                diff = cv2.Rodrigues(R_prev.T @ R_i)[0]
                dists.append(np.linalg.norm(diff))

            locked = self._ippe_locked_idx
            other = 1 - locked
            re_locked = reproj_errors[locked].item()
            re_other = reproj_errors[other].item()

            if (re_other < re_locked * 0.8) and (dists[other] < dists[locked] * 0.33):
                best_idx = other
            else:
                best_idx = locked

        self._ippe_locked_idx = best_idx
        pick_rvec, pick_tvec = rvecs_ippe[best_idx], tvecs_ippe[best_idx]

        # --- Step 3: ITERATIVE refinement with IPPE pick as initial guess ---
        success, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, K, DIST_COEFFS,
            rvec=pick_rvec.copy(), tvec=pick_tvec.copy(),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            self._lost_frames += 1
            return None, None, 0

        # --- Step 3.5: physical solution gate (optional, default off) ---
        # The repeated 2x2 face-ID layout has rotationally-symmetric PnP
        # assignments, so ~1% of frames flip to a ~90°-rotated solution even
        # for a static cube (observed: single-frame 91° spikes). The real
        # cube cannot rotate more than a few degrees per frame at 30 Hz, so
        # any jump beyond the gate is physically impossible: drop the frame
        # (do not publish, do NOT count as a lost frame — keeps the gate
        # armed and preserves filter continuity). If the gate rejects
        # _solution_gate_reset_after frames in a row, accept anyway: the
        # cube may genuinely have moved fast or filt_R may be stale.
        R_new, _ = cv2.Rodrigues(rvec)
        if not self._passes_solution_gate(R_new):
            return None, None, 0

        # --- Step 4: Reprojection-error gate ---
        reproj_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, DIST_COEFFS)
        reproj_err = float(np.mean(np.linalg.norm(
            img_pts.reshape(-1, 2) - reproj_pts.reshape(-1, 2), axis=1)))
        self._reproj_err = reproj_err
        if reproj_err > self._reproj_threshold:
            self._lost_frames += 1
            return None, None, 0

        # --- Step 5: Reset filters on reacquire so stale state doesn't contaminate ---
        if self._lost_frames > 0:
            self.corner_filter.reset()
            self.filter_R.reset()
            self.filter_t.reset()
            self.prev_quat = None

        self._lost_frames = 0

        # --- Update filters ---
        R, _ = cv2.Rodrigues(rvec)
        self.filt_R = self.filter_R.update(R)
        self.filt_t = self.filter_t.update(tvec.flatten())

        return self.filt_R, self.filt_t, len(ids)

    def _passes_solution_gate(self, rotation):
        """Return whether a new camera-frame cube rotation may update filters."""
        if self._solution_gate_rad <= 0.0 or not self.filter_R.is_initialized:
            return True
        jump = float(np.linalg.norm(cv2.Rodrigues(self.filt_R.T @ rotation)[0]))
        if jump <= self._solution_gate_rad:
            self._gate_rejects = 0
            return True
        self._gate_rejects += 1
        if self._gate_rejects < self._solution_gate_reset_after:
            return False
        self._gate_rejects = 0
        return True

    def _detect_calibrated_cube_pose(self, ids):
        """Solve camera-frame cube pose from calibrated per-tag offsets/normals."""
        if ids is None or len(ids) == 0 or self._cube_calibration is None:
            self._dominant_face = None
            self._calibrated_two_face_streak = 0
            self._lost_frames += 1
            return None, None, 0

        detections = self._last_cube_apriltag_detections
        if len(detections) != len(ids):
            self._calibrated_two_face_streak = 0
            self._lost_frames += 1
            return None, None, 0

        centers_by_face = {}
        detections_by_face = {}
        for detection in detections:
            face_id = int(detection.tag_id)
            face_data = self._cube_calibration["faces"].get(face_id)
            if face_data is None or not face_data.get("calibrated", False):
                continue
            offset = np.asarray(face_data["center_offset_tag_m"], dtype=float)
            centers_by_face.setdefault(face_id, []).append(
                estimate_center(detection, offset)
            )
            detections_by_face.setdefault(face_id, []).append(detection)

        center, center_faces = fuse_centers(centers_by_face, self._cube_size)
        rotation, orientation_faces = solve_cube_orientation(
            self._cube_calibration, detections_by_face
        )
        face_counts = {
            face_id: len(face_detections)
            for face_id, face_detections in detections_by_face.items()
        }
        if face_counts:
            dominant_id = max(face_counts, key=face_counts.get)
            self._dominant_face = self._tag_to_face.get(dominant_id)
            self._prev_dominant_face = self._dominant_face
        else:
            self._dominant_face = None
        self._active_faces = {
            self._tag_to_face[face_id]
            for face_id in set(center_faces) | set(orientation_faces)
            if face_id in self._tag_to_face
        }
        self._reproj_err = 0.0

        if center is None:
            self._calibrated_two_face_streak = 0
            self._lost_frames += 1
            return None, None, 0

        measured_rotation = rotation
        if measured_rotation is not None and not self._passes_solution_gate(
            measured_rotation
        ):
            measured_rotation = None

        was_using_history = (
            self._calibrated_orientation_from_history and self._lost_frames == 0
        )
        orientation_from_history = measured_rotation is None
        if orientation_from_history:
            self._calibrated_two_face_streak = 0
            cached_rotation = getattr(self, "_calibrated_last_rotation", None)
            if cached_rotation is None:
                self._lost_frames += 1
                return None, None, 0
            output_rotation = cached_rotation.copy()
        else:
            if was_using_history:
                self._calibrated_two_face_streak += 1
                if (
                    self._calibrated_two_face_streak
                    < CALIBRATED_TWO_FACE_CONFIRM_FRAMES
                ):
                    output_rotation = self._calibrated_last_rotation.copy()
                    orientation_from_history = True
                else:
                    self.filter_R.reset()
                    self.filt_R = self.filter_R.update(measured_rotation)
                    self._calibrated_last_rotation = self.filt_R.copy()
                    self._calibrated_two_face_streak = 0
                    output_rotation = self.filt_R
            else:
                self._calibrated_two_face_streak = 0
                if self._lost_frames > 0:
                    self.filter_R.reset()
                self.filt_R = self.filter_R.update(measured_rotation)
                self._calibrated_last_rotation = self.filt_R.copy()
                output_rotation = self.filt_R

        if self._lost_frames > 0:
            self.corner_filter.reset()
            self.filter_t.reset()
            self.prev_quat = None
        self._lost_frames = 0
        self._calibrated_orientation_from_history = orientation_from_history
        self.filt_t = self.filter_t.update(center)
        return output_rotation, self.filt_t, len(detections)

    def _detect_calibrated_24_cube_pose(self, ids):
        """Run the standalone detector's refinement, fusion, and pose EMA."""
        if (
            ids is None
            or len(ids) == 0
            or self._cube_24_geometry is None
        ):
            self._dominant_face = None
            self._lost_frames += 1
            return None, None, 0

        detections = self._last_cube_apriltag_detections
        if len(detections) != len(ids):
            self._lost_frames += 1
            return None, None, 0

        if self._cube_24_camera_matrix is None:
            raise RuntimeError("calibrated-24 camera intrinsics are not initialized.")
        (
            rotation,
            translation,
            accepted,
            filtered_rotation,
            filtered_translation,
        ) = update_color_weighted_24_cube_pose(
            detections,
            self._cube_24_geometry,
            self._cube_24_calibrated_ids,
            self._cube_24_camera_matrix,
            self._tag_size,
            previous_rotation=self._cube_24_filtered_rotation,
            previous_translation=self._cube_24_filtered_translation,
            filter_alpha=self._cube_24_filter_alpha,
            translation_threshold=self._cube_24_translation_outlier,
            rotation_threshold=DEFAULT_24_ROTATION_OUTLIER_DEG,
            max_reprojection_error=self._cube_24_max_reprojection_error,
            color_weight_floor=self._cube_24_color_weight_floor,
        )
        if rotation is None or translation is None or not accepted:
            self._dominant_face = None
            self._lost_frames += 1
            return None, None, 0

        face_counts = {}
        for candidate in accepted:
            face = self._tag_to_face.get(candidate.tag_id)
            if face is not None:
                face_counts[face] = face_counts.get(face, 0) + 1
        self._active_faces = set(face_counts)
        self._dominant_face = (
            max(face_counts, key=face_counts.get) if face_counts else None
        )
        self._prev_dominant_face = self._dominant_face
        pose_errors = [
            detection.pose_err
            for detection in detections
            if detection.pose_err is not None
        ]
        self._reproj_err = float(np.mean(pose_errors)) if pose_errors else 0.0

        self._lost_frames = 0
        self._cube_24_filtered_rotation = filtered_rotation
        self._cube_24_filtered_translation = filtered_translation
        self.filt_R = filtered_rotation
        self.filt_t = filtered_translation
        return self.filt_R, self.filt_t, len(accepted)

    def transform_to_world_frame(self, R_cube_cam, t_cube_cam):
        """Transform cube pose from camera frame to world frame."""
        if self.world_pose is None:
            return None, None
        R_world_cam, t_world_cam = self.world_pose
        R_cam_world = R_world_cam.T
        t_cam_world = -R_cam_world @ t_world_cam
        R_cube_world = R_cam_world @ R_cube_cam
        t_cube_world = R_cam_world @ t_cube_cam + t_cam_world
        return R_cube_world, t_cube_world

    def _draw_world_axes(self, img, axis_length=0.03, line_width=4):
        """Draw world coordinate axes with RGB colors for XYZ."""
        if self.world_pose is None:
            return

        R_world, t_world = self.world_pose

        # Project origin and axis endpoints to image
        origin = t_world.reshape(3, 1)
        x_end = origin + axis_length * R_world[:, 0:1]
        y_end = origin + axis_length * R_world[:, 1:2]
        z_end = origin + axis_length * R_world[:, 2:3]

        # Project to 2D
        origin_2d, _ = cv2.projectPoints(origin.T, np.zeros(3), np.zeros(3), K, DIST_COEFFS)
        x_2d, _ = cv2.projectPoints(x_end.T, np.zeros(3), np.zeros(3), K, DIST_COEFFS)
        y_2d, _ = cv2.projectPoints(y_end.T, np.zeros(3), np.zeros(3), K, DIST_COEFFS)
        z_2d, _ = cv2.projectPoints(z_end.T, np.zeros(3), np.zeros(3), K, DIST_COEFFS)

        origin_pt = tuple(origin_2d[0, 0].astype(int))
        x_pt = tuple(x_2d[0, 0].astype(int))
        y_pt = tuple(y_2d[0, 0].astype(int))
        z_pt = tuple(z_2d[0, 0].astype(int))

        # Draw axes: X=Red, Y=Green, Z=Blue (BGR format)
        cv2.arrowedLine(img, origin_pt, x_pt, (0, 0, 255), line_width, tipLength=0.3)   # X - Red
        cv2.arrowedLine(img, origin_pt, y_pt, (0, 255, 0), line_width, tipLength=0.3)   # Y - Green
        cv2.arrowedLine(img, origin_pt, z_pt, (255, 0, 0), line_width, tipLength=0.3)   # Z - Blue

        # Draw axis labels at arrow tips
        cv2.putText(img, "+X", x_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(img, "+Y", y_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, "+Z", z_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # Draw origin marker
        cv2.circle(img, origin_pt, 5, (255, 255, 255), -1)

    def _draw_cube_axes_in_world(self, img, R_cube_world, t_cube_world, axis_length=0.025, line_width=2):
        """Draw cube coordinate axes in world frame (transformed to camera for display)."""
        if self.world_pose is None:
            return

        R_world_cam, t_world_cam = self.world_pose

        # self.world_pose = (R_world_cam, t_world_cam) where:
        # - R_world_cam: rotation matrix whose columns are world axes in camera frame
        # - t_world_cam: world origin position in camera frame

        # For a point P_world in world coordinates, its camera coordinates:
        # P_cam = R_world_cam @ P_world + t_world_cam  (if R_world_cam rotates world->cam)
        # But actually from the code, R_world_cam columns are world axes in camera frame
        # So R_world_cam @ P_world gives P_cam (without translation consideration for rotation)

        # Cube position in camera frame
        t_cube_cam = R_world_cam @ t_cube_world + t_world_cam

        # Cube axes in camera frame
        # R_cube_world columns are cube axes in world frame
        # R_world_cam @ (cube axis in world) = cube axis in camera
        R_cube_cam = R_world_cam @ R_cube_world

        # Draw axes at cube position
        origin = t_cube_cam.reshape(3, 1)
        x_end = origin + axis_length * R_cube_cam[:, 0:1]
        y_end = origin + axis_length * R_cube_cam[:, 1:2]
        z_end = origin + axis_length * R_cube_cam[:, 2:3]

        # Project to 2D
        origin_2d, _ = cv2.projectPoints(origin.T, np.zeros(3), np.zeros(3), K, DIST_COEFFS)
        x_2d, _ = cv2.projectPoints(x_end.T, np.zeros(3), np.zeros(3), K, DIST_COEFFS)
        y_2d, _ = cv2.projectPoints(y_end.T, np.zeros(3), np.zeros(3), K, DIST_COEFFS)
        z_2d, _ = cv2.projectPoints(z_end.T, np.zeros(3), np.zeros(3), K, DIST_COEFFS)

        origin_pt = tuple(origin_2d[0, 0].astype(int))
        x_pt = tuple(x_2d[0, 0].astype(int))
        y_pt = tuple(y_2d[0, 0].astype(int))
        z_pt = tuple(z_2d[0, 0].astype(int))

        # Draw with lighter colors to distinguish from world axes
        cv2.arrowedLine(img, origin_pt, x_pt, (100, 100, 255), line_width, tipLength=0.3)   # X - Light Red
        cv2.arrowedLine(img, origin_pt, y_pt, (100, 255, 100), line_width, tipLength=0.3)   # Y - Light Green
        cv2.arrowedLine(img, origin_pt, z_pt, (255, 100, 100), line_width, tipLength=0.3)   # Z - Light Blue

        # Axis tip labels (autoresearch debug; only with --debug-face-colors)
        if getattr(self, "_debug_face_colors", False):
            cv2.putText(img, "x", x_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 255), 2)
            cv2.putText(img, "y", y_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 60), 2)
            cv2.putText(img, "z", z_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 60, 60), 2)

    def run(self):
        """Main detection loop."""
        print("\nCube World Observer running...")
        print("  Press 'q' to quit, 'r' to reset filters, 'w' to resample world frame\n")

        # Start world frame sampling on startup
        self.start_world_sampling()

        while True:
            grab_start = time.perf_counter()
            bgr = self.camera.read()
            if bgr is None:
                continue
            grab_dt = time.perf_counter() - grab_start

            # --- Buffer backlog detection & recovery ---
            if grab_dt > BACKLOG_LATENCY_S:
                self._grab_slow_count += 1
                if self._grab_slow_count >= BACKLOG_COUNT:
                    print(f"[WARN] slow camera grabs detected (last={grab_dt*1000:.1f}ms)")
                    self._grab_slow_count = 0
            else:
                self._grab_slow_count = 0

            self.frame_count += 1

            # Min-channel: white→255, any color→≈0; robust for dark ArUco on white cube
            gray_min = np.minimum(np.minimum(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2])

            # Optional CLAHE contrast enhancement (full-frame, before any ROI crop)
            if self._clahe is not None:
                gray = self._clahe.apply(gray_min)
            else:
                gray = gray_min

            color = bgr if self.visualize else None

            # Detect world AprilTag (skip when world frame is already fixed)
            finalize_world_after_cube_detection = False
            if not self._world_fixed:
                R_world, t_world, world_corners = self.detect_world_tag(gray)
                world_detected = R_world is not None
                # Sampling mode: collect samples
                if world_detected:
                    self._world_tag_image_corners = np.asarray(
                        world_corners, dtype=np.float32
                    ).copy()
                    self._world_samples_R.append(R_world)
                    self._world_samples_t.append(t_world)
                    if len(self._world_samples_R) >= self._world_sample_target:
                        # Include this frame's full-frame cube detection in the
                        # automatic ROI before switching to cropped detection.
                        finalize_world_after_cube_detection = True
            else:
                world_detected = True
                world_corners = None

            # Detect cube ArUco tags
            # In preview mode with world fixed, use software ROI crop for speed
            fast_roi = _cam_cfg.get('fast_roi')
            _use_sw_roi = (self.visualize and self._world_fixed
                           and fast_roi is not None)
            if _use_sw_roi:
                rx, ry = fast_roi['offset_x'], fast_roi['offset_y']
                rw, rh = fast_roi['width'], fast_roi['height']
                h, w = gray.shape[:2]
                if rx < 0 or ry < 0 or rx + rw > w or ry + rh > h:
                    print(
                        "[Fast ROI] Ignoring out-of-bounds ROI "
                        f"{rw}x{rh}@({rx},{ry}) for frame {w}x{h}. "
                        "Press 's' to save a new D435 ROI."
                    )
                    _use_sw_roi = False
                    gray_roi = gray
                    bgr_roi = bgr
                    rx, ry = 0, 0
                else:
                    gray_roi = gray[ry:ry+rh, rx:rx+rw]
                    bgr_roi = bgr[ry:ry+rh, rx:rx+rw]
            else:
                gray_roi = gray
                bgr_roi = bgr
                rx, ry = 0, 0

            corners, ids = self._detect_cube_markers(
                gray_roi, roi_offset=(rx, ry), bgr_roi=bgr_roi
            )

            # Map corners back to full-frame coordinates
            if _use_sw_roi and ids is not None and len(ids) > 0:
                corners = [c + np.array([[[rx, ry]]], dtype=c.dtype) for c in corners]
            corners, ids = self._filter_world_tag_from_cube_detections(corners, ids)
            cube_quat_world = None
            cube_pos_world = None
            n_tags = 0

            if ids is not None and len(ids) > 0:
                valid_ids = set(self._tag_to_face.keys())
                mask = np.array([int(tid) in valid_ids for tid in ids.flatten()], dtype=bool)
                if mask.any():
                    corners = [corners[i] for i in range(len(corners)) if mask[i]]
                    ids = ids[mask]
                    self._filter_cached_apriltag_detections(mask)
                else:
                    corners, ids = [], None
                    self._last_cube_apriltag_detections = []

            if not self._world_fixed and world_detected:
                self._record_auto_fast_roi(
                    corners, ids, gray.shape, world_corners=world_corners
                )
            if finalize_world_after_cube_detection:
                self._finalize_world_frame()

            # Corner-level EMA filter (state cache + reset hook before PnP)
            if self._cube_pose_method == "calibrated-24":
                # The shared 24-tag runtime refines raw corners against the
                # previous filtered rotation, matching the standalone tool.
                pass
            elif ids is not None and len(ids) > 0:
                corners, ids = self.corner_filter.update(corners, ids)
            else:
                self.corner_filter.update([], None)
            detected_marker_count = len(ids) if ids is not None else 0

            R_cube_cam = None
            if ids is not None and len(ids) > 0:
                R_cube_cam, t_cube_cam, n_tags = self.detect_cube_pose(corners, ids)
                # _lost_frames managed inside detect_cube_pose on the success / fail branches
            else:
                # No cube markers this frame — still counts as a lost frame so the
                # IPPE disambiguation reset logic sees a fresh reacquire next time.
                self._lost_frames += 1

            if R_cube_cam is not None and self.world_pose is not None:
                R_cube_world, t_cube_world = self.transform_to_world_frame(R_cube_cam, t_cube_cam)
                if R_cube_world is not None:
                    # Apply cube frame correction if specified
                    # This corrects the difference between ArUco board axes and MuJoCo mesh axes
                    if CUBE_FRAME_CORRECTION is not None:
                        if isinstance(CUBE_FRAME_CORRECTION, str):
                            cube_correction_R = parse_axis_remap(CUBE_FRAME_CORRECTION)
                        else:
                            cube_correction_R = np.array(CUBE_FRAME_CORRECTION)
                        # R_cube_world_corrected = R_cube_world @ cube_correction_R.T
                        R_cube_world = R_cube_world @ cube_correction_R.T

                    # Frame: training-aligned wrist-tag frame. Consumers
                    # (RealHandEnv via CubeReceiver) treat this as tag-frame
                    # cube pose, fed directly to policy obs via the deploy-side
                    # override funcs in lib/real_hand_obs.py.
                    # Store for visualization
                    self._R_cube_world = R_cube_world
                    self._t_cube_world = t_cube_world

                    # R_cube_world: transforms from cube frame TO world frame
                    # For MuJoCo mocap body, we need the quaternion that represents
                    # cube orientation in world frame (rotation from cube to world)
                    rot = Rotation.from_matrix(R_cube_world)
                    quat = rot.as_quat()  # (x, y, z, w)

                    # Quaternion sign continuity: q and -q represent same rotation
                    # Choose sign to minimize distance from previous quaternion
                    if self.prev_quat is not None:
                        if np.dot(quat, self.prev_quat) < 0:
                            quat = -quat
                    self.prev_quat = quat.copy()

                    cube_quat_world = quat
                    cube_pos_world = t_cube_world

            # Publish via ZMQ.
            # Frame: training-aligned wrist-tag frame from transform_to_world_frame.
            # Consumers (RealHandEnv via CubeReceiver) treat this as tag-frame
            # cube pose, fed directly to policy obs via the deploy-side override
            # funcs in lib/real_hand_obs.py — no mjworld round-trip.
            # Quaternion order: (x, y, z, w) — scipy convention. CubeReceiver
            # converts to MuJoCo (w, x, y, z) on receive (see zmq_bridge.py).
            if cube_quat_world is not None:
                msg = {
                    'timestamp': time.time(),
                    'frame': self.frame_count,
                    'world_detected': world_detected,
                    'world_fixed': self._world_fixed,
                    'cube_size': float(self._cube_size),
                    'cube1': {
                        'position': {'x': float(cube_pos_world[0]), 'y': float(cube_pos_world[1]), 'z': float(cube_pos_world[2])},
                        'orientation': {'x': float(cube_quat_world[0]), 'y': float(cube_quat_world[1]),
                                       'z': float(cube_quat_world[2]), 'w': float(cube_quat_world[3])},
                        'timestamp': time.time(),
                    }
                }
                self.zmq_socket.send_string(json.dumps(msg), flags=zmq.NOBLOCK)

            # Visualization
            if self.visualize and color is not None:
                # Draw world frame axes (RGB = XYZ)
                if self._world_fixed and self.world_pose is not None:
                    self._draw_world_axes(color)

                if world_corners is not None:
                    cv2.polylines(color, [world_corners.astype(int)], True, (255, 0, 255), 3)

                # Draw detection ROI when active
                if _use_sw_roi:
                    cv2.rectangle(color, (rx, ry), (rx + rw, ry + rh), (0, 200, 200), 2)

                if ids is not None and len(ids) > 0:
                    cv2.aruco.drawDetectedMarkers(color, corners, ids)

                # Face-color mask (autoresearch debug; --debug-face-colors).
                # Paints every detected marker quad with its cube-face color
                # (FACE_COLORS — same convention as the sim cube texture and
                # the goal ghost), so vision preview, MuJoCo mirror and goal
                # overlay can be compared face-by-face at a glance. BACK is
                # white-on-white, hence the stronger fill + colored border.
                if self._debug_face_colors and ids is not None and len(ids) > 0:
                    overlay = color.copy()
                    for marker_corners, marker_id in zip(corners, ids.flatten()):
                        face = self._tag_to_face.get(int(marker_id))
                        if face is None or face not in FACE_COLORS:
                            continue
                        _, face_bgr = FACE_COLORS[face]
                        cv2.fillConvexPoly(
                            overlay, marker_corners.reshape(4, 2).astype(int),
                            face_bgr)
                    cv2.addWeighted(overlay, 0.55, color, 0.45, 0, color)
                    for marker_corners, marker_id in zip(corners, ids.flatten()):
                        face = self._tag_to_face.get(int(marker_id))
                        if face is None or face not in FACE_COLORS:
                            continue
                        _, face_bgr = FACE_COLORS[face]
                        pts = marker_corners.reshape(4, 2).astype(int)
                        cv2.polylines(color, [pts], True, face_bgr, 3)
                        cx, cy = pts.mean(axis=0).astype(int)
                        lum = (0.114 * face_bgr[0] + 0.587 * face_bgr[1]
                               + 0.299 * face_bgr[2])
                        text_col = (0, 0, 0) if lum > 140 else (255, 255, 255)
                        cv2.putText(color, f"{face[:2]}{int(marker_id)}",
                                    (cx - 16, cy + 7),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_col, 2)

                if n_tags > 0 and self._R_cube_world is not None:
                    # Draw cube axes in world frame (lighter colors)
                    self._draw_cube_axes_in_world(color, self._R_cube_world, self._t_cube_world)

                # World frame status display
                if not self._world_fixed:
                    # Sampling mode: show progress bar
                    n_samples = len(self._world_samples_R)
                    progress = n_samples / self._world_sample_target
                    bar_width = 200
                    bar_height = 20
                    cv2.rectangle(color, (10, 10), (10 + bar_width, 10 + bar_height), (50, 50, 50), -1)
                    cv2.rectangle(color, (10, 10), (10 + int(bar_width * progress), 10 + bar_height), (0, 255, 255), -1)
                    cv2.rectangle(color, (10, 10), (10 + bar_width, 10 + bar_height), (255, 255, 255), 1)
                    cv2.putText(color, f"World Sampling: {n_samples}/{self._world_sample_target}",
                               (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                else:
                    # Fixed mode: show status
                    cv2.putText(color, "WORLD FIXED", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    if world_detected:
                        cv2.putText(color, "(tag visible)", (180, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)

                cv2.putText(color, f"Tags: {n_tags}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Display dominant face with color
                if self._dominant_face and self._dominant_face in FACE_COLORS:
                    face_name = self._dominant_face
                    color_name, face_bgr = FACE_COLORS[face_name]
                    # Draw color block + text
                    cv2.rectangle(color, (10, 75), (40, 105), face_bgr, -1)
                    cv2.rectangle(color, (10, 75), (40, 105), (255, 255, 255), 1)
                    cv2.putText(color, f"{face_name} ({color_name})", (50, 98),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, face_bgr, 2)

                if cube_quat_world is not None:
                    rpy = Rotation.from_quat(cube_quat_world).as_euler('xyz', degrees=True)
                    cv2.putText(color, f"RPY: ({rpy[0]:+.1f}, {rpy[1]:+.1f}, {rpy[2]:+.1f})", (10, 130),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # FPS overlay (top-right)
                fps_color = (0, 255, 0) if self._display_fps >= 20 else (0, 165, 255)
                fps_text = f"FPS: {self._display_fps:.1f}"
                (tw, th), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.putText(color, fps_text, (color.shape[1] - tw - 10, th + 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, fps_color, 2)

                # Key hints
                cv2.putText(color, "q:quit  r:reset  w:resample world  s:select ROI", (10, 755),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

                cv2.imshow('Cube World Observer', cv2.resize(color, (960, 768)))

            # Debug JPEG republish (autoresearch tooling; off unless
            # --debug-image-pub was passed). Prefers the annotated preview
            # frame so detections/axes are visible in the recording.
            if (self._debug_img_socket is not None
                    and self.frame_count % self._debug_image_every == 0):
                frame = color if (self.visualize and color is not None) else bgr
                ok, jpg = cv2.imencode('.jpg', frame,
                                       [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    self._debug_img_socket.send(jpg.tobytes(), flags=zmq.NOBLOCK)

            # Print status periodically
            now = time.time()
            if now - self.last_print_time > 2.0:
                elapsed = now - self.last_print_time if self.last_print_time > 0 else 1.0
                fps = (self.frame_count - self.last_frame_count) / elapsed
                self._display_fps = fps
                self.last_frame_count = self.frame_count
                fps_status = _format_fps_status(fps, self._expected_fps)
                if not self._world_fixed:
                    n_samples = len(self._world_samples_R)
                    print(
                        f"[{self.frame_count:6d}] {fps_status} | "
                        f"World Sampling: {n_samples}/{self._world_sample_target}"
                    )
                elif cube_quat_world is not None:
                    rpy = Rotation.from_quat(cube_quat_world).as_euler('xyz', degrees=True)
                    # cube_quat_world is (x,y,z,w) from scipy
                    qx, qy, qz, qw = cube_quat_world
                    px, py, pz = cube_pos_world
                    print(f"[{self.frame_count:6d}] {fps_status} | World: FIXED | Tags: {n_tags} | "
                          f"Pos: ({px:+.4f}, {py:+.4f}, {pz:+.4f}) | "
                          f"Quat(wxyz): ({qw:+.4f}, {qx:+.4f}, {qy:+.4f}, {qz:+.4f}) | "
                          f"Quat(xyzw): ({qx:+.4f}, {qy:+.4f}, {qz:+.4f}, {qw:+.4f}) | "
                          f"RPY: ({rpy[0]:+6.1f}, {rpy[1]:+6.1f}, {rpy[2]:+6.1f})")
                else:
                    match = self._last_repeated_match or {}
                    if match:
                        err = match.get('reproj_err')
                        err_txt = "n/a" if err is None else f"{err:.2f}px"
                        print(f"[{self.frame_count:6d}] {fps_status} | World: FIXED | "
                              f"Cube: NOT DETECTED | raw_tags={detected_marker_count} | "
                              f"face={match.get('face')} | best_reproj={err_txt} "
                              f"(thr={self._reproj_threshold:.1f}px) | "
                              f"rot_sense={match.get('rotation_sense')} "
                              f"offset={match.get('global_offset')} "
                              f"assign={match.get('assignment')}")
                    else:
                        print(f"[{self.frame_count:6d}] {fps_status} | World: FIXED | "
                              f"Cube: NOT DETECTED | raw_tags={detected_marker_count}")
                self.last_print_time = now

            if self.visualize:
                key = cv2.pollKey() & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    # Reset cube filters only (not world frame)
                    self.filter_R.reset()
                    self.filter_t.reset()
                    self.prev_quat = None
                    self._calibrated_last_rotation = None
                    self._calibrated_orientation_from_history = False
                    self._calibrated_two_face_streak = 0
                    self._cube_24_filtered_rotation = None
                    self._cube_24_filtered_translation = None
                    print("Cube filters reset!")
                elif key == ord('w'):
                    # Resample world frame
                    self.start_world_sampling()
                    # Also reset cube filters since world frame changed
                    self.filter_R.reset()
                    self.filter_t.reset()
                    self.prev_quat = None
                    self._calibrated_last_rotation = None
                    self._calibrated_orientation_from_history = False
                    self._calibrated_two_face_streak = 0
                    self._cube_24_filtered_rotation = None
                    self._cube_24_filtered_translation = None
                elif key == ord('s'):
                    self._select_and_save_fast_roi(bgr)

    def _select_and_save_fast_roi(self, current_frame):
        """Open selectROI dialog, save selection to config/camera.yaml and apply live.

        Draws a rectangle on the full-resolution frame. Coordinates are in full
        sensor coordinates (offset_x/offset_y from 0,0). Persists to camera.yaml.
        """
        import os

        if not isinstance(current_frame, np.ndarray) or current_frame.ndim != 3:
            print(f"[ROI] ERROR: expected BGR image, got {type(current_frame).__name__}")
            return

        print("\n[ROI] Drag a rectangle on the frame. ENTER/SPACE to confirm, C to cancel.")
        # Use a resized preview for selection (same size as main imshow)
        display_size = (960, 768)
        display = cv2.resize(current_frame, display_size)
        scale_x = current_frame.shape[1] / display_size[0]
        scale_y = current_frame.shape[0] / display_size[1]

        x, y, w, h = cv2.selectROI(
            "Select ROI (ENTER/SPACE=confirm, C=cancel)", display,
            showCrosshair=True, fromCenter=False,
        )
        cv2.destroyWindow("Select ROI (ENTER/SPACE=confirm, C=cancel)")

        if w == 0 or h == 0:
            print("[ROI] Selection cancelled.")
            return

        # Scale back to full resolution
        offset_x = int(round(x * scale_x))
        offset_y = int(round(y * scale_y))
        width = int(round(w * scale_x))
        height = int(round(h * scale_y))

        # Some Hikvision cameras require width/height to be multiples of 4 or 8
        width = (width // 8) * 8
        height = (height // 8) * 8
        offset_x = (offset_x // 8) * 8
        offset_y = (offset_y // 8) * 8
        if width < 64 or height < 64:
            print(f"[ROI] Selection too small ({width}x{height}), ignored.")
            return

        print(f"[ROI] New fast_roi: offset=({offset_x},{offset_y}) size={width}x{height}")

        # Persist to config/camera.yaml via yaml load → modify → atomic write
        yaml_path = os.path.join(ROOT_DIR, "config", "camera.yaml")
        try:
            with open(yaml_path, "r") as f:
                cfg = yaml.safe_load(f)
            cfg["fast_roi"] = {
                "offset_x": offset_x,
                "offset_y": offset_y,
                "width": width,
                "height": height,
            }
            tmp_path = yaml_path + ".tmp"
            with open(tmp_path, "w") as f:
                yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)
            os.replace(tmp_path, yaml_path)
            print(f"[ROI] Saved to {yaml_path}")
        except Exception as exc:
            print(f"[ROI] Failed to save: {exc}")
            # Clean up stray tmp file if any
            try:
                os.remove(yaml_path + ".tmp")
            except OSError:
                pass
            return

        # Apply live: update in-memory config so software ROI uses new values
        _cam_cfg["fast_roi"] = {
            "offset_x": offset_x,
            "offset_y": offset_y,
            "width": width,
            "height": height,
        }
        self._configured_fast_roi = dict(_cam_cfg["fast_roi"])
        print("[ROI] Applied. Next frames will use the new fast_roi.")

    def cleanup(self):
        """Release resources."""
        if self.visualize:
            cv2.destroyAllWindows()
        self.camera.close()
        self.zmq_socket.close()
        if self._debug_img_socket is not None:
            self._debug_img_socket.close()
        self.zmq_context.term()
        print("Cleanup done.")


def main():
    import argparse

    # Load config from file first
    cfg = load_observer_config()

    parser = argparse.ArgumentParser(description="Cube World Observer")
    parser.add_argument('--preview', action='store_true', help="Show preview window")
    parser.add_argument('--port', type=int, default=None, help="ZMQ port (override config)")
    parser.add_argument('--process-noise', type=float, default=None, help="SO3 Kalman Q (override config)")
    parser.add_argument('--measurement-noise', type=float, default=None, help="SO3 Kalman R (override config)")
    parser.add_argument('--alpha', type=float, default=None, help="Position LP alpha (override config)")
    parser.add_argument('--world-samples', type=int, default=WORLD_SAMPLE_FRAMES,
                        help=f"Number of frames to sample for world frame (default: {WORLD_SAMPLE_FRAMES})")
    parser.add_argument('--cube', type=str, default=None,
                        help="Cube tags config: a size suffix (e.g. '36', '40_5') "
                             "resolving to config/cube_tags<suffix>.json, or a literal "
                             "path. Default: config/cube_tags.json (54mm).")
    parser.add_argument(
        '--camera-backend',
        choices=('mvs', 'realsense', 'opencv'),
        default='mvs',
        help="Camera backend. Use 'realsense' for Intel RealSense D435.",
    )
    parser.add_argument('--camera-device', type=int, default=0,
                        help="OpenCV/V4L2 camera index, used only by --camera-backend opencv.")
    parser.add_argument('--camera-width', type=int, default=1280,
                        help="Requested color stream width for realsense/opencv.")
    parser.add_argument('--camera-height', type=int, default=720,
                        help="Requested color stream height for realsense/opencv.")
    parser.add_argument('--camera-fps', type=int, default=30,
                        help="Requested color stream FPS for realsense/opencv.")
    parser.add_argument('--world-tag-family', type=str, default='tag36h11',
                        help="AprilTag family for the fixed base/world tag.")
    parser.add_argument('--world-tag-id', type=int, default=WORLD_TAG_ID,
                        help="AprilTag ID for the fixed base/world tag.")
    parser.add_argument('--world-tag-size', type=float, default=WORLD_TAG_SIZE,
                        help="Base/world tag black-square width in meters.")
    parser.add_argument('--debug-image-pub', type=int, default=None, metavar='PORT',
                        help="Also PUB JPEG frames on this ZMQ port (debug/autoresearch "
                             "recording; default off).")
    parser.add_argument('--debug-image-every', type=int, default=3,
                        help="Publish every Nth frame to --debug-image-pub (default 3).")
    parser.add_argument('--solution-gate-deg', type=float, default=0.0,
                        help="Reject PnP solutions jumping more than this many degrees "
                             "from the filtered state in one frame (default 0 = off). "
                             "Kills ~90° repeated-face assignment flips.")
    parser.add_argument('--solution-gate-reset', type=int, default=10,
                        help="Accept anyway after this many consecutive gate rejects "
                             "(default 10).")
    parser.add_argument('--debug-face-colors', action='store_true',
                        help="Paint detected markers with their cube-face colors in "
                             "the preview (matches sim cube texture / goal ghost).")
    parser.add_argument('--auto-fast-roi', action='store_true',
                        help="Freeze fast_roi around cube tags detected during startup "
                             "world-frame sampling (default off).")
    parser.add_argument('--fast-roi-padding', type=int, default=55,
                        help="Padding around the startup-detected cube ROI in pixels "
                             "(default 55).")
    parser.add_argument(
        '--cube-pose-method',
        choices=('board-pnp', 'calibrated-offsets', 'calibrated-24'),
        default='board-pnp',
        help="Camera-frame cube pose solver (default: board-pnp).",
    )
    parser.add_argument(
        '--cube-calibration',
        type=str,
        default=None,
        help=("Calibrated AprilTag cube YAML; required by calibrated-offsets "
              "and calibrated-24."),
    )
    parser.add_argument(
        '--cube-min-tag-side',
        type=float,
        default=DEFAULT_24_MIN_TAG_SIDE_PX,
        help=("Minimum native AprilTag3 tag side in pixels "
              f"(default: {DEFAULT_24_MIN_TAG_SIDE_PX:g})."),
    )
    parser.add_argument(
        '--cube-min-decision-margin',
        type=float,
        default=DEFAULT_24_MIN_DECISION_MARGIN,
        help=("Minimum native AprilTag3 decoding margin "
              f"(default: {DEFAULT_24_MIN_DECISION_MARGIN:g})."),
    )
    parser.add_argument(
        '--cube-min-color-score',
        type=float,
        default=DEFAULT_24_MIN_COLOR_SCORE,
        help=("Minimum YAML quiet-zone color score in [0, 1] "
              f"(default: {DEFAULT_24_MIN_COLOR_SCORE:g})."),
    )
    parser.add_argument(
        '--cube-color-weight-floor',
        type=float,
        default=DEFAULT_24_COLOR_WEIGHT_FLOOR,
        help=("Minimum pose-weight multiplier before color scoring "
              f"(default: {DEFAULT_24_COLOR_WEIGHT_FLOOR:g})."),
    )
    parser.add_argument(
        '--cube-filter-alpha',
        type=float,
        default=DEFAULT_24_FILTER_ALPHA,
        help=("Shared 24-tag position/orientation EMA alpha "
              f"(default: {DEFAULT_24_FILTER_ALPHA:g})."),
    )
    parser.add_argument(
        '--cube-max-reprojection-error',
        type=float,
        default=DEFAULT_24_MAX_REPROJECTION_ERROR_PX,
        help=("Maximum 24-tag PnP reprojection RMS in pixels "
              f"(default: {DEFAULT_24_MAX_REPROJECTION_ERROR_PX:g})."),
    )
    args = parser.parse_args()
    cube_config_path = resolve_cube_config_path(args.cube)

    # Use config values, CLI args override
    # ZMQ port from unified config_loader (control.yaml)
    port = args.port if args.port is not None else cube_port()
    process_noise = args.process_noise if args.process_noise is not None else cfg['rotation_filter']['process_noise']
    measurement_noise = args.measurement_noise if args.measurement_noise is not None else cfg['rotation_filter']['measurement_noise']
    alpha = args.alpha if args.alpha is not None else cfg['position_filter']['alpha']

    print(f"Filter params: process_noise={process_noise}, measurement_noise={measurement_noise}, alpha={alpha}")
    print(f"World frame sampling: {args.world_samples} frames")

    observer = CubeWorldObserver(
        visualize=args.preview,
        zmq_port=port,
        process_noise=process_noise,
        measurement_noise=measurement_noise,
        alpha=alpha,
        world_sample_frames=args.world_samples,
        cube_config_path=cube_config_path,
        camera_backend=args.camera_backend,
        camera_device=args.camera_device,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_fps=args.camera_fps,
        world_tag_family=args.world_tag_family,
        world_tag_id=args.world_tag_id,
        world_tag_size=args.world_tag_size,
        debug_image_port=args.debug_image_pub,
        debug_image_every=args.debug_image_every,
        solution_gate_deg=args.solution_gate_deg,
        solution_gate_reset_after=args.solution_gate_reset,
        debug_face_colors=args.debug_face_colors,
        auto_fast_roi=args.auto_fast_roi,
        fast_roi_padding=args.fast_roi_padding,
        cube_pose_method=args.cube_pose_method,
        cube_calibration_path=args.cube_calibration,
        cube_min_tag_side=args.cube_min_tag_side,
        cube_min_decision_margin=args.cube_min_decision_margin,
        cube_min_color_score=args.cube_min_color_score,
        cube_color_weight_floor=args.cube_color_weight_floor,
        cube_filter_alpha=args.cube_filter_alpha,
        cube_max_reprojection_error=args.cube_max_reprojection_error,
    )
    try:
        observer.run()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        observer.cleanup()


if __name__ == "__main__":
    main()
