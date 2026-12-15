# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 hardware and mock hand drivers.

Interface contract:
  - home() — block until home pose is reached
  - write_target(qpos: np.ndarray) — (20,) joint targets in radians
  - read_encoders() -> np.ndarray — (20,) current joint angles
  - joint_names_in_encoder_order() -> tuple[str, ...] — verify real-hand vs sim order

Mock drivers run the full RealHandEnv pipeline without hardware. The real
driver uses the pip-installed ``handsdk`` package (imported as ``hand``).
"""
from __future__ import annotations

import abc
import re
import threading
import time
from typing import Tuple

import numpy as np

# Logical 20-joint naming order used to map Gaia20 SDK and MJCF order.

JOINT_NAMES_20: Tuple[str, ...] = (
    "right_finger1_joint1", "right_finger1_joint2", "right_finger1_joint3", "right_finger1_joint4",
    "right_finger2_joint1", "right_finger2_joint2", "right_finger2_joint3", "right_finger2_joint4",
    "right_finger3_joint1", "right_finger3_joint2", "right_finger3_joint3", "right_finger3_joint4",
    "right_finger4_joint1", "right_finger4_joint2", "right_finger4_joint3", "right_finger4_joint4",
    "right_finger5_joint1", "right_finger5_joint2", "right_finger5_joint3", "right_finger5_joint4",
)

GAIA20_SIM_JOINT_NAMES_20: Tuple[str, ...] = (
    "right_thumb_joint_1", "right_thumb_joint_2", "right_thumb_joint_3", "right_thumb_joint_4",
    "right_index_joint_1", "right_index_joint_2", "right_index_joint_3", "right_index_joint_4",
    "right_middle_joint_1", "right_middle_joint_2", "right_middle_joint_3", "right_middle_joint_4",
    "right_ring_joint_1", "right_ring_joint_2", "right_ring_joint_3", "right_ring_joint_4",
    "right_little_joint_1", "right_little_joint_2", "right_little_joint_3", "right_little_joint_4",
)

GAIA20_ACTION_JOINT_NAMES_16: Tuple[str, ...] = (
    "right_thumb_joint_1", "right_thumb_joint_2", "right_thumb_joint_3", "right_thumb_joint_4",
    "right_index_joint_1", "right_index_joint_2", "right_index_joint_3",
    "right_middle_joint_1", "right_middle_joint_2", "right_middle_joint_3",
    "right_ring_joint_1", "right_ring_joint_2", "right_ring_joint_3",
    "right_little_joint_1", "right_little_joint_2", "right_little_joint_3",
)


def _resolve_home_qpos() -> np.ndarray:
    """Build the (20,) home qpos array from REORIENT_JOINT_POS regex dict."""
    from stella_reorientation.tasks.reorient.reorient_constants import (
        REORIENT_JOINT_POS,
    )

    qpos = np.zeros(20, dtype=np.float64)
    for i, name in enumerate(JOINT_NAMES_20):
        for pattern, val in REORIENT_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                qpos[i] = val
                break
        else:
            raise ValueError(f"REORIENT_JOINT_POS has no match for {name}")
    return qpos


def _resolve_gaia20_home_qpos() -> np.ndarray:
    """Build Gaia20's (20,) deploy home qpos from the Gaia training constants."""
    from stella_reorientation.tasks.reorient.config.gaia20_hand.gaia20_constants import (
        GAIA20_REORIENT_JOINT_POS,
    )

    qpos = np.zeros(20, dtype=np.float64)
    for i, name in enumerate(GAIA20_SIM_JOINT_NAMES_20):
        for pattern, val in GAIA20_REORIENT_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                qpos[i] = val
                break
        else:
            raise ValueError(f"GAIA20_REORIENT_JOINT_POS has no match for {name}")
    return qpos


_GAIA20_PASSIVE_POLY = np.array(
    [0.00056309, 0.16688277, 0.34859814, -0.10241536, 0.04765188],
    dtype=np.float64,
)


def _gaia20_active16_from_qpos20(qpos20: np.ndarray) -> np.ndarray:
    qpos20 = np.asarray(qpos20, dtype=np.float64)
    assert qpos20.shape == (20,), f"expected (20,), got {qpos20.shape}"
    name_to_idx = {name: i for i, name in enumerate(GAIA20_SIM_JOINT_NAMES_20)}
    return np.asarray([qpos20[name_to_idx[name]] for name in GAIA20_ACTION_JOINT_NAMES_16], dtype=np.float64)


def _gaia20_fill_passive_joints(qpos20: np.ndarray) -> np.ndarray:
    """Fill non-thumb finger joint4 values from the MJCF equality polynomial."""
    out = np.asarray(qpos20, dtype=np.float64).copy()
    name_to_idx = {name: i for i, name in enumerate(GAIA20_SIM_JOINT_NAMES_20)}
    for finger in ("index", "middle", "ring", "little"):
        joint3_idx = name_to_idx[f"right_{finger}_joint_3"]
        joint4_idx = name_to_idx[f"right_{finger}_joint_4"]
        x = float(out[joint3_idx])
        out[joint4_idx] = float(
            np.polynomial.polynomial.polyval(x, _GAIA20_PASSIVE_POLY)
        )
    return out


def _reorder_qpos20_by_names(
    qpos20: np.ndarray,
    from_names: Tuple[str, ...],
    to_names: Tuple[str, ...],
) -> np.ndarray:
    qpos20 = np.asarray(qpos20, dtype=np.float64)
    assert qpos20.shape == (20,), f"expected (20,), got {qpos20.shape}"
    values = dict(zip(from_names, qpos20, strict=True))
    return np.asarray([values[name] for name in to_names], dtype=np.float64)


def _gaia20_sim_qpos_from_action16(action16: np.ndarray, base_qpos20: np.ndarray) -> np.ndarray:
    action16 = np.asarray(action16, dtype=np.float64)
    assert action16.shape == (16,), f"expected (16,), got {action16.shape}"
    qpos20 = np.asarray(base_qpos20, dtype=np.float64).copy()
    name_to_idx = {name: i for i, name in enumerate(GAIA20_SIM_JOINT_NAMES_20)}
    for name, value in zip(GAIA20_ACTION_JOINT_NAMES_16, action16, strict=True):
        qpos20[name_to_idx[name]] = value
    return _gaia20_fill_passive_joints(qpos20)


# ────────────────── interface ──────────────────

class HandDriverBase(abc.ABC):
    """Driver interface for HandDriver implementations.

    Context manager support lets hardware implementations acquire and release
    their controller while mock implementations remain no-ops.
    """

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False  # don't suppress

    @abc.abstractmethod
    def home(self) -> None: ...

    @abc.abstractmethod
    def write_target(self, joint_targets: np.ndarray) -> None: ...

    @abc.abstractmethod
    def read_encoders(self) -> np.ndarray: ...

    @abc.abstractmethod
    def joint_names_in_encoder_order(self) -> Tuple[str, ...]: ...


# ────────────────── Mock driver ──────────────────

class MockHandDriver(HandDriverBase):
    """In-memory mock: write→read echo with REORIENT home pose initialization.

    - `home()` resets encoder to REORIENT_JOINT_POS (strictly consistent with sim).
    - After `write_target(qpos)`, `read_encoders()` returns the last write value (ideal tracking).
    - Guards against NaN / Inf / shape errors.
    """

    def __init__(self) -> None:
        self._home_qpos = _resolve_home_qpos()
        self._encoders = self._home_qpos.copy()

    def home(self) -> None:
        self._encoders = self._home_qpos.copy()

    def write_target(self, joint_targets: np.ndarray) -> None:
        assert joint_targets.shape == (20,), (
            f"expected (20,), got {joint_targets.shape}"
        )
        assert np.isfinite(joint_targets).all(), "MockHandDriver refuses NaN/Inf"
        self._encoders[:] = joint_targets

    def read_encoders(self) -> np.ndarray:
        return self._encoders.copy()

    def joint_names_in_encoder_order(self) -> Tuple[str, ...]:
        return JOINT_NAMES_20


class Gaia20MockHandDriver(HandDriverBase):
    """In-memory Gaia20 mock using Gaia20 MJCF joint/action order."""

    def __init__(self) -> None:
        self._home_qpos = _resolve_gaia20_home_qpos()
        self._home_qpos = _gaia20_fill_passive_joints(self._home_qpos)
        self._encoders = self._home_qpos.copy()

    def home(self) -> None:
        self._encoders = self._home_qpos.copy()

    def write_target(self, joint_targets: np.ndarray) -> None:
        arr = np.asarray(joint_targets, dtype=np.float64)
        assert np.isfinite(arr).all(), "Gaia20MockHandDriver refuses NaN/Inf"
        if arr.shape == (16,):
            self._encoders = _gaia20_sim_qpos_from_action16(arr, self._encoders)
        elif arr.shape == (20,):
            self._encoders = _gaia20_fill_passive_joints(arr)
        else:
            raise AssertionError(f"expected (16,) or (20,), got {arr.shape}")

    def read_encoders(self) -> np.ndarray:
        return self._encoders.copy()

    def joint_names_in_encoder_order(self) -> Tuple[str, ...]:
        return GAIA20_SIM_JOINT_NAMES_20


class Gaia20HandDriver(HandDriverBase):
    """Gaia20/GaiaHand real-hardware driver via ``hand`` SDK.

    The Gaia20 policy emits 16 active joint targets.  The deploy sim keeps
    20 qpos entries because non-thumb DIP joints exist as passive/equality
    joints in the MJCF.  This driver therefore accepts either (16,) active
    targets or (20,) sim-order qpos, commands the 16 active hardware joints,
    and reports a (20,) encoder vector back to RealHandEnv.

    This class intentionally does not call SDK zero-calibration routines such
    as ``init_hand()`` or ``hand_zero()``.  It only connects, enables motors,
    optionally configures position smoothing, and moves to the Gaia20 training
    home pose.
    """

    def __init__(
        self,
        port: str | None = None,
        baudrate: int = 230400,
        use_slcan: bool = True,
        has_main_board: bool | None = True,
        slcan_tty_baudrate: int = 921600,
        slcan_arbitration_bitrate: int = 1_000_000,
        slcan_data_bitrate: int = 2_000_000,
        smooth_level: int = 3,
        home_duration_s: float = 3.0,
        read_timeout_s: float = 0.035,
        command_speed: float = 1.0,
        encoder_mode: str = "command",
    ):
        self._port = port
        self._baudrate = int(baudrate)
        self._use_slcan = bool(use_slcan)
        self._has_main_board = has_main_board
        self._slcan_tty_baudrate = int(slcan_tty_baudrate)
        self._slcan_arbitration_bitrate = int(slcan_arbitration_bitrate)
        self._slcan_data_bitrate = int(slcan_data_bitrate)
        self._smooth_level = int(smooth_level)
        self._home_duration_s = float(home_duration_s)
        self._read_timeout_s = float(read_timeout_s)
        self._command_speed = float(command_speed)
        if encoder_mode not in ("command", "sync", "async", "broadcast", "background"):
            raise ValueError(
                f"Unsupported GaiaHand encoder_mode {encoder_mode!r}; "
                "expected command, background, sync, async or broadcast."
            )
        self._encoder_mode = encoder_mode
        self._home_qpos20 = _resolve_gaia20_home_qpos()
        self._home_qpos20 = _gaia20_fill_passive_joints(self._home_qpos20)
        self._last_qpos20 = self._home_qpos20.copy()
        self._hand = None
        self._FingerType = None
        self._JointType = None
        self._active_finger_joints = None
        self._encoder_lock = threading.Lock()
        self._actual_qpos20: np.ndarray | None = None
        self._actual_timestamp = 0.0
        self._encoder_thread: threading.Thread | None = None
        self._encoder_running = False
        self._motors_enabled = False

    def __enter__(self):
        create_hand, HandType, FingerType, JointType = self._import_handsdk()
        self._FingerType = FingerType
        self._JointType = JointType
        self._active_finger_joints = (
            (FingerType.THUMB, JointType.JOINT_1),
            (FingerType.THUMB, JointType.JOINT_2),
            (FingerType.THUMB, JointType.JOINT_3),
            (FingerType.THUMB, JointType.JOINT_4),
            (FingerType.INDEX, JointType.JOINT_1),
            (FingerType.INDEX, JointType.JOINT_2),
            (FingerType.INDEX, JointType.JOINT_3),
            (FingerType.MIDDLE, JointType.JOINT_1),
            (FingerType.MIDDLE, JointType.JOINT_2),
            (FingerType.MIDDLE, JointType.JOINT_3),
            (FingerType.RING, JointType.JOINT_1),
            (FingerType.RING, JointType.JOINT_2),
            (FingerType.RING, JointType.JOINT_3),
            (FingerType.LITTLE, JointType.JOINT_1),
            (FingerType.LITTLE, JointType.JOINT_2),
            (FingerType.LITTLE, JointType.JOINT_3),
        )
        self._sdk_finger_joints = (
            (FingerType.THUMB, JointType.JOINT_1),
            (FingerType.THUMB, JointType.JOINT_2),
            (FingerType.THUMB, JointType.JOINT_3),
            (FingerType.THUMB, JointType.JOINT_4),
            (FingerType.INDEX, JointType.JOINT_1),
            (FingerType.INDEX, JointType.JOINT_2),
            (FingerType.INDEX, JointType.JOINT_3),
            (FingerType.MIDDLE, JointType.JOINT_1),
            (FingerType.MIDDLE, JointType.JOINT_2),
            (FingerType.MIDDLE, JointType.JOINT_3),
            (FingerType.RING, JointType.JOINT_1),
            (FingerType.RING, JointType.JOINT_2),
            (FingerType.RING, JointType.JOINT_3),
            (FingerType.LITTLE, JointType.JOINT_1),
            (FingerType.LITTLE, JointType.JOINT_2),
            (FingerType.LITTLE, JointType.JOINT_3),
        )

        kwargs = {
            "port": self._port,
            "baudrate": self._baudrate,
            "use_slcan": self._use_slcan,
            "has_main_board": self._has_main_board,
            "slcan_tty_baudrate": self._slcan_tty_baudrate,
            "slcan_arbitration_bitrate": self._slcan_arbitration_bitrate,
            "slcan_data_bitrate": self._slcan_data_bitrate,
        }
        # Gaia20 has 16 active joints. handsdk's generic GAIA type expects 15
        # positions, while GAIA_16 selects its 16-position protocol variant.
        self._hand = create_hand(HandType.GAIA_16, "right", **kwargs)
        if not self._hand.connect():
            raise RuntimeError(
                f"GaiaHand connect failed: port={self._port!r}, "
                f"use_slcan={self._use_slcan}"
            )
        print(
            f"[gaiahand] connected port={self._port or '(sdk default)'} "
            f"use_slcan={self._use_slcan}"
        )
        if self._smooth_level >= 0 and hasattr(self._hand, "config_pos_lpf_lv"):
            self._hand.config_pos_lpf_lv(device_id=255, level=self._smooth_level)
            time.sleep(0.2)
        if not self._hand.enable_all_motors_broadcast(True):
            raise RuntimeError("GaiaHand enable_all_motors_broadcast(True) failed")
        self._motors_enabled = True
        time.sleep(0.5)
        if self._encoder_mode == "background":
            self._start_background_encoder()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self._stop_background_encoder()
            if self._hand is not None:
                try:
                    self.disable_motors()
                except Exception as e:
                    print(f"[gaiahand] WARN: disable motors failed: {e}")
                try:
                    self._hand.close()
                except Exception:
                    try:
                        self._hand.disconnect()
                    except Exception as e:
                        print(f"[gaiahand] WARN: disconnect failed: {e}")
        finally:
            self._hand = None
        return False

    def disable_motors(self) -> None:
        """Disable all motors immediately; safe to call more than once."""
        if self._hand is None or not self._motors_enabled:
            return
        if not self._hand.enable_all_motors_broadcast(False):
            raise RuntimeError("GaiaHand enable_all_motors_broadcast(False) failed")
        self._motors_enabled = False

    @staticmethod
    def _import_handsdk():
        try:
            from hand import FingerType, HandType, JointType, create_hand
        except ImportError as e:
            raise ImportError(
                "Cannot import Gaia20 SDK. Install it with `pip install handsdk`."
            ) from e
        return create_hand, HandType, FingerType, JointType

    def home(self) -> None:
        current = self.read_encoders()
        steps = max(1, int(self._home_duration_s * 50))
        dt = self._home_duration_s / steps
        for i in range(steps):
            t = (i + 1) / steps
            t_smooth = t * t * (3 - 2 * t)
            q = current + t_smooth * (self._home_qpos20 - current)
            self.write_target(q)
            time.sleep(dt)

    def write_target(self, joint_targets: np.ndarray) -> None:
        assert self._hand is not None, "Gaia20HandDriver must be used as context manager"
        arr = np.asarray(joint_targets, dtype=np.float64)
        if arr.shape == (20,):
            active = _gaia20_active16_from_qpos20(arr)
        elif arr.shape == (16,):
            active = arr.copy()
        else:
            raise AssertionError(f"expected (16,) or (20,), got {arr.shape}")
        assert np.isfinite(active).all(), "Gaia20HandDriver refuses NaN/Inf"

        if hasattr(self._hand, "move_joints_pos"):
            active_by_finger_joint = dict(
                zip(self._active_finger_joints, active, strict=True)
            )
            sdk_active = [
                float(active_by_finger_joint[finger_joint])
                for finger_joint in self._sdk_finger_joints
            ]
            ok = self._hand.move_joints_pos(
                sdk_active,
                speed=self._command_speed,
                use_broadcast=True,
            )
            if ok is False:
                raise RuntimeError("GaiaHand move_joints_pos(..., use_broadcast=True) failed")
        else:
            for (finger, joint), pos in zip(
                self._active_finger_joints, active, strict=True
            ):
                self._hand._hand_instance.set_joint_angle(
                    finger, joint, float(pos), speed=self._command_speed
                )

        qpos20 = self._active16_to_qpos20(active)
        self._last_qpos20 = qpos20

    def read_encoders(self) -> np.ndarray:
        assert self._hand is not None, "Gaia20HandDriver must be used as context manager"
        if self._encoder_mode == "command":
            return self._last_qpos20.copy()
        if self._encoder_mode == "background":
            with self._encoder_lock:
                if self._actual_qpos20 is not None:
                    return self._actual_qpos20.copy()
            return self._last_qpos20.copy()

        return self._read_encoders_blocking(
            sync=self._encoder_mode == "sync",
            use_broadcast=self._encoder_mode == "broadcast",
        )

    def joint_names_in_encoder_order(self) -> Tuple[str, ...]:
        return GAIA20_SIM_JOINT_NAMES_20

    def _active16_to_qpos20(self, active: np.ndarray) -> np.ndarray:
        return _gaia20_sim_qpos_from_action16(active, self._last_qpos20)

    def _read_encoders_blocking(self, *, sync: bool, use_broadcast: bool) -> np.ndarray:
        assert self._hand is not None, "Gaia20HandDriver must be used as context manager"

        active = np.full(16, np.nan, dtype=np.float64)
        instance = getattr(self._hand, "_hand_instance", None)
        if instance is not None and hasattr(instance, "get_all_joints_pos_vel"):
            try:
                telemetry = instance.get_all_joints_pos_vel(
                    sync=sync,
                    timeout_per_motor=self._read_timeout_s,
                    total_timeout=self._read_timeout_s,
                    use_broadcast=use_broadcast,
                )
                for i, finger_joint in enumerate(self._active_finger_joints):
                    row = telemetry.get(finger_joint, {})
                    val = row.get("pos_rad")
                    if val is not None:
                        active[i] = float(val)
            except Exception as e:
                print(f"[gaiahand] WARN: encoder read failed, using last pose: {e}")
        else:
            try:
                raw = self._hand.get_joint_positions(sync=True, timeout=self._read_timeout_s)
                vals = np.asarray([np.nan if v is None else float(v) for v in raw], dtype=np.float64)
                if vals.shape[0] >= 16:
                    active[:] = vals[:16]
            except Exception as e:
                print(f"[gaiahand] WARN: encoder read failed, using last pose: {e}")

        if np.isfinite(active).any():
            last_active = _gaia20_active16_from_qpos20(self._last_qpos20)
            active = np.where(np.isfinite(active), active, last_active)
            self._last_qpos20 = self._active16_to_qpos20(active)
        return self._last_qpos20.copy()

    def _start_background_encoder(self) -> None:
        if self._encoder_thread is not None:
            return
        self._encoder_running = True
        self._encoder_thread = threading.Thread(
            target=self._encoder_loop,
            daemon=True,
            name="gaiahand-encoder",
        )
        self._encoder_thread.start()

    def _stop_background_encoder(self) -> None:
        self._encoder_running = False
        if self._encoder_thread is not None:
            self._encoder_thread.join(timeout=1.0)
            self._encoder_thread = None

    def _encoder_loop(self) -> None:
        while self._encoder_running:
            try:
                qpos = self._read_encoders_blocking(sync=False, use_broadcast=True)
                with self._encoder_lock:
                    self._actual_qpos20 = qpos.copy()
                    self._actual_timestamp = time.monotonic()
            except Exception as e:
                print(f"[gaiahand] WARN: background encoder read failed: {e}")
            time.sleep(0.02)
