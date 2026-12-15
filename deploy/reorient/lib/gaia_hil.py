# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Live single-environment Gaia20 hardware-in-the-loop mirroring."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from mjlab.viewer import NativeMujocoViewer

from deploy.reorient.lib.hand_driver import (
    GAIA20_ACTION_JOINT_NAMES_16,
    GAIA20_SIM_JOINT_NAMES_20,
    _gaia20_active16_from_qpos20,
)


class GaiaHilDriver(Protocol):
    def home(self) -> None: ...

    def write_target(self, joint_targets: np.ndarray) -> None: ...

    def read_encoders(self) -> np.ndarray: ...

    def disable_motors(self) -> None: ...

    def joint_names_in_encoder_order(self) -> tuple[str, ...]: ...


class GaiaHilMirrorEnv:
    """Mirror one wrapped simulation environment to one physical Gaia20 hand."""

    def __init__(
        self,
        env: Any,
        *,
        driver: GaiaHilDriver | None,
        log_file: str | Path,
    ) -> None:
        if env.num_envs != 1:
            raise ValueError(
                f"Gaia HIL requires exactly one environment, got {env.num_envs}"
            )
        self.env = env
        self.driver = driver
        self.log_file = Path(log_file)
        self._closed = False
        self._start_time = time.monotonic()
        self._timestamps: list[float] = []
        self._targets: list[np.ndarray] = []
        self._sim_qpos: list[np.ndarray] = []
        self._real_qpos: list[np.ndarray] = []
        self._dones: list[bool] = []

        robot = self.unwrapped.scene["robot"]
        sim_joint_names = tuple(robot.joint_names)
        if sim_joint_names != GAIA20_SIM_JOINT_NAMES_20:
            raise ValueError(
                "Gaia HIL simulation joint order mismatch: "
                f"got {sim_joint_names}, expected {GAIA20_SIM_JOINT_NAMES_20}"
            )

        action_term = self.unwrapped.action_manager.get_term("joint_pos")
        target_names = tuple(action_term.target_names)
        if target_names != GAIA20_ACTION_JOINT_NAMES_16:
            raise ValueError(
                "Gaia HIL action target order mismatch: "
                f"got {target_names}, expected {GAIA20_ACTION_JOINT_NAMES_16}"
            )
        if self.driver is not None:
            encoder_names = tuple(self.driver.joint_names_in_encoder_order())
            if encoder_names != GAIA20_SIM_JOINT_NAMES_20:
                raise ValueError(
                    "Gaia HIL physical encoder order mismatch: "
                    f"got {encoder_names}, expected {GAIA20_SIM_JOINT_NAMES_20}"
                )

        if self.driver is not None:
            self.driver.home()
            initial_qpos = self._read_real_active()
        else:
            initial_qpos = self._read_sim_active()
        self._last_target = initial_qpos.copy()

        mode = "ARMED" if self.driver is not None else "DRY-RUN"
        print(f"[hil] {mode}: env=0 joints=16 log={self.log_file}")

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    @property
    def unwrapped(self) -> Any:
        return self.env.unwrapped

    def get_observations(self) -> Any:
        return self.env.get_observations()

    def reset(self) -> Any:
        try:
            result = self.env.reset()
            self._home_hardware()
            return result
        except BaseException:
            self._safe_disable("reset failure")
            raise

    def step(self, actions: torch.Tensor) -> tuple[Any, ...]:
        try:
            result = self.env.step(actions)
            done = self._extract_done(result)
            if done:
                self._home_hardware()
                target = self._last_target.copy()
            else:
                target = self._read_processed_target()
                self._validate_target(target)
                if self.driver is not None:
                    self.driver.write_target(target)
                self._last_target = target.copy()

            sim_qpos = self._read_sim_active()
            real_qpos = (
                self._read_real_active()
                if self.driver is not None
                else np.full(16, np.nan, dtype=np.float64)
            )
            self._append_record(target, sim_qpos, real_qpos, done)
            return result
        except BaseException:
            self._safe_disable("control step failure")
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._write_log()
        finally:
            self._safe_disable("viewer closed")
            self.env.close()

    def _read_processed_target(self) -> np.ndarray:
        action_term = self.unwrapped.action_manager.get_term("joint_pos")
        target = action_term.processed_action[0].detach().cpu().numpy()
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (16,):
            raise RuntimeError(
                f"Gaia HIL expected processed target shape (16,), got {target.shape}"
            )
        return target

    def _read_sim_active(self) -> np.ndarray:
        qpos20 = (
            self.unwrapped.scene["robot"].data.joint_pos[0]
            .detach()
            .cpu()
            .numpy()
        )
        return _gaia20_active16_from_qpos20(qpos20)

    def _read_real_active(self) -> np.ndarray:
        if self.driver is None:
            raise RuntimeError("Cannot read physical encoders in dry-run mode")
        qpos20 = np.asarray(self.driver.read_encoders(), dtype=np.float64)
        if qpos20.shape != (20,):
            raise RuntimeError(
                f"Gaia HIL expected physical encoder shape (20,), got {qpos20.shape}"
            )
        if not np.isfinite(qpos20).all():
            raise RuntimeError("Gaia HIL received non-finite physical encoder values")
        return _gaia20_active16_from_qpos20(qpos20)

    def _validate_target(self, target: np.ndarray) -> None:
        if not np.isfinite(target).all():
            raise RuntimeError("Gaia HIL refuses non-finite processed targets")

    @staticmethod
    def _extract_done(result: tuple[Any, ...]) -> bool:
        if len(result) < 3:
            raise RuntimeError(
                f"Gaia HIL expected env.step result with at least 3 values, got {len(result)}"
            )
        dones = result[2]
        if not isinstance(dones, torch.Tensor) or dones.numel() != 1:
            raise RuntimeError(
                "Gaia HIL expected one tensor done flag, "
                f"got {type(dones).__name__} shape={getattr(dones, 'shape', None)}"
            )
        return bool(dones.reshape(-1)[0].item())

    def _home_hardware(self) -> None:
        if self.driver is not None:
            self.driver.home()
            self._last_target = self._read_real_active()
        else:
            self._last_target = self._read_sim_active()

    def _safe_disable(self, reason: str) -> None:
        if self.driver is None:
            return
        try:
            self.driver.disable_motors()
        except Exception as exc:
            print(f"[hil] WARN: motor disable failed after {reason}: {exc}")

    def _append_record(
        self,
        target: np.ndarray,
        sim_qpos: np.ndarray,
        real_qpos: np.ndarray,
        done: bool,
    ) -> None:
        self._timestamps.append(time.monotonic() - self._start_time)
        self._targets.append(target.copy())
        self._sim_qpos.append(sim_qpos.copy())
        self._real_qpos.append(real_qpos.copy())
        self._dones.append(done)

    def _write_log(self) -> None:
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        target = self._stack_records(self._targets)
        sim_qpos = self._stack_records(self._sim_qpos)
        real_qpos = self._stack_records(self._real_qpos)
        timestamps = np.asarray(self._timestamps, dtype=np.float64)

        sim_rmse = self._rmse_by_joint(target, sim_qpos)
        real_rmse = self._rmse_by_joint(target, real_qpos)
        sim_max_error = self._max_abs_error_by_joint(target, sim_qpos)
        real_max_error = self._max_abs_error_by_joint(target, real_qpos)
        lag_s = self._estimate_lag_seconds(timestamps, target, real_qpos)
        np.savez_compressed(
            self.log_file,
            joint_names=np.asarray(GAIA20_ACTION_JOINT_NAMES_16),
            timestamp_s=timestamps,
            target=target,
            sim_qpos=sim_qpos,
            real_qpos=real_qpos,
            sim_error=sim_qpos - target,
            real_error=real_qpos - target,
            done=np.asarray(self._dones, dtype=np.bool_),
            sim_rmse_rad=sim_rmse,
            real_rmse_rad=real_rmse,
            sim_max_abs_error_rad=sim_max_error,
            real_max_abs_error_rad=real_max_error,
            estimated_real_lag_s=lag_s,
        )
        print(f"[hil] saved {len(timestamps)} samples to {self.log_file}")
        if len(timestamps) > 0:
            sim_mean = float(np.nanmean(sim_rmse))
            real_text = (
                f"{float(np.nanmean(real_rmse)):.4f}rad"
                if np.isfinite(real_rmse).any()
                else "n/a (dry-run)"
            )
            print(f"[hil] mean RMSE: sim={sim_mean:.4f}rad real={real_text}")
            if np.isfinite(real_max_error).any():
                print(
                    "[hil] maximum absolute error: "
                    f"sim={float(np.nanmax(sim_max_error)):.4f}rad "
                    f"real={float(np.nanmax(real_max_error)):.4f}rad"
                )

    @staticmethod
    def _stack_records(records: list[np.ndarray]) -> np.ndarray:
        if not records:
            return np.empty((0, 16), dtype=np.float64)
        return np.stack(records).astype(np.float64, copy=False)

    @staticmethod
    def _rmse_by_joint(target: np.ndarray, actual: np.ndarray) -> np.ndarray:
        if target.shape[0] == 0 or not np.isfinite(actual).any():
            return np.full(16, np.nan, dtype=np.float64)
        return np.sqrt(np.nanmean(np.square(actual - target), axis=0))

    @staticmethod
    def _max_abs_error_by_joint(
        target: np.ndarray, actual: np.ndarray
    ) -> np.ndarray:
        if target.shape[0] == 0 or not np.isfinite(actual).any():
            return np.full(16, np.nan, dtype=np.float64)
        return np.nanmax(np.abs(actual - target), axis=0)

    @staticmethod
    def _estimate_lag_seconds(
        timestamps: np.ndarray,
        target: np.ndarray,
        actual: np.ndarray,
        max_lag_steps: int = 10,
    ) -> np.ndarray:
        lag_s = np.full(16, np.nan, dtype=np.float64)
        if len(timestamps) < 4 or not np.isfinite(actual).all():
            return lag_s
        dt = float(np.median(np.diff(timestamps)))
        if not np.isfinite(dt) or dt <= 0.0:
            return lag_s
        for joint_idx in range(16):
            command = target[:, joint_idx]
            measured = actual[:, joint_idx]
            if np.ptp(command) < 1.0e-3:
                continue
            best_lag = 0
            best_mse = float("inf")
            max_lag = min(max_lag_steps, len(command) - 2)
            for candidate in range(max_lag + 1):
                if candidate == 0:
                    command_view = command
                    measured_view = measured
                else:
                    command_view = command[:-candidate]
                    measured_view = measured[candidate:]
                mse = float(np.mean(np.square(measured_view - command_view)))
                if mse < best_mse:
                    best_mse = mse
                    best_lag = candidate
            lag_s[joint_idx] = best_lag * dt
        return lag_s


class GaiaHilNativeViewer(NativeMujocoViewer):
    """Native viewer with playback speed locked to real time for hardware."""

    def increase_speed(self) -> None:
        print("[hil] viewer speed is locked at 1x while hardware mirroring is active")

    def decrease_speed(self) -> None:
        print("[hil] viewer speed is locked at 1x while hardware mirroring is active")

    def reset_speed(self) -> None:
        super().reset_speed()
