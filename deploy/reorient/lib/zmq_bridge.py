#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""ZMQ Communication Bridge for Gaia20 Hand Deploy.

Provides unified ZMQ pub/sub classes for communication between processes:
- GoalPublisher: Publish goal orientation (toreal_viewer.py -> play_real.py)
- GoalReceiver: Receive goal orientation (play_real.py <- toreal_viewer.py)
- CubeReceiver: Receive cube pose (play_real.py <- cube_world_observer.py)

Example:
    >>> from zmq_bridge import GoalPublisher, CubeReceiver
    >>> publisher = GoalPublisher(port=5556)
    >>> publisher.publish(goal_quat)
    >>>
    >>> receiver = CubeReceiver(port=5555)
    >>> quat, pos, valid = receiver.get_pose()
"""
from __future__ import annotations

import json
import threading
import time
from typing import TYPE_CHECKING

import numpy as np
import zmq

if TYPE_CHECKING:
    pass

DEFAULT_CUBE_PORT: int = 5555
"""Default ZMQ port for cube pose (cube_world_observer.py)."""

DEFAULT_GOAL_PORT: int = 5556
"""Default ZMQ port for goal orientation (toreal_viewer.py)."""

_RECEIVER_POLL_INTERVAL: float = 0.001
"""Polling interval for receiver threads in seconds."""


def _normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).copy()
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q /= n
    if q[0] < 0.0:
        q = -q
    return q


def _quat_geodesic(q0: np.ndarray, q1: np.ndarray) -> float:
    q0 = _normalize_quat_wxyz(q0)
    q1 = _normalize_quat_wxyz(q1)
    dot = abs(float(np.dot(q0, q1)))
    dot = min(1.0, max(-1.0, dot))
    return float(2.0 * np.arccos(dot))


def _slerp_quat_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = _normalize_quat_wxyz(q0)
    q1 = _normalize_quat_wxyz(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    alpha = min(1.0, max(0.0, float(alpha)))
    if dot > 0.9995:
        return _normalize_quat_wxyz(q0 + alpha * (q1 - q0))
    theta_0 = np.arccos(dot)
    theta = theta_0 * alpha
    sin_theta = np.sin(theta)
    sin_theta_0 = np.sin(theta_0)
    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return _normalize_quat_wxyz((s0 * q0) + (s1 * q1))


class _CubePoseStabilizer:
    """Reject single-frame vision jumps while accepting persistent changes."""

    def __init__(
        self,
        *,
        pos_alpha: float = 0.45,
        quat_alpha: float = 0.60,
        max_pos_step_m: float = 0.030,
        max_angle_step_rad: float = np.deg2rad(50.0),
        reject_pos_jump_m: float = 0.080,
        reject_angle_jump_rad: float = np.deg2rad(95.0),
        accept_after: int = 3,
    ) -> None:
        self.pos_alpha = float(pos_alpha)
        self.quat_alpha = float(quat_alpha)
        self.max_pos_step_m = float(max_pos_step_m)
        self.max_angle_step_rad = float(max_angle_step_rad)
        self.reject_pos_jump_m = float(reject_pos_jump_m)
        self.reject_angle_jump_rad = float(reject_angle_jump_rad)
        self.accept_after = int(max(1, accept_after))
        self._pos: np.ndarray | None = None
        self._quat: np.ndarray | None = None
        self._pending_pos: np.ndarray | None = None
        self._pending_quat: np.ndarray | None = None
        self._pending_count = 0

    def reset(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._pos = np.asarray(pos, dtype=np.float64).copy()
        self._quat = _normalize_quat_wxyz(quat_wxyz)
        self._pending_pos = None
        self._pending_quat = None
        self._pending_count = 0
        return self._pos.copy(), self._quat.copy()

    def update(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        target_pos = np.asarray(pos, dtype=np.float64)
        target_quat = _normalize_quat_wxyz(quat_wxyz)
        if self._pos is None or self._quat is None:
            return self.reset(target_pos, target_quat)

        pos_dist = float(np.linalg.norm(target_pos - self._pos))
        angle = _quat_geodesic(self._quat, target_quat)
        is_jump = (
            pos_dist > self.reject_pos_jump_m
            or angle > self.reject_angle_jump_rad
        )
        if is_jump:
            if (
                self._pending_pos is not None
                and self._pending_quat is not None
                and float(np.linalg.norm(target_pos - self._pending_pos)) < 0.030
                and _quat_geodesic(self._pending_quat, target_quat) < np.deg2rad(35.0)
            ):
                self._pending_count += 1
            else:
                self._pending_pos = target_pos.copy()
                self._pending_quat = target_quat.copy()
                self._pending_count = 1
            if self._pending_count < self.accept_after:
                return self._pos.copy(), self._quat.copy()
            self._pos = self._pending_pos.copy()
            self._quat = self._pending_quat.copy()
            self._pending_pos = None
            self._pending_quat = None
            self._pending_count = 0
            return self._pos.copy(), self._quat.copy()

        self._pending_pos = None
        self._pending_quat = None
        self._pending_count = 0

        pos_delta = target_pos - self._pos
        pos_step_norm = float(np.linalg.norm(pos_delta))
        if pos_step_norm > 1e-9:
            pos_step = min(self.pos_alpha, self.max_pos_step_m / pos_step_norm)
            self._pos = self._pos + pos_step * pos_delta

        if angle > 1e-9:
            quat_step = min(self.quat_alpha, self.max_angle_step_rad / angle)
            self._quat = _slerp_quat_wxyz(self._quat, target_quat, quat_step)

        return self._pos.copy(), self._quat.copy()


class GoalPublisher:
    """Publish goal orientation via ZMQ.

    Publishes goal quaternion in MuJoCo convention (w, x, y, z) to subscribers.
    Used by toreal_viewer.py to send goals to play_real.py.

    Attributes:
        port: ZMQ port number.

    Example:
        >>> publisher = GoalPublisher(port=5556)
        >>> goal_quat = np.array([1.0, 0.0, 0.0, 0.0])  # Identity
        >>> publisher.publish(goal_quat)
        >>> publisher.close()
    """

    def __init__(self, port: int = DEFAULT_GOAL_PORT) -> None:
        """Initialize goal publisher.

        Args:
            port: ZMQ port to bind to.
        """
        self.port = port
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUB)
        self._socket.bind(f"tcp://*:{port}")
        print(f"GoalPublisher started on port {port}")

    def __repr__(self) -> str:
        """Return string representation."""
        return f"GoalPublisher(port={self.port})"

    def publish(self, goal_quat: np.ndarray) -> None:
        """Publish goal quaternion.

        Args:
            goal_quat: Goal orientation quaternion (w, x, y, z).
        """
        msg = {
            'timestamp': time.time(),
            'goal': {
                'orientation': {
                    'w': float(goal_quat[0]),
                    'x': float(goal_quat[1]),
                    'y': float(goal_quat[2]),
                    'z': float(goal_quat[3]),
                }
            }
        }
        self._socket.send_string(json.dumps(msg))

    def close(self) -> None:
        """Close the publisher and release resources."""
        self._socket.close()
        self._context.term()


class GoalReceiver:
    """Receive goal orientation from toreal_viewer.py via ZMQ.

    Runs a background thread to continuously receive goal updates.
    Returns the latest received goal quaternion in MuJoCo convention (w, x, y, z).

    Attributes:
        port: ZMQ port number.
        goal_count: Number of goals received.

    Example:
        >>> receiver = GoalReceiver(port=5556)
        >>> goal_quat = receiver.get_goal()  # Returns (w, x, y, z)
        >>> receiver.close()
    """

    def __init__(self, port: int = DEFAULT_GOAL_PORT, host: str = "localhost") -> None:
        """Initialize goal receiver.

        Args:
            port: ZMQ port to connect to.
            host: Host address to connect to.
        """
        self.port = port
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.connect(f"tcp://{host}:{port}")
        self._socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self._socket.setsockopt(zmq.RCVHWM, 1)
        self._socket.setsockopt(zmq.CONFLATE, 1)

        # State
        self._latest_goal = np.array([1.0, 0.0, 0.0, 0.0])  # Identity
        self.goal_count = 0
        self._running = True
        self._lock = threading.Lock()

        # Start receiver thread
        self._thread = threading.Thread(target=self._receiver_loop, daemon=True)
        self._thread.start()

    def __repr__(self) -> str:
        """Return string representation."""
        return f"GoalReceiver(port={self.port}, count={self.goal_count})"

    def get_goal(self) -> np.ndarray:
        """Get the latest goal quaternion.

        Returns:
            Goal quaternion (w, x, y, z).
        """
        with self._lock:
            return self._latest_goal.copy()

    def latest(self) -> np.ndarray:
        """Return latest goal quaternion (wxyz). Identity if no goal received yet.

        Mirrors the ABI consumed by RealHandEnv.step() and play_real so
        downstream consumers no longer need a per-script adapter.

        Returns:
            Goal quaternion (w, x, y, z), identity ``[1, 0, 0, 0]`` until a
            goal arrives over ZMQ.
        """
        with self._lock:
            return self._latest_goal.copy()

    def close(self) -> None:
        """Close the receiver and release resources."""
        self._running = False
        self._socket.close()
        self._context.term()

    def _receiver_loop(self) -> None:
        """Background thread to receive goals."""
        while self._running:
            try:
                data = self._socket.recv(zmq.NOBLOCK)
                msg = json.loads(data.decode('utf-8'))

                if 'goal' in msg:
                    q = msg['goal']['orientation']
                    with self._lock:
                        self._latest_goal = np.array([q['w'], q['x'], q['y'], q['z']])
                        self.goal_count += 1

            except zmq.Again:
                pass
            except (json.JSONDecodeError, KeyError):
                pass
            time.sleep(_RECEIVER_POLL_INTERVAL)


class CubeReceiver:
    """Receive cube pose from cube_world_observer.py via ZMQ.

    Runs a background thread to continuously receive cube pose updates.
    Returns quaternion in MuJoCo convention (w, x, y, z) and position.

    Attributes:
        port: ZMQ port number.
        cube_count: Number of cube poses received.
        world_fixed: Whether the world frame is calibrated.

    Example:
        >>> receiver = CubeReceiver(port=5555)
        >>> quat, pos, valid = receiver.get_pose()
        >>> if valid:
        ...     print(f"Cube at {pos}, orientation {quat}")
        >>> receiver.close()
    """

    def __init__(self, port: int = DEFAULT_CUBE_PORT, host: str = "localhost") -> None:
        """Initialize cube receiver.

        Args:
            port: ZMQ port to connect to.
            host: Host address to connect to.
        """
        self.port = port
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.connect(f"tcp://{host}:{port}")
        self._socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self._socket.setsockopt(zmq.RCVHWM, 1)
        self._socket.setsockopt(zmq.CONFLATE, 1)

        # State (w, x, y, z format for MuJoCo)
        self._latest_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self._latest_pos = np.zeros(3)
        self._position_offset = np.zeros(3)
        self._position_mode = "calibrated"
        self._position_lock_target = np.zeros(3)
        # Cached last *valid* samples (world_fixed=True). ``raw`` is the
        # camera/PnP output; ``stable`` is single-frame-jump filtered and is
        # what policy/viewer consumers use by default.
        # so consumers keep seeing the last good pose if the publisher
        # temporarily drops world_fixed back to False.  Consumers may replace
        # this startup fallback with a task-specific nominal pose via
        # set_fallback_pose().
        self._cached_raw_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self._cached_raw_pos = np.zeros(3)
        self._cached_stable_quat = np.array([1.0, 0.0, 0.0, 0.0])
        self._cached_stable_pos = np.zeros(3)
        self._pose_filter = _CubePoseStabilizer()
        self.cube_count = 0
        self.world_fixed = False
        # Latest cube_size announced by the publisher (meters, full edge length).
        # None until the first message containing the field arrives. Lets
        # consumers (e.g. play_real.py) auto-rescale the sim cube to match the
        # vision-side config without a duplicated CLI knob.
        self.cube_size: float | None = None
        self._running = True
        self._lock = threading.Lock()

        # Start receiver thread
        self._thread = threading.Thread(target=self._receiver_loop, daemon=True)
        self._thread.start()
        print(f"CubeReceiver started on port {port}")

    def __repr__(self) -> str:
        """Return string representation."""
        return f"CubeReceiver(port={self.port}, count={self.cube_count}, world_fixed={self.world_fixed})"

    def get_pose(self) -> tuple[np.ndarray, np.ndarray, bool]:
        """Get the latest cube pose.

        Returns:
            Tuple of (quaternion, position, valid) where:
            - quaternion: Cube orientation (w, x, y, z)
            - position: Cube position (x, y, z)
            - valid: Whether the pose is valid (world frame calibrated)
        """
        with self._lock:
            valid = self.cube_count > 0 and self.world_fixed
            return self._cached_stable_quat.copy(), self._cached_stable_pos.copy(), valid

    def latest(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (cube_pos, cube_quat_wxyz). Caches last valid sample.

        Matches the ABI consumed by RealHandEnv.step() and play_real so
        downstream consumers no longer need a per-script adapter. The cache
        only updates when ``world_fixed=True`` (i.e. a valid sample is in
        flight); before any valid sample arrives (or while world_fixed has
        dropped back to False) the previously cached pose — or the
        (zeros, identity) defaults that match the no-ZMQ fallback in
        RealHandEnv — is returned.

        Returns:
            Tuple of (cube_pos, cube_quat_wxyz), each ``(3,)`` / ``(4,)``.
        """
        with self._lock:
            pos = self._cached_stable_pos.copy() + self._position_offset.copy()
            if self._position_mode == "lock":
                pos = self._position_lock_target.copy()
            elif self._position_mode == "lock_z":
                pos[2] = self._position_lock_target[2]
            return pos, self._cached_stable_quat.copy()

    def raw_latest(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the latest cached valid pose before deploy-side calibration."""
        with self._lock:
            return self._cached_raw_pos.copy(), self._cached_raw_quat.copy()

    def calibrated_latest(self) -> tuple[np.ndarray, np.ndarray]:
        """Return stabilized vision pose plus startup translation calibration.

        Unlike latest(), this intentionally ignores position lock/lock_z. It is
        useful for visualization: the rendered cube stays in the calibrated
        camera/base frame while the policy may still receive a locked position
        to remain inside the training distribution.
        """
        with self._lock:
            pos = self._cached_stable_pos.copy() + self._position_offset.copy()
            return pos, self._cached_stable_quat.copy()

    def set_position_offset(self, offset_xyz: np.ndarray) -> None:
        """Apply a constant translation offset to poses returned by latest()."""
        with self._lock:
            self._position_offset = np.asarray(offset_xyz, dtype=np.float64).copy()

    def set_position_mode(self, mode: str, target_pos_xyz: np.ndarray | None = None) -> None:
        """Select how latest() reports cube position after calibration.

        Modes:
            calibrated: use raw vision + translation offset.
            lock: always report target_pos_xyz while still updating orientation.
            lock_z: report calibrated x/y, but keep z at target_pos_xyz[2].
        """
        if mode not in ("calibrated", "lock", "lock_z"):
            raise ValueError(
                f"Unsupported cube position mode {mode!r}; "
                "expected calibrated, lock or lock_z."
            )
        with self._lock:
            self._position_mode = mode
            if target_pos_xyz is not None:
                self._position_lock_target = np.asarray(target_pos_xyz, dtype=np.float64).copy()

    def calibrate_position_to(self, target_pos_xyz: np.ndarray) -> np.ndarray | None:
        """Set translation offset so the current raw pose equals target_pos_xyz.

        Returns:
            The offset applied, or None if no valid sample is available yet.
        """
        with self._lock:
            if not (self.cube_count > 0 and self.world_fixed):
                return None
            self._position_offset = (
                np.asarray(target_pos_xyz, dtype=np.float64) - self._cached_stable_pos
            )
            return self._position_offset.copy()

    def has_valid_sample(self) -> bool:
        """Return True after at least one world-fixed cube pose has arrived."""
        with self._lock:
            return self.cube_count > 0 and self.world_fixed

    def set_fallback_pose(
        self,
        pos_xyz: np.ndarray,
        quat_wxyz: np.ndarray | None = None,
    ) -> None:
        """Set startup fallback used by latest() before valid vision arrives."""
        if quat_wxyz is None:
            quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0])
        with self._lock:
            if self.cube_count == 0:
                stable_pos = (
                    np.asarray(pos_xyz, dtype=np.float64).copy()
                    - self._position_offset
                )
                stable_quat = _normalize_quat_wxyz(np.asarray(quat_wxyz, dtype=np.float64))
                self._cached_raw_pos = stable_pos.copy()
                self._cached_raw_quat = stable_quat.copy()
                self._cached_stable_pos, self._cached_stable_quat = (
                    self._pose_filter.reset(stable_pos, stable_quat)
                )

    def close(self) -> None:
        """Close the receiver and release resources."""
        self._running = False
        self._socket.close()
        self._context.term()

    def _receiver_loop(self) -> None:
        """Background thread to receive cube pose."""
        while self._running:
            try:
                data = self._socket.recv(zmq.NOBLOCK)
                msg = json.loads(data.decode('utf-8'))

                if 'cube1' in msg:
                    cube = msg['cube1']
                    q = cube['orientation']  # (x, y, z, w) from scipy
                    p = cube['position']
                    with self._lock:
                        # Convert to (w, x, y, z) for MuJoCo
                        self._latest_quat = _normalize_quat_wxyz(
                            np.array([q['w'], q['x'], q['y'], q['z']], dtype=np.float64)
                        )
                        self._latest_pos = np.array(
                            [p['x'], p['y'], p['z']], dtype=np.float64
                        )
                        # world_fixed means world frame is calibrated
                        self.world_fixed = msg.get('world_fixed', False)
                        if self.world_fixed:
                            self._cached_raw_pos = self._latest_pos.copy()
                            self._cached_raw_quat = self._latest_quat.copy()
                            (
                                self._cached_stable_pos,
                                self._cached_stable_quat,
                            ) = self._pose_filter.update(
                                self._cached_raw_pos,
                                self._cached_raw_quat,
                            )
                        # Optional: cube_size (publisher started carrying it after
                        # the cube_tags refactor; keep backward-compat)
                        cs = msg.get('cube_size')
                        if cs is not None:
                            self.cube_size = float(cs)
                        self.cube_count += 1

            except zmq.Again:
                pass
            except (json.JSONDecodeError, KeyError):
                pass
            time.sleep(_RECEIVER_POLL_INTERVAL)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='ZMQ Bridge Test')
    parser.add_argument('--mode', choices=['pub', 'sub'], required=True)
    parser.add_argument('--type', choices=['goal', 'cube'], default='goal')
    args = parser.parse_args()

    if args.mode == 'pub' and args.type == 'goal':
        pub = GoalPublisher()
        try:
            i = 0
            while True:
                quat = np.array([1.0, 0.0, 0.0, 0.0])
                pub.publish(quat)
                if i % 20 == 0:
                    print(f"Published goal {i}")
                i += 1
                time.sleep(0.05)
        except KeyboardInterrupt:
            pub.close()

    elif args.mode == 'sub' and args.type == 'goal':
        recv = GoalReceiver()
        try:
            while True:
                goal = recv.get_goal()
                print(f"Goal: {goal}, count={recv.goal_count}")
                time.sleep(0.5)
        except KeyboardInterrupt:
            recv.close()

    elif args.mode == 'sub' and args.type == 'cube':
        recv = CubeReceiver()
        try:
            while True:
                quat, pos, valid = recv.get_pose()
                print(f"Cube: pos={pos}, quat={quat}, valid={valid}")
                time.sleep(0.5)
        except KeyboardInterrupt:
            recv.close()
