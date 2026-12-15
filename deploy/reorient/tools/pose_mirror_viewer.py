#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pose-mirror viewer: watch the real cube pose (vision) against the goal
ghost in the MuJoCo digital twin — NO policy, NO hand hardware.

Purpose (autoresearch debug tool): verify the whole vision→tag-frame→viewer
chain end-to-end while rotating the cube BY HAND:

  1. Tracking: the sim cube mirrors the live vision pose (calibrated mode,
     same code path as play_real --viz-cube-position-mode calibrated).
  2. Face-color consistency: sim cube / goal ghost use the same colored
     texture as the observer preview's face mask — mismatched colors reveal
     a frame-convention error (e.g. CUBE_FRAME_CORRECTION).
  3. Target detection: rotate the real cube until it visually matches the
     ghost. The HUD prints the geodesic error, the policy's 6D rotation
     error input, and lights "AT TARGET" when the error stays below the
     success threshold (0.35 rad) for the hold time (2.5 s). If the cube is
     physically aligned with the ghost but the error stays large, the frame
     chain is wrong — and the 6D vector shows the residual structure.

Keys (typed in the terminal, then Enter):
  <empty>/n  next goal (cycles the 6 canonical face-aligned goals)
  m          MEASURE frame residual R_delta = quat_vision * goal^-1.
             Align the real cube to the ghost, press m. Repeat at >=2
             different goals: a CONSTANT residual means a pure rotation
             offset (fixable via CUBE_FRAME_CORRECTION); a VARYING one
             means a mirror/per-face print mismatch (config fix needed).
  c          redo start-position calibration
  q          quit

Usage (from repo root, vision process must be running):
  pixi run -e deploy python deploy/reorient/tools/pose_mirror_viewer.py \
      [--cube-port 5555] [--no-calibration]
"""

from __future__ import annotations

import argparse
import select
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import mujoco
import numpy as np
from stella_reorientation.tasks.reorient.reorient_constants import (
    TAG_IN_PALM_POS,
    TAG_IN_PALM_QUAT_WXYZ,
)

from deploy.reorient.lib.frame_transform import (
    quat_apply,
    quat_conjugate,
    quat_mul,
)
from deploy.reorient.lib.hand_driver import Gaia20MockHandDriver
from deploy.reorient.lib.real_hand_env import RealHandEnv
from deploy.reorient.lib.real_hand_env_cfg import make_real_hand_env_cfg
from deploy.reorient.lib.zmq_bridge import CubeReceiver
from deploy.reorient.scripts.play_real import (
    _FACE_BASE_QUATS,
    _draw_goal_overlay_fixed,
    _tag_pose_to_mjworld,
    _viz_mj_data,
    _write_cube_to_sim_for_viz,
    quat_geodesic,
)

SUCCESS_THR_RAD = 0.35
HOLD_SEC = 2.5

# Same values as the policy sidecar config.json — avoids loading the ONNX
# just to build the env cfg.
_SIDECAR = {
    "action_scale": 0.5,
    "ema_alpha": 0.5,
    "warmup_time_s": 0.4,
    "ctrl_dt": 0.05,
    "history_len": 3,
    "control_mode": "absolute",
}


def _ori_error_6d(cube_quat_wxyz: np.ndarray, goal_quat_wxyz: np.ndarray) -> np.ndarray:
    """Policy's goal_rot_err_6d input (tag frame). Identity at target →
    [0,1,0, 0,0,1]. Mirrors real_hand_obs.goal_rot_err_6d_from_zmq."""
    import torch
    from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv
    from mjlab.utils.lab_api.math import quat_mul as ml_quat_mul

    cube = torch.from_numpy(cube_quat_wxyz).float().unsqueeze(0)
    goal = torch.from_numpy(goal_quat_wxyz).float().unsqueeze(0)
    q_err = ml_quat_mul(cube, quat_inv(goal))
    rot = matrix_from_quat(q_err)
    return rot.reshape(1, 9)[0, 3:].numpy()


_AXIS_COLORS = (
    np.array([1.0, 0.2, 0.2, 0.9], dtype=np.float32),   # X red
    np.array([0.2, 1.0, 0.2, 0.9], dtype=np.float32),   # Y green
    np.array([0.3, 0.5, 1.0, 0.9], dtype=np.float32),   # Z blue
)


def _measure_residual(cube_quat_wxyz: np.ndarray, goal_quat_wxyz: np.ndarray,
                      goal_idx: int, history: list) -> None:
    """Print residual R_delta = cube * goal^-1 as matrix / axis-angle /
    nearest axis-aligned rotation, and cross-measurement consistency."""
    from scipy.spatial.transform import Rotation

    from deploy.reorient.lib.frame_transform import quat_mul as ft_quat_mul

    def qinv(q):
        return np.array([q[0], -q[1], -q[2], -q[3]])

    delta = ft_quat_mul(cube_quat_wxyz, qinv(goal_quat_wxyz))
    delta = delta / np.linalg.norm(delta)
    rot = Rotation.from_quat([delta[1], delta[2], delta[3], delta[0]])
    mat = rot.as_matrix()
    rv = rot.as_rotvec()
    ang = np.rad2deg(np.linalg.norm(rv))
    axis = rv / max(np.linalg.norm(rv), 1e-12)
    euler = rot.as_euler("xyz", degrees=True)

    # nearest of the 24 axis-aligned rotations
    best_name, best_deg = None, 1e9
    axes = []
    for a in range(3):
        for s in (1.0, -1.0):
            v = np.zeros(3)
            v[a] = s
            axes.append(v)
    for x in axes:
        for y in axes:
            if abs(float(np.dot(x, y))) > 0.5:
                continue
            z = np.cross(x, y)
            cand = np.stack([x, y, z], axis=1)  # columns = new axes
            d = Rotation.from_matrix(cand.T @ mat).magnitude()
            if np.rad2deg(d) < best_deg:
                best_deg = float(np.rad2deg(d))
                best_name = (f"X->{x.astype(int)} Y->{y.astype(int)} "
                             f"Z->{z.astype(int)}")
    print(f"\n=== MEASUREMENT @ goal#{goal_idx} ===")
    print(f"R_delta (cube * goal^-1) matrix:\n{np.array2string(mat, precision=3, suppress_small=True)}")
    print(f"axis-angle: {ang:.1f}° about ({axis[0]:+.2f},{axis[1]:+.2f},{axis[2]:+.2f})")
    print(f"euler xyz: ({euler[0]:+.1f},{euler[1]:+.1f},{euler[2]:+.1f})°")
    print(f"nearest axis-aligned rotation: {best_name} (off by {best_deg:.1f}°)")
    history.append((goal_idx, delta, mat))
    if len(history) >= 2:
        from deploy.reorient.scripts.play_real import quat_geodesic as qg
        print("residual consistency across measurements:")
        for i in range(1, len(history)):
            d = qg(history[i][1], history[i - 1][1])
            print(f"  goal#{history[i-1][0]} -> goal#{history[i][0]}: "
                  f"residual delta changed by {np.rad2deg(d):.1f}°")
        print("(constant => pure rotation offset, fix via CUBE_FRAME_CORRECTION;\n"
              " varying  => mirror / per-face print mismatch, config fix needed)")
    print("=" * 40 + "\n", flush=True)


def _draw_frame_axes(viewer, pos: np.ndarray, quat_wxyz: np.ndarray,
                     length: float, start_idx: int) -> int:
    """Draw 3 axis arrows (X/Y/Z = R/G/B) of a frame into user_scn slots
    [start_idx, start_idx+3). Returns the next free slot index."""
    from deploy.reorient.scripts.play_real import _quat_wxyz_to_mat

    rot = _quat_wxyz_to_mat(quat_wxyz)
    for axis in range(3):
        idx = start_idx + axis
        if idx >= len(viewer.user_scn.geoms):
            return idx
        g = viewer.user_scn.geoms[idx]
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        direction = rot[:, axis] * length
        mujoco.mjv_connector(
            g, mujoco.mjtGeom.mjGEOM_ARROW, 0.0035,
            np.asarray(pos, dtype=np.float64),
            np.asarray(pos, dtype=np.float64) + direction,
        )
        g.rgba[:] = _AXIS_COLORS[axis]
    return start_idx + 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cube-port", type=int, default=5555)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--no-calibration", action="store_true",
                    help="Skip the start position calibration (viz uses raw pose)")
    ap.add_argument("--viz-goal-offset", default="0,-0.16,0.04")
    args = ap.parse_args()
    goal_offset = np.array([float(x) for x in args.viz_goal_offset.split(",")])

    print("[1/4] connecting to vision stream ...")
    cube_recv = CubeReceiver(port=args.cube_port, host=args.host)

    print("[2/4] building sim (mock driver — no hand hardware) ...")
    cfg = make_real_hand_env_cfg(policy_config=_SIDECAR)
    cfg.observations["policy"].enable_corruption = False
    driver = Gaia20MockHandDriver()
    env = RealHandEnv(cfg=cfg, hand_driver=driver)
    env._cube_zmq = cube_recv
    env.reset()
    print("      sim ready (hand at mock home pose)")

    # cube_ref_pos in tag frame (same derivation as play_real)
    mj_data_ref = _viz_mj_data(env)
    cube_body_id = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, "object/cube")
    palm_body_id = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/right_palm_link")
    cube_pos_w = np.asarray(mj_data_ref.xpos[cube_body_id])
    palm_pos_w = np.asarray(mj_data_ref.xpos[palm_body_id])
    palm_quat_w = np.asarray(mj_data_ref.xquat[palm_body_id])
    tag_pos_w = palm_pos_w + quat_apply(palm_quat_w, np.asarray(TAG_IN_PALM_POS))
    tag_quat_w = quat_mul(palm_quat_w, np.asarray(TAG_IN_PALM_QUAT_WXYZ))
    cube_ref_pos = quat_apply(quat_conjugate(tag_quat_w), cube_pos_w - tag_pos_w)
    print(f"      cube_ref_pos (tag): ({cube_ref_pos[0]:+.4f}, {cube_ref_pos[1]:+.4f}, {cube_ref_pos[2]:+.4f})")

    cube_recv.set_fallback_pose(cube_ref_pos)
    print("[3/4] waiting for first vision sample (10s timeout) ...")
    t0 = time.time()
    while not cube_recv.has_valid_sample():
        if time.time() - t0 > 10.0:
            print("      WARNING: no vision sample — is the vision process running "
                  "and the cube visible? continuing with fallback pose")
            break
        time.sleep(0.1)
    else:
        print("      vision stream OK")
        if not args.no_calibration:
            off = cube_recv.calibrate_position_to(cube_ref_pos)
            print(f"      position calibration offset: {off}")

    print("[4/4] launching viewer ...")
    env.sim.mj_model.vis.quality.shadowsize = 0
    env.sim.mj_model.vis.quality.offsamples = 0
    viewer_data = mujoco.MjData(env.sim.mj_model)
    viewer_data.qpos[:] = _viz_mj_data(env).qpos
    mujoco.mj_forward(env.sim.mj_model, viewer_data)
    viewer = mujoco.viewer.launch_passive(
        env.sim.mj_model, viewer_data, show_left_ui=False, show_right_ui=False)

    goal_idx = 0
    goal_quat = _FACE_BASE_QUATS[goal_idx].copy()
    _cs = getattr(cube_recv, "cube_size", None)
    cube_size = float(_cs) if _cs else 0.054

    print("\n" + "=" * 76)
    print("POSE MIRROR VIEWER running.")
    print("  Rotate the cube BY HAND. Match its colored faces to the ghost.")
    print("  Keys: [Enter]/n = next goal | c = recalibrate | q = quit")
    print("=" * 76 + "\n")

    hold_since = None
    last_print = 0.0
    running = True
    measurements: list = []
    cube_pos_tag, cube_quat_tag = cube_recv.calibrated_latest()
    stdin_ok = sys.stdin.isatty()  # background/CI runs: skip key handling
    if not stdin_ok:
        print("(stdin is not a tty — keyboard commands disabled; "
              "goal stays #0. Run in a terminal for keys.)")
    try:
        while running and viewer.is_running():
            loop_t = time.time()

            # stdin key handling (line-buffered: key + Enter)
            if stdin_ok:
                try:
                    if select.select([sys.stdin], [], [], 0)[0]:
                        line = sys.stdin.readline()
                        if line == "":      # EOF — stop reading stdin
                            stdin_ok = False
                            continue
                        cmd = line.strip().lower()
                        if cmd in ("", "n"):
                            goal_idx = (goal_idx + 1) % len(_FACE_BASE_QUATS)
                            goal_quat = _FACE_BASE_QUATS[goal_idx].copy()
                            hold_since = None
                            print(f">>> goal #{goal_idx} = {_FACE_BASE_QUATS[goal_idx]}")
                        elif cmd == "m":
                            _measure_residual(cube_quat_tag, goal_quat,
                                              goal_idx, measurements)
                        elif cmd == "c":
                            off = cube_recv.calibrate_position_to(cube_ref_pos)
                            cube_pos_tag, cube_quat_tag = cube_recv.calibrated_latest()
                            print(f">>> recalibrated, offset: {off}")
                        elif cmd == "q":
                            running = False
                except (EOFError, OSError):
                    stdin_ok = False

            cube_pos_tag, cube_quat_tag = cube_recv.calibrated_latest()

            # Viewer mirror uses the same direct pose path as play_real.
            viewer_data.qpos[:] = _viz_mj_data(env).qpos
            mujoco.mj_forward(env.sim.mj_model, viewer_data)
            cube_pos_mj = _write_cube_to_sim_for_viz(
                env, cube_pos_tag, cube_quat_tag, mj_data=viewer_data,
                contact_projection=False)
            if cube_pos_mj is not None:
                _draw_goal_overlay_fixed(
                    viewer, env, goal_quat_tag=goal_quat,
                    cube_size_m=cube_size, goal_offset_tag=goal_offset,
                    mj_data=viewer_data)
                # Axes overlays: cube (mjworld), wrist tag, mjworld origin.
                # Slot 0 is the goal ghost (set inside _draw_goal_overlay_fixed).
                cube_pos_w, cube_quat_w = _tag_pose_to_mjworld(
                    env, cube_pos_tag, cube_quat_tag, mj_data=viewer_data)
                next_idx = _draw_frame_axes(viewer, cube_pos_w, cube_quat_w, 0.06, 1)
                next_idx = _draw_frame_axes(viewer, tag_pos_w, tag_quat_w, 0.08, next_idx)
                next_idx = _draw_frame_axes(
                    viewer, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), 0.10, next_idx)
                viewer.user_scn.ngeom = next_idx
            viewer.sync()

            # policy-input observables
            geo = quat_geodesic(cube_quat_tag, goal_quat)
            if geo < SUCCESS_THR_RAD:
                if hold_since is None:
                    hold_since = time.time()
            else:
                hold_since = None
            at_target = hold_since is not None and (time.time() - hold_since) >= HOLD_SEC

            if time.time() - last_print > 0.25:
                err6 = _ori_error_6d(cube_quat_tag, goal_quat)
                hold_txt = (f"{time.time() - hold_since:.1f}/{HOLD_SEC}s"
                            if hold_since is not None else "--")
                status = "AT TARGET ✓✓✓" if at_target else (
                    "holding... " + hold_txt if hold_since is not None else "")
                print(
                    f"geo={np.rad2deg(geo):6.1f}° (thr {np.rad2deg(SUCCESS_THR_RAD):.0f}°) "
                    f"| goal#{goal_idx} "
                    f"| 6D=[{err6[0]:+.2f},{err6[1]:+.2f},{err6[2]:+.2f},"
                    f"{err6[3]:+.2f},{err6[4]:+.2f},{err6[5]:+.2f}] "
                    f"| pos_tag=({cube_pos_tag[0]:+.3f},{cube_pos_tag[1]:+.3f},{cube_pos_tag[2]:+.3f}) "
                    f"{status}",
                    flush=True)
                last_print = time.time()

            dt = time.time() - loop_t
            if dt < 1.0 / 30.0:
                time.sleep(1.0 / 30.0 - dt)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        try:
            viewer.close()
        except Exception:
            pass
        cube_recv.close()
        env.close()
    print("pose mirror viewer closed.")


if __name__ == "__main__":
    sys.exit(main())
