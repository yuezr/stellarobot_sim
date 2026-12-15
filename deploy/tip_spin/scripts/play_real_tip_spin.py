#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Real-hand deployment for the tip_spin task family (gaia20_nailong_tip_*).

The policy is **blind** — it sees only joint encoders with history. No camera,
no AprilTag, no goal injection, no ZMQ pipeline.

Pipeline: ONNXPolicy(ckpt) -> make_tip_spin_deploy_env_cfg(task_id=infer_task(ckpt))
         -> TipSpinRealHandEnv(Gaia20HandDriver)
         -> step(20 Hz) — spin runs until Ctrl+C

The task id is recovered from the checkpoint path (``infer_task``) before the
deploy env is built, so a slow/HORA checkpoint picks up the tendon hand model
and its speed caps instead of the fast ``+Z`` defaults. Deploying the HORA
release: ``--ckpt releases/gaia20_nailong_tip_z_slow_hora/policy_seed1.onnx``.

Usage:
    pixi run -e deploy python deploy/tip_spin/scripts/play_real_tip_spin.py \
        [--ckpt PATH] [--port /dev/ttyACM0] [--duration 300]

Quick-start (default ONNX from releases):
    pixi run -e deploy python deploy/tip_spin/scripts/play_real_tip_spin.py

The script:
  1. Homes the hand to the object's grasp pose -- nailong v4 constants
     (default) or an npy-saved object (``--object agility_ball|cube``, or auto
     from the checkpoint's task id) -- smooth interpolation
  2. Resolves the policy task id from the checkpoint path and builds the
     deploy env from the policy sidecar config.json
  3. Runs the blind spin loop until Ctrl+C or --duration expires
  4. On exit, homes back to the cube reorient pose (relaxed, safe)

Tips:
  - Run ``home_tip_spin.py`` first to position the hand, then insert the
    nailong object, then run this script with ``--no-grasp-home``.
  - For the agility-ball release:
    ``--ckpt releases/gaia20_agility_ball_tip_z_slow_hora/policy_seed1.onnx``
    (object auto-detected from the path; --home first with the ball if not
    already holding it).
  - The initial home-to-grasp is the default (it is safer to always home).
    Pass ``--no-grasp-home`` when the object is already in the hand.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))
# The deploy env's editable ``stella_reorientation`` install can point at a
# stale checkout (its .pth is baked at ``pixi install`` time). Resolve the
# package from THIS repo's src/ so tasks always match the scripts' tree.
sys.path.insert(0, str(_REPO_ROOT / "src"))

# Module-level: only stdlib + numpy + torch.
# All mjlab-dependent imports are deferred to main() / class methods,
# avoiding mjlab's eager task-scanner which triggers circular imports.

log = logging.getLogger(__name__)


# ────────────────── grasp pose builder ──────────────────


def _build_v4_grasp_qpos20() -> np.ndarray:
    """Build a (20,) joint command for the nailong v4 grasp pose."""
    import re

    from deploy.reorient.lib.hand_driver import (
        GAIA20_SIM_JOINT_NAMES_20,
        _gaia20_fill_passive_joints,
    )
    from stella_reorientation.assets.objects.inhand_object.nailong_grasp_constants import (
        NAILONG_V4_GRASP_JOINT_POS,
    )

    qpos = np.zeros(20, dtype=np.float64)
    for i, name in enumerate(GAIA20_SIM_JOINT_NAMES_20):
        for pattern, val in NAILONG_V4_GRASP_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                qpos[i] = val
                break
    return _gaia20_fill_passive_joints(qpos)


def _build_npy_grasp_qpos20(name: str) -> np.ndarray:
    """Build a (20,) joint command for an npy-saved object grasp.

    Reads ``cache/<name>_initial_state.npy`` (via the registry's
    ``default_grasp_npy``), the same ``pose_editor`` file the object's training
    env reads, so the real hand homes to exactly the pose that was trained.
    Layout: q20 in ``GAIA20_SIM_JOINT_NAMES_20`` order (mimic joint_4s already
    filled), then object pos/quat, hand y-angle, size, mass, axis.
    """
    from stella_reorientation.assets.objects.inhand_object.spin_object import (
      default_grasp_npy,
    )

    path = default_grasp_npy(name)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; save {name}'s start grasp from pose_editor with C "
            "first (the deploy path reads the same file the training env reads)"
        )
    arr = np.load(path)
    if arr.size < 20:
        raise ValueError(f"{path}: expected >= 20 floats, got {arr.size}")
    return np.asarray(arr[:20], dtype=np.float64)


def _object_for_task(task_id: str) -> str:
    """Map a tip-spin task id back to its registry object name.

    Task ids are ``gaia20_<name>_tip_*``, so the object name is the segment
    between ``gaia20_`` and ``_tip_``. Iterating the registry and matching the
    ``gaia20_<name>_tip_`` prefix is unambiguous -- the object names are
    prefix-disjoint (``agility_ball`` vs ``ball_4cm`` do not collide).
    """
    import stella_reorientation.assets.objects.inhand_object.spin_object as spin

    for name in spin.SPIN_OBJECTS:
        if task_id.startswith(f"gaia20_{name}_tip_"):
            return name
    raise ValueError(
        f"cannot resolve object from task_id {task_id!r}; pass --object explicitly."
    )


# ────────────────── main ──────────────────


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    # Derive the home-able grasp poses from the spin-object registry. Imported
    # inside main() (mjlab first) for the same reason the other mjlab imports are
    # deferred: importing the asset layer at module load triggers mjlab's eager
    # task-scanner, which hits a circular import and logs a WARN.
    import mjlab  # noqa: F401
    from stella_reorientation.assets.objects.inhand_object.spin_object import (
      SPIN_OBJECTS,
    )

    grasp_builders = {
        name: partial(_build_npy_grasp_qpos20, name)
        for name in SPIN_OBJECTS
        if name != "nailong"
    }
    grasp_builders["nailong"] = _build_v4_grasp_qpos20

    parser = argparse.ArgumentParser(
        description="Deploy a tip-spin blind spin policy to the real Gaia20 hand"
    )
    parser.add_argument(
        "--ckpt",
        default=str(
            _REPO_ROOT
            / "releases/gaia20_nailong_tip_z_slow_hora/policy_seed1.onnx"
        ),
        help="Path to the ONNX policy (default: HORA release policy_seed1.onnx)",
    )
    parser.add_argument(
        "--port",
        default="/dev/ttyACM0",
        help="Gaia20 serial port (default: /dev/ttyACM0)",
    )
    parser.add_argument(
        "--use-slcan",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use slcan CAN interface (default: True)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=float("inf"),
        help="Run for N seconds, then stop (default: run until Ctrl+C)",
    )
    parser.add_argument(
        "--no-grasp-home",
        action="store_true",
        help="Skip the initial home-to-grasp (hand is already holding the object)",
    )
    parser.add_argument(
        "--smooth-level",
        type=int,
        default=-1,
        help="Gaia20 SDK pos_lpf level (-1 = disable, 0 = most aggressive, 3 = default)",
    )
    parser.add_argument(
        "--command-speed",
        type=float,
        default=1.0,
        help="Gaia20 SDK command speed factor (default: 1.0)",
    )
    parser.add_argument(
        "--disable-action-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable the client-side EMA action smoothing on the real hand "
             "(default: on, i.e. EMA off -- the real hand supplies its own lag; "
             "pass --no-disable-action-ema to re-apply the trained per-joint "
             "lag). Mirrors --smooth-level's own off-by-default (-1).",
    )
    parser.add_argument(
        "--encoder-mode",
        default="background",
        choices=["command", "sync", "async", "broadcast", "background"],
        help="Gaia20 encoder read mode (default: background = return the actual "
             "encoded pose cached by a background poll thread; the only real-obs "
             "mode that does not block the 50 ms control step. 'command' returns "
             "the last commanded pose instead of the real hand state.)",
    )
    parser.add_argument(
        "--home-duration",
        type=float,
        default=3.0,
        help="Seconds for home-to-grasp motion (default: 3.0)",
    )
    parser.add_argument(
        "--show-sim",
        action="store_true",
        help="Open MuJoCo passive viewer showing sim mirror of real hand",
    )
    parser.add_argument(
        "--object",
        choices=sorted(grasp_builders),
        default="auto",
        help="Which object the checkpoint was trained for; selects the home-to-grasp "
        "pose (nailong v4 constants, or an npy-saved object). Default auto "
        "resolves it from the task id inferred from --ckpt.",
    )
    parser.add_argument(
        "--record-traj",
        type=str,
        default=None,
        help="Optional .npz path to record the real hand's joint trajectory "
        "(`t` seconds + `qpos` (n,20) in GAIA20_SIM_JOINT_NAMES_20 order) each "
        "control step, for later replay in scripts/tools/replay_real_traj_sim.py. "
        "Reads env._hand.read_encoders(), so the recorded pose is the ACTUAL "
        "encoded pose only under a real-obs --encoder-mode (the default "
        "'background'); 'command' mode records the EMA-smoothed command instead.",
    )
    args = parser.parse_args()

    # ── Lazy imports (mjlab-dependent) ──
    from deploy.reorient.lib.hand_driver import Gaia20HandDriver, Gaia20MockHandDriver
    from deploy.reorient.lib.onnx_policy import ONNXPolicy
    from deploy.reorient.lib.real_hand_env import RealHandEnv
    from deploy.tip_spin.lib.deploy_env_cfg import make_tip_spin_deploy_env_cfg
    from stella_reorientation.tasks.tip_spin.tooling.task_resolution import infer_task

    # ── TipSpinRealEnv (local class inside main) ──
    class TipSpinRealHandEnv(RealHandEnv):
        """RealHandEnv subclass for the blind tip_spin task.

        Differences from the parent:
        1. step() — guards against a None command term (tip_spin sets
           cfg.obs = {} so the task goal term returns None;
           the goal-injection block is skipped).
        2. reset() — homes to the object's grasp pose (``_object_kind``, set by
           the caller: "nailong" v4 constants or an npy-saved object name)
           instead of cube reorient home.
        3. _safe_stop() — homes to cube reorient home (relaxed pose, safer than
           holding a tight grasp when the object may have fallen).
        """
        _object_kind: str = "nailong"

        def step(self, action: torch.Tensor):
            if not torch.isfinite(action).all():
                self._safe_stop("Non-finite action from policy")
                raise RuntimeError("Policy emitted NaN/Inf action; refused.")

            processed = self._processed_joint_target(action)
            processed_np = processed[0].cpu().numpy()
            processed_np = self._clamp_to_joint_limits(processed_np)

            sensor_data_ok = False
            joint_angles: np.ndarray | None = None
            try:
                self._hand.write_target(processed_np)
                self._next_tick += self._ctrl_dt
                sleep_remaining = self._next_tick - time.monotonic()
                if sleep_remaining > 0:
                    time.sleep(sleep_remaining)
                joint_angles = self._hand.read_encoders()
                sensor_data_ok = True
            except (TimeoutError, IOError, ConnectionError) as e:
                self._io_failure_streak += 1
                log.warning(
                    "IO failure %d/%d: %s",
                    self._io_failure_streak,
                    self.MAX_CONSECUTIVE_IO_FAILURES,
                    e,
                )
                if self._io_failure_streak >= self.MAX_CONSECUTIVE_IO_FAILURES:
                    self._safe_stop(f"IO failure streak: {e}")
                    raise
                self._next_tick = time.monotonic()

            if not sensor_data_ok:
                self.sim.forward()
                zero = torch.zeros(1, device=self.device)
                self._fast_forward()
                return self.obs_buf, zero, zero.bool(), zero.bool(), {"stale_frame": True}

            self._io_failure_streak = 0
            env_ids = torch.tensor([0], device=self.device)

            self.scene["robot"].write_joint_position_to_sim(
                torch.from_numpy(joint_angles).float().unsqueeze(0).to(self.device),
                env_ids=env_ids,
            )
            # NOTE: tip_spin has no command manager — goal injection is skipped.

            self.episode_length_buf += 1
            self.common_step_counter += 1
            self._fast_forward()
            self.obs_buf = self.observation_manager.compute(update_history=True)

            zero = torch.zeros(1, device=self.device)
            return self.obs_buf, zero, zero.bool(), zero.bool(), {}

        def reset(self, env_ids=None):
            """Home to object grasp pose, then prime the obs pipeline."""
            self.release_joint_target_hold()
            env_ids = (
                env_ids if env_ids is not None
                else torch.tensor([0], device=self.device)
            )
            self._home_to_grasp()
            home_qpos = self._hand.read_encoders()
            self.scene["robot"].write_joint_position_to_sim(
                torch.from_numpy(home_qpos).float().unsqueeze(0).to(self.device),
                env_ids=env_ids,
            )
            self.episode_length_buf[env_ids] = 0
            self.action_manager.reset(env_ids)
            self.observation_manager.reset(env_ids)
            self.action_manager.process_action(
                torch.zeros(
                    self.num_envs,
                    self.action_manager.total_action_dim,
                    device=self.device,
                )
            )
            self._fast_forward()
            self.obs_buf = self.observation_manager.compute(update_history=True)
            self._next_tick = time.monotonic()
            self._io_failure_streak = 0
            return self.obs_buf, {}

        def _home_to_grasp(self, duration_s: float = 3.0) -> None:
            """Smoothly move the hand from current pose to the object grasp pose."""
            target = grasp_builders[self._object_kind]()
            current = self._hand.read_encoders()
            steps = max(1, int(duration_s * 50))
            dt = duration_s / steps
            for i in range(steps):
                t = (i + 1) / steps
                t_smooth = t * t * (3 - 2 * t)
                q = current + t_smooth * (target - current)
                self._hand.write_target(q)
                time.sleep(dt)
            log.info("Homed to %s grasp pose.", self._object_kind)

        def _safe_stop(self, reason: str) -> None:
            """Home to cube reorient pose (relaxed, all fingers open)."""
            log.error("SAFE STOP: %s", reason)
            try:
                self._hand.home()
            except Exception:
                log.exception("safe_stop home() failed")

    # ────────────────── validate checkpoint ──────────────────

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"ERROR: ONNX checkpoint not found: {ckpt_path}")
        sys.exit(1)

    policy = ONNXPolicy(str(ckpt_path))
    print(f"[play_real_tip_spin] ONNX loaded: {ckpt_path.name}")
    print(f"  input_dim={policy.input_dim}, action_dim={policy.action_dim}")
    print(f"  sidecar keys: {list(policy.config.keys())}")

    task_id = infer_task(ckpt_path)
    print(f"[play_real_tip_spin] resolved task_id: {task_id}")

    # Which object's grasp to home to. Default: resolve from the task id.
    object_kind = args.object
    if object_kind == "auto":
        object_kind = _object_for_task(task_id)
        print(f"[play_real_tip_spin] --object auto resolved to {object_kind!r}")

    cfg = make_tip_spin_deploy_env_cfg(
        policy_config=policy.config,
        task_id=task_id,
        disable_action_ema=args.disable_action_ema,
    )

    # --- build env (validation only, no hardware yet) ---
    print("[play_real_tip_spin] Building RealSpinRealHandEnv ...")
    env = TipSpinRealHandEnv(cfg, hand_driver=None)
    env._object_kind = object_kind

    try:
        policy.validate_against_env(env)
        print("[play_real_tip_spin] Policy-env validation passed.")
    except Exception as e:
        print(f"WARNING: policy-env validation failed: {e}")
        print("  (continuing anyway - sidecar was used to build the env)")

    # --- hardware connect + run ---
    use_mock = args.port == "mock"
    if use_mock:
        env._hand = Gaia20MockHandDriver()
        _run_loop(env, policy, args)
    else:
        print("[play_real_tip_spin] Connecting to hardware ...")
        with Gaia20HandDriver(
            port=args.port,
            use_slcan=args.use_slcan,
            smooth_level=args.smooth_level,
            command_speed=args.command_speed,
            encoder_mode=args.encoder_mode,
            home_duration_s=args.home_duration,
        ) as drv:
            env._hand = drv
            _run_loop(env, policy, args)


def _run_loop(env, policy, args):
    """Reset, optionally launch viewer, run spin loop."""
    # --- reset / home-to-grasp ---
    if args.no_grasp_home:
        env.release_joint_target_hold()
        env_ids = torch.tensor([0], device=env.device)
        current_qpos = env._hand.read_encoders()
        env.scene["robot"].write_joint_position_to_sim(
            torch.from_numpy(current_qpos).float().unsqueeze(0).to(env.device),
            env_ids=env_ids,
        )
        env.episode_length_buf[env_ids] = 0
        env.action_manager.reset(env_ids)
        env.observation_manager.reset(env_ids)
        env.action_manager.process_action(
            torch.zeros(
                env.num_envs,
                env.action_manager.total_action_dim,
                device=env.device,
            )
        )
        env._fast_forward()
        env.obs_buf = env.observation_manager.compute(update_history=True)
        env._next_tick = time.monotonic()
        env._io_failure_streak = 0
        print("[play_real_tip_spin] Skipped home-to-grasp. Using current hand pose.")
    else:
        print(f"[play_real_tip_spin] Homing to {env._object_kind} grasp pose...")
        obs, _ = env.reset()

    # --- Optional MuJoCo viewer ---
    sim_viewer = None
    viewer_data = None
    if args.show_sim:
        import warnings
        import mujoco
        import mujoco.viewer
        try:
            from glfw import GLFWError
            warnings.filterwarnings("ignore", category=GLFWError)
        except ImportError:
            pass
        env_mj_data = env._mj_data if hasattr(env, "_mj_data") else env.sim.mj_data
        mj_model = env.sim.mj_model
        viewer_data = mujoco.MjData(mj_model)
        viewer_data.qpos[:] = env_mj_data.qpos[:]
        mujoco.mj_forward(mj_model, viewer_data)
        sim_viewer = mujoco.viewer.launch_passive(
            mj_model, viewer_data,
            show_left_ui=False, show_right_ui=False,
        )
        print("[play_real_tip_spin] MuJoCo passive viewer launched (--show-sim).")

    # --- spin loop ---
    print("[play_real_tip_spin] Starting spin loop...")
    print("  Press Ctrl+C to stop and home to relaxed pose.")
    step = 0
    t_start = time.monotonic()

    # --- optional real-trajectory recording (for sim replay) ---
    record_traj = args.record_traj is not None
    t_rows: list[float] = []
    qpos_rows: list[np.ndarray] = []

    def _record_frame(t):
        t_rows.append(float(t))
        qpos_rows.append(np.asarray(env._hand.read_encoders(), dtype=np.float64))

    if record_traj:
        _record_frame(0.0)

    def _get_obs_vec(obs_buf):
        vec = obs_buf["policy"] if isinstance(obs_buf, dict) else obs_buf
        return vec[0]

    try:
        while True:
            elapsed = time.monotonic() - t_start
            if elapsed > args.duration:
                print(f"[play_real_tip_spin] Reached --duration {args.duration}s.")
                break

            obs_vec = _get_obs_vec(env.obs_buf)
            action_np = policy(obs_vec.cpu().numpy())
            action_t = torch.from_numpy(action_np).float().unsqueeze(0)
            obs, _, _, _, _ = env.step(action_t)

            step += 1

            if record_traj:
                _record_frame(time.monotonic() - t_start)

            if sim_viewer is not None and sim_viewer.is_running():
                env_mj_data = env._mj_data if hasattr(env, "_mj_data") else env.sim.mj_data
                viewer_data.qpos[:] = env_mj_data.qpos[:]
                mujoco.mj_forward(mj_model, viewer_data)
                sim_viewer.sync()

            if step % 100 == 0:
                obs_vec_out = _get_obs_vec(obs)
                spin_time = time.monotonic() - t_start
                print(
                    f"  Step {step:>5d} | elapsed {spin_time:>6.1f}s | "
                    f"obs_norm={float(torch.norm(obs_vec_out)):.2f}"
                )

    except KeyboardInterrupt:
        print("\n[play_real_tip_spin] Ctrl+C detected.")
    except Exception:
        log.exception("Unhandled error in spin loop")
    finally:
        if sim_viewer is not None:
            sim_viewer.close()
            print("[play_real_tip_spin] Viewer closed.")
        if record_traj:
            from deploy.reorient.lib.hand_driver import GAIA20_SIM_JOINT_NAMES_20

            out = Path(args.record_traj)
            out.parent.mkdir(parents=True, exist_ok=True)
            t_arr = np.asarray(t_rows, dtype=np.float64)
            qpos_arr = np.asarray(qpos_rows, dtype=np.float64)  # (n, 20)
            np.savez(
                out,
                t=t_arr,
                qpos=qpos_arr,
                ctrl_dt=float(getattr(env, "_ctrl_dt", 0.05)),
                encoder_mode=args.encoder_mode,
                joint_names=np.asarray(GAIA20_SIM_JOINT_NAMES_20),
            )
            print(
                f"[play_real_tip_spin] recorded {len(t_rows)} frames -> {out}"
            )
        print("[play_real_tip_spin] Stopping. Homing to relaxed pose...")
        env._safe_stop("shutdown")
if __name__ == "__main__":
    main()
