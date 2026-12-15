#!/usr/bin/env python3
"""Measure ball-centre height above the palm (z_in_palm) at the npy initial state.

Uses the exact same formula as ``fingertip_drop_penalty`` /
``palm_distance_penalty`` in mdp/rewards.py:
    z_in_palm = quat_apply_inverse(palm_quat, obj_pos - palm_pos)[2]
i.e. the object centre's local-Z coordinate in the right_palm_link frame.

Scene construction matches pose_editor (build_calib_scene + npy layout), so
what is measured is what the editor shows at C-save time.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import calibrate_grasp as cg  # noqa: E402
from pose_editor import load_initial_state_npy  # noqa: E402


def quat_apply_inverse(q, v):
  """wxyz quaternion inverse rotation. numpy analogue of torch quat_apply_inverse."""
  q = np.asarray(q, dtype=np.float64)
  v = np.asarray(v, dtype=np.float64)
  w, x, y, z = q
  qinv = np.array([w, -x, -y, -z])
  flip = np.array([1.0, 1.0, 1.0]) if w >= 0 else -np.array([1.0, 1.0, 1.0])
  # two-step multiply: qinv * (v as pure quat) * q
  # pure quat multiply helper
  def qmul(a, b):
    wa, xa, ya, za = a
    wb, xb, yb, zb = b
    return np.array([
      wa * wb - xa * xb - ya * yb - za * zb,
      wa * xb + xa * wb + ya * zb - za * yb,
      wa * yb - xa * zb + ya * wb + za * xb,
      wa * zb + xa * yb - ya * xb + za * wb,
    ])
  vq = np.concatenate([[0.0], v])
  r = qmul(qmul(qinv, vq), q)
  return r[1:]


def main() -> int:
  npy = Path(__file__).resolve().parents[0] / "agility_ball_initial_state.npy"
  s = load_initial_state_npy(npy)

  sim_dt = 0.02
  scene = cg.build_calib_scene(
    math.radians(s["hand_y_deg"]), s["mass_kg"], sim_dt, s["size_scale"],
    object_name="agility_ball",
  )

  # --- mirror pose_editor._load_seed_pose ------------------------------- #
  q = np.zeros(20, dtype=np.float64)
  for name, val in s["joint_pos"].items():
    q[cg.GAIA20_SIM_JOINT_NAMES_20.index(name)] = val
  q = cg._gaia20_fill_passive_joints(q)
  q = np.clip(q, scene.raw_lower, scene.raw_upper)
  scene.data.qpos[scene.joint_qpos_adr] = q
  scene.data.ctrl[scene.act_ids] = q[scene.act_joint_idx]
  a = scene.obj_qpos_adr
  scene.data.qpos[a:a + 3] = s["object_pos"]
  scene.data.qpos[a + 3:a + 7] = s["object_quat"]
  scene.data.qvel[:] = 0.0
  mujoco.mj_forward(scene.model, scene.data)
  # ---------------------------------------------------------------------- #

  palm_pos = scene.data.xpos[scene.palm_body_id].copy()
  palm_quat = scene.data.xquat[scene.palm_body_id].copy()
  obj_pos = scene.data.xpos[scene.obj_body_id].copy()

  v_world = obj_pos - palm_pos
  z_in_palm = quat_apply_inverse(palm_quat, v_world)[2]

  print(f"hand_y_deg                = {s['hand_y_deg']:.2f}")
  print(f"size_scale                = {s['size_scale']:.3f}")
  print(f"mass_kg                   = {s['mass_kg']:.3f}")
  print(f"palm pos (world)          = {palm_pos}")
  print(f"obj  pos (world)          = {obj_pos}")
  print(f"obj_pos - palm_pos (world)= {v_world}")
  print(f"z_in_palm (palm local z)  = {z_in_palm*1000:.1f} mm  = {z_in_palm:.4f} m")
  print()
  print("compare:")
  print(f"  fingertip_drop floor_z  = 0.0850 -> dist to floor = {(z_in_palm-0.085)*1000:+.1f} mm")
  print(f"  palm_distance clear_z   = 0.0800 -> dist to clear = {(z_in_palm-0.080)*1000:+.1f} mm")
  print(f"  measured resting orbit  = 0.0987 median (train log) -> {(z_in_palm-0.0987)*1000:+.1f} mm vs orbit")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())