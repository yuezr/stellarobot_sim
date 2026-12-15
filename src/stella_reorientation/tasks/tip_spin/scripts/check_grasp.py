#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Acceptance test for a candidate in-hand grasp.

Two numbers decide whether a grasp can support a sustained spinning gait, and
both are measured here under ZERO action so they describe the grasp itself, not
a policy:

  1. Passive hold time. How long the fingers keep the object with the joints
     simply held at the tuned pose. The old v2 grasp managed 4.01 s -- and the
     policy trained on it averaged 4.26 s episodes, i.e. it was already at the
     physical ceiling and could do nothing more.

  2. Free fingers. How many fingers can be retracted out of the grasp while the
     rest still hold. This is the property that actually predicted success:
     v2 had ZERO free fingers and learned a single opening stroke
     (last/peak = 0.09); v4 had four and learned a real gait (0.96 / 0.68 / 0.43
     across three seeds). A finger has to be able to leave and come back for a
     release-reposition-reengage cycle to exist at all.

ACCEPT means hold >= the full test window AND at least two free fingers.

Usage:
  # the shipped grasps, at their own wrist angles
  pixi run python src/.../check_grasp.py --grasp v4
  # the same grasp carried upright -- what "rotate the setup to 0 deg" gives
  pixi run python src/.../check_grasp.py --grasp v4 --y-angle-deg 0
  # a pose pasted from pose_editor (a python dict literal in a file)
  pixi run python src/.../check_grasp.py --pose-file /tmp/v5.py
"""

from __future__ import annotations

import argparse
import ast
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path("scripts/tools").resolve()))

import calibrate_grasp as cg  # noqa: E402
from stella_reorientation.tasks.tip_spin.mdp.spin_axis import (  # noqa: E402
  carried_object_pose,
  hand_to_object_offsets,
)
from validate_tip_spin_grasp import (  # noqa: E402
  _fingertip_centroid,
  _object_pose,
  _tip_contacts,
  build_sweep_scene,
)

_FINGERS = ("thumb", "index", "middle", "ring", "little")
_IDX20 = {n: i for i, n in enumerate(cg.GAIA20_SIM_JOINT_NAMES_20)}
_MIN_FREE_FINGERS = 2


def _seed_from_name(name: str) -> dict:
  return {"v2": cg.USER_SEED, "v3": cg.V3_SEED, "v4": cg.V4_SEED}[name]


def _seed_from_file(path: Path) -> dict:
  """Parse a pose_editor TASK SETUP block saved to a file.

  Accepts the printed assignments verbatim, so a pasted block needs no editing.
  """
  text = path.read_text()
  ns: dict = {}
  for line in text.splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
      continue
    if "=" in line and line.split("=")[0].strip().isupper():
      key = line.split("=")[0].strip()
      rest = text[text.index(line) + len(key) + 1 :]
      try:
        ns[key] = ast.literal_eval(rest.split("\n" + key.split()[0])[0].strip().split("\n")[0]) \
          if not rest.lstrip().startswith("{") else None
      except Exception:
        ns[key] = None
  # Simpler and more reliable: exec the file with a restricted namespace.
  ns = {}
  exec(compile(text, str(path), "exec"), {"__builtins__": {}}, ns)  # noqa: S102
  joints = ns["GRASP_JOINT_POS"]
  return {
    "hand_y_deg": float(ns.get("HAND_Y_DEG", -60.0)),
    "joint_pos": {k.replace(".*_", "right_"): v for k, v in joints.items()},
    "object_pos": tuple(ns["OBJECT_INIT_POS"]),
    "object_quat": tuple(ns["OBJECT_INIT_ROT"]),
    "size_scale": float(ns.get("OBJECT_SIZE_SCALE", 1.0)),
  }


def _q20(seed: dict, scene) -> np.ndarray:
  q = np.zeros(20)
  for n, v in seed["joint_pos"].items():
    q[_IDX20[n]] = v
  return np.clip(cg._gaia20_fill_passive_joints(q), scene.raw_lower, scene.raw_upper)


def _offsets(seed: dict):
  ph = torch.tensor(cg._HAND_ROOT_POS, dtype=torch.float64).unsqueeze(0)
  qh = torch.tensor(
    cg.rot_y_quat(math.radians(seed["hand_y_deg"])), dtype=torch.float64
  ).unsqueeze(0)
  po = torch.tensor(seed["object_pos"], dtype=torch.float64).unsqueeze(0)
  qo = torch.tensor(seed["object_quat"], dtype=torch.float64).unsqueeze(0)
  return hand_to_object_offsets(ph, qh, po, qo)


def _hold(scene, env, q20, r, qh, hold_s, retract, driver=None):
  model, data = scene.model, scene.data
  mujoco.mj_resetData(model, data)
  q = q20.copy()
  if driver is not None:
    for j in (2, 3, 4):
      nm = f"right_{driver}_joint_{j}"
      if nm in _IDX20:
        q[_IDX20[nm]] -= retract
    q = np.clip(cg._gaia20_fill_passive_joints(q), scene.raw_lower, scene.raw_upper)

  data.qpos[env.joint_qpos_adr] = q
  qh_t = torch.tensor(
    cg.rot_y_quat(math.radians(env.y_angle_deg)), dtype=torch.float64
  ).unsqueeze(0)
  ph_t = torch.tensor(env.hand_pos, dtype=torch.float64).unsqueeze(0)
  p_obj, q_obj = carried_object_pose(ph_t, qh_t, r, qh)
  a = env.obj_qpos_adr
  data.qpos[a : a + 3] = p_obj[0].numpy()
  data.qpos[a + 3 : a + 7] = q_obj[0].numpy()
  data.qvel[env.obj_qvel_adr : env.obj_qvel_adr + 6] = 0.0
  mujoco.mj_forward(model, data)

  driven = [_IDX20[n] for n in cg.GAIA20_ACTION_JOINT_NAMES_16]
  ctrl = q[driven].copy()
  pos0 = _object_pose(scene, env)[0]
  dt = model.opt.timestep
  held = 0.0
  for step in range(int(hold_s / dt)):
    data.ctrl[env.act_ids] = ctrl
    mujoco.mj_step(model, data)
    if not np.all(np.isfinite(data.qpos)):
      break
    pos, _ = _object_pose(scene, env)
    if (pos0[2] - pos[2]) > 0.05:
      break
    if float(np.linalg.norm(pos - _fingertip_centroid(scene, env))) > 0.15:
      break
    held = (step + 1) * dt
  return held, _tip_contacts(scene, env)


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  g = p.add_mutually_exclusive_group(required=True)
  p.add_argument("--object", default="nailong", choices=sorted(cg._OBJECT_FACTORIES))
  g.add_argument("--grasp", choices=("v2", "v3", "v4"))
  g.add_argument("--pose-file", type=Path)
  p.add_argument("--y-angle-deg", type=float, default=None,
                 help="carry the grasp to this wrist pitch (default: its own)")
  p.add_argument("--size-scale", type=float, default=None)
  p.add_argument("--friction", type=float, default=None)
  p.add_argument(
    "--friction-scale",
    type=float,
    default=1.0,
    help=(
      "scale ALL THREE friction components (sliding, torsional, rolling). "
      "Use this rather than --friction to reproduce a _slow task's contact "
      "model: --friction only moves the sliding term, leaving torsional at the "
      "calibrated 0.10, and torsional is what an enclosing grip uses to resist "
      "spin about the contact normal."
    ),
  )
  p.add_argument("--mass-kg", type=float, default=0.030)
  p.add_argument(
    "--coupling",
    choices=("equality", "tendon"),
    default="equality",
    help=(
      "joint_3 -> joint_4 linkage model. 'tendon' makes joint_4 a "
      "contact-driven DOF on a soft spring instead of a solved polynomial, so "
      "both hold time and free-finger count have to be re-measured under it."
    ),
  )
  p.add_argument("--hold-seconds", type=float, default=10.0)
  p.add_argument("--retract", type=float, default=0.25)
  args = p.parse_args()

  seed = _seed_from_name(args.grasp) if args.grasp else _seed_from_file(args.pose_file)
  y = seed["hand_y_deg"] if args.y_angle_deg is None else args.y_angle_deg
  scale = args.size_scale if args.size_scale is not None else seed.get("size_scale", 1.0)

  scene = build_sweep_scene(
    angles_deg=[y], mass_kg=args.mass_kg, sim_dt=0.0025, spacing=0.45,
    with_visual=False, size_scale=scale, sliding_friction=args.friction,
    friction_scale=args.friction_scale, coupling=args.coupling,
    object_name=args.object,
  )
  env = scene.envs[0]
  q20 = _q20(seed, scene)
  r, qh = _offsets(seed)

  carried = abs(y - seed["hand_y_deg"]) > 1e-9
  print()
  print("=" * 66)
  print("GRASP ACCEPTANCE TEST")
  print("=" * 66)
  src = args.grasp or str(args.pose_file)
  print(f"  grasp        : {src}")
  print(f"  wrist pitch  : {y:.1f} deg" + (
    f"  (CARRIED from {seed['hand_y_deg']:.0f}; relative grasp preserved, "
    "gravity direction changed)" if carried else "  (its own)"))
  print(f"  size scale   : {scale:.3f}")
  print(f"  friction     : {'default' if args.friction is None else args.friction}"
        + (f"  x{args.friction_scale}" if args.friction_scale != 1.0 else ""))
  print(f"  coupling     : {args.coupling}")
  print()

  base, tips = _hold(scene, env, q20, r, qh, args.hold_seconds, args.retract)
  print(f"  passive hold : {base:.2f} s / {args.hold_seconds:.0f} s   "
        f"(end contacts {tips})")

  free = []
  print()
  print(f"  {'lift finger':>12} {'hold_s':>8} {'end tips':>9}")
  for f in _FINGERS:
    h, t = _hold(scene, env, q20, r, qh, args.hold_seconds, args.retract, driver=f)
    ok = h >= args.hold_seconds - 1e-6
    if ok:
      free.append(f)
    print(f"  {f:>12} {h:>8.2f} {t:>9d}   {'free' if ok else ''}")

  full_hold = base >= args.hold_seconds - 1e-6
  accept = full_hold and len(free) >= _MIN_FREE_FINGERS
  print()
  print(f"  free fingers : {len(free)}  ({', '.join(free) or 'none'})")
  print()
  if accept:
    print("  VERDICT: ACCEPT -- holds for the full window and has a driver finger.")
    print("  For reference v4 at -60 deg scores 10.00 s with 4 free fingers, and")
    print("  the policy trained on it reached last/peak 0.96.")
  else:
    reasons = []
    if not full_hold:
      reasons.append(f"passive hold {base:.2f}s < {args.hold_seconds:.0f}s")
    if len(free) < _MIN_FREE_FINGERS:
      reasons.append(f"only {len(free)} free finger(s), need >= {_MIN_FREE_FINGERS}")
    print(f"  VERDICT: REJECT -- {'; '.join(reasons)}.")
    print("  With no finger able to leave the grasp there is no")
    print("  release-reposition-reengage cycle, which is the v2 failure mode that")
    print("  produced a single opening stroke (last/peak = 0.09).")
  return 0 if accept else 1


if __name__ == "__main__":
  raise SystemExit(main())
