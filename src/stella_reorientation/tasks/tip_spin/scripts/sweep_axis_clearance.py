#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Kinematic clearance of a full turn about a candidate spin axis.

Answers one question, cheaply and before any training: **does the hand
geometrically have room for the object to complete a revolution about this
axis?**

The object is driven KINEMATICALLY -- rotated about the candidate body-frame
axis in fixed increments with the joints frozen at the grasp pose, using
``mj_forward`` only. No physics, no policy, no contact solver. At each angle the
signed distance from the object's collision hull to every hand collision geom is
evaluated; negative means the object would have to occupy the same space as the
hand.

This is a WEAK, NECESSARY-not-sufficient test, and its limits were MEASURED
rather than assumed. Run across the three shipped grasps, the worst-case excess
penetration about +Z came out:

    v2  0.38 mm  -> the grasp that FAILED (single stroke, last/peak 0.09)
    v4  3.35 mm  -> the grasp that WORKS  (sustained gait, last/peak 0.96)
    v3  5.63 mm

i.e. it ANTI-correlates with the training outcome. That makes sense in
hindsight: a deep static overlap means the fingers are wrapped around the object
with real preload, which is what lets them drive it, whereas v2's shallow overlap
is a fingertip pinch with nothing to push against. So neither the absolute depth
nor a cross-grasp ratio may be used as a pass/fail gate.

What it IS good for is comparing AXES WITHIN ONE GRASP, where finger geometry and
preload are held constant and the only variable is which way the object turns.
Even then it bounds nothing about dynamics: MuJoCo resolves overlap with contact
forces, so "the fingers must deform 10 mm" describes how hard the motion pushes,
not whether it is possible. Read a large cross-axis ratio as a reason to expect a
harder problem and to go look at the zero-action and open-loop measurements --
not as a verdict.

``--torque`` adds a second, DYNAMIC test with full contact physics (see
:func:`_drive_axis`). It is the more trustworthy of the two, but it shares a hard
limit: the fingers are FROZEN, so the release-reposition-reengage cycle that
makes the +Z task work cannot happen. Measured on v4 at 0.01 N.m, where every
axis is still held at the end, the last-second/first-second rotation ratio was

    +Z  0.38     +X  0.06     +Y  0.02

i.e. even +Z -- the axis that trains to a 0.96 sustained gait -- STALLS against a
frozen grasp. Neither test can therefore certify an axis as trainable. What they
give is a RANKING under one protocol; the decisive measurement is an open-loop or
trained rollout with the fingers free to move.

Usage:
  # every axis, the shipped v4 grasp
  pixi run python src/.../sweep_axis_clearance.py --grasp v4
  # one axis, finer steps
  pixi run python src/.../sweep_axis_clearance.py --grasp v4 --axes +X --step-deg 1
  # kinematic only
  pixi run python src/.../sweep_axis_clearance.py --grasp v4 --torque 0
"""

from __future__ import annotations

import argparse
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
  spin_about_local_axis,
)
from stella_reorientation.tasks.tip_spin.scripts.check_grasp import (  # noqa: E402
  _IDX20,
  _offsets,
  _q20,
  _seed_from_file,
  _seed_from_name,
)
from validate_tip_spin_grasp import (  # noqa: E402
  _fingertip_centroid,
  _tip_contacts,
  build_sweep_scene,
)

# The three distinct axes. Sign is deliberately absent: a full 360 deg turn about
# -X traverses exactly the same SET of orientations as one about +X, just in the
# opposite order, so clearance is direction-independent. Spin direction matters
# for the dynamics (and is a separate knob, ``spin_direction``), not for whether
# the motion geometrically fits.
_AXES: dict[str, tuple[float, float, float]] = {
  "+Z": (0.0, 0.0, 1.0),
  "+Y": (0.0, 1.0, 0.0),
  "+X": (1.0, 0.0, 0.0),
}

# Beyond this the exact distance stops being computed and is reported as the cap.
# Only the near field matters here and an unbounded query is much slower.
_DISTMAX = 0.05


def _hand_collision_geoms(model, instance: int) -> dict[str, int]:
  """Every collision geom belonging to hand instance ``instance``.

  Includes the proximal links and the palm base, not just the fingertips: a long
  axis sweeping through the grasp can strike link_1/link_2 well before anything
  reaches a fingertip, and that collision is just as disqualifying.
  """
  out: dict[str, int] = {}
  prefix = f"h{instance}/"
  for gid in range(model.ngeom):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    if name and name.startswith(prefix) and name.endswith("_col"):
      out[name[len(prefix) :]] = gid
  return out


def _sweep_axis(scene, env, q20, r, qh, axis, step_deg):
  """Rotate the object about ``axis`` through 360 deg; return per-angle clearance.

  Returns ``(angles_deg, min_dist, worst_geom)`` where ``min_dist[i]`` is the
  smallest signed object-to-hand distance at angle ``i`` and ``worst_geom[i]``
  names the geom that produced it.
  """
  model, data = scene.model, scene.data
  geoms = _hand_collision_geoms(model, env.index)

  mujoco.mj_resetData(model, data)
  data.qpos[env.joint_qpos_adr] = q20

  # The object's carried pose at this wrist angle, from the same transform the
  # training reset uses -- so the sweep starts exactly where an episode does.
  qh_t = torch.tensor(
    cg.rot_y_quat(math.radians(env.y_angle_deg)), dtype=torch.float64
  ).unsqueeze(0)
  ph_t = torch.tensor(env.hand_pos, dtype=torch.float64).unsqueeze(0)
  p_obj, q_obj0 = carried_object_pose(ph_t, qh_t, r, qh)

  axis_t = torch.tensor(axis, dtype=torch.float64).unsqueeze(0)
  angles = np.arange(0.0, 360.0, step_deg)
  min_dist = np.zeros(len(angles))
  worst_geom = []

  a = env.obj_qpos_adr
  fromto = np.zeros(6)
  for i, ang in enumerate(angles):
    q_obj = spin_about_local_axis(
      q_obj0, torch.tensor([math.radians(ang)], dtype=torch.float64), axis_t
    )
    data.qpos[a : a + 3] = p_obj[0].numpy()
    data.qpos[a + 3 : a + 7] = q_obj[0].numpy()
    mujoco.mj_forward(model, data)

    best, best_name = _DISTMAX, "(clear)"
    for name, gid in geoms.items():
      d = mujoco.mj_geomDistance(model, data, env.obj_geom_id, gid, _DISTMAX, fromto)
      if d < best:
        best, best_name = d, name
    min_dist[i] = best
    worst_geom.append(best_name)

  return angles, min_dist, worst_geom


def _finger_of(geom_name: str) -> str:
  for f in ("thumb", "index", "middle", "ring", "little"):
    if f in geom_name:
      return f
  return "palm/base"


def _drive_axis(scene, env, q20, r, qh, axis, torque, seconds, hold_ctrl=True):
  """Apply a constant torque about the world spin axis; report what actually turns.

  This is the DYNAMIC counterpart to the kinematic sweep, and the more
  trustworthy of the two. Full contact physics, joints held at the grasp pose by
  their position actuators, and an external torque applied to the object about
  the candidate axis. It asks: with the fingers doing nothing clever, how far can
  this object be turned about this axis before the grasp gives out?

  It deliberately does NOT model what a policy does -- a real gait regrasps, and
  frozen fingers cannot. The number is a floor, useful for RANKING axes under an
  identical protocol, not a prediction of trained performance.

  Returns ``(turned_deg, held_s, tilt_deg, contacts, last_frac)``:
    turned_deg  net rotation about the axis, unwrapped, signed
    held_s      time before the object was dropped (or the full window)
    tilt_deg    final angle between the object's spin axis and the target axis
    contacts    fingertip contacts at the end
    last_frac   rotation delivered in the LAST second over that in the FIRST.
      This is the number that separates real rotation from elastic deflection.
      A grasp is a spring: apply a constant torque and the object rocks into the
      compliance, then STOPS, which still shows a healthy-looking cumulative
      angle. If ``last_frac`` is near 0 the object stalled and the cumulative
      figure is just the deflection; near 1 it kept turning. Same idea as
      ``diagnose_gait.py``'s ``last/peak``.
  """
  model, data = scene.model, scene.data
  mujoco.mj_resetData(model, data)
  data.qpos[env.joint_qpos_adr] = q20

  qh_t = torch.tensor(
    cg.rot_y_quat(math.radians(env.y_angle_deg)), dtype=torch.float64
  ).unsqueeze(0)
  ph_t = torch.tensor(env.hand_pos, dtype=torch.float64).unsqueeze(0)
  p_obj, q_obj = carried_object_pose(ph_t, qh_t, r, qh)

  a, v = env.obj_qpos_adr, env.obj_qvel_adr
  data.qpos[a : a + 3] = p_obj[0].numpy()
  data.qpos[a + 3 : a + 7] = q_obj[0].numpy()
  data.qvel[v : v + 6] = 0.0
  mujoco.mj_forward(model, data)

  # Target axis in WORLD, from the object's start orientation -- the same
  # construction the trainer uses, then held fixed (palm-fixed, not re-read).
  axis_w = _quat_apply(data.qpos[a + 3 : a + 7].copy(), np.asarray(axis, dtype=float))
  axis_w = axis_w / np.linalg.norm(axis_w)

  driven = [_IDX20[n] for n in cg.GAIA20_ACTION_JOINT_NAMES_16]
  ctrl = q20[driven].copy()

  # SweepEnv carries the object's GEOM id; xfrc_applied is indexed by BODY.
  obj_body_id = int(model.geom_bodyid[env.obj_geom_id])

  dt = model.opt.timestep
  pos0 = data.qpos[a : a + 3].copy()
  q_prev = data.qpos[a + 3 : a + 7].copy()
  turned = 0.0
  held = 0.0
  n_steps = int(seconds / dt)
  one_sec = int(1.0 / dt)
  first_sec = 0.0
  last_sec = 0.0
  for step in range(n_steps):
    if hold_ctrl:
      data.ctrl[env.act_ids] = ctrl
    # xfrc_applied is (nbody, 6): [force(3), torque(3)] in the WORLD frame.
    data.xfrc_applied[obj_body_id, 3:6] = axis_w * torque
    mujoco.mj_step(model, data)
    if not np.all(np.isfinite(data.qpos)):
      break

    q_now = data.qpos[a + 3 : a + 7].copy()
    # Net rotation this step, projected on the axis -- the same finite-difference
    # measurement the reward uses, for the same reason (instantaneous cvel is
    # phase-locked and exploitable).
    d = math.degrees(_axis_angle_delta(q_prev, q_now) @ axis_w)
    turned += d
    if step < one_sec:
      first_sec += d
    if step >= n_steps - one_sec:
      last_sec += d
    q_prev = q_now

    pos = data.qpos[a : a + 3]
    if (pos0[2] - pos[2]) > 0.05:
      break
    if float(np.linalg.norm(pos - _fingertip_centroid(scene, env))) > 0.15:
      break
    held = (step + 1) * dt

  data.xfrc_applied[obj_body_id] = 0.0
  axis_now = _quat_apply(data.qpos[a + 3 : a + 7].copy(), np.asarray(axis, dtype=float))
  axis_now = axis_now / max(np.linalg.norm(axis_now), 1e-9)
  tilt = math.degrees(math.acos(float(np.clip(axis_now @ axis_w, -1.0, 1.0))))
  last_frac = last_sec / first_sec if abs(first_sec) > 1e-6 else 0.0
  return turned, held, tilt, _tip_contacts(scene, env), last_frac


def _quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  out = np.zeros(3)
  mujoco.mju_rotVecQuat(out, np.asarray(v, dtype=float), np.asarray(q, dtype=float))
  return out


def _axis_angle_delta(q_prev: np.ndarray, q_now: np.ndarray) -> np.ndarray:
  """Rotation vector taking ``q_prev`` to ``q_now``, in world coordinates."""
  q_inv = np.zeros(4)
  mujoco.mju_negQuat(q_inv, np.asarray(q_prev, dtype=float))
  q_rel = np.zeros(4)
  mujoco.mju_mulQuat(q_rel, np.asarray(q_now, dtype=float), q_inv)
  out = np.zeros(3)
  mujoco.mju_quat2Vel(out, q_rel, 1.0)
  return out


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  g = p.add_mutually_exclusive_group(required=True)
  g.add_argument("--grasp", choices=("v2", "v3", "v4"))
  g.add_argument("--pose-file", type=Path)
  p.add_argument(
    "--axes",
    nargs="+",
    default=["+Z", "+Y", "+X"],
    choices=sorted(_AXES),
    help="body-frame axes to sweep",
  )
  p.add_argument("--step-deg", type=float, default=5.0)
  p.add_argument(
    "--y-angle-deg",
    type=float,
    default=None,
    help="carry the grasp to this wrist pitch (default: its own)",
  )
  p.add_argument("--size-scale", type=float, default=None)
  p.add_argument("--mass-kg", type=float, default=0.030)
  p.add_argument(
    "--torque",
    type=float,
    default=0.02,
    help="N.m applied about the target axis in the driven test (0 disables). "
    "0.02 is the same order as the hand's own joint forcerange (0.15-0.65 N.m "
    "acting through ~3 cm), i.e. what the fingers could plausibly deliver.",
  )
  p.add_argument("--drive-seconds", type=float, default=3.0)
  args = p.parse_args()

  seed = _seed_from_name(args.grasp) if args.grasp else _seed_from_file(args.pose_file)
  y = seed["hand_y_deg"] if args.y_angle_deg is None else args.y_angle_deg
  scale = (
    args.size_scale if args.size_scale is not None else seed.get("size_scale", 1.0)
  )

  scene = build_sweep_scene(
    angles_deg=[y],
    mass_kg=args.mass_kg,
    sim_dt=0.0025,
    spacing=0.45,
    with_visual=False,
    size_scale=scale,
    sliding_friction=None,
  )
  env = scene.envs[0]
  q20 = _q20(seed, scene)
  r, qh = _offsets(seed)

  print()
  print("=" * 74)
  print("KINEMATIC AXIS CLEARANCE SWEEP")
  print("=" * 74)
  print(f"  grasp       : {args.grasp or args.pose_file}")
  print(f"  wrist pitch : {y:.1f} deg")
  print(f"  size scale  : {scale:.3f}")
  print(f"  step        : {args.step_deg:.1f} deg   (joints FROZEN, mj_forward only)")
  print()
  print("  Negative distance = the object would overlap the hand at that angle.")
  print("  Read these RELATIVE to +Z, which is the axis known to train.")
  print()

  results = {}
  for name in args.axes:
    angles, dist, worst = _sweep_axis(
      scene, env, q20, r, qh, _AXES[name], args.step_deg
    )
    results[name] = (angles, dist, worst)

  # Angle 0 is the grasp pose itself, identical for every axis: the fingers are
  # tuned to squeeze, so the object already interpenetrates there. That preload
  # is a constant offset and says nothing about the axis. What the ROTATION
  # demands is the EXCESS over it, which is the number to compare.
  preload = float(results[args.axes[0]][1][0])

  hdr = (
    f"  {'axis':>5} {'worst mm':>9} {'excess mm':>10} {'at deg':>7}"
    f" {'blocked %':>10} {'blocking fingers':>30}"
  )
  print(hdr)
  print("  " + "-" * (len(hdr) - 2))
  for name in args.axes:
    angles, dist, worst = results[name]
    i = int(np.argmin(dist))
    blocked = dist < 0.0
    culprits = sorted({_finger_of(w) for w, b in zip(worst, blocked, strict=True) if b})
    print(
      f"  {name:>5} {dist[i] * 1000:>9.2f} {(dist[i] - preload) * 1000:>10.2f}"
      f" {angles[i]:>7.0f} {100.0 * blocked.mean():>9.1f}%"
      f" {', '.join(culprits) or '(none)':>30}"
    )
  print()
  print(f"  Grasp preload at 0 deg (same for all axes): {preload * 1000:.2f} mm.")

  if "+Z" in results:
    ref = float(np.min(results["+Z"][1])) - preload
    print()
    print("  Excess relative to +Z, the axis known to train ON THIS GRASP:")
    for name in args.axes:
      if name == "+Z":
        continue
      cand = float(np.min(results[name][1])) - preload
      if ref < 0.0:
        print(f"    {name}: {abs(cand) / abs(ref):.2f}x the +Z excess")
      else:
        print(f"    {name}: excess {cand * 1000:+.2f} mm (+Z demands none)")
    print()
    print("  DO NOT read this as a pass/fail gate -- see the module docstring.")
    print("  Measured across grasps, excess penetration ANTI-correlates with")
    print("  training outcome: v2 shows the least (0.38 mm) and is the grasp")
    print("  that failed. Use this only to compare AXES WITHIN ONE GRASP.")

  print()
  print("  Per-angle profile (mm, '#' = overlap):")
  for name in args.axes:
    angles, dist, _ = results[name]
    print(f"    {name}:", end="")
    for j in range(0, len(angles), max(1, int(round(30.0 / args.step_deg)))):
      mark = "#" if dist[j] < 0 else " "
      print(f" {angles[j]:>3.0f}:{dist[j] * 1000:>6.1f}{mark}", end="")
    print()

  if args.torque > 0.0:
    print()
    print("=" * 74)
    print("DRIVEN-TORQUE TEST  (full physics, fingers frozen at the grasp)")
    print("=" * 74)
    print(
      f"  torque {args.torque * 1000:.1f} mN.m about the target axis, "
      f"{args.drive_seconds:.1f} s window"
    )
    print()
    print("  Frozen fingers cannot regrasp, so these are FLOORS, not predictions.")
    print("  Their value is the RANKING between axes under one protocol.")
    print()
    hdr2 = (
      f"  {'axis':>5} {'turned deg':>11} {'held s':>8}"
      f" {'end tilt deg':>13} {'end tips':>9} {'last/first':>11}"
    )
    print(hdr2)
    print("  " + "-" * (len(hdr2) - 2))
    for name in args.axes:
      turned, held, tilt, tips, lf = _drive_axis(
        scene, env, q20, r, qh, _AXES[name], args.torque, args.drive_seconds
      )
      print(
        f"  {name:>5} {turned:>11.1f} {held:>8.2f} {tilt:>13.1f} {tips:>9d} {lf:>11.2f}"
      )
    print()
    print("  last/first near 0 = the object deflected into the grasp's compliance")
    print("  and STALLED; the cumulative angle is elastic, not rotation.")

  print()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
