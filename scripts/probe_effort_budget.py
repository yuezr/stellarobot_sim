# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Re-derive the weight of Eq. (10)'s two effort penalties on real physics.

POISE Eq. (10) ends in two terms::

    - 0.10 ||tau||^2 - 0.15 (tau^T qdot)^2

Both replace terms that are *not* the paper's, so neither old weight transfers:

  ==================  =========================  ==============================
  term                pose_reach shipped         Eq. (10)
  ==================  =========================  ==============================
  ``torque``          ``-24.0 * sum((tau/tau_max)^2)``   ``-0.10 * sum(tau^2)``
  ``power``           (absent)                   ``-0.15 * (tau . qdot)^2``
  ==================  =========================  ==============================

The function *shape* changed (normalised -> raw, dimensionless -> N^2 m^2) and
the units changed with it, so ``-24`` is meaningless against ``sum(tau^2)`` and
``-0.10`` was never measured against *this* hand at all. What a weight has to
satisfy is a budget: the penalty is a per-step tax on the reward the policy is
trying to earn, and it is wrong if it is either negligible (a dead term) or
dominant (a policy that freezes to stop paying it -- the failure that got the
old ``-24`` rejected in tip_spin).

So this measures the tax and prints it against the budget. It builds the real
scene on the CPU-MuJoCo path (``tooling/scene_builder.py``), resets to the tuned
grasp exactly as the env does, and steps it in two regimes:

  * **hold** -- zero action, i.e. the reset instant and the policy's earliest
    behaviour. This is where the episode spends its time, and it is the regime a
    torque penalty can freeze;
  * **act** -- a constant joint offset of a few magnitudes, to see what moving
    costs. ``(tau . qdot)^2`` is a *power*, so it should be near zero while
    holding and grow only while the hand is doing work on the world. That
    asymmetry is the whole reason the paper uses power beside torque, and the
    table below is its measurement.

Run it before choosing the weights; nothing here is training and nothing is
written except ``--json-out``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from stella_reorientation.tasks.pose_reach.tooling.scene_builder import (
  apply_action,
  build_pose_reach_scene,
  reset_scene,
)

#: The paper's coefficients, and the weight the normalised form shipped with.
PAPER_TORQUE_W = 0.10
PAPER_POWER_W = 0.15
SHIPPED_TORQUE_W = 24.0

#: ``r^pose + 0.5 * s_t`` at the two ends of a successful episode: holding with
#: the goal reached, and holding at a first-stage draw (10 deg / 10 mm). The tax
#: below is read as a fraction of these.
BUDGET_AT_GOAL = (1.0 / 6.0) + (1.0 / 4.0) + 0.5
BUDGET_AT_DRAW = (1.0 / 6.0) * math.exp(-10.0 / 30.0) + (1.0 / 4.0) * math.exp(
  -10.0 / 15.0
) + 0.5


def _hand_dofs(model: mujoco.MjModel, scene) -> np.ndarray:
  """DOF address of each actuated hand joint, in actuator order.

  ``joint_vel`` is indexed by JOINT and ``actuator_force`` by ACTUATOR. On
  GaiaPro those are the same 21 in the same order (``nu == njnt``, actuator *i*
  drives joint *i*, gear 1.0) -- but that is a property of the asset, not of the
  API, and tip_spin's Gaia20 is 16 actuators over 20 joints. This probe is the
  measurement the reward term's pairing is justified by, so it derives the
  pairing here rather than assuming it, and prints the check.
  """
  qpos_adr = {int(a) for a in scene.joint_qpos_adr}
  dofs = [
    j
    for j in range(model.njnt)
    if int(model.jnt_qposadr[j]) in qpos_adr
    and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  if len(dofs) != model.nu:
    raise SystemExit(
      f"{len(dofs)} actuated hand joints against {model.nu} actuators -- this "
      "probe's index pairing is the thing under test and it does not hold"
    )
  driven = [int(model.actuator_trnid[i][0]) for i in range(model.nu)]
  if driven != dofs:
    raise SystemExit(
      f"actuator i does not drive joint i: {driven} vs {dofs}"
    )
  gear = np.unique(model.actuator_gear[:, 0])
  if not np.allclose(gear, 1.0):
    raise SystemExit(f"actuator gear is {gear}, not 1.0: actuator_force is not "
                     "the joint torque and sum(tau^2) is not the paper's ||tau||^2")
  return np.array([int(model.jnt_dofadr[j]) for j in dofs])


def _limits(model: mujoco.MjModel) -> np.ndarray:
  """Per-actuator effort limit (N.m), from ``forcerange``."""
  if not model.actuator_forcelimited.any():
    raise SystemExit("no actuator is force-limited; there is no tau_max to normalise by")
  lo = model.actuator_forcerange[:, 0]
  hi = model.actuator_forcerange[:, 1]
  return np.maximum(np.abs(lo), np.abs(hi))


def _run(
  scene, dofs: np.ndarray, action: np.ndarray, steps: int, flip_every: int = 0
) -> dict:
  """Step ``steps`` control steps under ``action``; sample each one.

  ``flip_every`` negates the action on that cadence, which is what puts the
  hand in *motion* rather than at a posture. The distinction is the whole point
  of a power term: ``tau . qdot`` is ~0 whenever the hand is holding anything
  still, so a probe that only steps to new postures and waits measures the term
  as dead everywhere and cannot size its weight.
  """
  prev_target = scene.default_joint_pos.copy()
  sumsq, power, normed, sat, moving = [], [], [], [], []
  for step in range(steps):
    a = action if not flip_every or (step // flip_every) % 2 == 0 else -action
    prev_target = apply_action(scene, a, prev_target, step)
    for _ in range(scene.n_substeps):
      mujoco.mj_step(scene.model, scene.data)
    tau = scene.data.actuator_force.copy()
    qdot = scene.data.qvel[dofs].copy()
    sumsq.append(float(np.sum(tau * tau)))
    power.append(float(np.dot(tau, qdot)) ** 2)
    normed.append(normed_value(tau, scene._tau_max))
    sat.append(float(np.max(np.abs(tau) / scene._tau_max)))
    moving.append(float(np.max(np.abs(qdot))))
  return {
    "tau_sq": np.array(sumsq),
    "power_sq": np.array(power),
    "normed_sq": np.array(normed),
    "saturation": np.array(sat),
    "qdot_max": np.array(moving),
  }


def normed_value(tau: np.ndarray, tau_max: np.ndarray) -> float:
  return float(np.sum((tau / tau_max) ** 2))


def _summarise(tag: str, out: dict, n_warm: int) -> dict:
  """Drop the warmup steps, then report median and p95 of the steady regime.

  Both, not just the median: the terms are squared, so their cost lives in the
  tail. A weight chosen on the median alone is the weight that lets one transient
  dominate an episode's return -- the failure tip_spin clamps against.
  """
  tau_sq = out["tau_sq"][n_warm:]
  power_sq = out["power_sq"][n_warm:]
  normed = out["normed_sq"][n_warm:]
  sat = out["saturation"][n_warm:]
  qdot = out["qdot_max"][n_warm:]
  row = {
    "regime": tag,
    "tau_sq_median": float(np.median(tau_sq)),
    "tau_sq_p95": float(np.percentile(tau_sq, 95)),
    "power_sq_median": float(np.median(power_sq)),
    "power_sq_p95": float(np.percentile(power_sq, 95)),
    "normed_sq_median": float(np.median(normed)),
    "qdot_max": float(np.max(qdot)),
    "saturation_max": float(np.max(sat)),
    "n": int(len(tau_sq)),
  }
  print(
    f"{tag:<18} {row['tau_sq_median']:>11.6f} {row['tau_sq_p95']:>11.6f} "
    f"{row['power_sq_median']:>11.8f} {row['power_sq_p95']:>11.6f} "
    f"{row['normed_sq_median']:>10.5f} {row['saturation_max']:>6.3f} "
    f"{row['qdot_max']:>8.2f}"
  )
  return row


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--steps", type=int, default=60, help="control steps per regime")
  parser.add_argument(
    "--settle-s", type=float, default=0.4, help="warmup before sampling (env: 0.4)"
  )
  parser.add_argument(
    "--actions",
    type=float,
    nargs="*",
    default=[0.0, 0.1, 0.3, 0.6],
    help="constant |action| magnitudes to step under",
  )
  parser.add_argument("--json-out", type=Path, default=None)
  args = parser.parse_args()

  scene = build_pose_reach_scene()
  model = scene.model
  reset_scene(scene)

  dofs = _hand_dofs(model, scene)
  scene._tau_max = _limits(model)
  n_warm = int(round(args.settle_s / scene.ctrl_dt))

  print("=" * 108)
  print("POISE Eq. (10) effort-budget probe -- real physics, no policy, no training")
  print("=" * 108)
  print(
    f"{model.nu} actuators, gear 1.0, all force-limited; "
    f"tau_max {scene._tau_max.min():.4f}-{scene._tau_max.max():.4f} N.m"
  )
  print(f"sampling {args.steps} control steps per regime at dt={scene.ctrl_dt}s")
  print()
  print(
    f"{'regime':<18} {'med tau^2':>11} {'p95 tau^2':>11} "
    f"{'med pow^2':>11} {'p95 pow^2':>11} {'med (t/tm)^2':>10} "
    f"{'sat':>6} {'|qdot|':>8}"
  )
  print("-" * 96)

  total = n_warm + args.steps
  rows = [
    _summarise("hold (zero)", _run(scene, dofs, np.zeros(model.nu), total), n_warm)
  ]
  for mag in args.actions:
    if mag == 0.0:
      continue
    action = np.full(model.nu, mag)
    rows.append(
      _summarise(
        f"posture +-{mag:g}", _run(scene, dofs, action, total), n_warm
      )
    )
    reset_scene(scene)
    rows.append(
      _summarise(
        f"chatter +-{mag:g}", _run(scene, dofs, action, total, flip_every=6), n_warm
      )
    )
    reset_scene(scene)

  print()
  print("per-step reward the tax is charged against (r^pose + 0.5 s_t):")
  print(f"  holding at the goal        {BUDGET_AT_GOAL:.4f}")
  print(f"  holding at a stage-1 draw  {BUDGET_AT_DRAW:.4f}")
  print()
  print("tax as a fraction of that budget, at each candidate coefficient:")
  print(
    f"{'regime':<18} {'old -24 x norm':>15} {'paper -0.10 x tau^2':>20} "
    f"{'paper -0.15 x pow^2':>20}"
  )
  print("-" * 78)
  for row in rows:
    print(
      f"{row['regime']:<18} "
      f"{SHIPPED_TORQUE_W * row['normed_sq_median'] / BUDGET_AT_GOAL:>14.2%} "
      f"{PAPER_TORQUE_W * row['tau_sq_median'] / BUDGET_AT_GOAL:>19.4%} "
      f"{PAPER_POWER_W * row['power_sq_median'] / BUDGET_AT_GOAL:>19.4%}"
    )
  print()
  print("weight that would put the MEDIAN tax of each regime at 2% of budget:")
  target = 0.02 * BUDGET_AT_GOAL
  for row in rows:
    torque_w = target / max(row["tau_sq_median"], 1e-12)
    power_w = target / max(row["power_sq_median"], 1e-12)
    print(
      f"  {row['regime']:<18} torque {torque_w:>12.1f}   power {power_w:>14.1f}"
    )

  if args.json_out:
    args.json_out.write_text(
      json.dumps(
        {
          "tau_max_min": float(scene._tau_max.min()),
          "tau_max_max": float(scene._tau_max.max()),
          "budget_at_goal": BUDGET_AT_GOAL,
          "budget_at_draw": BUDGET_AT_DRAW,
          "regimes": rows,
        },
        indent=2,
      )
    )
    print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
  main()
