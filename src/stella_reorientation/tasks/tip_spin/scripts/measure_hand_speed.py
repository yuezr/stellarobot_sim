#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Measure how FAST a trained policy moves the hand, not how well it spins.

Why this exists
---------------
Every existing tool here scores the *task* (spin rate, alignment, survival).
None of them reports the quantity that decides whether a policy is safe to run
on hardware: how far the joint targets move per control step, and how fast the
joints actually turn. "The real hand moves too fast" is a statement about those
numbers, and until they are measured there is no baseline to reduce by 35 %.

Three distinct speeds, deliberately reported separately because they can
disagree:

  1. ``|dtarget|`` -- per-joint change in the action term's PROCESSED target
     between consecutive control steps, in rad/step. This is what a rate limiter
     clamps, so its p99 is the direct basis for choosing ``max_target_delta``.
     Measured on ``processed_action`` rather than the raw network output because
     the EMA and the soft-limit clamp both sit between the two, and the target
     is what the PD controller chases.
  2. ``|qvel|`` -- actual joint angular velocity, rad/s. This is the physical
     quantity a hardware safety limit is written against; it differs from (1)
     divided by dt because the joints do not reach their target within one step.
  3. ``spin_rate`` -- the object's rotation, rad/s. A policy can be gentle in
     joint space and still spin the object fast, or the reverse.

Quantiles are taken over every (env, joint, step) sample rather than over
per-step means: a mean hides the single fast joint that is the actual hazard.
The warmup window is skipped because the action term pins the target to the
default pose there (``JointPositionOffsetEMAAction.process_actions``), which
would pack the distribution with structural zeros.

Usage:
  pixi run python src/.../measure_hand_speed.py releases/gaia20_nailong_tip_y/policy_seed1.pt
  pixi run python src/.../measure_hand_speed.py <ckpt> --task gaia20_nailong_tip_y_slow
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from stella_reorientation.tasks.tip_spin.tooling.task_resolution import (
  axis_label,
  infer_task,
)

# Quantiles reported for both speed distributions. p99 is the one the rate limit
# is derived from: the max is a single solver-noise sample and the mean hides the
# tail that actually matters on hardware.
_QUANTILES = (0.5, 0.95, 0.99)


def _build_env(task: str, num_envs: int, device: str, episode_length_s: float):
  """The task's own reference environment, exactly as the other tools build it."""
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(task)
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = float(episode_length_s)
  return ManagerBasedRlEnv(cfg=cfg, device=device)


def _load_policy(checkpoint: Path, env, device: str, task: str):
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

  # The TASK's agent cfg, not the +Z one. Hardcoding the latter built a plain
  # MLP actor for every task, so any checkpoint whose network differs (a HORA
  # actor carries extra env_mlp/adapt_tconv submodules) failed the strict load
  # below. strict=True is kept deliberately: with the right cfg it is a genuine
  # guard that the checkpoint matches the architecture being scored.
  agent_cfg = load_rl_cfg(task)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(
    str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
  )
  return runner.get_inference_policy(device=device), wrapped


def _quantiles(samples: torch.Tensor) -> dict[str, float]:
  """Quantiles of a 1-D sample tensor, computed in chunks.

  ``torch.quantile`` caps its input at ~16 M elements, and a 256-env x 20-joint
  x 500-step sweep is well past that. Sorting once and indexing is exact and has
  no such limit.
  """
  if samples.numel() == 0:
    return {f"p{int(q * 100)}": float("nan") for q in _QUANTILES} | {
      "mean": float("nan"),
      "max": float("nan"),
    }
  ordered, _ = torch.sort(samples)
  n = ordered.numel()
  out = {}
  for q in _QUANTILES:
    idx = min(n - 1, max(0, int(round(q * (n - 1)))))
    out[f"p{int(q * 100)}"] = float(ordered[idx])
  out["mean"] = float(ordered.mean())
  out["max"] = float(ordered[-1])
  return out


def measure(
  checkpoint: Path,
  task: str,
  num_envs: int,
  steps: int,
  device: str,
  episode_length_s: float,
) -> dict:
  from stella_reorientation.tasks.tip_spin.mdp import metrics as tip_metrics

  env = _build_env(task, num_envs, device, episode_length_s)
  policy, wrapped = _load_policy(checkpoint, env, device, task)

  action_term = env.action_manager.get_term("joint_pos")
  robot = env.scene[action_term.cfg.entity_name]

  obs, _ = wrapped.reset()
  prev_target = action_term.processed_action.clone()

  # The action term holds the target at the default pose for warmup_time_s, so
  # every |dtarget| there is structurally zero and would skew the quantiles.
  warmup_steps = int(round(float(action_term.cfg.warmup_time_s) / env.step_dt))
  # A reset teleports the target back to the default pose; that step's delta is a
  # reset artifact, not policy motion. Tracked so those samples can be dropped.
  since_reset = torch.zeros(num_envs, device=device, dtype=torch.long)

  d_target: list[torch.Tensor] = []
  q_vel: list[torch.Tensor] = []
  rates: list[float] = []

  with torch.inference_mode():
    for _ in range(steps):
      obs, _, dones, _ = wrapped.step(policy(obs))
      since_reset += 1

      target = action_term.processed_action
      live = since_reset > warmup_steps
      if bool(live.any()):
        delta = (target - prev_target).abs()[live]
        d_target.append(delta.flatten().clone())
        q_vel.append(robot.data.joint_vel[live].abs().flatten().clone())
        rates.append(float(tip_metrics.spin_rate_rad_s(env)[live].mean()))

      prev_target = target.clone()
      d = dones.nonzero(as_tuple=False).flatten()
      if d.numel():
        since_reset[d] = 0

  result = {
    "checkpoint": str(checkpoint),
    "task": task,
    "axis": axis_label(task),
    "num_envs": num_envs,
    "steps": steps,
    "ctrl_dt": float(env.step_dt),
    "action_scale": float(action_term.cfg.action_scale),
    "ema_alpha": float(action_term.cfg.ema_alpha),
    "max_target_delta": getattr(action_term.cfg, "max_target_delta", None),
    "target_delta_rad_per_step": _quantiles(torch.cat(d_target)),
    "joint_vel_rad_per_s": _quantiles(torch.cat(q_vel)),
    "spin_rate_rad_s": (sum(rates) / len(rates)) if rates else float("nan"),
  }
  env.close()
  return result


def _print(result: dict) -> None:
  dt = result["ctrl_dt"]
  td = result["target_delta_rad_per_step"]
  qv = result["joint_vel_rad_per_s"]
  print()
  print("=" * 72)
  print("HAND SPEED")
  print("=" * 72)
  print(f"  checkpoint     : {Path(result['checkpoint']).name}")
  print(f"  task           : {result['task']}  (spin axis {result['axis']})")
  print(
    f"  control        : dt {dt:.3f} s ({1.0 / dt:.0f} Hz), "
    f"action_scale {result['action_scale']:.2f}, "
    f"ema_alpha {result['ema_alpha']:.2f}"
  )
  mtd = result["max_target_delta"]
  print(f"  rate limit     : {'off' if mtd is None else f'{mtd:.4f} rad/step'}")
  print()
  print(f"  {'':<26}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}")
  print(
    f"  {'|dtarget| (rad/step)':<26}"
    + "".join(f"{td[k]:>9.4f}" for k in ("mean", "p50", "p95", "p99", "max"))
  )
  # Same distribution expressed as the speed a hardware limit would be set in.
  print(
    f"  {'  -> rad/s':<26}"
    + "".join(f"{td[k] / dt:>9.3f}" for k in ("mean", "p50", "p95", "p99", "max"))
  )
  print(
    f"  {'|qvel| (rad/s)':<26}"
    + "".join(f"{qv[k]:>9.3f}" for k in ("mean", "p50", "p95", "p99", "max"))
  )
  print()
  print(f"  object spin rate : {result['spin_rate_rad_s']:.3f} rad/s")
  print()
  print("  For a 65 % slow variant:")
  print(f"    max_target_delta = {0.65 * td['p99']:.4f} rad/step  (0.65 x p99)")
  print(f"    spin_speed_end   = {0.65 * result['spin_rate_rad_s']:.3f} rad/s")
  print()


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("checkpoints", type=Path, nargs="+")
  p.add_argument(
    "--task",
    default=None,
    help="reference env task id; default: inferred per checkpoint from its path",
  )
  p.add_argument("--num-envs", type=int, default=256)
  p.add_argument("--steps", type=int, default=500)
  p.add_argument("--episode-length-s", type=float, default=5.0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--json-out", type=Path, default=None)
  args = p.parse_args()

  results = []
  for ck in args.checkpoints:
    if not ck.exists():
      print(f"missing: {ck}")
      return 1
    task = args.task or infer_task(ck)
    r = measure(
      ck, task, args.num_envs, args.steps, args.device, args.episode_length_s
    )
    _print(r)
    results.append(r)

  if len(results) > 1:
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"  {'axis':>6}{'spin':>9}{'|dt| p99':>11}{'|dt| max':>11}{'qvel p99':>11}")
    for r in results:
      print(
        f"  {r['axis']:>6}{r['spin_rate_rad_s']:>9.3f}"
        f"{r['target_delta_rad_per_step']['p99']:>11.4f}"
        f"{r['target_delta_rad_per_step']['max']:>11.4f}"
        f"{r['joint_vel_rad_per_s']['p99']:>11.3f}"
      )
    print()

  if args.json_out:
    args.json_out.write_text(json.dumps(results, indent=2))
    print(f"wrote {args.json_out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
