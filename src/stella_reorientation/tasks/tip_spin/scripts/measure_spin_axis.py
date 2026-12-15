#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Measure which axis a trained policy ACTUALLY spins the object about.

``spin_rate`` rewards the PROJECTION of the object's rotation onto the commanded
palm-fixed axis, and ``axis_align`` only penalises tilt through a soft kernel. So
a policy has a reachable shortcut: tumble the object onto some other axis that is
easier to turn, spin it hard there, and collect the projection. The training logs
cannot distinguish that from success -- a high ``spin_rate`` with a high
``object_tilt_deg`` is exactly what both look like.

This resolves it by measuring the rotation axis directly, in the OBJECT's own body
frame, via a finite difference of its orientation (the same construction the
reward uses, and for the same reason: instantaneous ``cvel`` is sampled at a fixed
substep phase and is exploitable).

Read the output as: if the mean rotation axis lies along the object's own +Z when
+X was commanded, the policy is spinning the easy long axis and banking the
projection, which is a reward-shaping problem rather than a control one. If it
lies along +X, the policy is genuinely doing the commanded motion and any
shortfall is a physical difficulty.

The reference axis is ``SpinRateReward.marker_in_object``: the object's own axis
under ``axis_frame="object"``, or the object-body vector aligned with the palm z
axis at the carrying pose under ``axis_frame="palm"`` -- so one read serves both
modes and the reported angle is meaningful either way.

Usage:
  pixi run python src/.../measure_spin_axis.py <ckpt.pt> --task gaia20_nailong_tip_x
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch


def _build(task: str, num_envs: int, device: str, episode_s: float):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(task)
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = episode_s
  return ManagerBasedRlEnv(cfg=cfg, device=device)


def _load_policy(checkpoint: Path, env, task: str, device: str):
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


def main() -> int:
  from mjlab.utils.lab_api.math import (
    axis_angle_from_quat,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
  )

  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("checkpoint", type=Path)
  p.add_argument("--task", required=True)
  p.add_argument("--num-envs", type=int, default=256)
  p.add_argument("--steps", type=int, default=300)
  p.add_argument("--episode-length-s", type=float, default=5.0)
  p.add_argument("--device", default="cuda:0")
  args = p.parse_args()

  env = _build(args.task, args.num_envs, args.device, args.episode_length_s)
  policy, wrapped = _load_policy(args.checkpoint, env, args.task, args.device)

  term = env.reward_manager.get_term_cfg("spin_rate").func
  # Reference axis in the OBJECT's own body frame. In axis_frame="object" mode
  # the marker equals the object's own axis (bit-identical to the old local_axis
  # read); in "palm" mode it is the object-body vector aligned with the palm z
  # axis at the carrying pose, which is exactly what a palm-z spin looks like in
  # the body frame. One read serves both modes.
  commanded_local = term.marker_in_object.to(device=env.device, dtype=torch.float32)

  obj = env.scene["object"]
  obs = wrapped.get_observations()
  prev_q = obj.data.root_link_quat_w.clone()
  # Accumulate the rotation vector in the OBJECT body frame. Summing the vector
  # (not its magnitude) is deliberate: a consistent spin adds coherently while
  # rocking back and forth cancels, so the norm ratio below separates them.
  acc = torch.zeros(env.num_envs, 3, device=env.device)
  acc_abs = torch.zeros(env.num_envs, device=env.device)
  n = 0
  with torch.inference_mode():
    for _ in range(args.steps):
      obs, _, _, _ = wrapped.step(policy(obs))
      q = obj.data.root_link_quat_w
      dq = quat_mul(q, quat_inv(prev_q))
      w_world = axis_angle_from_quat(dq) / env.step_dt
      w_world = w_world.clamp(-8.0, 8.0)
      w_local = quat_apply_inverse(prev_q, w_world)
      acc += w_local
      acc_abs += w_local.norm(dim=-1)
      prev_q = q.clone()
      n += 1

  mean_local = acc / n
  mean_speed = acc_abs / n
  coherent = mean_local.norm(dim=-1)
  # Population-level axis: normalize per env, then average, so a fast env cannot
  # outvote the rest.
  unit = mean_local / mean_local.norm(dim=-1, keepdim=True).clamp_min(1e-9)
  pop = unit.mean(dim=0)
  pop = pop / pop.norm().clamp_min(1e-9)

  print()
  print("=" * 72)
  print("ACTUAL SPIN AXIS, in the OBJECT's own body frame")
  print("=" * 72)
  print(f"  task            : {args.task}")
  print(f"  checkpoint      : {args.checkpoint.name}")
  print(
    f"  commanded axis  : ({commanded_local[0]:+.3f}, {commanded_local[1]:+.3f},"
    f" {commanded_local[2]:+.3f})"
  )
  print(f"  measured axis   : ({pop[0]:+.3f}, {pop[1]:+.3f}, {pop[2]:+.3f})")
  ang = math.degrees(math.acos(float(torch.dot(pop, commanded_local).clamp(-1, 1))))
  print(f"  angle between   : {ang:.1f} deg")
  # The POPULATION mean can look well-aligned while no individual env is: axes
  # scattered symmetrically about the target average to the target. Reporting the
  # per-env angle separately is what distinguishes "every env spins about +X" from
  # "envs spin all over the place and it averages to +X".
  per_env_cos = (unit * commanded_local).sum(dim=-1).clamp(-1, 1)
  per_env_ang = torch.rad2deg(torch.acos(per_env_cos))
  print()
  print(
    f"  per-env angle to commanded : mean {float(per_env_ang.mean()):.1f} deg,"
    f" median {float(per_env_ang.median()):.1f}, "
    f"p90 {float(per_env_ang.quantile(0.9)):.1f}"
  )
  print(
    f"  envs within 30 deg         : {float((per_env_ang < 30).float().mean()) * 100:.0f}%"
  )
  print()
  print("  Component of the rotation along each of the object's OWN axes:")
  for i, name in enumerate("XYZ"):
    print(f"    |{name}| = {float(unit[:, i].abs().mean()):.3f}")
  print()
  print(f"  mean |omega| per step        : {float(mean_speed.mean()):.3f} rad/s")
  print(f"  coherent (vector-summed)     : {float(coherent.mean()):.3f} rad/s")
  ratio = float((coherent / mean_speed.clamp_min(1e-6)).mean())
  print(f"  coherence ratio              : {ratio:.3f}")
  print("    1.0 = every step turns the same way (a directed spin)")
  print("    0.0 = motion cancels out over time (rocking, not spinning)")
  print()
  env.close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
