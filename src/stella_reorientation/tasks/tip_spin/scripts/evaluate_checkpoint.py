#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Evaluate a trained tip-spin checkpoint in the CANONICAL environment.

Why this exists
---------------
The objective scores a run from its own TensorBoard metrics, so the
score depends on the environment the policy was trained in. That is fine while
every candidate shares one environment, but it silently breaks the moment a
change touches the termination set: adding a tilt termination mechanically
shortens episodes, ``survival_steps`` falls, and the objective drops whether or
not the policy got better. The comparison would measure the rule change, not the
policy.

This evaluates any checkpoint under one fixed reference environment -- the
baseline config, always -- so policies trained under different rules become
comparable. Episode length is measured from actual ``done`` transitions rather
than the ``episode_length_buf`` average that ``survival_steps`` reports (that one
is a sawtooth and reads roughly half the true length).

Note what this does and does not fix. Evaluating a fixed checkpoint over many
parallel environments is precise, so it removes *measurement* noise. It does not
remove *training* noise: the measured seed-to-seed spread of the learned policy
is CV 5.6%, so comparing two configs still needs several training seeds each.
This makes each data point sharp; it does not make one data point sufficient.

Reads a checkpoint; writes stdout and an optional ``--json-out``.

Usage:
  pixi run python src/stella_reorientation/tasks/tip_spin/scripts/evaluate_checkpoint.py \
      logs/rsl_rl/gaia20_nailong_tip_z/<run>/model_1499.pt
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import torch
from stella_reorientation.tasks.tip_spin.tooling.task_resolution import (  # noqa: E402
  axis_label,
  infer_task,
)


def _build_reference_env(num_envs: int, device: str, task: str):
  """The fixed reference environment for ``task``.

  Deliberately the plain baseline config -- but the config OF THAT AXIS, so a
  policy is always scored on the objective it was trained against.
  """
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(task)
  cfg.scene.num_envs = num_envs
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


def evaluate(
  checkpoint: Path, num_envs: int, steps: int, device: str, task: str
) -> dict:
  from stella_reorientation.tasks.reorient.mdp.metrics import fingertip_contact_count
  from stella_reorientation.tasks.tip_spin.mdp import metrics as tip_metrics
  from stella_reorientation.tasks.tip_spin.mdp.spin_state import get_tip_spin_state

  env = _build_reference_env(num_envs, device, task)
  policy, wrapped = _load_policy(checkpoint, env, device, task)

  obs, _ = wrapped.reset()
  ep_len = torch.zeros(num_envs, device=device)
  completed: list[float] = []
  completed_timeout = 0
  completed_total = 0
  rates: list[float] = []
  tilts: list[float] = []
  contacts: list[float] = []

  # A burn-in avoids scoring the synchronized reset at t=0, where every
  # environment is in the same freshly-placed state.
  burn_in = min(200, steps // 4)

  for t in range(steps):
    with torch.no_grad():
      obs_p = obs["policy"] if not isinstance(obs, torch.Tensor) else obs
      action = policy(obs)
    obs, _, dones, extras = wrapped.step(action)
    ep_len += 1.0

    st = get_tip_spin_state(env)
    if t >= burn_in:
      # Call the SAME metric functions the training loop logs, rather than
      # recomputing them here. Reimplementing invites exactly the mismatch that
      # showed up first time round: spin_rate_rad_s is the SIGNED projection
      # (direction counts), spin_rate_abs is a different metric, and using the
      # latter inflated the rate from 1.04 to 1.83.
      rates.append(float(tip_metrics.spin_rate_rad_s(env).mean()))
      tilts.append(float(tip_metrics.object_tilt_deg(env).mean()))
      contacts.append(float(fingertip_contact_count(env).mean()))

    d = dones.nonzero(as_tuple=False).flatten()
    if d.numel() and t >= burn_in:
      to = env.termination_manager.get_term("time_out")[d]
      completed.extend(ep_len[d].tolist())
      completed_timeout += int(to.sum().item())
      completed_total += int(d.numel())
    if d.numel():
      ep_len[d] = 0.0

  from stella_reorientation.tasks.tip_spin.tooling.objective import objective

  mean_len = statistics.fmean(completed) if completed else float("nan")
  metrics = {
    "spin_rate_rad_s": statistics.fmean(rates) if rates else 0.0,
    "object_tilt_deg": statistics.fmean(tilts) if tilts else 90.0,
    # objective() expects the sawtooth convention (~half the true length), so
    # feed it that to stay numerically comparable with the search history.
    "survival_steps": mean_len / 2.0 if completed else 0.0,
  }
  out = {
    "checkpoint": str(checkpoint),
    "episodes_completed": completed_total,
    "mean_episode_len": mean_len,
    "timeout_frac": completed_timeout / max(completed_total, 1),
    "spin_rate_abs": metrics["spin_rate_rad_s"],
    "object_tilt_deg": metrics["object_tilt_deg"],
    "fingertip_contacts": statistics.fmean(contacts) if contacts else float("nan"),
    "objective_canonical": objective(metrics, 100.0),
  }
  return out


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("checkpoints", type=Path, nargs="+")
  p.add_argument("--num-envs", type=int, default=1024)
  p.add_argument("--steps", type=int, default=1000)
  p.add_argument("--device", default="cuda:0")
  p.add_argument(
    "--task",
    default=None,
    help="reference env task id; default: inferred per checkpoint from its path",
  )
  p.add_argument("--json-out", type=Path, default=None)
  args = p.parse_args()

  results = []
  for ck in args.checkpoints:
    if not ck.exists():
      print(f"missing: {ck}")
      return 1
    task = args.task or infer_task(ck)
    r = evaluate(ck, args.num_envs, args.steps, args.device, task)
    r["task"] = task
    results.append(r)

  print()
  print("=" * 92)
  print("CANONICAL EVALUATION (fixed reference env, identical for every checkpoint)")
  print("=" * 92)
  print(
    f"{'checkpoint':38s} {'axis':>9s} {'obj':>8s} {'rate':>7s} {'ep_len':>7s} "
    f"{'timeout':>8s} {'tilt':>6s} {'tips':>5s}"
  )
  for r in results:
    name = str(Path(r["checkpoint"]).parent.name)[:38]
    print(
      f"{name:38s} {axis_label(r['task']):>9s} {r['objective_canonical']:8.4f} "
      f"{r['spin_rate_abs']:7.3f} "
      f"{r['mean_episode_len']:7.1f} {r['timeout_frac']:7.1%} "
      f"{r['object_tilt_deg']:6.1f} {r['fingertip_contacts']:5.2f}"
    )
  if any("_slow" in r["task"] for r in results) and any(
    "_slow" not in r["task"] for r in results
  ):
    print()
    print(
      "  NOTE: objective is proportional to spin rate, and the _slow tasks are\n"
      "  configured for a lower one. Their scores are NOT comparable to the fast\n"
      "  tasks' -- compare each against its own baseline."
    )

  if args.json_out:
    args.json_out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.json_out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
