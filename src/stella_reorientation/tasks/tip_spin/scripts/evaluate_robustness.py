#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Evaluate a checkpoint across the conditions it will meet on hardware.

``evaluate_checkpoint.py`` scores a policy in ONE nominal environment. That says
nothing about robustness, which is the property that decides whether a model can
be deployed under a mounting angle, an object and a friction that differ from the
ones it trained on. This sweeps those axes and reports the spread.

Two of the axes cannot be randomized during training, which is why measuring them
here matters more than usual:

  * Object size. ``dr.geom_size`` raises ValueError on mesh geoms
    (mjlab/envs/mdp/dr/geom.py) and mjlab cannot swap a mesh per world, so scale
    is fixed for a whole run. Robustness to it can only be MEASURED, never
    trained in -- if a policy trained at 2.15 collapses at 2.0, that is a real
    deployment limit and no amount of further training at 2.15 will fix it.
  * Friction is randomized, but only within a scale factor of the authored value;
    this checks the endpoints explicitly rather than trusting the range.

Wrist pitch IS randomized during training, so the sweep here is a check that the
randomization did its job, not a discovery.

Each condition rebuilds the model, so this is slower than a single evaluation.
Reports per-condition spin rate, episode length, drop rate and contact count.

``--view`` opens the MuJoCo viewer instead of measuring, and walks the same
conditions one at a time so the behaviour behind the numbers can be watched.
Close the window to advance to the next condition.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path

import torch


def _build_env(num_envs: int, device: str, wrist_deg: float, scale: float,
               friction: float | None, episode_length_s: float, task: str):
  """One evaluation condition. Wrist is PINNED, not randomized, so each row
  isolates a single angle rather than averaging over the training range."""
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg
  from stella_reorientation.assets.objects.inhand_object.nailong_cfg import (
    NAILONG_DEFAULT_MASS_KG,
    get_nailong_object_cfg,
  )
  from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
    friction_scale_for_task,
  )

  cfg = load_env_cfg(task)
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = float(episode_length_s)
  # Pin the wrist to this condition's angle: the delta is relative to the -60 deg
  # nominal baked into the robot's init_state.
  d = math.radians(wrist_deg + 60.0)
  cfg.events["reset_hand_and_object_coupled"].params["pitch_range"] = (d, d)
  # The object is REBUILT here (size is a compile-time mesh scale), which resets
  # every unspecified argument to its default -- including the friction scale.
  # Carrying the task's own scale is what keeps the wrist and size rows measuring
  # the policy's task rather than the fast task's contact model.
  obj = get_nailong_object_cfg(
    mass_kg=NAILONG_DEFAULT_MASS_KG,
    size_scale=scale,
    sliding_friction=friction,
    friction_scale=friction_scale_for_task(task),
  )
  obj.init_state = cfg.scene.entities["object"].init_state
  cfg.scene.entities["object"] = obj
  # Strip friction randomization so the requested value is what is actually used.
  if friction is not None:
    cfg.events.pop("object_friction", None)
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
  runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True,
              map_location=device)
  return runner.get_inference_policy(device=device), wrapped


def run_condition(checkpoint, num_envs, steps, device, wrist_deg, scale,
                  friction, episode_length_s, task) -> dict:
  from stella_reorientation.tasks.reorient.mdp.metrics import fingertip_contact_count
  from stella_reorientation.tasks.tip_spin.mdp import metrics as tm

  env = _build_env(
    num_envs, device, wrist_deg, scale, friction, episode_length_s, task
  )
  policy, wrapped = _load_policy(checkpoint, env, device, task)
  obs, _ = wrapped.reset()

  ep_len = torch.zeros(num_envs, device=device)
  done_lens, n_timeout, n_done = [], 0, 0
  rates, tips, tilts = [], [], []
  burn = min(150, steps // 4)

  for t in range(steps):
    with torch.no_grad():
      a = policy(obs)
    obs, _, dones, _ = wrapped.step(a)
    ep_len += 1.0
    if t >= burn:
      rates.append(float(tm.spin_rate_rad_s(env).mean()))
      tips.append(float(fingertip_contact_count(env).mean()))
      tilts.append(float(tm.object_tilt_deg(env).mean()))
    d = dones.nonzero(as_tuple=False).flatten()
    if d.numel():
      if t >= burn:
        to = env.termination_manager.get_term("time_out")[d]
        done_lens.extend(ep_len[d].tolist())
        n_timeout += int(to.sum().item())
        n_done += int(d.numel())
      ep_len[d] = 0.0

  out = {
    "wrist_deg": wrist_deg, "scale": scale,
    "friction": friction if friction is not None else -1.0,
    "spin_rate": statistics.fmean(rates) if rates else 0.0,
    "tips": statistics.fmean(tips) if tips else 0.0,
    "tilt_deg": statistics.fmean(tilts) if tilts else 90.0,
    "ep_len": statistics.fmean(done_lens) if done_lens else float("nan"),
    "hold_frac": n_timeout / max(n_done, 1),
    "episodes": n_done,
  }
  del env
  torch.cuda.empty_cache()
  return out



def _view(args, task: str) -> int:
  """Walk the conditions in a live viewer instead of measuring them.

  Domain randomization stays ON so what is on screen is the distribution the
  policy is scored against, not a cleaned-up nominal case. The wrist angle is
  pinned per condition, which is the whole point -- with the training-time
  randomization the angle changes every episode and cannot be attributed.
  """
  from mjlab.viewer import NativeMujocoViewer

  conditions = [(w, 2.15, None) for w in (-90, -60, -30, 0)]
  conditions += [(-60, 2.00, None), (-60, 2.30, None)]

  print()
  print("Close the viewer window to advance to the next condition.")
  for i, (w, sc, fr) in enumerate(conditions, 1):
    print(f"\n[{i}/{len(conditions)}] wrist {w:+.0f} deg, object scale {sc:.2f}"
          + ("  <- untrained angle" if w == 0 else "")
          + ("  <- untrained scale" if sc != 2.15 else ""))
    env = _build_env(
      args.view_envs, args.device, w, sc, fr, args.episode_length_s, task
    )
    policy, wrapped = _load_policy(args.checkpoint, env, args.device, task)
    try:
      NativeMujocoViewer(wrapped, policy).run()
    except KeyboardInterrupt:
      print("\ninterrupted")
      return 0
    finally:
      del env, wrapped
      torch.cuda.empty_cache()
  return 0


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("checkpoint", type=Path)
  p.add_argument("--num-envs", type=int, default=256)
  p.add_argument("--steps", type=int, default=500)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--episode-length-s", type=float, default=5.0)
  p.add_argument(
    "--task",
    default=None,
    help="task id; default: inferred from the checkpoint path",
  )
  p.add_argument("--json-out", type=Path, default=None)
  p.add_argument(
    "--view",
    action="store_true",
    help="watch each condition in the MuJoCo viewer instead of measuring it; "
    "close the window to advance to the next condition",
  )
  p.add_argument(
    "--view-envs", type=int, default=4,
    help="parallel environments shown side by side in --view mode",
  )
  args = p.parse_args()

  from stella_reorientation.tasks.tip_spin.tooling.task_resolution import (
    axis_label,
    infer_task,
  )

  task = args.task or infer_task(args.checkpoint)
  print(f"task {task}  (spin axis {axis_label(task)})")

  if args.view:
    return _view(args, task)

  results = []

  def sweep(title, conditions):
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)
    print(f"{'wrist':>7} {'scale':>6} {'mu':>6} {'rate':>7} {'ep_len':>8} "
          f"{'hold%':>7} {'tips':>6} {'tilt':>6}")
    print("-" * 74)
    for w, sc, fr in conditions:
      r = run_condition(args.checkpoint, args.num_envs, args.steps, args.device,
                        w, sc, fr, args.episode_length_s, task)
      results.append(r)
      mu = "train" if fr is None else f"{fr:.1f}"
      print(f"{w:>7.0f} {sc:>6.2f} {mu:>6} {r['spin_rate']:>7.3f} "
            f"{r['ep_len']:>8.1f} {r['hold_frac']:>6.1%} {r['tips']:>6.2f} "
            f"{r['tilt_deg']:>6.1f}")

  # Wrist: inside the trained span, so this verifies the randomization worked.
  sweep("A. WRIST PITCH (randomized during training over -90..-15)",
        [(w, 2.15, None) for w in (-90, -75, -60, -45, -30, -15)])
  # Size: NOT trainable (mesh limitation) -- pure generalization.
  sweep("B. OBJECT SIZE (fixed at 2.15 during training -- untrained axis)",
        [(-60, sc, None) for sc in (2.00, 2.15, 2.30)])
  # Friction: trained within a range; check the endpoints hold. The points move
  # with the task's authored mu -- sweeping a _slow policy over the fast task's
  # 1.0/1.6/2.2 would put two of the three rows outside its trained band and read
  # as a robustness failure that is really a mis-specified test.
  from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
    friction_scale_for_task,
  )

  fs = friction_scale_for_task(task)
  mu_points = tuple(round(m * fs, 3) for m in (1.0, 1.6, 2.2))
  lo, hi = round(0.96 * fs, 2), round(2.24 * fs, 2)
  sweep(
    f"C. FRICTION (trained over mu ~{lo}-{hi})",
    [(-60, 2.15, fr) for fr in mu_points],
  )
  # The angle the grasp is known to fail at, included to quantify the gap.
  sweep("D. UPRIGHT (0 deg -- OUTSIDE the trained span; grasp fails passively)",
        [(0, 2.15, None), (0, 2.30, None)])

  if args.json_out:
    args.json_out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.json_out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
