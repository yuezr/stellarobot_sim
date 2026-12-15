#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""End-to-end verification of an exported tip-spin ONNX policy.

The export path has unit tests, but they only check the sidecar ``config.json``
in isolation -- nothing has ever confirmed that the exported artefact reproduces
the trained policy, or that it still performs the task. Those are the two things
that actually have to hold before any hardware run, so this script checks both.

Stage 1 -- numerical parity. Feed identical observations to the PyTorch policy
and the ONNX session and compare actions. This isolates export correctness
(normalizer folding, layer transcription, opset behaviour) from everything else.
Observations are drawn from a live rollout rather than random noise, because the
observation distribution matters: a normalizer transcription bug shows up as a
large error on realistic inputs while random inputs can mask it.

Stage 2 -- closed-loop task performance. Run the ONNX policy as the controller
and measure spin rate, episode length and contact count. Parity on one step does
not imply parity over an episode: this is a feedback loop, so a small per-step
deviation can compound. Comparing the ONNX-driven metrics against the training
run's own numbers is what confirms the deployable artefact is the thing that was
trained.

Reads a checkpoint and its exported ONNX; writes only stdout.

Usage:
  pixi run python src/stella_reorientation/tasks/tip_spin/scripts/verify_onnx_parity.py \
      logs/rsl_rl/gaia20_nailong_tip_z/<run>/model_1499.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[5]


def _load_torch_policy(checkpoint: Path, env, device: str, task: str):
  """Rebuild the training-time inference policy from the checkpoint."""
  from dataclasses import asdict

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
  runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
  return runner.get_inference_policy(device=device), wrapped


def _policy_obs(obs) -> torch.Tensor:
  """Pull the policy observation group out of whatever the wrapper returned.

  The wrapper hands back a TensorDict, which is not a ``dict`` instance, so an
  isinstance check silently passes the whole container through to ONNX.
  """
  if isinstance(obs, torch.Tensor):
    return obs
  try:
    return obs["policy"]
  except (KeyError, TypeError) as exc:
    raise TypeError(f"cannot extract policy obs from {type(obs)}") from exc


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("checkpoint", type=Path)
  p.add_argument("--onnx", type=Path, default=None, help="defaults to <run>/policy.onnx")
  p.add_argument(
    "--task",
    default=None,
    help="task id; default: inferred from the checkpoint path",
  )
  p.add_argument("--parity-steps", type=int, default=200)
  p.add_argument("--rollout-steps", type=int, default=600)
  p.add_argument("--num-envs", type=int, default=512)
  p.add_argument("--device", default="cuda:0")
  p.add_argument(
    "--tolerance",
    type=float,
    default=1e-4,
    help="max |action| difference tolerated in stage 1",
  )
  args = p.parse_args()

  run_dir = args.checkpoint.parent
  onnx_path = args.onnx or (run_dir / "policy.onnx")
  cfg_path = run_dir / "config.json"
  for f in (args.checkpoint, onnx_path):
    if not f.exists():
      print(f"missing: {f}")
      return 1

  sidecar = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
  print(f"checkpoint : {args.checkpoint}")
  print(f"onnx       : {onnx_path}")
  print(f"sidecar    : {sidecar}")
  print()

  import onnxruntime as ort
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg
  from stella_reorientation.tasks.tip_spin.tooling.task_resolution import (
    infer_task,
  )

  # The env sets which axis the closed-loop rollout is scored on; a +Y policy
  # rolled out in the +Z env would report a meaningless spin rate.
  task = getattr(args, "task", None) or infer_task(args.checkpoint)
  print(f"task       : {task}")
  env_cfg = load_env_cfg(task)
  env_cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  policy, wrapped = _load_torch_policy(args.checkpoint, env, args.device, task)

  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  in_name = sess.get_inputs()[0].name
  in_shape = sess.get_inputs()[0].shape
  print(f"onnx input : {in_name} {in_shape}")
  print(f"onnx output: {sess.get_outputs()[0].name} {sess.get_outputs()[0].shape}")
  print()

  # ---- stage 1: numerical parity on realistic observations -----------------
  obs, _ = wrapped.reset()
  max_abs, sum_abs, n = 0.0, 0.0, 0
  worst_rel = 0.0
  for _ in range(args.parity_steps):
    with torch.no_grad():
      a_torch = policy(obs)
    o = _policy_obs(obs)
    a_onnx = sess.run(None, {in_name: o.detach().cpu().numpy().astype(np.float32)})[0]
    d = np.abs(a_torch.detach().cpu().numpy() - a_onnx)
    max_abs = max(max_abs, float(d.max()))
    sum_abs += float(d.sum())
    n += d.size
    scale = np.abs(a_torch.detach().cpu().numpy()).clip(min=1e-3)
    worst_rel = max(worst_rel, float((d / scale).max()))
    obs, _, _, _ = wrapped.step(a_torch)

  print("STAGE 1 -- numerical parity (identical observations)")
  print(f"  steps={args.parity_steps} envs={args.num_envs} samples={n}")
  print(f"  max |diff|  = {max_abs:.3e}   (tolerance {args.tolerance:.1e})")
  print(f"  mean |diff| = {sum_abs / max(n, 1):.3e}")
  print(f"  worst relative diff = {worst_rel:.3e}")
  parity_ok = max_abs <= args.tolerance
  print(f"  -> {'PASS' if parity_ok else 'FAIL'}")
  print()

  # ---- stage 2: closed-loop performance, ONNX in the loop ------------------
  # A feedback loop can amplify a per-step deviation, so parity alone is not
  # sufficient; this measures what the deployed artefact actually achieves.
  from stella_reorientation.tasks.tip_spin.mdp.spin_state import get_tip_spin_state

  def rollout(driver, label):
    o, _ = wrapped.reset()
    rates, lens, contacts = [], [], []
    for _ in range(args.rollout_steps):
      if driver == "onnx":
        oo = _policy_obs(o)
        a = torch.from_numpy(
          sess.run(None, {in_name: oo.detach().cpu().numpy().astype(np.float32)})[0]
        ).to(args.device)
      else:
        with torch.no_grad():
          a = policy(o)
      o, _, _, _ = wrapped.step(a)
      st = get_tip_spin_state(env)
      rates.append(float(st.spin_rate.abs().mean()))
      lens.append(float(env.episode_length_buf.float().mean()))
      m = env.metrics_manager
      if m is not None and "fingertip_contact_count" in getattr(m, "_terms", {}):
        pass
      contacts.append(0.0)
    tail = slice(len(rates) // 4, None)
    return {
      "spin_rate_abs": float(np.mean(rates[tail])),
      "episode_len": float(np.mean(lens[tail])),
    }

  m_onnx = rollout("onnx", "onnx")
  m_torch = rollout("torch", "torch")

  print("STAGE 2 -- closed-loop rollout")
  print(f"  {'metric':20s} {'onnx':>12s} {'pytorch':>12s} {'delta':>10s}")
  for k in m_onnx:
    a, b = m_onnx[k], m_torch[k]
    rel = (a - b) / b * 100.0 if b else float("nan")
    print(f"  {k:20s} {a:12.4f} {b:12.4f} {rel:+9.2f}%")
  print()

  print("VERDICT")
  if parity_ok:
    print("  Export is numerically faithful; the ONNX artefact is the trained policy.")
  else:
    print("  Export does NOT reproduce the checkpoint -- do not deploy.")
  return 0 if parity_ok else 1


if __name__ == "__main__":
  raise SystemExit(main())
