# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""ONNX export for the tip-spin task.

Reuses every building block from
:mod:`stella_reorientation.tasks.reorient.tooling.onnx_export_core` (network
rebuild, normalizer extraction, ONNX writing) and overrides only the sidecar
``config.json`` generation.

Why the override is needed: the reorient exporter computes the control period as
``decimation * env_cfg["sim"]["timestep"]``, but mjlab serializes the timestep at
``sim.mujoco.timestep``. The lookup misses and silently falls back to a hardcoded
0.01 s. That is invisible for reorient (whose real timestep IS 0.01) but wrong
here: tip-spin runs a 2.5 ms step with decimation 20, and the buggy path reports
``ctrl_dt = 20 * 0.01 = 0.2 s`` — a 4x error that would make the deployed hand
run at 5 Hz instead of 20 Hz, in a task whose entire reward is a *rate*.

``ctrl_dt`` is consumed by ``deploy/.../real_hand_env_cfg._apply_policy_config_overrides``
to set the real-time control loop period, so getting it wrong is a silent
sim-to-real mismatch rather than a crash.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import torch
import torch.nn as nn
from rsl_rl.modules import MLP, EmpiricalNormalization
from rsl_rl.modules.distribution import _MeanSliceDeterministicOutput

from stella_reorientation.tasks.reorient.tooling.onnx_export_core import (
  _ONNX_OPSET_VERSION,
  _build_architecture,
  _check_unsupported,
  _extract_actor_mlp_state_dict,
  _extract_normalizer_state_dict,
  _get_policy_history_length,
  _infer_control_config,
  _load_yaml,
  _resolve_export_state_dict,
  _StandaloneExporter,
)


def resolve_control_dt(env_cfg: dict[str, Any]) -> float:
  """Control period in seconds, reading the timestep from where mjlab writes it.

  Checks ``sim.mujoco.timestep`` first (mjlab's actual layout) and only then the
  legacy ``sim.timestep``. Raises rather than silently defaulting: a wrong control
  period is a systematic sim-to-real error that no downstream check would catch.
  """
  decimation = env_cfg.get("decimation")
  if decimation is None:
    raise ValueError("env.yaml has no 'decimation'; cannot derive ctrl_dt")

  sim_cfg = env_cfg.get("sim")
  if not isinstance(sim_cfg, dict):
    raise ValueError("env.yaml has no 'sim' section; cannot derive ctrl_dt")

  mujoco_cfg = sim_cfg.get("mujoco")
  timestep = None
  if isinstance(mujoco_cfg, dict):
    timestep = mujoco_cfg.get("timestep")
  if timestep is None:
    timestep = sim_cfg.get("timestep")
  if timestep is None:
    raise ValueError(
      "env.yaml has neither sim.mujoco.timestep nor sim.timestep; "
      "cannot derive ctrl_dt"
    )

  return int(decimation) * float(timestep)


def _joint_action_cfg(env_cfg: dict[str, Any]) -> dict[str, Any] | None:
  """The joint action term's serialized config, or ``None``."""
  actions = env_cfg.get("actions")
  if not isinstance(actions, dict):
    return None
  for term_cfg in actions.values():
    if isinstance(term_cfg, dict):
      return term_cfg
  return None


def build_tip_spin_config(env_cfg: dict[str, Any] | None) -> dict[str, Any]:
  """Build the deploy sidecar config for a tip-spin run."""
  config: dict[str, Any] = {}
  if not isinstance(env_cfg, dict):
    return config

  config.update(_infer_control_config(env_cfg))
  config["ctrl_dt"] = resolve_control_dt(env_cfg)

  # The per-step rate limit is checkpoint-intrinsic in exactly the way
  # action_scale and ema_alpha are -- a policy trained under it produces actions
  # that assume it is there -- but ``_infer_control_config`` predates it and does
  # not read it, so it is picked up here.
  #
  # Omitted entirely when absent rather than written as null: runs predating the
  # limiter have no such key, and deploy applies only the keys that are present.
  action_cfg = _joint_action_cfg(env_cfg)
  if isinstance(action_cfg, dict):
    mtd = action_cfg.get("max_target_delta")
    if mtd is not None:
      # A scalar applies one ceiling to every joint; a per-joint sequence (like
      # the per-joint EMA table) applies one ceiling per joint, in actuator
      # order. The sidecar records whichever shape it is for the deploy side to
      # re-apply, and publishes the TIGHTEST ceiling as the hardware safety speed
      # so no joint is ever allowed to run faster than its own limit.
      if isinstance(mtd, (list, tuple)):
        config["max_target_delta"] = list(float(x) for x in mtd)
        config["max_joint_speed_rad_s"] = (
          min(float(x) for x in mtd) / config["ctrl_dt"]
        )
      else:
        config["max_target_delta"] = float(mtd)
        # The same limit as the quantity a hardware safety check is written
        # against, so the real-hand side does not have to rederive it.
        config["max_joint_speed_rad_s"] = float(mtd) / config["ctrl_dt"]

  observations = env_cfg.get("observations", {})
  if isinstance(observations, dict):
    policy_obs = observations.get("policy", {})
    if isinstance(policy_obs, dict):
      history_len = _get_policy_history_length(policy_obs)
      if history_len is not None:
        config["history_len"] = history_len
      # Record the policy obs term order so deploy can assert it matches.
      terms = policy_obs.get("terms")
      if isinstance(terms, dict):
        config["policy_obs_terms"] = list(terms)

  # Deployment contract: this policy is blind. Recorded explicitly so the deploy
  # side can assert it and refuse to wire up any exteroceptive input.
  config["requires_vision"] = False
  config["requires_object_pose"] = False
  return config


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Export a trained tip-spin policy checkpoint to ONNX"
  )
  parser.add_argument("checkpoint", help="Path to a model_*.pt checkpoint")
  parser.add_argument("--filename", default="policy.onnx", help="Output ONNX filename")
  args = parser.parse_args()

  if not os.path.exists(args.checkpoint):
    print(f"Error: checkpoint not found: {args.checkpoint}")
    sys.exit(1)

  run_dir = os.path.dirname(args.checkpoint)
  agent_cfg = _load_yaml(os.path.join(run_dir, "params", "agent.yaml"))
  env_cfg = _load_yaml(os.path.join(run_dir, "params", "env.yaml"))

  print(f"Loading checkpoint: {args.checkpoint}")
  ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  state_dict = _resolve_export_state_dict(ckpt)

  arch = _build_architecture(agent_cfg, state_dict)
  print("Inferred architecture:")
  print(f"  num_actor_obs: {arch['num_actor_obs']}")
  print(f"  hidden_dims:   {arch['hidden_dims']}")
  print(f"  num_actions:   {arch['num_actions']}")
  _check_unsupported(state_dict, arch, agent_cfg)

  norm_state = _extract_normalizer_state_dict(state_dict)
  if norm_state:
    normalizer: nn.Module = EmpiricalNormalization(arch["num_actor_obs"])
    normalizer.load_state_dict(norm_state)
    normalizer.eval()
    print("  normalizer:    EmpiricalNormalization (loaded)")
  else:
    normalizer = nn.Identity()
    print("  normalizer:    none")

  actor: nn.Module = MLP(
    input_dim=arch["num_actor_obs"],
    output_dim=arch["actor_output_dim"],
    hidden_dims=arch["hidden_dims"],
    activation=arch["activation"],
  )
  actor.load_state_dict(_extract_actor_mlp_state_dict(state_dict))
  actor.eval()
  if arch["state_dependent_std"]:
    actor = nn.Sequential(actor, _MeanSliceDeterministicOutput())

  exporter = _StandaloneExporter(normalizer, actor)
  exporter.eval()

  onnx_path = os.path.join(run_dir, args.filename)
  print(f"\nExporting to: {onnx_path}")
  torch.onnx.export(
    exporter,
    torch.zeros(1, arch["num_actor_obs"]),
    onnx_path,
    input_names=["obs"],
    output_names=["actions"],
    opset_version=_ONNX_OPSET_VERSION,
    dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
  )

  config = build_tip_spin_config(env_cfg)
  config_path = os.path.join(run_dir, "config.json")
  with open(config_path, "w") as f:
    json.dump(config, f, indent=2)
  print(f"\nGenerated config: {config_path}")
  print(f"  {json.dumps(config)}")
  ctrl_dt = config.get("ctrl_dt")
  if ctrl_dt:
    print(f"  -> control rate {1.0 / ctrl_dt:.1f} Hz")
  print("\nDone.")


if __name__ == "__main__":
  main()
