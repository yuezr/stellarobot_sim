#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""ONNX export for a HORA **stage-2** tip-spin policy.

The generic exporter (``reorient/tooling/onnx_export_core.py``) rebuilds a
single MLP from the checkpoint. A HORA actor has two more branches, so that path
would either fail on a shape mismatch or -- before this work hardened it --
silently export a truncated policy. This module builds the real graph instead.

**Stage 2 only.** A stage-1 actor reads ``priv_info``: ground-truth object pose
and domain-randomization parameters. Those do not exist on hardware, which is
the entire reason stage 2 exists, so a stage-1 checkpoint is refused rather than
exported with a second input nothing can supply.

The exported graph has the SAME signature as every other tip-spin export --
one observation tensor in, joint targets out -- because the extrinsics estimator
is internal:

    obs (1, T*terms*joints)
      |-> obs_normalizer ------------------------------> proprio
      `-> unflatten -> hist_normalizer -> adapt_tconv
                       -> tanh --------------------------> extrin
                                    cat -> mlp -> mean-slice -> actions (1, 16)

So the deploy side changes only by ``history_len``. Everything else about the
sidecar contract is unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import torch
import torch.nn as nn

from stella_reorientation.tasks.reorient.tooling.onnx_export_core import (
  _ONNX_OPSET_VERSION,
  _load_yaml,
  _resolve_export_state_dict,
)
from stella_reorientation.tasks.tip_spin.tooling.onnx_export_core import (
  build_tip_spin_config,
)


class HoraStage2Exporter(nn.Module):
  """Single-input wrapper around a stage-2 ``HoraActor``.

  Holds the actor itself rather than reconstructing its layers, so there is no
  second implementation of the forward pass to drift out of sync with the one
  that was trained. ``verify_onnx_parity`` compares against the same object.
  """

  def __init__(self, actor) -> None:
    super().__init__()
    if getattr(actor, "stage", None) != "stage2":
      raise ValueError(
        f"only a stage-2 HORA actor is exportable; got stage="
        f"{getattr(actor, 'stage', None)!r}. Stage 1 reads privileged state "
        "(object pose, DR parameters) that hardware cannot supply -- that is "
        "what stage 2 exists to replace."
      )
    self.actor = actor
    self.actor.eval()

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    from tensordict import TensorDict

    # The actor indexes its observation by group name, so wrap the single input
    # tensor as the proprioception group. ``priv_info`` is deliberately absent:
    # a stage-2 actor never reads it, and its absence here proves that.
    td = TensorDict({self.actor.obs_groups[0]: obs}, batch_size=[obs.shape[0]])
    output = self.actor.mlp(self.actor.get_latent(td))
    # Matches ``_MeanSliceDeterministicOutput``: a state-dependent-std head
    # emits [mean, std] and only the mean is deployed.
    if self.actor.distribution is not None:
      return self.actor.distribution.deterministic_output(output)
    return output


def build_stage2_exporter(checkpoint: str, run_dir: str) -> tuple[nn.Module, int]:
  """Rebuild the stage-2 actor from a checkpoint. Returns (exporter, obs_dim)."""
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
  from stella_reorientation.rl.hora.models import HoraActor
  from stella_reorientation.tasks.tip_spin.tooling.task_resolution import infer_task
  from tensordict import TensorDict

  task = infer_task(checkpoint)
  agent_cfg = load_rl_cfg(task)
  if getattr(agent_cfg.actor, "stage", None) != "stage2":
    raise ValueError(
      f"{checkpoint} resolves to task {task!r}, which is not a HORA stage-2 "
      "task. Only stage 2 is deployable."
    )

  # Shapes come from the checkpoint plus the registered config, not inferred
  # from the weights alone: the un-flattening depends on history_length and the
  # term count, neither of which a state_dict records.
  env_cfg = load_env_cfg(task)
  state = _resolve_export_state_dict(
    torch.load(checkpoint, map_location="cpu", weights_only=True)
  )
  # The ONNX input is the FULL history group, because that is what the deployed
  # env supplies and what ``adapt_tconv`` needs. ``obs_normalizer`` is sized for
  # the actor's short slice instead, so it is the wrong source for this width --
  # take it from ``hist_normalizer``, which is shaped (1, T, frame_dim).
  hist_shape = state["hist_normalizer._mean"].shape  # (1, T, D)
  proprio_dim = int(hist_shape[-2] * hist_shape[-1])
  priv_dim = int(state["priv_normalizer._mean"].shape[-1])

  # The action count from the head's width. A state-dependent-std distribution
  # emits [mean, std], so the layer is twice the action dim; ``HoraActor`` is
  # constructed with the action dim and rebuilds that doubling itself, so
  # passing the raw width would double it again.
  head_key = max(
    (k for k in state if k.startswith("mlp.") and k.endswith(".weight")),
    key=lambda k: int(k.split(".")[1]),
  )
  head_width = int(state[head_key].shape[0])
  dist_class = str((agent_cfg.actor.distribution_cfg or {}).get("class_name", ""))
  state_dependent_std = "Softplus" in dist_class or "Heteroscedastic" in dist_class
  if state_dependent_std:
    if head_width % 2:
      raise ValueError(
        f"{dist_class} emits [mean, std] so the head width must be even, got "
        f"{head_width}"
      )
    action_dim = head_width // 2
  else:
    action_dim = head_width

  dummy = TensorDict(
    {
      "policy": torch.zeros(1, proprio_dim),
      "priv_info": torch.zeros(1, priv_dim),
    },
    batch_size=[1],
  )
  actor = HoraActor(
    dummy,
    {"actor": ["policy", "priv_info"]},
    "actor",
    output_dim=action_dim,
    hidden_dims=agent_cfg.actor.hidden_dims,
    activation=agent_cfg.actor.activation,
    obs_normalization=agent_cfg.actor.obs_normalization,
    distribution_cfg=dict(agent_cfg.actor.distribution_cfg or {}),
    stage="stage2",
    priv_group=agent_cfg.actor.priv_group,
    priv_mlp_units=agent_cfg.actor.priv_mlp_units,
    history_length=agent_cfg.actor.history_length,
    actor_frames=agent_cfg.actor.actor_frames,
    num_proprio_terms=len(env_cfg.observations["policy"].terms),
  )
  # strict=True on purpose: this is the guard that the checkpoint and the
  # registered config describe the same network.
  actor.load_state_dict(state, strict=True)
  return HoraStage2Exporter(actor), proprio_dim


def main() -> int:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("checkpoint", help="a HORA stage-2 model_*.pt")
  parser.add_argument("--filename", default="policy.onnx")
  args = parser.parse_args()

  if not os.path.exists(args.checkpoint):
    print(f"Error: checkpoint not found: {args.checkpoint}")
    return 1

  run_dir = os.path.dirname(args.checkpoint)
  exporter, obs_dim = build_stage2_exporter(args.checkpoint, run_dir)
  exporter.eval()

  onnx_path = os.path.join(run_dir, args.filename)
  dummy = torch.zeros(1, obs_dim)
  with torch.no_grad():
    actions = exporter(dummy)
  print(f"Exporting HORA stage-2 policy: ({obs_dim},) -> ({actions.shape[-1]},)")

  torch.onnx.export(
    exporter,
    dummy,
    onnx_path,
    input_names=["obs"],
    output_names=["actions"],
    opset_version=_ONNX_OPSET_VERSION,
    dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
  )
  print(f"  wrote {onnx_path}")

  env_cfg = _load_yaml(os.path.join(run_dir, "params", "env.yaml"))
  config: dict[str, Any] = build_tip_spin_config(env_cfg)
  # Neither of these is recoverable from the serialized env cfg -- the hand XML
  # is bound inside a ``partial`` that yaml cannot round-trip -- so the sidecar
  # is the only record of which physical hand model the policy was trained on.
  config["hand_coupling"] = "tendon"
  config["hora_stage"] = "stage2"
  config_path = os.path.join(run_dir, "config.json")
  with open(config_path, "w") as f:
    json.dump(config, f, indent=2)
  print(f"  wrote {config_path}")
  ctrl_dt = config.get("ctrl_dt")
  if ctrl_dt:
    print(f"  -> control rate {1.0 / ctrl_dt:.1f} Hz, history {config.get('history_len')}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
