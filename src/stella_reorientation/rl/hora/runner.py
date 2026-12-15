# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Runner for HORA stage-2 distillation.

Adds exactly one thing to :class:`StellaOnPolicyRunner`: loading the frozen
stage-1 teacher before training starts, and refusing to run without one.

That guard is the point of the class. A stage 2 launched with randomly
initialized stage-1 weights runs happily -- the loss falls, the logs look
healthy -- and produces a policy that never learned anything, because the
"teacher" it distilled was noise. rsl-rl's own ``DistillationRunner`` carries the
same check for the same reason.
"""

from __future__ import annotations

from pathlib import Path

import torch

from stella_reorientation.rl.runner import StellaOnPolicyRunner


class HoraStage2Runner(StellaOnPolicyRunner):
  """On-policy runner that distils a frozen stage-1 teacher into ``adapt_tconv``."""

  def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device="cpu"):
    super().__init__(env, train_cfg, log_dir, device)
    self._teacher_loaded = False
    teacher = train_cfg.get("algorithm", {}).get("teacher_checkpoint") or ""
    if teacher:
      self.load_teacher(teacher)

  def load_teacher(self, checkpoint: str | Path) -> None:
    """Copy stage-1 weights into this actor, then freeze them.

    ``strict=False`` is required and correct here: the checkpoint has no
    ``adapt_tconv.*`` keys (stage 1 does not own that module) while this actor
    does. What must NOT be missing is the policy itself, so the shared keys are
    checked explicitly rather than trusting a silent partial load -- a
    ``strict=False`` that matched nothing would look identical to a successful
    one.
    """
    path = Path(checkpoint)
    if not path.exists():
      raise FileNotFoundError(f"HORA stage-1 teacher checkpoint not found: {path}")

    loaded = torch.load(path, map_location=self.device, weights_only=False)
    if "actor_state_dict" not in loaded:
      raise ValueError(
        f"{path} has no 'actor_state_dict'; it does not look like a stage-1 "
        "tip-spin checkpoint."
      )
    teacher_state = loaded["actor_state_dict"]

    actor = self.alg.actor
    result = actor.load_state_dict(teacher_state, strict=False)
    if result.unexpected_keys:
      raise ValueError(
        f"teacher checkpoint {path} carries keys this actor does not have: "
        f"{sorted(result.unexpected_keys)}. The stage-1 and stage-2 "
        "architectures disagree; check priv_mlp_units and history_length."
      )
    # Everything absent must belong to the adaptation module -- that is the part
    # stage 2 is here to learn. Anything else missing means the teacher did not
    # actually supply the policy.
    unexplained = [
      k
      for k in result.missing_keys
      if not (k.startswith("adapt_tconv.") or k.startswith("hist_normalizer."))
    ]
    if unexplained:
      raise ValueError(
        f"teacher checkpoint {path} is missing policy weights: "
        f"{sorted(unexplained)}. Loading it would leave part of the frozen "
        "policy randomly initialized."
      )

    actor.freeze_stage1()
    self._teacher_loaded = True
    print(f"[INFO] HORA stage 2: loaded frozen teacher from {path}")

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    if not self._teacher_loaded:
      raise ValueError(
        "HORA stage 2 has no teacher. Distilling from randomly initialized "
        "stage-1 weights trains without error and produces a policy that never "
        "learned anything, so this is refused rather than defaulted. Pass "
        "agent.algorithm.teacher_checkpoint=<path to a stage-1 model_*.pt>."
      )
    super().learn(num_learning_iterations, init_at_random_ep_len)
