# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""What goes *into* the world model, and where each piece comes from.

The policy and critic observations are deliberately **not** here. Imagination
runs the real ``ObservationManager`` against a tensor-backed environment
(``imagination_env``), so there is one implementation of "what the actor sees"
and no second copy to drift. This module only fixes the contract of the world
model's own input, which nothing else defines:

``x``
    The physical state (``state.py``), 60 numbers in the palm frame.

``context``
    The startup domain randomisation (``startup_context``), constant for the
    whole episode. It is what makes the same ``x`` and the same action produce
    a different next state in a different environment; without it the model has
    to average over every friction and stiffness it was ever shown.

``disturbance``
    The exogenous per-step cache the task's interval event writes: a random
    velocity impulse on the object (``mdp/event_impl/episode.py``). It is
    *measured*, not predicted -- the impulse is drawn by the environment -- so
    it is an input here and a recorded label in the buffer, exactly as the
    critic's ``pert_dir``/``pert_velocity`` terms see it.

The state itself is the first block rather than a transformed version of it:
the model predicts a delta on ``x``, and every extra feature derived from ``x``
would be a function of a number the network already has.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stella_reorientation.rl.world_model.state import StateLayout

__all__ = ["DISTURBANCE_DIM", "DynamicsLayout", "auxiliary"]

#: ``pert_force_dir(3) + pert_velocity_cache(6)``, the task's own cache width.
DISTURBANCE_DIM = 9


@dataclass(frozen=True)
class DynamicsLayout:
  """The widths of the world model's input, derived rather than stated.

  ``dim`` is what the network's first layer is built from, so a task with a
  different joint count, a longer startup context or a new disturbance block
  changes the architecture instead of silently misaligning a slice.
  """

  state: StateLayout
  context_dim: int
  disturbance_dim: int = DISTURBANCE_DIM

  @property
  def dim(self) -> int:
    return self.state.dim + self.context_dim + self.disturbance_dim

  def pack(
    self,
    x: torch.Tensor,
    context: torch.Tensor,
    disturbance: torch.Tensor,
  ) -> torch.Tensor:
    """``(..., dim)``: state, then startup context, then the disturbance cache.

    Order is the contract, and it is the order of the three arguments. The
    disturbance goes last because it is the only block whose width can change
    (a task with a different event set) without touching the other two, so an
    old checkpoint's first layers stay aligned if that block is appended to.
    """
    if context.shape[-1] != self.context_dim:
      raise ValueError(
        f"context has {context.shape[-1]} columns, the layout expects "
        f"{self.context_dim}"
      )
    if disturbance.shape[-1] != self.disturbance_dim:
      raise ValueError(
        f"disturbance has {disturbance.shape[-1]} columns, the layout expects "
        f"{self.disturbance_dim}"
      )
    return torch.cat((x, context, disturbance), -1)


def auxiliary(env) -> torch.Tensor:
  """``(num_envs, 9)``: the current disturbance cache, as the critic sees it.

  Read through the task's own accessor rather than from ``env`` attributes, so
  the cache is the object ``reset_disturbance_caches`` and
  ``apply_velocity_disturbance`` write. It is *not* zero-mean or normalised:
  the world model's ``RunningNorm`` does that from data, and clipping here
  would hide an impulse larger than expected from the diagnostics.

  The cache holds the last impulse fired, not "this step's impulse" -- the
  event zeroes and re-sets it only when it fires. That is a property of the
  observation the actor receives, and the world model is given the same one;
  the actual per-step jump in the state is recorded separately as ``push``.
  """
  from stella_reorientation.tasks.pose_reach.mdp.event_impl.state import (
    get_pose_reach_event_state,
  )

  state = get_pose_reach_event_state(env)
  direction = state.pert_force_dir
  velocity = state.pert_velocity_cache
  if direction is None or velocity is None:  # pragma: no cover - lazily created
    zeros = torch.zeros((env.num_envs, DISTURBANCE_DIM), device=env.device)
    return zeros
  return torch.cat((direction, velocity), -1).detach()
