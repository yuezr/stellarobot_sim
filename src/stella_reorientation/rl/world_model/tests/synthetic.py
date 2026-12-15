# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Synthetic transitions with the shapes the real replay produces.

Shared by the network, training and diagnostics tests. Nothing here is a
physical simulation: the point is to hand the code *valid* states -- rotations
that are rotations, deltas that ``integrate`` accepts -- so that a shape or a
sign error shows up as a wrong number rather than as a NaN that could have come
from anywhere.

The state chain is built forward, the way collection builds it: ``x1[j]`` is
followed by a measured jump ``push[j]`` and that is where ``x[j+1]`` starts. A
test that wants the chain consistent can therefore assert it, and one that only
wants shapes still gets a plausible one.
"""

from __future__ import annotations

import torch

from stella_reorientation.rl.world_model.rotations import so3_exp
from stella_reorientation.rl.world_model.state import (
  PhysicalState,
  StateLayout,
  integrate,
  pack,
)

__all__ = ["random_delta", "random_state", "sampled_batch", "state_chain"]


def random_state(
  layout: StateLayout,
  batch: int,
  generator: torch.Generator | None = None,
  scale: float = 0.2,
) -> torch.Tensor:
  """``(batch, state_dim)`` with a rotation built from an axis-angle vector."""
  return pack(
    layout,
    PhysicalState(
      joint_pos=scale * torch.randn(batch, layout.num_joints, generator=generator),
      joint_vel=scale * torch.randn(batch, layout.num_joints, generator=generator),
      obj_pos=0.05 * torch.randn(batch, 3, generator=generator),
      obj_rot=so3_exp(scale * torch.randn(batch, 3, generator=generator)),
      obj_lin_vel=0.1 * torch.randn(batch, 3, generator=generator),
      obj_ang_vel=0.5 * torch.randn(batch, 3, generator=generator),
    ),
  )


def random_delta(
  layout: StateLayout,
  batch: int,
  generator: torch.Generator | None = None,
  scale: float = 0.02,
) -> torch.Tensor:
  """``(batch, delta_dim)`` -- small enough to be a step, not a teleport."""
  return scale * torch.randn(batch, layout.delta_dim, generator=generator)


def state_chain(
  layout: StateLayout,
  batch: int,
  window: int,
  generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """``(x, x1, push)``, each ``(batch, window, state_dim | delta_dim)``.

  ``x[j+1] == integrate(x1[j], push[j])`` holds by construction, which is the
  invariant :func:`...training.open_loop` relies on to carry the state forward.
  """
  start = random_state(layout, batch, generator)
  states = [start]
  targets = []
  pushes = []
  for _ in range(window):
    x1 = random_state(layout, batch, generator)
    push = random_delta(layout, batch, generator)
    targets.append(x1)
    pushes.append(push)
    states.append(integrate(layout, x1, push))
  x = torch.stack(states[:window], 1)
  return x, torch.stack(targets, 1), torch.stack(pushes, 1)


def sampled_batch(
  layout: StateLayout,
  *,
  batch: int = 4,
  window: int = 4,
  num_envs: int = 3,
  context_dim: int = 5,
  control_dim: int = 2,
  contact_dim: int = 8,
  found_channels: int = 7,
  generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
  """A ``ReplayBuffer.sample``-shaped dict plus the per-env context array."""
  x, x1, push = state_chain(layout, batch, window, generator)
  context = torch.zeros(num_envs, context_dim)
  env = torch.arange(batch) % num_envs
  contact = torch.zeros(batch, window, contact_dim)
  contact[..., :found_channels] = (
    torch.rand(batch, window, found_channels, generator=generator) > 0.5
  ).float()
  contact[..., found_channels:] = torch.rand(batch, window, 1, generator=generator)
  batch_dict = {
    "x": x,
    "x1": x1,
    "push": push,
    "u": torch.randn(batch, window, control_dim, generator=generator),
    "aux": torch.randn(batch, window, 9, generator=generator),
    "contact": contact,
    "mask": torch.ones(batch, window),
    "env": env,
  }
  return batch_dict, context
