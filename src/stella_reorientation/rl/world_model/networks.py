# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The four networks: transition model, actor, critic, failure head.

Every width is derived from an argument, never from a module constant. The
state is 60 numbers only because this hand has 21 joints; a different hand must
change the architecture by changing ``StateLayout``, not by editing a literal
here that a shape check would then have to catch.

**The transition model predicts a delta, not a state.** ``x`` is a physically
constrained object -- a rotation matrix, velocities that are continuous in
time -- and predicting its 60 numbers directly lets the network spend capacity
on reconstructing what is already given. The 54-number delta is
``state.difference``'s parametrisation: a rotation delta of 3 numbers through
``log(R^T R_target)``, which is the only smooth, redundancy-free choice, and
which ``integrate`` turns back into a state differentiably (that is what makes
the actor's gradient flow).

**The output layer starts at zero.** Both the delta head and the contact logits
are zero-initialised, with the contact bias at -3 (a probability of 0.05, close
to the base rate). A world model that starts by predicting "nothing changes" is
a stable starting point for the recursive rollout; one that starts by
predicting noise injects it into its own next input on every step.

**The error floor is a per-block prior, in physical units.** The loss
normalises the delta by a running std, which is right until a component is
almost constant -- a quiet grasp has an almost constant object velocity -- and
the std collapses towards zero, making float noise the dominant term of the
loss. The floor says, per state block, how small an error is still worth
caring about: 3 mrad of joint angle, 1 mm of object position, 5 mrad of
orientation, from the same numbers the PPO reward treats as negligible.
"""

from __future__ import annotations

import torch
from torch import nn

from stella_reorientation.rl.world_model.common import RunningNorm, mlp
from stella_reorientation.rl.world_model.observations import DynamicsLayout
from stella_reorientation.rl.world_model.state import StateLayout, integrate

__all__ = [
  "Actor",
  "Critic",
  "FailureHead",
  "WorldModel",
  "default_error_floor",
]

#: Per-delta-dimension floors, in the delta's own units: joint rad, joint
#: rad/s, object m, object rad, object m/s, object rad/s.
_FLOORS = (0.003, 0.05, 0.001, 0.005, 0.02, 0.05)


def default_error_floor(layout: StateLayout) -> torch.Tensor:
  """``(delta_dim,)``: the smallest error worth calling an error, per block."""
  widths = (
    layout.num_joints,
    layout.num_joints,
    3,
    3,
    3,
    3,
  )
  return torch.cat(
    [
      torch.full((w,), f, dtype=torch.float32)
      for w, f in zip(widths, _FLOORS, strict=True)
    ]
  )


class WorldModel(nn.Module):
  """One control step: ``(x, u, dynamics) -> (x1, contact logits)``.

  ``dynamics`` is the state concatenated with the startup context and the
  disturbance cache (``observations.DynamicsLayout``). ``u`` is the action term's
  output -- ``processed_action``, after the EMA, the soft limits and the warmup
  hold -- not the raw policy action and not ``ctrl``: the encoder bias is a
  per-env constant that ``context`` already carries, and the rollout hands the
  model the same ``u`` it hands the torque model, so the two cannot disagree.
  """

  def __init__(
    self,
    dynamics: DynamicsLayout,
    control_dim: int,
    contact_dim: int,
    hidden: tuple[int, ...] = (2048, 2048, 2048),
    amp: bool = True,
    delta_eps: float = 1e-4,
    initial_contact_bias: float = -3.0,
    num_strata: int = 4,
  ):
    super().__init__()
    self.dynamics_layout = dynamics
    self.layout = dynamics.state
    self.contact_dim = int(contact_dim)
    self.amp = amp
    width = dynamics.dim + control_dim
    self.norm = RunningNorm(width)
    self.net = mlp(
      width,
      list(hidden),
      self.layout.delta_dim + contact_dim,
      act=nn.SiLU,
      layer_norm=True,
    )
    # ``delta_eps`` is tighter than the input normaliser's: a delta that is
    # genuinely near-constant is a fact about the dynamics, and scaling it by
    # 1e-2 (the input floor) would hide a 1 cm/s drift under rounding.
    self.delta_norm = RunningNorm(self.layout.delta_dim, eps=delta_eps)
    # One spread per transition stratum, alongside the global one. The delta is
    # heavy tailed by more than an order of magnitude -- a quiet hold moves the
    # object 0.6 mm, a reset transient 9 mm -- so a single scale makes the quiet
    # steps worth a thousandth of the loud ones in a squared loss, and the model
    # is free to be wrong exactly where the accuracy gate reads. These are used
    # to *weight the loss* only; the head keeps predicting in global units,
    # because at inference the stratum is not an input and cannot be known.
    self.strata_norm = nn.ModuleList(
      [
        RunningNorm(self.layout.delta_dim, eps=delta_eps)
        for _ in range(int(num_strata))
      ]
    )
    nn.init.zeros_(self.net[-1].weight)
    nn.init.zeros_(self.net[-1].bias)
    with torch.no_grad():
      self.net[-1].bias[self.layout.delta_dim :] = initial_contact_bias
    self.register_buffer("error_floor", default_error_floor(self.layout))

  def inputs(self, dynamics: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return torch.cat((dynamics, u), -1)

  def delta_scale(
    self, stratum: torch.Tensor, min_count: float = 64.0
  ) -> torch.Tensor:
    """``(*stratum.shape, delta_dim)``: the spread that transition is scored in.

    Each stratum is scaled by its *own* delta spread, so an error that is large
    for a quiet hold is as expensive as one that is large for a reset transient.
    That is the regime the accuracy gate scores in (it is a median), and it is
    the regime a squared loss otherwise cannot see: a 1.4 mm error on a step
    where the object truly moved 0.6 mm is 0.16 sigma against the global spread
    and 1.4 sigma against the quiet one.

    A stratum whose statistics pass saw too few transitions falls back to the
    global spread. ``min_count`` is a count of *transitions*, and the rarest
    stratum is about 1 % of them, so a 64-transition floor is met by any
    realistic statistics batch while keeping a std fitted on a handful of rows
    from setting the weight of thousands.
    """
    global_scale = torch.maximum(self.delta_norm.std(), self.error_floor)
    if not len(self.strata_norm):
      return global_scale.expand(*stratum.shape, -1)
    scale = torch.stack(
      [torch.maximum(norm.std(), self.error_floor) for norm in self.strata_norm]
    )
    count = torch.stack([norm.count for norm in self.strata_norm])
    labels = stratum.long()
    if labels.numel() and (
      int(labels.min()) < 0 or int(labels.max()) >= len(self.strata_norm)
    ):
      raise IndexError(
        f"stratum labels must lie in 0..{len(self.strata_norm) - 1}; the buffer "
        "and the model disagree about how many strata there are"
      )
    scale = torch.where((count >= min_count)[:, None], scale, global_scale)
    return scale[labels]

  def step(
    self,
    x: torch.Tensor,
    u: torch.Tensor,
    context: torch.Tensor,
    disturbance: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """One step from the three input blocks, packed the way the layout says."""
    return self(
      x, u, self.dynamics_layout.pack(x, context, disturbance)
    )

  def forward(
    self, x: torch.Tensor, u: torch.Tensor, dynamics: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x1, contact)``. ``contact`` is a logit vector; sigmoid it to read it."""
    features = self.norm(self.inputs(dynamics, u))
    with torch.autocast(
      "cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda
    ):
      y = self.net(features)
    y = y.float()
    delta, contact = y.split((self.layout.delta_dim, self.contact_dim), -1)
    scale = self.delta_norm.std()
    return integrate(self.layout, x, delta * scale + self.delta_norm.mean), contact


class Actor(nn.Module):
  """``obs -> action`` in ``[-1, 1]``. The last layer starts near zero.

  A gain of 0.01 on the orthogonal initialisation means the untrained policy
  commands almost nothing. That matters here because the actor's very first
  collected steps go into the replay the world model is fitted on: a policy
  that starts by thrashing fills the buffer with transitions from a regime the
  task never visits.
  """

  def __init__(
    self,
    obs_dim: int,
    control_dim: int,
    hidden: tuple[int, ...] = (512, 256, 128),
  ):
    super().__init__()
    self.norm = RunningNorm(obs_dim)
    self.net = mlp(obs_dim, list(hidden), control_dim)
    nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
    nn.init.zeros_(self.net[-1].bias)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return torch.tanh(self.net(self.norm(obs)))


class Critic(nn.Module):
  """Privileged value estimate, in the units the reward is paid in."""

  def __init__(
    self,
    dim: int,
    hidden: tuple[int, ...] = (512, 256, 128),
    amp: bool = True,
  ):
    super().__init__()
    self.amp = amp
    self.norm = RunningNorm(dim)
    self.net = mlp(dim, list(hidden), 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    features = self.norm(x)
    with torch.autocast(
      "cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda
    ):
      return self.net(features).float().squeeze(-1)


class FailureHead(nn.Module):
  """``P(episode ends here)`` from an imagined state plus its context.

  Dreamer's continue head. Its input is ``(x1, context)`` rather than the
  world model's internal features, because it is trained twice as often as it
  is applied: once on the *real* recorded state and once on the model's
  prediction of it, so that it learns the distribution it will actually be
  asked about in imagination rather than only the clean one.
  """

  def __init__(
    self,
    state_dim: int,
    context_dim: int,
    hidden: tuple[int, ...] = (256, 128),
  ):
    super().__init__()
    dim = state_dim + context_dim
    self.norm = RunningNorm(dim)
    self.net = mlp(dim, list(hidden), 1)

  def features(self, x1: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    return torch.cat((x1, context), -1)

  def forward(self, features: torch.Tensor) -> torch.Tensor:
    return self.net(self.norm(features)).squeeze(-1)
