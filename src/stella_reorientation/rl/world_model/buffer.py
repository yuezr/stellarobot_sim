# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Replay of collected transitions, sliced into fixed-length windows.

The world model is trained on *open-loop* windows: a start state, the actions
that followed, and the states that actually resulted. Three properties of the
real environment make naive window slicing wrong, and each is handled here:

``episodes end mid-buffer``
    A window must not cross a reset. ``mask`` is a per-step cumulative product
    that turns off from the first ``done`` in a window, so the loss sees only the
    part of the window that belongs to one episode.

``an invalid state poisons everything after it``
    A NaN or inf state (the ``nan_detection`` termination exists because physics
    can produce one) makes every later prediction in the window wrong for a
    reason the model cannot fix. ``valid`` is folded into ``mask`` for the same
    reason and by the same mechanism.

``some windows matter more``
    A uniformly sampled window is almost always a quiet hold, because that is
    what most steps look like; the violent, object-losing transitions are rare
    and are exactly what the failure head has to learn from. Two opt-in
    reweightings address it: ``stratified_fraction`` balances the four amplitude
    strata the collector assigns, and ``failure_frac`` over-samples windows that
    contain a termination. Both return ``importance`` so the loss can stay
    unbiased.
"""

from __future__ import annotations

import torch

__all__ = ["ReplayBuffer"]


class ReplayBuffer:
  """A GPU replay indexed by ``(step, env)``.

  ``capacity`` counts *steps*, so the buffer holds ``capacity * num_envs``
  transitions. ``holdout_fraction`` reserves a contiguous block of environments
  -- not a random subset of steps -- because the accuracy gate is "does it
  generalise to an environment it has not seen", and an env shares its startup
  context across all of its steps.
  """

  def __init__(self, capacity, num_envs, device, holdout_fraction=0.1):
    self.capacity = int(capacity)
    self.num_envs = int(num_envs)
    self.device = device
    held = max(1, int(self.num_envs * holdout_fraction)) if holdout_fraction else 0
    # ``train_end`` is the boundary: envs ``[0, train_end)`` train, the rest are
    # the holdout. Clamped so a one-env buffer still trains.
    self.train_end = max(1, self.num_envs - held)
    self.data: dict[str, torch.Tensor] = {}
    self.ptr = 0
    self.size = 0
    self._failure_pools: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

  def __len__(self) -> int:
    return self.size

  def add(self, transition: dict[str, torch.Tensor]) -> None:
    """Append one step for every env. Shapes must be ``(num_envs, ...)``."""
    if not self.data:
      self.data = {
        key: torch.empty(
          (self.capacity, *value.shape), device=self.device, dtype=value.dtype
        )
        for key, value in transition.items()
      }
    elif set(transition) != set(self.data):
      raise KeyError(
        "transition keys changed mid-collection: "
        f"missing {sorted(set(self.data) - set(transition))}, "
        f"extra {sorted(set(transition) - set(self.data))}"
      )
    # The pools are window-dependent and indexed into the ring order, so any
    # write invalidates them.
    self._failure_pools.clear()
    for key, value in transition.items():
      # ``nan_to_num`` on the way in, with ``valid`` carrying the information
      # that a value was sanitised: the alternative is a NaN spreading through
      # every downstream loss while the mask says the step was fine.
      stored = torch.nan_to_num(value) if value.is_floating_point() else value
      self.data[key][self.ptr].copy_(stored)
    self.ptr = (self.ptr + 1) % self.capacity
    self.size = min(self.capacity, self.size + 1)

  def sample(
    self,
    batch: int,
    window: int = 1,
    holdout: bool = False,
    stratified_fraction: float = 0.0,
    generator: torch.Generator | None = None,
    failure_frac: float = 0.0,
    failure_horizon: int = 16,
  ) -> dict[str, torch.Tensor]:
    """``batch`` windows of ``window`` steps; ``(batch, window, ...)`` per key.

    Additionally returns ``mask`` (``(batch, window)``: which steps belong to the
    episode and are numerically valid), ``importance`` (``(batch, window)``: the
    inverse sampling probability, so a reweighted draw can be corrected) and
    ``env`` (``(batch,)``: which environment each window came from).
    """
    if self.size < window:
      raise ValueError(
        f"buffer holds {self.size} steps, a window needs {window}"
      )
    lo, hi = (self.train_end, self.num_envs) if holdout else (0, self.train_end)
    if lo == hi:
      raise ValueError(
        "no held-out environments: holdout_fraction was 0 at construction"
      )
    count = self.size - window + 1
    nenv = hi - lo
    total = count * nenv

    probability = None
    if stratified_fraction and "stratum" in self.data:
      probability = torch.full((total,), 1.0 / total, device=self.device)
      chronological = self._chronological()
      labels = self.data["stratum"][chronological, lo:hi]
      # A window belongs to every class it contains, so a window that crosses
      # from "quiet" into "violent" is drawn by both rather than being assigned
      # to whichever class happened to be at its first step. One-hot first: the
      # labels are class *indices*, so folding them over the window directly
      # would mix classes together instead of testing membership.
      one_hot = torch.nn.functional.one_hot(labels.long(), num_classes=4).bool()
      membership = one_hot.unfold(0, window, 1).any(-1).reshape(-1, 4)
      present = membership.any(0)
      balanced = torch.zeros_like(probability)
      for category in range(4):
        pool = membership[:, category].float()
        balanced += pool / pool.sum().clamp_min(1)
      balanced /= present.sum().clamp_min(1)
      if bool(present.any()):
        probability = (
          1 - stratified_fraction
        ) * probability + stratified_fraction * balanced

    # Uniform integer sampling rather than a multinomial over a million-entry
    # CDF when no reweighting is asked for: same distribution, and this runs once
    # per world-model batch.
    if probability is None:
      ids = torch.randint(
        total, (batch,), device=self.device, generator=generator
      )
    else:
      ids = torch.multinomial(
        probability, batch, replacement=True, generator=generator
      )
    importance = torch.ones(batch, device=self.device)
    if probability is not None:
      importance = 1.0 / (total * probability[ids])

    if failure_frac:
      if stratified_fraction:
        raise ValueError(
          "choose either failure-window or stratified sampling: the two "
          "reweightings would multiply into a probability the importance "
          "weights below do not describe"
        )
      key = (window, holdout, failure_horizon)
      if key not in self._failure_pools:
        chronological = self._chronological()
        terminated = self.data["terminated"][chronological, lo:hi].int()
        cumulative = torch.nn.functional.pad(terminated.cumsum(0), (0, 0, 1, 0))
        starts = torch.arange(count, device=self.device)
        ends = (starts + failure_horizon).clamp(max=self.size)
        failure = ((cumulative[ends] - cumulative[starts]) > 0).flatten()
        self._failure_pools[key] = (failure, failure.nonzero(as_tuple=True)[0])
      failure, pool = self._failure_pools[key]
      n_failure = pool.numel()
      n_draw = int(batch * failure_frac)
      if n_draw and n_failure:
        ids[:n_draw] = pool[
          torch.randint(n_failure, (n_draw,), device=self.device, generator=generator)
        ]
      ids = ids[torch.randperm(batch, device=self.device, generator=generator)]
      q = n_draw / batch if n_failure else 0.0
      selected = (1 - q) / total + q * failure[ids].float() / max(n_failure, 1)
      importance = 1.0 / (total * selected)

    step, env = ids // nenv, ids % nenv + lo
    rows = (
      self.ptr - self.size + step[:, None] + torch.arange(window, device=self.device)
    ) % self.capacity
    out = {key: value[rows, env[:, None]] for key, value in self.data.items()}

    # A window keeps the transition into its first ``done`` -- that terminal
    # transition is a label, not garbage -- and drops everything after it.
    alive = torch.cat(
      (torch.ones_like(out["done"][:, :1]), ~out["done"][:, :-1]), 1
    ).float().cumprod(1)
    out["mask"] = alive * out["valid"].float().cumprod(1)
    out["importance"] = importance[:, None].expand(-1, window)
    out["env"] = env
    return out

  def _chronological(self) -> torch.Tensor:
    """Ring indices in write order, oldest first."""
    return (self.ptr - self.size + torch.arange(self.size, device=self.device)) % (
      self.capacity
    )

  # -- persistence -----------------------------------------------------------

  def state_dict(self) -> dict:
    """Everything needed to refit without re-running the environment.

    Collection is by far the expensive half of the accuracy gate, and the buffer
    is the only input the fit needs; keeping it beside the checkpoint is what
    makes "train longer" a two-minute experiment instead of a re-rollout.
    """
    return {
      "data": self.data,
      "ptr": self.ptr,
      "size": self.size,
      "train_end": self.train_end,
      "capacity": self.capacity,
      "num_envs": self.num_envs,
    }

  @classmethod
  def from_state_dict(cls, state: dict, device) -> ReplayBuffer:
    """Rebuild a buffer saved by :meth:`state_dict` on ``device``."""
    buffer = cls(state["capacity"], state["num_envs"], device)
    buffer.data = {key: value.to(device) for key, value in state["data"].items()}
    buffer.ptr = int(state["ptr"])
    buffer.size = int(state["size"])
    # Assigned rather than recomputed: the saved split is the one the run was
    # gated on, and re-deriving it from a default fraction would silently move
    # the boundary and turn training rows into holdout rows.
    buffer.train_end = int(state["train_end"])
    return buffer
