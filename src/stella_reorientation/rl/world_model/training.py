# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Supervised fitting of the world model on collected windows.

A window is trained **open loop**: the model is given the first state and then
its own predictions are the input to every later step. Teacher-forcing each step
from the recorded state -- the obvious alternative -- measures a model that is
never deployed, because the moment an imagined rollout starts, every input after
the first is the model's own output.

The state is not the only thing carried forward. Between two collected steps the
environment may fire a velocity impulse at the object *after* the reward instant
(``mdp/event_impl/episode.py``), so the state at the next step is the prediction
plus a jump the model has no way to foresee. That jump is measured and recorded
as ``push``; applying it with ``integrate`` is what keeps the rollout aligned
with reality instead of diverging by exactly the disturbance magnitude every
time one fires. The model predicts the physics; the environment's dice are
replayed.

**Normalisation is fitted from collection, not from this loop.** ``RunningNorm``
statistics are updated by :func:`update_statistics` on real transitions only --
never inside the loss -- for the same reason the accuracy gate uses held-out
environments: a normaliser fitted on the model's own predicted deltas shrinks
around the model's errors and reports a loss that improves while the model
does not. It is also why held-out rows must be excluded before calling it.

**The loss is a masked mean, not a sum over the window.** A window that crosses
a reset has fewer valid steps; dividing by the batch (which counts masked-out
steps) would make the gradient scale depend on how often the policy dropped the
object -- learning rate by accident.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from stella_reorientation.rl.world_model.networks import WorldModel
from stella_reorientation.rl.world_model.state import difference, integrate

__all__ = [
  "DEFAULT_WINDOW",
  "IMAGINATION_HORIZON",
  "FitReport",
  "LossWeights",
  "fit_world_model",
  "open_loop",
  "update_statistics",
  "world_model_loss",
]

#: Eight control steps = 0.4 s at 20 Hz. Long enough that an error has to
#: compound to show up (one step is dominated by the model's own inertia), short
#: enough that most windows contain no reset and the reward horizon is inside it.
DEFAULT_WINDOW = 8

#: How many control steps one imagination rollout runs, and therefore the only
#: horizon the accuracy gate has to clear. It is *measured*, not chosen from the
#: task: on a held-out 100k-step fit, the fraction of transitions where the
#: predicted object pose beats "the object did not move in the palm frame" is
#:
#:     h       1     2     4     8    12    16    20    24    32
#:     pos  .562  .580  .587  .586  .571  .548  .516  .494  .437
#:     rot  .609  .584  .559  .550  .508  .476  .449  .420  .379
#:
#: The model stops being worth more than that trivial predictor at about 21
#: steps on position and 13 on rotation, and past 24 it is actively worse: the
#: predicted displacement keeps growing (1.45x the truth at h=32) after the real
#: object has settled. Since rotation is the axis the task is made of, the usable
#: horizon is the *rotation* crossover -- and 12 steps is already 0.506, a coin
#: flip, so the value taken is the training window, where the margin is real.
#: Rolling imagination past this trains the actor on states the model does not
#: know; the tail of the return is the critic's job to bootstrap instead.
IMAGINATION_HORIZON = 8

#: Huber knee, in units of the normalised error. ``0`` means pure L1.
_HUBER_DELTA = 0.0


def _state_cost(error: torch.Tensor, delta: float = _HUBER_DELTA) -> torch.Tensor:
  """``(*shape[:-1])``: the per-transition state cost of a normalised error.

  ``delta == 0`` is L1, whose minimiser is the conditional *median* -- and the
  accuracy gate scores medians. Measured on a real collection, a model fitted
  with a squared cost emitted object position deltas 1.5x the true median: it had
  the direction (cosine 0.90) and an inflated magnitude, so it scored *worse than
  predicting no motion*, which is exactly what fitting a conditional mean does to
  a heavy-tailed target. A squared cost also spent 0.0 % of itself on the
  quietest half of the error elements and 36 % on the loudest 0.1 %.

  A positive ``delta`` is Huber: quadratic inside the knee, linear outside, which
  keeps a clean gradient near zero. It is *not* a substitute for L1 here, because
  the knee is expressed in spreads and a spread is the RMS, which for this data
  sits about ten times above the median transition -- so a Huber knee at one
  spread leaves the median regime under the square, where it changes nothing.
  """
  magnitude = error.abs()
  if delta <= 0.0:
    return magnitude.mean(-1)
  return torch.where(
    magnitude <= delta,
    0.5 * error.square(),
    delta * (magnitude - 0.5 * delta),
  ).mean(-1)


@dataclass(frozen=True)
class LossWeights:
  """Relative weights of the three terms.

  ``contact`` and ``force`` are on their own scales: the found channels are
  summed BCE over seven booleans, the force channel is a mean squared error on a
  single bounded quantity, so equal weights do not mean equal influence. These
  are the starting point, and the accuracy gate -- not this file -- decides
  whether they were right.
  """

  state: float = 1.0
  contact: float = 1.0
  force: float = 1.0


def _context_rows(context: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
  """``(batch, context_dim)``: each window's startup context, by its ``env``."""
  return context[batch["env"].long()]


def _broadcast(rows: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
  """``(B, D)`` -> ``(B, W, D)``, so a per-window row covers the whole window."""
  return rows.unsqueeze(1).expand(-1, steps.shape[1], -1)


@torch.no_grad()
def update_statistics(
  model: WorldModel,
  batch: dict[str, torch.Tensor],
  context: torch.Tensor,
  mask: torch.Tensor | None = None,
) -> None:
  """Fold a sampled batch into the input and delta normalisers.

  ``context`` is ``(num_envs, context_dim)`` and is indexed by ``batch["env"]``.
  ``mask`` defaults to the batch's own (which already excludes post-reset and
  numerically invalid steps); pass the train-side mask explicitly to keep the
  holdout out of the statistics.
  """
  state = batch["x"]
  rows = _broadcast(_context_rows(context, batch), state)
  features = model.dynamics_layout.pack(state, rows, batch["aux"])
  flat_inputs = model.inputs(
    features.reshape(-1, features.shape[-1]), batch["u"].reshape(-1, batch["u"].shape[-1])
  )
  flat_delta = difference(
    model.layout,
    state.reshape(-1, state.shape[-1]),
    batch["x1"].reshape(-1, batch["x1"].shape[-1]),
  )
  keep = batch.get("mask") if mask is None else mask
  if keep is not None:
    keep = keep.reshape(-1).bool()
    flat_inputs = flat_inputs[keep]
    flat_delta = flat_delta[keep]
  model.norm.update(flat_inputs)
  model.delta_norm.update(flat_delta)
  labels = batch.get("stratum")
  if labels is not None and len(model.strata_norm):
    labels = labels.reshape(-1).long()
    if keep is not None:
      labels = labels[keep]
    for index, norm in enumerate(model.strata_norm):
      rows = labels == index
      if bool(rows.any()):
        norm.update(flat_delta[rows])


def open_loop(
  model: WorldModel,
  batch: dict[str, torch.Tensor],
  context: torch.Tensor,
  window: int | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
  """Run ``window`` steps from the first state, feeding predictions back in.

  Returns one ``(x1, contact_logits)`` per step. ``context`` is
  ``(num_envs, context_dim)``; ``batch`` needs ``x``, ``u``, ``aux`` and ``push``
  shaped ``(batch, window, ...)``, as :class:`ReplayBuffer` returns them.
  """
  state = batch["x"][:, 0]
  rows = _context_rows(context, batch)
  steps = batch["x"].shape[1] if window is None else int(window)
  if steps > batch["x"].shape[1]:
    raise ValueError(
      f"asked for a {steps}-step rollout, the batch holds {batch['x'].shape[1]}"
    )
  predicted: list[tuple[torch.Tensor, torch.Tensor]] = []
  for j in range(steps):
    x1, contact = model.step(state, batch["u"][:, j], rows, batch["aux"][:, j])
    predicted.append((x1, contact))
    if j + 1 < steps:
      # The measured jump across the boundary, not a prediction: see the module
      # docstring. Skipped on the last step, whose successor is never read.
      state = integrate(model.layout, x1, batch["push"][:, j])
  return predicted


def world_model_loss(
  model: WorldModel,
  batch: dict[str, torch.Tensor],
  context: torch.Tensor,
  window: int | None = None,
  weights: LossWeights | None = None,
  found_channels: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """The supervised loss over an open-loop window, plus its parts.

  ``found_channels`` is how many of the contact head's outputs are booleans
  (``CONTACT_NAMES`` puts the palm-force channel last, so this defaults to
  ``contact_dim - 1``). Those get a cross-entropy against the recorded 0/1; the
  remainder is the continuous, already-clamped palm force and gets a squared
  error on the sigmoid -- the number the reward actually consumes.

  The delta is divided by ``max(std, error_floor)`` per dimension: the running
  std makes a metre and a microradian comparable, and the floor stops a component
  that is nearly constant in the data -- object velocity during a quiet grasp --
  from turning float noise into the dominant term.

  **That std is per transition stratum when the batch carries ``stratum``.** The
  delta distribution is heavy tailed by more than an order of magnitude -- the
  median transition moves the object 0.7 mm and a reset transient 15 times that
  -- so with one global scale the loss is dominated by the loud tail and puts a
  quiet step's error underneath its own rounding. The accuracy gate scores
  medians, so a model can fit this objective, look settled, and still fail the
  gate on the regime the objective could not see. Weights come from the *target*
  label; nothing about ``stratum`` reaches the network, which never gets it as an
  input at inference.

  The per-dimension error is then charged by :func:`_state_cost` -- absolute
  error, whose minimiser is the conditional *median* -- for the half of the
  problem the strata do not fix: the loud tail lives inside every stratum, not
  only between them, and the gate reads medians.
  """
  weights = LossWeights() if weights is None else weights
  contact_dim = model.contact_dim
  found = contact_dim - 1 if found_channels is None else int(found_channels)
  if not 0 <= found <= contact_dim:
    raise ValueError(
      f"found_channels={found} outside the {contact_dim}-channel contact head"
    )

  predicted = open_loop(model, batch, context, window)
  mask = batch["mask"]
  if mask.shape[1] < len(predicted):
    raise ValueError(
      f"mask has {mask.shape[1]} steps for a {len(predicted)}-step rollout"
    )
  mask = mask[:, : len(predicted)]

  # ``error_floor`` is a buffer, so this stays on the model's device and dtype
  # without a host round trip per step.
  stratum = batch.get("stratum")
  if stratum is None:
    scale = torch.maximum(model.delta_norm.std(), model.error_floor)
  else:
    # Per-stratum spread, ``(batch, window, delta_dim)``: a single global scale
    # is set by the loudest transitions (a reset moves the object ~15x further
    # than a quiet hold), which makes the quiet ones free to get wrong -- and
    # the quiet ones are what a median-based accuracy gate reads.
    scale = model.delta_scale(stratum)

  totals: dict[str, list[torch.Tensor]] = {"state": [], "contact": [], "force": []}
  for j, (x1, contact) in enumerate(predicted):
    error = difference(model.layout, x1, batch["x1"][:, j]) / (
      scale if stratum is None else scale[:, j]
    )
    state_loss = _state_cost(error)
    target = batch["contact"][:, j]
    contact_loss = F.binary_cross_entropy_with_logits(
      contact[:, :found], target[:, :found], reduction="none"
    ).sum(-1)
    force_loss = (
      torch.sigmoid(contact[:, found:]) - target[:, found:]
    ).square().sum(-1)
    totals["state"].append(state_loss)
    totals["contact"].append(contact_loss)
    totals["force"].append(force_loss)

  steps = {key: torch.stack(value, 1) for key, value in totals.items()}
  stack = (
    weights.state * steps["state"]
    + weights.contact * steps["contact"]
    + weights.force * steps["force"]
  )
  denom = mask.sum().clamp_min(1.0)
  loss = (stack * mask).sum() / denom
  # Per-part means over the same valid steps the loss averages, so that the
  # weighted sum of these three equals ``loss`` and a change in one part is
  # not confused with a change in how much of the window survived.
  metrics = {
    f"wm/{key}": (value * mask).sum().detach() / denom
    for key, value in steps.items()
  }
  metrics["wm/valid_fraction"] = (mask.sum() / mask.numel()).detach()
  return loss, metrics


@dataclass(frozen=True)
class FitReport:
  """Per-step metrics, plus the level the loss settled at.

  ``settled`` averages the last tenth of the run rather than reporting the best
  step: the loss is a noisy curve and the minimum of it is a number the training
  loop chose, not one the model reached.
  """

  history: tuple[dict[str, float], ...]

  @property
  def steps(self) -> int:
    return len(self.history)

  def settled(self, key: str = "wm/loss", fraction: float = 0.1) -> float:
    tail = self.history[-max(1, int(len(self.history) * fraction)) :]
    return sum(row[key] for row in tail) / len(tail)


def fit_world_model(
  model: WorldModel,
  buffer,
  context: torch.Tensor,
  *,
  steps: int = 2000,
  batch_size: int = 256,
  window: int = DEFAULT_WINDOW,
  lr: float = 3e-4,
  weight_decay: float = 1e-4,
  grad_clip: float = 1.0,
  stratified_fraction: float = 0.25,
  statistics_batches: int = 8,
  weights: LossWeights | None = None,
  generator: torch.Generator | None = None,
) -> FitReport:
  """Fit on the training environments; the holdout is never sampled here.

  ``update_statistics`` runs first, on the same train-only draw, because the
  loss divides the delta by a standard deviation: fitting the normaliser on
  held-out rows would leak the gate's data into the model, and fitting it on the
  model's own predictions inside the loop would shrink it around the model's
  errors.

  ``stratified_fraction`` over-samples the violent strata by default. Uniform
  windows are overwhelmingly quiet holds, and a model that has only seen quiet
  holds reports a beautiful median error on the gate and is useless the moment
  imagination pushes the object.

  There is no learning-rate schedule: the world model is refit from scratch on
  freshly collected data every round (``runner.py``), so a schedule would be
  measuring the data as much as the optimiser.
  """
  optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
  model.train()
  for _ in range(int(statistics_batches)):
    update_statistics(
      model,
      buffer.sample(batch_size, window, holdout=False, generator=generator),
      context,
    )

  history: list[dict[str, float]] = []
  for _ in range(int(steps)):
    batch = buffer.sample(
      batch_size,
      window,
      holdout=False,
      stratified_fraction=stratified_fraction,
      generator=generator,
    )
    loss, metrics = world_model_loss(model, batch, context, weights=weights)
    if not torch.isfinite(loss):
      # A non-finite loss would otherwise be averaged into the history as ``nan``
      # and the run would look like it trained.
      raise FloatingPointError(
        f"world-model loss became non-finite at step {len(history)}"
      )
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip:
      torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimiser.step()
    history.append({"wm/loss": float(loss.detach()), **_as_floats(metrics)})
  return FitReport(history=tuple(history))


def _as_floats(metrics: dict[str, torch.Tensor]) -> dict[str, float]:
  return {key: float(value) for key, value in metrics.items()}
