# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The failure head: ``P(this state ends the episode)``, and how it is fitted.

Imagination has no termination. A rollout that keeps paying reward for a hand
that has already dropped the object teaches the actor that dropping is free, so
the return has to be cut where the real episode would have ended. The cage
counter cannot supply that in imagination -- it is a reward term's state, driven
by the recorded contact -- so the horizon's worth of that signal is predicted
instead, from the state.

**Two inputs, one head.** Dreamer trains the continue head on both the recorded
next state and the model's own prediction of it. Only the second is what
deployment asks about, and it is the one with the model's error in it; training
on the recorded state alone gives a head that is accurate on a distribution the
rollout never produces, which is the same exposure-bias mistake as
teacher-forcing the world model (``training.py``). Both are in the loss, sharing
the label.

**The label is ``terminated``, not ``done``.** The buffer's ``done`` folds in
truncation, which here means the episode ran out of time -- a fact about the
clock, not about the state, and one the imagined rollout already tracks exactly
through ``EpisodeModel``. ``terminated`` is ``cage_drop | nan``: the object left
the cage, or the physics blew up.

**AUROC, not accuracy.** A cage drop is rare -- a few per mille of transitions on
a policy that is still learning -- so a head that answers "no" everywhere scores
above 0.99 on accuracy and says nothing. The AUROC is threshold-free, and
:func:`~...diagnostics.auroc` scores ties as half so a saturated head is not
flattered.

For calibration, the *contact* head on the same ``cage_drop`` labels scored 0.55
in the stage-4 gate -- indistinguishable from chance, and expected: it is asked
whether the fingers are touching, not whether the object is about to leave.
That number is the floor this head has to beat, not a target.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from stella_reorientation.rl.world_model.diagnostics import auroc
from stella_reorientation.rl.world_model.networks import FailureHead
from stella_reorientation.rl.world_model.training import IMAGINATION_HORIZON, open_loop

__all__ = [
  "FailureReport",
  "failure_auroc",
  "failure_scores",
  "fit_failure_head",
]


@dataclass(frozen=True)
class FailureReport:
  """What the fit settled at, and on how many positives.

  ``positives`` is reported because the AUROC is meaningless without it: on a
  batch with a handful of drops the number moves by tenths between draws, and a
  fit that quietly saw ten positives should not be read as a measurement.
  """

  history: tuple[dict[str, float], ...]
  positives: int
  total: int

  @property
  def steps(self) -> int:
    return len(self.history)

  def settled(self, key: str = "failure/loss", fraction: float = 0.1) -> float:
    tail = self.history[-max(1, int(len(self.history) * fraction)) :]
    return sum(row[key] for row in tail) / len(tail)


def _context_rows(context: torch.Tensor, batch: dict[str, torch.Tensor]):
  return context[batch["env"].long()]


def _predicted_states(world_model, batch, context, window: int) -> torch.Tensor:
  """``(B, window, state_dim)``: the model's own next states, open loop."""
  predicted = open_loop(world_model, batch, context, window)
  return torch.stack([x1 for x1, _ in predicted], 1)


def failure_scores(
  head: FailureHead,
  batch: dict[str, torch.Tensor],
  context: torch.Tensor,
  *,
  world_model=None,
  window: int | None = None,
  realised: bool = False,
) -> torch.Tensor:
  """``(B, window)`` logits, from the recorded or the imagined next state.

  ``realised=True`` uses ``batch["x1"]`` -- the state the environment actually
  reached; otherwise ``world_model`` is rolled open loop and its prediction is
  scored, which is the distribution the head is applied to in imagination.
  """
  steps = int(batch["x1"].shape[1]) if window is None else int(window)
  rows = _context_rows(context, batch)
  if realised:
    x1 = batch["x1"][:, :steps]
  else:
    if world_model is None:
      raise ValueError("an imagined score needs a world_model; pass realised=True")
    x1 = _predicted_states(world_model, batch, context, steps)
  features = head.features(x1.reshape(-1, x1.shape[-1]), rows.repeat_interleave(steps, 0))
  return head(features).reshape(x1.shape[0], steps)


def _masked_bce(
  logits: torch.Tensor, labels: torch.Tensor, keep: torch.Tensor, pos_weight: float
) -> torch.Tensor:
  per_step = F.binary_cross_entropy_with_logits(
    logits, labels, reduction="none", pos_weight=torch.tensor(pos_weight)
  )
  weight = keep.float()
  return (per_step * weight).sum() / weight.sum().clamp_min(1.0)


def fit_failure_head(
  head: FailureHead,
  buffer,
  context: torch.Tensor,
  *,
  world_model=None,
  steps: int = 500,
  batch_size: int = 256,
  window: int = IMAGINATION_HORIZON,
  lr: float = 3e-4,
  weight_decay: float = 0.0,
  grad_clip: float = 1.0,
  failure_frac: float = 0.5,
  generator: torch.Generator | None = None,
) -> FailureReport:
  """Fit on the training environments; the holdout is never sampled here.

  ``failure_frac`` over-samples windows that end inside ``window`` steps. Cage
  drops are rare enough that a uniform draw spends most iterations on batches
  with no positive at all, where the gradient is "predict zero" -- which is also
  what a head that never fires emits, so the loss curve cannot tell them apart.

  The positive weight is derived per batch (``negatives / positives``) so that
  "never fires" and "always fires" cost the same and the head is pushed toward a
  ranking rather than toward the majority class.
  """
  optimiser = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
  head.train()
  history: list[dict[str, float]] = []
  positives = total = 0
  for _ in range(int(steps)):
    batch = buffer.sample(
      batch_size,
      window,
      holdout=False,
      failure_frac=failure_frac,
      failure_horizon=window,
      generator=generator,
    )
    labels = batch["terminated"][:, :window].float()
    keep = batch["mask"][:, :window] > 0.5
    n_pos = float((labels * keep).sum())
    n = float(keep.sum())
    pos_weight = (n - n_pos) / n_pos if n_pos > 0 else 1.0

    logits = failure_scores(
      head, batch, context, window=window, realised=True
    )
    loss = _masked_bce(logits, labels, keep, pos_weight)
    if world_model is not None:
      imagined = failure_scores(
        head, batch, context, world_model=world_model, window=window
      )
      loss = 0.5 * (loss + _masked_bce(imagined, labels, keep, pos_weight))

    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), grad_clip)
    optimiser.step()

    positives += int(n_pos)
    total += int(n)
    history.append(
      {
        "failure/loss": float(loss),
        "failure/positives": n_pos,
        "failure/pos_weight": pos_weight,
      }
    )
  return FailureReport(tuple(history), positives, total)


@torch.no_grad()
def failure_auroc(
  head: FailureHead,
  buffer,
  context: torch.Tensor,
  *,
  world_model=None,
  batch_size: int = 4096,
  horizon: int = IMAGINATION_HORIZON,
  generator: torch.Generator | None = None,
) -> dict[str, float]:
  """Held-out AUROC at ``horizon``, from the recorded and the imagined state.

  ``realised`` is the head's own quality; ``imagined`` is the number that
  matters, because it is the state the head will be asked about. The gap between
  them is the world model's error arriving at the failure prediction, and a large
  one says the head was fitted on a distribution imagination does not produce.

  ``count`` and ``positives`` accompany both: on a held-out draw with a few dozen
  drops the AUROC is a range, not a point.
  """
  batch = buffer.sample(
    batch_size,
    horizon,
    holdout=True,
    generator=generator,
  )
  labels = batch["terminated"][:, horizon - 1].float()
  keep = batch["mask"][:, horizon - 1] > 0.5
  out = {
    "failure/holdout/count": float(keep.sum()),
    "failure/holdout/positives": float((labels * keep.float()).sum()),
  }
  realised = failure_scores(
    head, batch, context, window=horizon, realised=True
  )[:, horizon - 1]
  out["failure/holdout/auroc/realised"] = auroc(realised, labels, keep)
  if world_model is not None:
    imagined = failure_scores(
      head, batch, context, world_model=world_model, window=horizon
    )[:, horizon - 1]
    out["failure/holdout/auroc/imagined"] = auroc(imagined, labels, keep)
  return out
