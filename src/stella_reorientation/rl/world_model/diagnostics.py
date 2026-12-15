# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Open-loop accuracy of the world model, in physical units, on held-out data.

Everything here is computed on a fixed sampled batch and reported in the units
the gate is written in -- millimetres of object position, degrees of object
rotation -- rather than in the normalised numbers the training loss uses. A
normalised loss can improve while the quantity anyone cares about does not: the
normaliser is fitted on the same data, so it shrinks around whatever the model
gets wrong.

**Why medians.** The distribution of rollout error is heavy-tailed -- most
windows are quiet grasps that the model reproduces almost exactly, a few contain
the object leaving the fingers. A mean over that mixture reports the outliers;
the accuracy gate is stated as a median for exactly this reason.

**Why strata.** An aggregate error hides the only interesting question: *which*
transitions the model cannot do. A model that is excellent on stationary holds
and useless at the moment contact changes looks fine in the mean and is
worthless for imagination, because imagination is mostly used where the reward
is about to change. :func:`transition_strata` labels each transition by what is
happening in it, and every metric is reported per label as well as overall.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from stella_reorientation.rl.world_model.state import StateLayout, difference
from stella_reorientation.rl.world_model.training import open_loop

__all__ = [
  "DEFAULT_HORIZONS",
  "GROUP_NAMES",
  "STRATA_NAMES",
  "auroc",
  "evaluate_world_model",
  "group_errors",
  "partial_spearman",
  "spearman",
  "transition_strata",
]

#: The default horizon table: 0.05 s, 0.2 s, 0.4 s, 0.8 s, 1.6 s at 20 Hz.
#: ``8`` is the training window and the imagination horizon
#: (``training.IMAGINATION_HORIZON``); the last is only a display: it is where a
#: model that has quietly diverged shows it, and the accuracy gate prints it
#: without failing on it. A measurement, not a verdict -- see that gate's
#: docstring.
DEFAULT_HORIZONS = (1, 4, 8, 16, 32)

GROUP_NAMES = (
  "q_rad",
  "qd_rad_s",
  "p_m",
  "R_rad",
  "v_m_s",
  "omega_rad_s",
)

STRATA_NAMES = ("stationary", "moving", "contact_switch", "near_failure")

#: "Moving" thresholds, in SI units. A joint moving faster than 0.05 rad/s RMS,
#: or an object moving faster than 1 cm/s / 0.1 rad/s, is not being held still.
MOVING_JOINT_SPEED = 0.05
MOVING_OBJECT_SPEED = 0.01
MOVING_OBJECT_SPIN = 0.1


def _group_widths(layout: StateLayout) -> tuple[int, ...]:
  return (layout.num_joints, layout.num_joints, 3, 3, 3, 3)


def group_errors(
  layout: StateLayout, prediction: torch.Tensor, target: torch.Tensor
) -> dict[str, torch.Tensor]:
  """Per-group error magnitude, ``(...,)`` each, in the group's own units.

  The rotation group is the **angle** of the relative rotation (the L2 norm of
  the log), which is the only one of the six that is an angle rather than a
  coordinate; the rest are RMS over their components so that a 3-component and a
  21-component block contribute comparable numbers.

  ``torch.split`` by explicit widths rather than slices: an off-by-one slice
  silently clamps in torch and would report one group's error under another's
  name.
  """
  errors = difference(layout, prediction, target)
  parts = torch.split(errors, _group_widths(layout), -1)
  out = {}
  for name, part in zip(GROUP_NAMES, parts, strict=True):
    out[name] = part.norm(dim=-1) if name == "R_rad" else part.square().mean(-1).sqrt()
  return out


def transition_strata(
  layout: StateLayout,
  x1: torch.Tensor,
  contact: torch.Tensor,
  previous_contact: torch.Tensor,
  *,
  drop: torch.Tensor | None = None,
  cage: torch.Tensor | None = None,
  max_outside_steps: int | None = None,
  found_channels: int | None = None,
) -> torch.Tensor:
  """``(..., 4)`` booleans: stationary / moving / contact-switch / near-failure.

  The four overlap on purpose -- a transition can be moving *and* about to fail,
  and that is the case worth seeing.

  ``found_channels`` is how many leading channels of ``contact`` are booleans
  (``CONTACT_NAMES`` puts the continuous palm force last). Comparing the force
  channel for equality would flag essentially every transition as a switch, so
  only the boolean channels are compared; ``None`` means "all but the last".
  """
  found = contact.shape[-1] - 1 if found_channels is None else int(found_channels)
  qd = x1[..., layout.joint_vel]
  v = x1[..., layout.obj_lin_vel]
  w = x1[..., layout.obj_ang_vel]
  moving = (
    (qd.square().mean(-1).sqrt() > MOVING_JOINT_SPEED)
    | (v.norm(dim=-1) > MOVING_OBJECT_SPEED)
    | (w.norm(dim=-1) > MOVING_OBJECT_SPIN)
  )
  switch = (contact[..., :found] != previous_contact[..., :found]).any(-1)
  failure = torch.zeros_like(moving)
  if drop is not None:
    failure = failure | drop.bool()
  if cage is not None and max_outside_steps is not None:
    # Half the counter is where an escape is already being paid for and one more
    # stretch of contact loss ends the episode -- upstream's definition.
    failure = failure | (cage.reshape(moving.shape) >= 0.5 * float(max_outside_steps))
  return torch.stack((~moving, moving, switch, failure), -1)


def auroc(
  scores: torch.Tensor,
  labels: torch.Tensor,
  mask: torch.Tensor | None = None,
) -> float:
  """Area under the ROC curve, with ties scored as half.

  Rank-based, so it is exact and threshold-free. Ties matter here: a failure
  head that saturates ends up with many identical scores, and the naive
  "fraction of positive-negative pairs ordered correctly" loop would call them
  all wrong.

  Returns ``nan`` when one class is absent -- there is no curve to integrate, and
  a fabricated 0.5 would silently pass or fail a gate.
  """
  scores = scores.reshape(-1).float()
  labels = labels.reshape(-1).bool()
  if mask is not None:
    keep = mask.reshape(-1).bool()
    scores, labels = scores[keep], labels[keep]
  keep = torch.isfinite(scores)
  scores, labels = scores[keep], labels[keep]
  n_pos = int(labels.sum())
  n_neg = int(labels.numel() - n_pos)
  if n_pos == 0 or n_neg == 0:
    return float("nan")
  _, inverse, counts = torch.unique(scores, return_inverse=True, return_counts=True)
  cumulative = counts.cumsum(0)
  # Ranks 1..N within each tie group, averaged: (first + last) / 2.
  average_rank = (cumulative - counts + 1 + cumulative).float() / 2
  ranks = average_rank[inverse]
  statistic = ranks[labels].sum() - n_pos * (n_pos + 1) / 2
  return float(statistic / (n_pos * n_neg))


def _average_ranks(values: torch.Tensor) -> torch.Tensor:
  """Ranks 1..N, ties sharing their mean rank -- ``auroc``'s tie handling."""
  _, inverse, counts = torch.unique(values, return_inverse=True, return_counts=True)
  cumulative = counts.cumsum(0)
  return ((cumulative - counts + 1 + cumulative).float() / 2)[inverse]


def spearman(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> float:
  """Rank correlation between two vectors, with ties averaged.

  Spearman rather than Pearson because the question a return-ranking gate asks
  is ordinal: imagination has to put the better state on top, not reproduce the
  reward in its own units. A model that pays 20 % low but orders every window
  correctly gives the actor the same gradient sign, and Pearson would call it a
  failure while a model with no ordering at all but the right scale would pass.

  ``nan`` when either side is constant (no variance, so nothing is ranked) or
  when fewer than two rows survive -- the same rule as :func:`auroc`, and for
  the same reason: a fabricated 0.0 reads as "measured, and it is chance".

  Under the null the coefficient has standard error ``1/sqrt(n - 1)``, which is
  what a caller should print beside it. On a few hundred windows that is +-0.05
  and on a few thousand it is +-0.02; without it, 0.3 from thirty windows and 0.3
  from three thousand read the same and do not mean the same thing.
  """
  a = a.reshape(-1).float()
  b = b.reshape(-1).float()
  if mask is not None:
    keep = mask.reshape(-1).bool()
    a, b = a[keep], b[keep]
  keep = torch.isfinite(a) & torch.isfinite(b)
  a, b = a[keep], b[keep]
  if a.numel() < 2:
    return float("nan")
  ra, rb = _average_ranks(a), _average_ranks(b)
  ra = ra - ra.mean()
  rb = rb - rb.mean()
  denominator = ra.norm() * rb.norm()
  if float(denominator) == 0.0:
    return float("nan")
  # A rank correlation is in [-1, 1] by construction; the float round trip is
  # not, and 1.0000001 in a printed table invites a reader to wonder.
  return float((ra * rb).sum().div(denominator).clamp(-1.0, 1.0))


def partial_spearman(
  a: torch.Tensor,
  b: torch.Tensor,
  control: torch.Tensor,
  mask: torch.Tensor | None = None,
) -> float:
  """Rank correlation of ``a`` and ``b`` with ``control``'s ordering removed.

  Two returns can agree on almost everything because they agree on where they
  *started*: a window that begins near the goal pays well under any dynamics,
  and a control that reproduces the initial state -- "nothing changes" -- then
  scores a high correlation without modelling anything. This removes that part,
  so what is left is the ordering the dynamics decided.

  Both sides are rank-transformed and the control's rank is regressed out of
  each; the coefficient is the Pearson correlation of the two residuals. Rank
  space rather than raw units for the same reason as :func:`spearman`, and a
  linear residual because a monotone one would not be identified -- the control
  *is* the thing being held fixed.

  ``nan`` when fewer than three rows survive (two points and a control leave no
  degrees of freedom), when the control is constant, or when either side is a
  function of the control alone -- in that last case the residual is zero and
  there is no ordering left to correlate, which is a real answer and not a
  failure of the measurement.
  """
  a = a.reshape(-1).float()
  b = b.reshape(-1).float()
  control = control.reshape(-1).float()
  if mask is not None:
    keep = mask.reshape(-1).bool()
    a, b, control = a[keep], b[keep], control[keep]
  keep = torch.isfinite(a) & torch.isfinite(b) & torch.isfinite(control)
  a, b, control = a[keep], b[keep], control[keep]
  if a.numel() < 3:
    return float("nan")
  ra = _average_ranks(a)
  rb = _average_ranks(b)
  rc = _average_ranks(control)
  ra = ra - ra.mean()
  rb = rb - rb.mean()
  rc = rc - rc.mean()
  spread = rc.square().sum()
  if float(spread) == 0.0:
    return float("nan")
  ra = ra - rc * (ra * rc).sum() / spread
  rb = rb - rc * (rb * rc).sum() / spread
  denominator = ra.norm() * rb.norm()
  if float(denominator) == 0.0:
    return float("nan")
  return float((ra * rb).sum().div(denominator).clamp(-1.0, 1.0))


def _summarize(out: dict[str, float], key: str, values: torch.Tensor, selected: torch.Tensor) -> None:
  """Median/mean/p95 of ``values`` over ``selected``; nothing if it is empty."""
  chosen = values[selected.bool()]
  chosen = chosen[torch.isfinite(chosen)]
  if not chosen.numel():
    return
  out[f"{key}/median"] = float(chosen.median())
  out[f"{key}/mean"] = float(chosen.mean())
  out[f"{key}/p95"] = float(chosen.quantile(0.95))


@torch.no_grad()
def evaluate_world_model(
  model,
  batch: dict[str, torch.Tensor],
  context: torch.Tensor,
  horizons: tuple[int, ...] = DEFAULT_HORIZONS,
  strata: torch.Tensor | None = None,
  strata_reduce: str = "any",
) -> dict[str, float]:
  """Open-loop error at each horizon, overall and per stratum.

  One rollout to the longest horizon serves all of them: the model is
  deterministic, so the state at step 7 of a 32-step rollout is the same state a
  8-step rollout would have produced. Running it once is also the only version
  that measures the compounding error the long horizon is there to catch.

  ``strata`` is ``(batch, window, 4)`` booleans (``transition_strata``'s output,
  recorded by the collector). ``strata_reduce`` decides which step labels the
  window:

  ``"any"``
      Any step up to the horizon. Labels the *rollout*: "did this window ever
      get violent". Usable when the strata are narrow.
  ``"last"``
      The transition into the horizon step -- the one whose error is printed.
      This is the honest label for a per-horizon table, and the only one that
      works with the collector's collapsed index: contact switches are common
      (7 boolean channels), so ``any`` over 8 steps marks nearly every window
      and buries the difference between the classes.
  """
  if strata_reduce not in ("any", "last"):
    raise ValueError(f"strata_reduce={strata_reduce!r}, expected 'any' or 'last'")
  window = int(batch["x"].shape[1])
  horizon = min(max(horizons), window)
  predicted = open_loop(model, batch, context, horizon)

  out: dict[str, float] = {}
  for h in horizons:
    if h > horizon:
      continue
    x1, contact = predicted[h - 1]
    errors = group_errors(model.layout, x1, batch["x1"][:, h - 1])
    target = batch["contact"][:, h - 1]
    found = contact.shape[-1] - 1
    probability = torch.sigmoid(contact)
    per_step = {
      "contact/brier": (probability - target).square().mean(-1),
      "contact/error_rate": (
        (probability >= 0.5) != target.bool()
      ).float().mean(-1),
      "contact/bce": F.binary_cross_entropy_with_logits(
        contact[:, :found], target[:, :found], reduction="none"
      ).mean(-1),
      "contact/force_rmse": (
        probability[:, found:] - target[:, found:]
      ).square().mean(-1).sqrt(),
      **errors,
    }
    # The recorded mask is a float weight; the selection here is boolean.
    mask = batch["mask"][:, h - 1] > 0.5
    categories = {"all": mask}
    if strata is not None:
      if strata_reduce == "last":
        prefix = strata[:, h - 1]
      else:
        prefix = strata[:, :h].any(1)
      for index, name in enumerate(STRATA_NAMES):
        categories[name] = mask & prefix[:, index]
    for name, selected in categories.items():
      out[f"diag/h{h}/{name}/count"] = float(selected.sum())
      for metric, values in per_step.items():
        _summarize(out, f"diag/h{h}/{name}/{metric}", values, selected)
  return out
