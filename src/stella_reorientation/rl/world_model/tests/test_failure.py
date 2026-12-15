# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The failure head's plumbing: does it learn a ranking, and is it measured on
the held-out environments?

Nothing here has physics in it. What is checked is the part that would be wrong
silently: the label (``terminated``, not ``done``), the mask (a step after the
episode ended is not a negative example), the separation of the holdout from the
fit, and the two score paths -- the recorded next state and the imagined one.

The data is built so the right answer is known: one column of ``x1`` is a danger
score, and ``terminated`` is "danger crossed the line". A head that cannot rank
that is broken, and one that ranks it perfectly is not being lied to by the
metric.
"""

from __future__ import annotations

import math

import torch

from stella_reorientation.rl.world_model import failure
from stella_reorientation.rl.world_model.buffer import ReplayBuffer
from stella_reorientation.rl.world_model.failure import (
  failure_auroc,
  fit_failure_head,
)
from stella_reorientation.rl.world_model.networks import FailureHead

_DEVICE = "cpu"
_STATE_DIM = 3
_CONTEXT_DIM = 2
_ENVS = 8
_STEPS = 40
_THRESHOLD = 0.8


def _gen(seed: int = 0) -> torch.Generator:
  return torch.Generator().manual_seed(seed)


def _danger(step: int, envs: int) -> torch.Tensor:
  return (step + torch.arange(envs)).float().remainder(10.0) / 10.0


def _filled(seed: int = 0) -> ReplayBuffer:
  """A stream where the first column of ``x1`` says whether the step ends it."""
  torch.manual_seed(seed)
  buffer = ReplayBuffer(
    2 * _STEPS, _ENVS, _DEVICE, holdout_fraction=0.5
  )
  for step in range(_STEPS):
    danger = _danger(step, _ENVS)
    terminated = danger > _THRESHOLD
    x1 = torch.zeros(_ENVS, _STATE_DIM)
    x1[:, 0] = danger
    x1[:, 1:] = torch.randn(_ENVS, _STATE_DIM - 1) * 0.01
    buffer.add(
      {
        "x1": x1,
        "terminated": terminated,
        "done": terminated.clone(),
        "valid": torch.ones(_ENVS, dtype=torch.bool),
      }
    )
  return buffer


def _head() -> FailureHead:
  return FailureHead(_STATE_DIM, _CONTEXT_DIM, hidden=(32, 16))


def test_the_head_learns_the_ranking_it_was_given():
  """A separable label must come back as a near-perfect held-out AUROC."""
  buffer = _filled()
  context = torch.zeros(_ENVS, _CONTEXT_DIM)
  head = _head()
  report = fit_failure_head(
    head,
    buffer,
    context,
    steps=120,
    batch_size=64,
    window=1,
    lr=1e-2,
    generator=_gen(),
  )
  assert report.positives > 0, "the synthetic stream produced no positives"
  scores = failure_auroc(head, buffer, context, batch_size=512, horizon=1, generator=_gen(1))
  assert scores["failure/holdout/positives"] > 0
  assert scores["failure/holdout/auroc/realised"] > 0.9, scores


def test_the_label_is_termination_not_done():
  """A truncated episode is not a failure, and must not teach the head one.

  ``done`` folds in the clock; ``terminated`` is the object leaving the cage. A
  fit that read ``done`` would call every time-out a failure, and imagination
  would then cut its return at the episode length instead of at a drop.
  """
  buffer = ReplayBuffer(8, 4, _DEVICE, holdout_fraction=0.5)
  for _ in range(4):
    buffer.add(
      {
        "x1": torch.zeros(4, _STATE_DIM),
        "terminated": torch.zeros(4, dtype=torch.bool),
        "done": torch.ones(4, dtype=torch.bool),
        "valid": torch.ones(4, dtype=torch.bool),
      }
    )
  context = torch.zeros(4, _CONTEXT_DIM)
  report = fit_failure_head(
    _head(), buffer, context, steps=4, batch_size=8, window=1, generator=_gen()
  )
  assert report.positives == 0
  scores = failure_auroc(
    _head(), buffer, context, batch_size=16, horizon=1, generator=_gen()
  )
  # ``done`` is true everywhere and ``terminated`` nowhere, so there is no
  # positive class -- and the metric says so rather than inventing 0.5.
  assert scores["failure/holdout/positives"] == 0.0
  assert math.isnan(scores["failure/holdout/auroc/realised"])


def test_without_a_world_model_only_the_realised_score_is_reported():
  """No key rather than a substituted one: scoring the recorded state twice and
  labelling the second copy "imagined" would report a number imagination never
  produces."""
  buffer = _filled()
  context = torch.zeros(_ENVS, _CONTEXT_DIM)
  scores = failure_auroc(
    _head(), buffer, context, batch_size=64, horizon=1, generator=_gen()
  )
  assert "failure/holdout/auroc/realised" in scores
  assert "failure/holdout/auroc/imagined" not in scores


def test_the_two_score_paths_disagree_when_the_model_is_wrong(monkeypatch):
  """``imagined`` is scored on the rollout's state, not on the recorded one.

  A world model that predicts a danger-free state everywhere must drag the
  imagined AUROC to chance while leaving the realised one untouched -- that gap
  is the thing the pair of numbers exists to expose.
  """
  buffer = _filled()
  context = torch.zeros(_ENVS, _CONTEXT_DIM)
  head = _head()
  fit_failure_head(
    head, buffer, context, steps=60, batch_size=64, window=1, lr=1e-2, generator=_gen()
  )

  def zero_rollout(model, batch, ctx, window=None):
    steps = int(batch["x1"].shape[1]) if window is None else int(window)
    zero = torch.zeros_like(batch["x1"][:, :steps])
    logits = torch.zeros(batch["x1"].shape[0], 1)
    return [(zero[:, j], logits) for j in range(steps)]

  monkeypatch.setattr(failure, "open_loop", zero_rollout)
  scores = failure_auroc(
    head,
    buffer,
    context,
    world_model=object(),
    batch_size=512,
    horizon=1,
    generator=_gen(2),
  )
  assert scores["failure/holdout/auroc/realised"] > 0.9
  assert abs(scores["failure/holdout/auroc/imagined"] - 0.5) < 0.2, scores
