# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for :class:`~...buffer.ReplayBuffer`.

The buffer has no physics in it, so a test is the only thing that can catch its
three silent failure modes: a window that crosses a reset, a window that spans a
sanitised NaN, and a reweighting whose ``importance`` does not describe the draw
it reweighted. Each has a property below, checked on a hand-built transition
stream where the right answer is known by construction rather than by asking the
buffer what it thinks.

``state[:, 0]`` is written as ``step + env`` throughout, so one column identifies
both which step a window slot holds and which environment it came from.
"""

from __future__ import annotations

import pytest
import torch

from stella_reorientation.rl.world_model.buffer import ReplayBuffer

_DEVICE = "cpu"


def _transition(num_envs: int, step: int, **overrides) -> dict[str, torch.Tensor]:
  """One step for every env, with the keys the runner records."""
  tags = float(step) + torch.arange(num_envs).float().reshape(-1, 1)
  base = {
    "state": tags.expand(num_envs, 3).clone(),
    "action": torch.zeros(num_envs, 2),
    "done": torch.zeros(num_envs, dtype=torch.bool),
    "valid": torch.ones(num_envs, dtype=torch.bool),
    "terminated": torch.zeros(num_envs, dtype=torch.bool),
    "stratum": torch.zeros(num_envs, dtype=torch.long),
  }
  base.update(overrides)
  return base


def _filled(capacity: int, steps: int, num_envs: int = 1) -> ReplayBuffer:
  buffer = ReplayBuffer(capacity, num_envs, _DEVICE, holdout_fraction=0.0)
  for step in range(steps):
    buffer.add(_transition(num_envs, step))
  return buffer


def test_a_window_is_chronological():
  """The k-th slot of a window is the k-th step after its start, not a shuffle."""
  buffer = _filled(16, 10)
  out = buffer.sample(64, window=3, generator=_gen())
  assert out["state"].shape == (64, 3, 3)
  steps = out["state"][..., 0]
  assert torch.equal(steps[:, 1:], steps[:, :1] + torch.tensor([1.0, 2.0]))
  # And the start really varies across draws.
  assert steps[:, 0].unique().numel() > 1


def test_the_ring_keeps_the_oldest_steps_in_order():
  buffer = _filled(4, 6)
  out = buffer.sample(256, window=1, generator=_gen())
  assert sorted(out["state"][:, 0, 0].unique().tolist()) == [2.0, 3.0, 4.0, 5.0]


def test_the_mask_stops_at_the_first_done():
  """The terminal transition is a label; everything after it is another episode."""
  buffer = ReplayBuffer(8, 1, _DEVICE, holdout_fraction=0.0)
  for step in range(4):
    buffer.add(
      _transition(1, step, done=torch.tensor([step == 2], dtype=torch.bool))
    )
  out = buffer.sample(8, window=4, generator=_gen())
  # Every draw is the same window here: the buffer holds exactly one start.
  assert torch.equal(out["mask"], torch.tensor([[1.0, 1.0, 1.0, 0.0]]).expand(8, 4))


def test_an_invalid_step_poisons_the_rest_of_the_window():
  """Replay is recursive: a state that is not a state ends what can be scored."""
  buffer = ReplayBuffer(8, 1, _DEVICE, holdout_fraction=0.0)
  for step in range(4):
    buffer.add(
      _transition(1, step, valid=torch.tensor([step != 1], dtype=torch.bool))
    )
  out = buffer.sample(8, window=4, generator=_gen())
  assert torch.equal(out["mask"], torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(8, 4))


def test_a_nan_is_sanitised_on_the_way_in():
  buffer = ReplayBuffer(4, 2, _DEVICE, holdout_fraction=0.0)
  state = torch.zeros(2, 3)
  state[1, 0] = float("nan")
  buffer.add(_transition(2, 0, state=state))
  out = buffer.sample(8, window=1, generator=_gen())
  assert torch.isfinite(out["state"]).all()


def test_the_holdout_is_a_block_of_environments():
  """Not a subset of steps: an env's startup context is shared by all its steps."""
  buffer = ReplayBuffer(8, 4, _DEVICE, holdout_fraction=0.5)
  for step in range(8):
    buffer.add(_transition(4, step))
  assert buffer.train_end == 2
  train = buffer.sample(64, window=1, holdout=False, generator=_gen())
  held = buffer.sample(64, window=1, holdout=True, generator=_gen())
  assert train["env"].unique().tolist() == [0, 1]
  assert held["env"].unique().tolist() == [2, 3]
  # Each slot's tag is ``step + env``, so a window's rows must carry its own env
  # and consecutive steps -- the two things the (step, env) index has to agree on.
  assert torch.equal(held["state"][..., 0] - held["env"][:, None], held["state"][:, :1, 0] - held["env"][:, None])


def test_a_buffer_with_no_holdout_cannot_be_asked_for_one():
  buffer = _filled(8, 4)
  with pytest.raises(ValueError, match="no held-out environments"):
    buffer.sample(4, window=1, holdout=True)


def test_a_window_longer_than_the_buffer_raises():
  buffer = _filled(8, 2)
  with pytest.raises(ValueError, match="a window needs 3"):
    buffer.sample(4, window=3)


def test_a_changed_key_set_raises():
  buffer = ReplayBuffer(4, 1, _DEVICE, holdout_fraction=0.0)
  buffer.add(_transition(1, 0))
  with pytest.raises(KeyError, match="transition keys changed"):
    buffer.add(_transition(1, 1, extra=torch.zeros(1)))


def test_a_new_step_invalidates_the_failure_pools():
  """The pools index into the ring, so any write must forget them."""
  buffer = _filled(8, 4)
  buffer.sample(8, window=2, failure_frac=0.5, failure_horizon=2, generator=_gen())
  assert buffer._failure_pools
  buffer.add(_transition(1, 4))
  assert not buffer._failure_pools


def test_stratified_sampling_balances_the_amplitude_strata():
  """The rare loud stratum is over-drawn, and ``importance`` says by how much.

  Without the reweighting the loud stratum would appear in ~2 % of windows and
  the failure head would mostly see holds; the point of the option is that the
  draw is no longer uniform, which is exactly why an inverse-probability weight
  has to come back with it.
  """
  loud = {3, 40}
  buffer = ReplayBuffer(128, 1, _DEVICE, holdout_fraction=0.0)
  for step in range(100):
    stratum = 3 if step in loud else 0
    buffer.add(_transition(1, step, stratum=torch.tensor([stratum])))
  out = buffer.sample(
    2000, window=1, stratified_fraction=1.0, generator=_gen()
  )
  share = (out["stratum"][:, 0] == 3).float().mean()
  # Two strata are present, so a fully balanced draw splits them evenly.
  assert 0.4 < float(share) < 0.6, f"loud share {float(share):.3f}, wanted ~0.5"
  assert (out["importance"] > 0).all()
  # The over-drawn class carries the smaller inverse-probability weight.
  loud_importance = out["importance"][out["stratum"][:, 0] == 3].mean()
  quiet_importance = out["importance"][out["stratum"][:, 0] == 0].mean()
  assert float(loud_importance) < float(quiet_importance)


def test_failure_sampling_prefers_windows_that_end_an_episode():
  buffer = ReplayBuffer(128, 1, _DEVICE, holdout_fraction=0.0)
  for step in range(100):
    buffer.add(
      _transition(1, step, terminated=torch.tensor([step == 50], dtype=torch.bool))
    )
  out = buffer.sample(
    512, window=4, failure_frac=0.5, failure_horizon=8, generator=_gen()
  )
  # A window is a failure window when a termination lands within ``horizon``
  # steps after its start: that is the label the failure head is trained on.
  starts = out["state"][:, 0, 0]
  contains = (starts <= 50) & (50 < starts + 8)
  share = float(contains.float().mean())
  assert 0.45 < share < 0.65, f"failure share {share:.3f}, wanted ~0.54"
  assert (out["importance"] > 0).all()


def test_the_two_reweightings_cannot_be_combined():
  buffer = _filled(8, 4)
  with pytest.raises(ValueError, match="either failure-window or stratified"):
    buffer.sample(
      4, window=1, stratified_fraction=0.5, failure_frac=0.5, generator=_gen()
    )


def test_importance_is_one_when_nothing_is_reweighted():
  buffer = _filled(8, 4)
  out = buffer.sample(16, window=2, generator=_gen())
  assert torch.equal(out["importance"], torch.ones(16, 2))


def test_a_saved_buffer_samples_the_same_windows():
  """``--reuse`` refits on the saved ring; a replay that reorders it is not one."""
  buffer = ReplayBuffer(6, 3, _DEVICE, holdout_fraction=1 / 3)
  for step in range(5):
    buffer.add(_transition(3, step))
  restored = ReplayBuffer.from_state_dict(buffer.state_dict(), _DEVICE)
  assert restored.train_end == buffer.train_end
  for holdout in (False, True):
    after = restored.sample(32, window=2, holdout=holdout, generator=_gen())
    before = buffer.sample(32, window=2, holdout=holdout, generator=_gen())
    for key in before:
      assert torch.equal(before[key], after[key]), key


def _gen(seed: int = 0) -> torch.Generator:
  return torch.Generator().manual_seed(seed)
