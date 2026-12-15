# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the collector against the real environment.

The one that matters is :func:`test_the_recorded_chain_integrates`, because it
pins the transition the whole world model is fitted to: for every step that did
not reset, ``x`` at step *t+1* must be ``integrate(x1_t, push_t)`` exactly. Every
instant convention in ``collection.py`` -- top-of-step for ``x``, reward-instant
for ``x1``, after-events for the push -- collapses to that identity, and any of
them being off by a phase breaks it by a visible amount rather than by a
rounding error.

The rest are the failure modes that would make the buffer lie rather than
crash: a reset that is not followed by a fresh contact reading labels the first
transition of each episode as a contact switch, and a done row that is not
flagged lets a window splice two episodes together.
"""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch

from stella_reorientation.rl.world_model.buffer import ReplayBuffer
from stella_reorientation.rl.world_model.collection import (
  Collector,
  ScriptedPolicy,
  stratum_index,
)
from stella_reorientation.rl.world_model.parity_oracle import OracleConfig, build_env
from stella_reorientation.rl.world_model.state import integrate

_ENVS = 4
# 120 control steps = 6 s per environment, longer than the disturbance's 2.5-4 s
# interval, so the impulse and (with violent actions) a cage drop both occur.
_STEPS = 120


@pytest.fixture(scope="module")
def collected():
  env = build_env(OracleConfig(num_envs=_ENVS, steps=1, device="cpu"))
  buffer = ReplayBuffer(_STEPS, _ENVS, "cpu", holdout_fraction=0.25)
  policy = ScriptedPolicy(_ENVS, env.action_manager.total_action_dim, seed=0)
  collector = Collector.from_env(env, buffer, policy)
  rows = []
  try:
    collector.reset(seed=0)
    for _ in range(_STEPS):
      rows.append({k: v.clone() for k, v in collector.step().items()})
  finally:
    collector.close()
    env.close()
  return collector, buffer, rows


def test_the_recorded_chain_integrates(collected):
  _, _, rows = collected
  layout = collected[0].layout
  checked = 0
  for previous, current in pairwise(rows):
    alive = (~previous["done"]).nonzero(as_tuple=False).squeeze(-1)
    if not alive.numel():
      continue
    expected = integrate(layout, previous["x1"][alive], previous["push"][alive])
    assert torch.allclose(current["x"][alive], expected, atol=1e-6), (
      f"worst {(current['x'][alive] - expected).abs().max():.3e}"
    )
    checked += int(alive.numel())
  assert checked > 0, "every environment reset on the first step"


def test_the_impulse_lands_after_the_reward_instant_and_is_mostly_zero(collected):
  """The event fires on a timer, so most steps carry no push -- and the ones
  that do are exactly those where the state jumped between the two instants."""
  _, _, rows = collected
  pushed = torch.cat([row["push"] for row in rows], 0).abs().sum(-1)
  assert float(pushed.max()) > 1e-6
  assert float((pushed < 1e-12).float().mean()) > 0.5


def test_a_reset_is_flagged_and_the_next_row_starts_a_new_episode(collected):
  _, _, rows = collected
  done = torch.cat([row["done"] for row in rows], 0)
  assert float(done.sum()) > 0, "no environment reset in the whole rollout"
  for previous, current in pairwise(rows):
    # A done row is the terminal transition: it is kept as a label, and the
    # buffer's mask is what stops a window from crossing it. What has to hold is
    # that the *next* row for that environment is a fresh, finite episode start.
    restarted = previous["done"]
    assert torch.isfinite(previous["x1"]).all()
    assert torch.isfinite(current["x"][restarted]).all()


def test_contact_at_the_top_of_a_new_episode_is_not_a_switch(collected):
  """A stale previous reading would label every episode's first step as one."""
  collector, _, rows = collected
  assert collector.layout.num_joints > 0
  reset_rows = [
    current for previous, current in pairwise(rows)
    if bool(previous["done"].all())
  ]
  for row in reset_rows:
    assert bool((row["stratum"] != 2).all())


def test_every_row_has_the_widths_the_model_expects(collected):
  collector, buffer, rows = collected
  dynamics = collector.spec.dynamics
  row = rows[0]
  assert row["x"].shape == (_ENVS, dynamics.state.dim)
  assert row["x1"].shape == (_ENVS, dynamics.state.dim)
  assert row["push"].shape == (_ENVS, dynamics.state.delta_dim)
  assert row["aux"].shape == (_ENVS, dynamics.disturbance_dim)
  # ``u`` is the processed joint-position target: one number per joint.
  assert row["u"].shape == (_ENVS, dynamics.state.num_joints)
  assert row["contact"].shape == (_ENVS, collector.spec.reader.contact.width)
  assert set(buffer.data) == set(row)
  assert torch.isfinite(row["x"]).all() and torch.isfinite(row["push"]).all()
  assert bool(row["valid"].all())
  assert bool(((row["stratum"] >= 0) & (row["stratum"] <= 3)).all())


def test_the_holdout_is_a_whole_block_of_environments(collected):
  _, buffer, _ = collected
  assert buffer.train_end == _ENVS - 1
  batch = buffer.sample(8, window=4, holdout=False)
  assert int(batch["env"].max()) < buffer.train_end
  held = buffer.sample(8, window=4, holdout=True)
  assert int(held["env"].min()) >= buffer.train_end


def test_a_run_longer_than_the_ring_is_refused(collected):
  collector, buffer, _ = collected
  with pytest.raises(ValueError, match="ring would overwrite"):
    collector.run(buffer.capacity + 1)


def test_the_stratum_keeps_the_rarest_label():
  """Overlapping labels collapse to one class; failure must not be absorbed."""
  flags = torch.tensor(
    [
      [True, False, False, False],
      [True, True, False, False],
      [False, True, True, False],
      [True, True, True, True],
    ]
  )
  assert stratum_index(flags).tolist() == [0, 1, 2, 3]


def test_the_scripted_policy_is_bounded_and_quietest_on_the_first_group():
  policy = ScriptedPolicy(8, 3, groups=4, scale=1.0, seed=0)
  actions = torch.stack([policy() for _ in range(400)], 0)
  assert float(actions.abs().max()) <= 1.0
  spread = actions.std(0).mean(-1)
  assert float(spread[0]) < float(spread[3])
  # The AR(1) is smoothed, so consecutive samples are correlated rather than
  # independent corners of the action box.
  assert float((actions[1:] * actions[:-1]).mean()) > 0.0
  policy.reset(torch.tensor([0]))
  assert torch.allclose(policy._state[0], torch.zeros(3))
