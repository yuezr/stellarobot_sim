# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The acceptance test for :class:`~...imagination_env.ImaginationEnv`.

The claim this file has to settle is narrow and load-bearing: **on one state, the
task's own reward and observation functions produce the same numbers whether they
read the simulator or this object.** Everything downstream -- the actor update,
the critic target, the failure head -- is built on that number, and a fake env
that is merely plausible is worse than none, because a world model that is 0.5 mm
off and a stand-in that reads the wrong body's pose look identical in the loss.

So the test is arranged so that a missed override cannot pass:

* the values are captured while the live env sits at state ``S``;
* the fake env is bound to ``S`` and *the live env is then stepped away*, so its
  own arrays no longer hold ``S``;
* the fake env's numbers are compared against the captured ones elementwise.

A read that falls through to the live env therefore returns the wrong state's
value and fails, rather than returning ``S`` by luck. Two further tests make the
same point for the object: it is scattered into the ``sim.data`` rows that the
task's own ``active_object`` accessors find, not into a getter of our own.

The observation comparison seeds the global RNG before each call, because the
registered terms inject noise; without it a correct implementation fails on the
draws. That the seeding is needed is part of the result -- it says the noise
pipeline is running on imagined state too.
"""

from __future__ import annotations

import pytest
import torch

from stella_reorientation.rl.world_model.imagination_env import ImaginationEnv
from stella_reorientation.rl.world_model.parity_oracle import OracleConfig, build_env
from stella_reorientation.rl.world_model.sim_reader import SimReader, probe_reader_spec
from stella_reorientation.rl.world_model.startup_context import probe_context_spec
from stella_reorientation.rl.world_model.state import StateLayout, to_world, unpack
from stella_reorientation.rl.world_model.task_spec import probe_task_spec

_NUM_ENVS = 8

#: Enough steps to leave the 0.4 s action warmup and give the cage counter and
#: the command machine something other than their reset values.
_WARMUP_STEPS = 12

#: Steps taken after the capture, so the live env is demonstrably elsewhere.
_DRIFT_STEPS = 3

#: Reward terms are deterministic, so this is float round-trip slack only: the
#: palm-force channel travels to the reward as ``clamp(|F|/F_ref, 1)`` and back
#: through a multiply, and ``(a*b)/b`` is not bitwise ``a`` in float32.
_ATOL = 1e-5

#: Seed for the observation terms' noise draws, applied immediately before each
#: call. Same seed, same draws, or the comparison is measuring the RNG.
_NOISE_SEED = 1234


@pytest.fixture(scope="module")
def rig():
  """A live env at an arbitrary state, the fake env bound to it, then drift."""
  env = build_env(OracleConfig(num_envs=_NUM_ENVS, steps=1, seed=0))
  env.reset(seed=0)
  task = probe_task_spec(env)
  reader = SimReader(
    probe_reader_spec(
      env,
      state_layout=StateLayout(num_joints=task.num_joints),
      context=probe_context_spec(env),
      palm_body_id=task.cage.palm_body_id,
    ),
    env,
  )
  gen = torch.Generator().manual_seed(0)

  def drive(steps: int, scale: float) -> None:
    for _ in range(steps):
      action = scale * torch.randn(env.num_envs, task.action_dim, generator=gen)
      _, _, terminated, truncated, _ = env.step(action.to(env.device))
      ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
      if ids.numel():
        env.reset(env_ids=ids)

  drive(_WARMUP_STEPS, 0.6)

  # Capture at S, while the live env is genuinely at S. The counter is read
  # before any reward call below, because computing a reward advances it.
  state = reader.state(env)
  contact = reader.contact(env)
  torque = env.scene["robot"].data.qfrc_actuator.detach().clone()

  # Seed the fake from the live state machines *before* the reward call, for the
  # same reason: the call advances the live cage counter.
  fake = ImaginationEnv.from_env(env, task)
  fake.seed_from_env(env)
  # No ``action=`` here: ``seed_from_env`` already copied the live history
  # verbatim, and binding advances it. Passing ``action`` too would push it a
  # second time and the ``action_rate`` term would read ``[a, a, a_{t-1}]``.
  fake.bind(state, contact=contact, torque=torque)

  rewards = env.reward_manager.compute(env.step_dt).detach().clone()
  # Seeded here as well as in the comparison: the registered terms inject noise,
  # so the two calls agree only if they draw from the same stream. Seeding one
  # side only would make a correct implementation fail on the draws and an
  # incorrect one pass whenever the noise happened to be zero.
  torch.manual_seed(_NOISE_SEED)
  observations = {
    group: env.observation_manager.compute_group(group).detach().clone()
    for group in env.observation_manager._group_obs_term_names
  }

  drive(_DRIFT_STEPS, 0.9)
  drifted = reader.state(env)

  try:
    yield {
      "env": env,
      "task": task,
      "fake": fake,
      "state": state,
      "drifted": drifted,
      "rewards": rewards,
      "observations": observations,
    }
  finally:
    env.close()


@pytest.mark.slow
def test_the_live_env_is_no_longer_at_the_bound_state(rig):
  """The premise of every comparison below: falling through would be visible."""
  moved = (rig["state"] - rig["drifted"]).abs().max()
  assert moved > 1e-3, (
    "the live env barely moved after the capture, so a read that falls through "
    f"to it would pass the parity tests by accident (max delta {moved:.2e})"
  )


@pytest.mark.slow
def test_the_rewards_are_the_ones_the_real_terms_pay(rig):
  """Every registered reward term, elementwise, on the same state.

  This is the acceptance criterion for "the real code runs on imagined state":
  the vector returned by ``reward_manager.compute`` is a sum over the registered
  terms at their registered weights, so a term that reads the wrong body, the
  wrong sensor or the live env's cage counter cannot hide.
  """
  env, fake = rig["env"], rig["fake"]
  with fake.use(env):
    imagined = env.reward_manager.compute(env.step_dt).detach()

  torch.testing.assert_close(imagined, rig["rewards"], rtol=0.0, atol=_ATOL)
  assert torch.isfinite(imagined).all()


@pytest.mark.slow
def test_the_reward_vector_is_not_all_zeros(rig):
  """Guard against a vacuous pass: a zero vector matches a zero vector."""
  rewards = rig["rewards"]
  assert int((rewards.abs() > 1e-6).sum()) > 1, (
    "the captured reward vector has at most one live term, so the equality test "
    f"above says almost nothing (rewards={rewards.tolist()})"
  )


@pytest.mark.slow
def test_the_observations_are_the_ones_the_real_terms_emit(rig):
  """Every observation group, elementwise, with the noise draws pinned.

  ``compute_group`` is called with ``update_history=False``, which reads the
  history buffers without advancing them -- so the window itself is what gets
  compared, and it has to be the window *of the bound state*. That is the point
  of capturing the fake's copy in ``seed_from_env``: a copy taken when ``use``
  is entered would be three steps of drift further on.

  The groups are recomputed in the *same order* under a single seed, because the
  noise is drawn from one global stream: seeding per group would put each
  group's draws at the head of the stream while the capture had them at
  whatever offset the previous groups left.
  """
  env, fake = rig["env"], rig["fake"]
  for group, expected in rig["observations"].items():
    assert isinstance(expected, torch.Tensor), (
      f"group {group!r} is not a single tensor; this test assumes a "
      "concatenated group, and a dict would compare as one object"
    )
  torch.manual_seed(_NOISE_SEED)
  with fake.use(env):
    imagined = {
      group: env.observation_manager.compute_group(group).detach()
      for group in rig["observations"]
    }
  for group, expected in rig["observations"].items():
    torch.testing.assert_close(imagined[group], expected, rtol=0.0, atol=_ATOL)


@pytest.mark.slow
def test_the_object_is_where_the_tasks_own_accessors_look_for_it(rig):
  """The object lives in ``sim.data`` rows, not in a getter of our own.

  ``read_active_root_pos_w`` and friends are what the reward terms and the cage
  read; scattering the predicted pose anywhere else would leave them reading the
  simulator's copy of a state that no longer exists.
  """
  from stella_reorientation.tasks.pose_reach import mdp

  fake = rig["fake"]
  state = unpack(StateLayout(num_joints=rig["task"].num_joints), rig["state"])
  pos, quat, lin, ang = to_world(
    fake.palm_frame(),
    state.obj_pos,
    state.obj_rot,
    state.obj_lin_vel,
    state.obj_ang_vel,
  )

  torch.testing.assert_close(mdp.read_active_root_pos_w(fake), pos, rtol=0, atol=1e-6)
  torch.testing.assert_close(mdp.read_active_root_quat_w(fake), quat, rtol=0, atol=1e-6)
  torch.testing.assert_close(mdp.read_active_root_lin_vel_w(fake), lin, rtol=0, atol=1e-5)
  torch.testing.assert_close(mdp.read_active_root_ang_vel_w(fake), ang, rtol=0, atol=1e-5)


@pytest.mark.slow
def test_running_on_imagined_state_leaves_the_live_env_untouched(rig):
  """The three pieces of live state a careless implementation would corrupt.

  The cage counter decides when an episode ends, the episode-reward sums are what
  the env logs, and the observation history window is the actor's input.
  Advancing any of them from inside imagination silently changes the next *real*
  step -- and it would look like the world model getting worse.
  """
  from stella_reorientation.tasks.pose_reach.mdp.cage import (
    read_cage_penalty_counter,
  )

  env, fake = rig["env"], rig["fake"]
  counter = read_cage_penalty_counter(env)
  sums = {
    name: value.clone() for name, value in env.reward_manager._episode_sums.items()
  }
  history = env.observation_manager._group_obs_term_history_buffer
  windows = {
    (group, name): term.buffer.clone()
    for group, terms in history.items()
    for name, term in terms.items()
  }

  with fake.use(env):
    env.reward_manager.compute(env.step_dt)
    env.observation_manager.compute(update_history=True)

  after = read_cage_penalty_counter(env)
  if counter is None:
    assert after is None
  else:
    torch.testing.assert_close(after, counter, rtol=0, atol=0)
  for name, value in env.reward_manager._episode_sums.items():
    torch.testing.assert_close(value, sums[name], rtol=0, atol=0)
  for group, terms in history.items():
    for name, term in terms.items():
      torch.testing.assert_close(term.buffer, windows[(group, name)], rtol=0, atol=0)
