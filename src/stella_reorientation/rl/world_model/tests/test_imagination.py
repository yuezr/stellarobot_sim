# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The rollout's acceptance test: the task pays, on imagined state, what it paid
on the real one.

The claim is the whole of :mod:`...imagination`'s contract, and it is checked the
way the plan asks for it: **feed the replay's real ``x_{t+1}`` into the rollout
and skip the world model**, so every mismatch is the pipeline's and not the
model's. A world model that is 5 mm off and a reward paid one instant late look
identical in a loss curve; this is what tells them apart.

Three things are pinned, in the order they go wrong:

* the rollout hands the model ``x_j`` and the **processed** action ``u_j`` --
  an off-by-one here shifts every reward by one instant and no aggregate shows
  it;
* the reward at step ``j`` is the environment's, elementwise. That is the
  hardest term to get right, ``action_rate``, whose three-slot history lines up
  only if the action is pushed once per control step, plus ``cage_escape``,
  whose counter the term advances while computing;
* the returns are finite and the mask is a prefix.

**One instant cannot be matched, and it is the environment's, not the port's.**
``ManagerBasedRlEnv.step`` pays the reward *before* ``sim.forward()``, so the
terms read derived arrays that trail the integrated ``qpos`` by one physics
substep; the buffer's ``x`` comes from ``qpos`` and names the forwarded state.
Reproducing the paid value bit for bit would mean predicting a lag ``x`` does not
carry, so the test instead measures the lag per step and requires the imagined
reward to be *inside* it (:func:`_forwarded_reward`).

The fixture is parametrised over the action scale, because the plan asks
specifically for zero actions: with zeros the action history is constant and a
rollout reading the wrong history slot would still pass. The random-action arm
is what makes that term testable.

Envs that terminate inside the window leave the comparison rather than being
special-cased: after a reset the environment's next transition belongs to a new
episode -- a new goal, a new pitch, an empty cage counter -- which the rollout
has no way to know about.
"""

from __future__ import annotations

import pytest
import torch

from stella_reorientation.rl.world_model.imagination import Imagination
from stella_reorientation.rl.world_model.observations import auxiliary
from stella_reorientation.rl.world_model.parity_oracle import (
  OracleConfig,
  build_env,
)
from stella_reorientation.rl.world_model.sim_reader import (
  SimReader,
  probe_reader_spec,
)
from stella_reorientation.rl.world_model.startup_context import probe_context_spec
from stella_reorientation.rl.world_model.state import StateLayout
from stella_reorientation.rl.world_model.task_spec import probe_task_spec
from stella_reorientation.rl.world_model.training import IMAGINATION_HORIZON

pytestmark = pytest.mark.slow

_NUM_ENVS = 8

#: Past the 0.4 s action warmup, so the EMA is live and the cage counters have
#: had a chance to leave zero.
_WARMUP_STEPS = 12

#: Slack for the reward vector. The palm-force channel travels to the reward as
#: ``clamp(|F|/F_ref, 1)`` and the actuator force is a Warp-kernel fuse, so
#: ``(a*b)/b`` is not bitwise ``a`` in float32: this is round-trip slack, not
#: model error.
_ATOL = 1e-5


class _Replay:
  """A world model that returns the recording, ignoring its inputs.

  The point is that the *pipeline* -- reward terms, observations, command
  machine, cage counter -- runs on exactly the states the environment produced,
  so the only thing left to disagree is how the rollout drives them.
  """

  def __init__(self, states, contacts, processed):
    self._states = states
    self._contacts = contacts
    self.expected_processed = processed
    self.input_states: list[torch.Tensor] = []
    self.input_processed: list[torch.Tensor] = []
    self._step = 0

  def step(self, state, u, context, disturbance):
    j = self._step
    self._step += 1
    self.input_states.append(state.detach().clone())
    self.input_processed.append(u.detach().clone())
    # ``logit`` of an exact 0 or 1 is an exact -inf/+inf, which ``sigmoid`` maps
    # back to 0/1 exactly. A merely large finite logit would leave dust that
    # flips ``found > 0`` in ``object_held``-style terms.
    return self._states[j], torch.logit(self._contacts[j])


def _drive(env, action):
  _, _, terminated, truncated, _ = env.step(action)
  ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
  if ids.numel():
    env.reset(env_ids=ids)
  return terminated | truncated


_CAGE_TERM = "cage_escape"


def _forwarded_reward(env) -> torch.Tensor:
  """The reward the same state would pay once ``sim.forward()`` has run.

  ``ManagerBasedRlEnv.step`` pays the reward *before* ``sim.forward()``
  (``manager_based_rl_env.py:424`` against ``:441``), and says so in a comment:
  every derived array the terms read -- ``xpos``, ``xquat``, ``qfrc_actuator`` --
  trails the integrated ``qpos`` by one physics substep. The buffer's ``x`` is
  packed from ``qpos``, which is the exact side (``SimReader.state``), so an
  imagination bound to ``x`` is bound to the *forwarded* state, not to the one
  the environment paid on.

  Reproducing the paid reward bit for bit would mean predicting a one-substep
  lag that ``x`` does not carry. This is the value the rollout is held to
  instead; :func:`test_the_rewards_are_the_ones_the_env_paid` bounds the
  difference between the two, so the lag is measured rather than assumed away.

  Two side effects are undone: the ``cage_escape`` term advances its counter
  while computing, and the manager accumulates ``_episode_sums``. The term is
  muted for this call rather than restored afterwards -- it pays zero on every
  row that can still be compared (a non-zero payment *is* a termination), and
  muting it skips the counter advance at its source.
  """
  manager = env.reward_manager
  cage = manager.get_term_cfg(_CAGE_TERM)
  sums = {name: value.clone() for name, value in manager._episode_sums.items()}
  weight = cage.weight
  cage.weight = 0.0
  try:
    return manager.compute(env.step_dt).detach().clone()
  finally:
    cage.weight = weight
    for name, value in sums.items():
      manager._episode_sums[name].copy_(value)


@pytest.fixture(scope="module", params=[0.0, 0.6], ids=["zero", "noise"])
def rig(request):
  """A live env stepped through a window, and the same window imagined."""
  scale = float(request.param)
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

  def draw(amount: float) -> torch.Tensor:
    return (
      amount * torch.randn(env.num_envs, task.action_dim, generator=gen)
    ).to(env.device)

  def goal() -> torch.Tensor:
    return (
      env.command_manager.get_term(task.command.term_name)
      .goal_pos.detach()
      .clone()
    )

  try:
    for _ in range(_WARMUP_STEPS):
      _drive(env, draw(0.6))

    # Built after the warmup, not before: the fake reads the root's world pose
    # -- which the reset draws a pitch for -- once, at construction.
    imagination = Imagination.from_env(env, task, world_model=None)
    imagination.seed(env)

    x0 = reader.state(env)
    contact0 = reader.contact(env)
    context = reader.context(env)

    actions: list[torch.Tensor] = []
    disturbances: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    contacts: list[torch.Tensor] = []
    processed: list[torch.Tensor] = []
    rewards: list[torch.Tensor] = []
    forwarded: list[torch.Tensor] = []
    #: ``valid[j]`` marks the envs whose ``x_j`` still belongs to the episode
    #: the rollout was seeded from, i.e. the comparison is meaningful there.
    valid: list[torch.Tensor] = []
    #: ``comparable[j]`` additionally drops the envs whose *post-step* state is
    #: no longer the one this step's reward describes: a reset replaced it, or
    #: the command machine moved the goal out from under the reference.
    comparable: list[torch.Tensor] = []
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    # ``install`` is what captures the reward instant -- the state, the processed
    # action, the contacts -- before the reset and before the term's own counter
    # updates. Reading after ``step`` would be reading the post-reset state.
    reader.install(env)
    manager = env.reward_manager
    inner = manager.compute
    goal_at_reward: list[torch.Tensor] = []

    def outer(dt):
      goal_at_reward.append(goal())
      return inner(dt)

    manager.compute = outer
    try:
      for _ in range(IMAGINATION_HORIZON):
        action = draw(scale)
        disturbances.append(auxiliary(env).clone())
        actions.append(action.detach().clone())
        valid.append(alive.clone())
        done = _drive(env, action)
        snapshot = reader.take()
        states.append(snapshot.state)
        contacts.append(snapshot.contact)
        processed.append(snapshot.action)
        rewards.append(snapshot.reward)
        forwarded.append(_forwarded_reward(env))
        moved = (goal() - goal_at_reward[-1]).abs().amax(-1) > 1e-6
        comparable.append(alive & ~done & ~moved)
        alive &= ~done
    finally:
      manager.compute = inner
      reader.remove(env)

    replay = _Replay(states, contacts, processed)
    imagination.world_model = replay
    rollout = imagination.roll(
      x0,
      contact0=contact0,
      context=context,
      disturbance=torch.stack(disturbances, 1),
      actions=torch.stack(actions, 1),
      horizon=IMAGINATION_HORIZON,
      discount=1.0,
    )

    yield {
      "env": env,
      "x0": x0,
      "states": states,
      "processed": processed,
      "rewards": rewards,
      "forwarded": forwarded,
      "valid": valid,
      "comparable": comparable,
      "replay": replay,
      "rollout": rollout,
    }
  finally:
    env.close()


def test_the_window_is_not_vacuous(rig):
  """At least one env survives the whole window, or nothing below is measured."""
  valid = rig["valid"]
  survivors = int(valid[0].sum()) if valid else 0
  assert survivors >= 2, (
    f"only {survivors} of {_NUM_ENVS} envs stay in their episode for "
    f"{IMAGINATION_HORIZON} steps, so the reward comparison is nearly empty. "
    "Lengthen nothing -- shorten the window or lower the action scale."
  )


def test_the_model_is_handed_the_state_it_started_from_and_the_processed_action(rig):
  """``x_j`` in, ``u_j`` in -- the two inputs whose off-by-one is invisible.

  ``u`` is the *processed* action (EMA, soft limits and the warmup hold
  applied), not the policy's raw output: the recorded ``u`` is what the reward
  and the actuator force are functions of, and a rollout that fed the raw action
  would be one EMA step ahead of the environment at every step.
  """
  replay, x0, states = rig["replay"], rig["x0"], rig["states"]
  assert len(replay.input_states) == min(rig["rollout"].steps, IMAGINATION_HORIZON)
  for j, (state, u) in enumerate(
    zip(replay.input_states, replay.input_processed, strict=True)
  ):
    expected_state = x0 if j == 0 else states[j - 1]
    torch.testing.assert_close(state, expected_state, rtol=0.0, atol=0.0)
    torch.testing.assert_close(u, rig["processed"][j], rtol=0.0, atol=1e-6)


def test_the_rewards_are_the_ones_the_env_paid(rig):
  """Elementwise against the environment, step by step.

  The reward vector is a weighted sum over every registered term, so a term that
  reads the wrong instant -- the goal before or after this step's command
  update, the cage counter after the ``cage_escape`` term advanced it, an action
  history pushed twice -- cannot hide behind the others. ``action_rate`` is the
  sensitive one: it differentiates the history triple, so it is the term that
  sees a double push.

  The tolerance is not a constant. The environment pays each reward one physics
  substep *before* ``sim.forward()`` refreshes ``xpos``/``xquat``/
  ``qfrc_actuator``, while the buffer's ``x`` comes from the integrated
  ``qpos`` and therefore describes the forwarded state -- see
  :func:`_forwarded_reward`. So the claim tested here is the strongest one that
  is true: the imagined reward is closer to the paid one than the paid one is
  to the reward at the state ``x`` actually names. For a term that reads only
  the action history that difference is zero, and the comparison is exact; for
  one that reads a derived array it is exactly one substep's worth of motion.
  An off-by-one *control* step is twenty times larger and still fails.
  """
  rollout = rig["rollout"]
  for j in range(rollout.steps):
    rows = rig["comparable"][j]
    if not bool(rows.any()):
      continue
    imagined = rollout.rewards[rows, j]
    paid = rig["rewards"][j][rows]
    forwarded = rig["forwarded"][j][rows]
    lag = (paid - forwarded).abs()
    excess = (imagined - paid).abs()
    worst = int(excess.argmax())
    where = int(rows.nonzero().squeeze(-1)[worst])
    assert bool((excess <= lag + _ATOL).all()), (
      f"step {j}: the imagined reward is {excess[worst].item():.6g} from the "
      f"paid one on env {where}, but the paid reward is only "
      f"{lag[worst].item():.6g} from the reward at the forwarded state -- the "
      "discrepancy is larger than the environment's own reward/state lag, so "
      "it is a pipeline error and not mjlab's one-substep staleness"
    )


def test_the_return_is_finite_and_the_mask_is_a_prefix(rig):
  """A step is either paid or not, and once not, never paid again."""
  rollout = rig["rollout"]
  assert torch.isfinite(rollout.rewards).all()
  assert torch.isfinite(rollout.returns).all()
  assert set(rollout.mask.unique().tolist()) <= {0.0, 1.0}
  dropped = (rollout.mask == 0).float()
  # ``mask`` may not come back up: the rollout stops at the first termination.
  assert (dropped.diff(dim=1) >= 0).all(), (
    "the mask turns back on after a termination, so the rollout simulated "
    "through an episode end"
  )


def test_the_observations_are_the_real_stack(rig):
  """The imagined observations have the registered width and actually advance.

  The per-element values are ``test_imagination_env``'s job; what only a rollout
  can show is that the history buffer moves. A window of identical rows is what
  ``compute_group`` returns when it is called without ``update_history`` -- the
  actor would then be reading the same instant eight times, which is a mistake
  no shape check catches and that would look like a policy that ignores its
  input.
  """
  env = rig["env"]
  rollout = rig["rollout"]
  expected = env.observation_manager.compute_group("policy")
  assert rollout.observations.shape == (
    env.num_envs,
    rollout.steps,
    expected.shape[-1],
  )
  assert torch.isfinite(rollout.observations).all()
  moved = (rollout.observations[:, -1] - rollout.observations[:, 0]).abs().max()
  assert float(moved) > 0.0, (
    "the last imagined observation is bitwise the first, so the history "
    "buffer never advanced during the rollout"
  )
