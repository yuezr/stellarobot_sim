# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Rolling the world model forward under a policy, with the task paying.

Dreamer's loop, with the environment replaced by :class:`ImaginationEnv`: the
policy chooses an action from the *real* observation stack, the world model
predicts the next state, and the *real* reward manager pays for the transition
that was just made. Nothing here re-implements a reward, an observation or the
action pipeline -- the three things that would otherwise have to be kept in step
with a config that is edited often.

**The order inside one step is the environment's, and it is not the obvious
one.** ``ManagerBasedRlEnv.step`` applies the action, simulates, increments the
clock, computes the reward at the *post-physics / pre-command-update* state
(``manager_based_rl_env.py:424-433``), and only afterwards advances the command
machine (``:449``) and computes the observation (``:459``). Reproduced here, one
imagined step is:

1. read the policy observation at ``x_j`` -- the clock, the action history and
   the command state all as the previous step left them;
2. choose ``a_j``, process it through the action term (EMA warmup and soft
   limits) to get ``u_j``;
3. predict ``x_{j+1} = f(x_j, u_j)`` and the contact channels at it;
4. advance the clock, evaluate the actuator force at ``x_{j+1}``;
5. **pay the reward on ``x_{j+1}`` with ``a_j``** -- the termination set is read
   from the counter *before* the ``cage_escape`` term advances it, because that
   is the value the env's own termination read one line earlier;
6. advance the command machine, then take the observation for ``a_{j+1}``.

Paying the reward on ``x_j`` instead -- the natural thing to write, since ``x_j``
is what is bound at the top of the loop -- is a one-step shift that no aggregate
metric would show: every reward would be the one from the previous instant, and
the actor would learn to act on the state *before* the one it is scored on.

**Two read instants, one push.** The policy's observation is read before the
action is chosen, so its action history is one step older than the reward's:
observation ``[a_{j-1}, a_{j-2}, a_{j-3}]``, reward ``[a_j, a_{j-1}, a_{j-2}]``.
Hence :meth:`ImaginationEnv.bind` without an action for the first read and again
*with* it for the second -- one push per *control step*, which is what the
``action_rate`` term differentiates.

**A rollout stops at a termination; it does not simulate through one.** A cage
drop or a time-out ends the episode, and what follows is a fresh episode with a
newly drawn goal -- which this rollout cannot know. The return therefore ends at
the terminal step and the horizon's remainder is the critic's bootstrap
(``Rollout.bootstrap_observations``). A goal *switch* is treated the same way:
it happens only after a success, and the goal that replaces it is drawn by the
environment, not by anything here.

**The horizon is a measured constant, not a knob.** :data:`IMAGINATION_HORIZON`
is where the world model stops beating "the object did not move in the palm
frame" (see ``training.py``): past that, rolling further trains the actor on
states the model is free to be wrong about, and the critic is the cheaper place
to put the tail.

**One substep of lag is inherited, and it is the environment's.** The env pays
each reward *before* ``sim.forward()`` (``manager_based_rl_env.py:424`` against
``:441``), so its terms read ``xpos``/``xquat``/``qfrc_actuator`` one physics
substep behind the integrated ``qpos``. The state ``x`` here is packed from
``qpos`` -- the exact side (``SimReader.state``) -- so the reward this rollout
pays is the one the env would pay on its own next observation, not the one it
recorded. The gap is one substep of motion (measured at ~2.6e-4 m of object
translation and ~0.4% of ``pose_reach`` on a settled grasp), far below the world
model's own error at any horizon it is used at. Reproducing it would mean
predicting a lag ``x`` does not carry; the acceptance test in
``tests/test_imagination.py`` measures it instead of hiding it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stella_reorientation.rl.world_model.imagination_env import ImaginationEnv
from stella_reorientation.rl.world_model.training import IMAGINATION_HORIZON

__all__ = ["Imagination", "Rollout"]


def _object_in_world(fake) -> tuple[torch.Tensor, torch.Tensor]:
  """The object's predicted world pose, through the task's own accessors.

  Not ``fake.sim.data.xpos`` directly: the accessors are what the reward and the
  cage read, so asking them is asking the same question the environment asks.
  """
  from stella_reorientation.tasks.pose_reach import mdp

  return (
    mdp.read_active_root_pos_w(fake),
    mdp.read_active_root_quat_w(fake),
  )


@dataclass(frozen=True)
class Rollout:
  """What one imagined rollout produced, per env.

  ``mask`` is ``1`` on the steps whose reward is paid and ``0`` after a
  termination. ``returns`` is the (optionally discounted) masked sum, and is the
  quantity the actor's gradient and the return-ranking check both read.

  ``states`` and ``critic_observations`` are the two things a *training* loop
  needs on top of the return, and both are detached:

  ``states``
      ``(B, steps, state_dim)``: the predicted ``x_{j+1}`` of each step. The
      failure head is a function of the state, so cutting the return where an
      episode would end needs the trajectory, not just the reward it paid.
  ``critic_observations``
      ``(B, steps + 1, dim)``: the critic group at ``x_0 .. x_H``. The last entry
      is the same tensor as :attr:`bootstrap_observations`, so a caller that
      bootstraps with one and trains targets with the other cannot disagree
      about the state the rollout stopped on.
  """

  observations: torch.Tensor
  actions: torch.Tensor
  rewards: torch.Tensor
  mask: torch.Tensor
  returns: torch.Tensor
  bootstrap_observations: torch.Tensor
  states: torch.Tensor
  critic_observations: torch.Tensor

  def __len__(self) -> int:
    return self.rewards.shape[0]

  @property
  def steps(self) -> int:
    return self.rewards.shape[1]


class Imagination:
  """One rollout engine per task, reseeded with an episode before each batch."""

  def __init__(
    self,
    env,
    task,
    world_model,
    *,
    fake: ImaginationEnv,
    torque_model,
    episode_model,
    cage_model,
    policy_group: str = "policy",
    critic_group: str = "critic",
  ):
    self.env = env
    self.task = task
    self.world_model = world_model
    self.fake = fake
    # The action and command models are the fake's, not copies: the fake serves
    # ``processed_action`` and the goal counters off exactly these objects, and a
    # second copy would let the rollout advance one while the reward reads the
    # other.
    self.action_model = fake.action_model
    self.command_model = fake.command_model
    self.torque_model = torque_model
    self.episode = episode_model
    # Only the predicate, not the counter: the episode's cage counter is advanced
    # by the real ``cage_escape`` term while it computes the reward, and the
    # rollout reads it there (``ImaginationEnv.cage_counter``) rather than
    # carrying a parallel copy. ``drop_indicator`` supplies the threshold.
    self.cage = cage_model
    if policy_group not in task.observation_terms:
      raise ValueError(
        f"no observation group {policy_group!r}; the task registers "
        f"{sorted(task.observation_terms)}"
      )
    if critic_group not in task.observation_terms:
      raise ValueError(
        f"no observation group {critic_group!r}; the task registers "
        f"{sorted(task.observation_terms)}"
      )
    if task.cage.palm_body_id is None:  # pragma: no cover - spec invariant
      raise ValueError("the task's cage has no palm body, so no drop can be read")
    self.policy_group = policy_group
    self.critic_group = critic_group
    self.discount = 1.0

  # -- construction ----------------------------------------------------------

  @classmethod
  def from_env(cls, env, task, world_model, *, fake=None, gains=None, **kw):
    """Build the stateful models off a live env and wrap an ``ImaginationEnv``."""
    from stella_reorientation.rl.world_model.task_model import (
      CageModel,
      EpisodeModel,
      TorqueModel,
    )
    from stella_reorientation.rl.world_model.task_spec import probe_actuator_gains

    fake = ImaginationEnv.from_env(env, task) if fake is None else fake
    fake.action_model.bind_episode(float(env.step_dt))
    gains = probe_actuator_gains(env) if gains is None else gains
    return cls(
      env,
      task,
      world_model,
      fake=fake,
      torque_model=TorqueModel(task.actuator, gains, env.num_envs, env.device),
      episode_model=EpisodeModel(task.episode, env.num_envs, env.device),
      cage_model=CageModel(task.cage, env.num_envs, env.device),
      **kw,
    )

  def seed(self, env) -> None:
    """Adopt the live episode's state: goal, counters, action history, clock."""
    self.fake.seed_from_env(env)
    self.episode.length = self.fake.episode_length_buf.to(self.episode.length.dtype)

  # -- the rollout -----------------------------------------------------------

  def roll(
    self,
    x0: torch.Tensor,
    *,
    contact0: torch.Tensor,
    context: torch.Tensor,
    disturbance: torch.Tensor,
    actor=None,
    actions: torch.Tensor | None = None,
    horizon: int = IMAGINATION_HORIZON,
    discount: float | None = None,
  ) -> Rollout:
    """Imagine ``horizon`` control steps from ``x0``.

    ``disturbance`` is ``(B, horizon, 9)`` -- the exogenous impulse cache each
    step is worth. It cannot be predicted, so it is supplied, exactly as the
    world model was trained with it; zeros mean "no impulse fires".

    ``actions`` (``(B, horizon, action_dim)``) overrides the policy, which is
    what a return *ranking* check needs: the recorded return was produced by
    those actions, so ranking a rollout under different ones against it would be
    ranking two different questions.
    """
    batch = int(x0.shape[0])
    device = x0.device
    steps = int(horizon)
    discount = self.discount if discount is None else float(discount)
    if steps < 1:
      raise ValueError(f"a rollout needs at least one step, got {steps}")
    if actions is None and actor is None:
      raise ValueError("a rollout needs either an actor or explicit actions")
    if actions is not None and actions.shape[1] < steps:
      raise ValueError(
        f"actions cover {actions.shape[1]} steps, the rollout wants {steps}"
      )
    disturbance = disturbance.to(device)
    if disturbance.shape[1] < steps:
      raise ValueError(
        f"disturbance covers {disturbance.shape[1]} steps, the rollout wants "
        f"{steps}"
      )
    context = context.to(device)

    observations: list[torch.Tensor] = []
    critic_observations: list[torch.Tensor] = []
    chosen: list[torch.Tensor] = []
    rewards: list[torch.Tensor] = []
    mask: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    alive = torch.ones(batch, dtype=torch.bool, device=device)

    state = x0.to(device)
    contact = contact0.to(device)

    with self.fake.use(self.env):
      self.fake.bind(
        state,
        contact=contact,
        episode_length=self.episode.length,
      )
      # The goal is authored against the palm and re-expressed by ``bind``, so it
      # is read *after* the first bind rather than before it. It does not move in
      # imagination: the hand is a fixed base, so every later bind reproduces it.
      goal_pos = self.fake.goal_pos
      goal_quat = self.fake.goal_quat
      # The first observation is *not* appended to the history: the real
      # environment appended the observation of this exact state at the end of
      # its last step, and ``seed_from_env`` copied that window. Appending it
      # again would show the policy the same instant twice.
      obs = self.env.observation_manager.compute_group(self.policy_group)
      critic_obs = self.env.observation_manager.compute_group(self.critic_group)

      for j in range(steps):
        observations.append(obs.detach())
        critic_observations.append(critic_obs.detach())
        action = actions[:, j].to(device) if actions is not None else actor(obs)
        chosen.append(action.detach())

        # The action term is processed *before* the clock advances, which is what
        # makes the warmup last ``ceil(0.4/0.05) = 8`` steps rather than 7.
        processed = self.action_model.step(action, self.episode.length)
        state, logits = self.world_model.step(
          state, processed, context, disturbance[:, j]
        )
        # Detached: the failure head's continuation is a *weight* on this step's
        # reward, not a term the actor differentiates through. Keeping the graph
        # alive would carry the whole world-model rollout into the head's input.
        states.append(state.detach())
        contact = torch.sigmoid(logits)

        # The actuator force at the substep just simulated, and the clock as the
        # reward term will read it -- both after the transition.
        self.episode.advance()
        joint_pos, joint_vel = self._predicted_joints(state)
        torque = self.torque_model.step(processed, joint_pos, joint_vel)

        # The counter *before* the reward's own update: ``cage_drop`` is
        # evaluated before the ``cage_escape`` term advances the counter, so the
        # termination on this step reads the pre-update value. Reading it after
        # the reward would be one step late.
        counter_before = self.fake.cage_counter()
        self.fake.bind(
          state,
          contact=contact,
          torque=torque,
          action=action,
          episode_length=self.episode.length,
        )
        reward = self.env.reward_manager.compute(self.env.step_dt)
        steps_alive = alive & torch.isfinite(reward)
        rewards.append(torch.where(steps_alive, reward, torch.zeros_like(reward)))
        mask.append(steps_alive)

        dropped = (
          torch.zeros(batch, dtype=torch.bool, device=device)
          if counter_before is None
          else self.cage.drop_indicator(counter_before).bool()
        )
        alive = alive & ~dropped & ~self.episode.time_out()

        # The command machine advances *after* the reward, exactly as the env's
        # does -- and a switch ends this window, because the goal that replaces
        # it is drawn by the environment and cannot be imagined.
        obj_pos, obj_quat = _object_in_world(self.fake)
        switched = self.command_model.step(
          obj_pos,
          obj_quat,
          goal_pos,
          goal_quat,
          float(self.env.step_dt),
        )
        alive = alive & ~switched.bool()
        if j + 1 == steps or not bool(alive.any()):
          break
        # The observation for the next action, appended the way the env appends
        # it: after the command update, from the same bound state.
        obs = self.env.observation_manager.compute_group(
          self.policy_group, update_history=True
        )
        # Same instant as the policy observation above, and the same
        # ``update_history``: the critic is trained on the states the rollout
        # visits, so its inputs have to be read where the environment would read
        # them rather than on a trajectory of its own.
        critic_obs = self.env.observation_manager.compute_group(
          self.critic_group, update_history=True
        )

      # The critic's input at the state the rollout stopped on, so the caller can
      # bootstrap whatever the horizon does not cover.
      self.fake.bind(
        state,
        contact=contact,
        episode_length=self.episode.length,
      )
      bootstrap = self.env.observation_manager.compute_group(
        self.critic_group, update_history=False
      ).detach()

    return _pack(
      observations,
      chosen,
      rewards,
      mask,
      [*critic_observations, bootstrap],
      states,
      discount,
    )

  def _predicted_joints(self, state: torch.Tensor):
    """``(joint_pos, joint_vel)`` of a predicted state, without binding it."""
    from stella_reorientation.rl.world_model.state import unpack

    decoded = unpack(self.fake.layout, state)
    return decoded.joint_pos, decoded.joint_vel


def _pack(
  observations, chosen, rewards, mask, critic_observations, states, discount
) -> Rollout:
  mask_t = torch.stack(mask, 1).float()
  reward_t = torch.stack(rewards, 1)
  if discount == 1.0:
    returns = (reward_t * mask_t).sum(1)
  else:
    weights = torch.as_tensor(
      [discount**j for j in range(reward_t.shape[1])],
      device=reward_t.device,
      dtype=reward_t.dtype,
    )
    returns = (reward_t * mask_t * weights).sum(1)
  critic_observations_t = torch.stack(critic_observations, 1)
  return Rollout(
    observations=torch.stack(observations, 1),
    actions=torch.stack(chosen, 1),
    rewards=reward_t,
    mask=mask_t,
    returns=returns,
    # The same tensor, not a copy: a caller that bootstraps with one and trains
    # the critic's targets with the other must not be able to disagree about
    # the state the rollout stopped on.
    bootstrap_observations=critic_observations_t[:, -1],
    states=torch.stack(states, 1),
    critic_observations=critic_observations_t,
  )
