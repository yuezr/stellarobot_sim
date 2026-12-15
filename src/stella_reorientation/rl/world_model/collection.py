# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Rolling the real environment and recording world-model transitions.

Everything the world model is trained on is produced here, so the three
conventions that make a recorded row mean something are stated once:

**Which instant each field is taken at.** ``x`` is read at the *top* of the
control step -- it is the state the actor acted on. ``x1``, ``u``, ``contact``,
``reward`` and ``cage_drop`` come from the reward instant inside ``env.step``
(``sim_reader`` captures them there). ``push`` is the *difference* between the
reward instant and the state after the step's events and ``sim.forward``, i.e.
the velocity impulse the task's interval event injected -- the one part of
``x_{t+1}`` that the model cannot predict from its inputs and therefore must be
told. Recorder order matters: the disturbance fires *after* the reward
(``manager_based_rl_env.py:449-455``), so ``x1 == x_post`` on the steps it did
not fire and the recorded push is exactly zero.

**Resets are ours.** ``build_env`` sets ``auto_reset=False`` (mjlab then refuses
to step a pending env), so a done environment keeps its terminal state until
:meth:`Collector.step` resets it *after* the row has been written. That is what
makes the terminal transition recordable at all: with ``auto_reset=True`` the
state read back from ``step`` is already the next episode's. The price is
``mjlab``'s known quirk that a manual ``env.reset(env_ids=...)`` also runs
``command_manager.compute(dt=0.0)`` for the whole batch; the goal state machine
is the policy's input, not the world model's, so it changes the data
distribution and not the labels.

**A row is the transition, not the episode.** ``done`` and ``valid`` are per-step
flags and :class:`ReplayBuffer` folds them into the window mask, so a window that
runs into a reset or a non-finite state trains on the prefix and drops the rest
rather than being silently spliced across two episodes.

The stratum is a single class index even though :func:`transition_strata`
returns four overlapping flags, because the buffer balances *classes*: a step
that is both moving and about to fail is filed under the failure, which is the
rare and useful label, and stationary is the residual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from stella_reorientation.rl.world_model.buffer import ReplayBuffer
from stella_reorientation.rl.world_model.diagnostics import transition_strata
from stella_reorientation.rl.world_model.observations import (
  DynamicsLayout,
  auxiliary,
)
from stella_reorientation.rl.world_model.sim_reader import (
  ReaderSpec,
  SimReader,
  probe_reader_spec,
)
from stella_reorientation.rl.world_model.startup_context import probe_context_spec
from stella_reorientation.rl.world_model.state import StateLayout, difference
from stella_reorientation.rl.world_model.task_spec import probe_task_spec

__all__ = ["Collector", "ScriptedPolicy", "stratum_index"]


def stratum_index(flags: torch.Tensor) -> torch.Tensor:
  """``(..., 4)`` booleans -> ``(...)`` class index, highest priority last.

  :func:`transition_strata` deliberately lets the labels overlap. The buffer
  balances classes, so each transition needs exactly one: near-failure wins over
  contact-switch over moving over stationary, which keeps the rare failure label
  attached to the steps that carry it instead of being absorbed by "moving".
  """
  labels = torch.zeros(flags.shape[:-1], dtype=torch.long, device=flags.device)
  for index in range(flags.shape[-1]):
    labels = torch.where(flags[..., index], torch.full_like(labels, index), labels)
  return labels


class ScriptedPolicy:
  """A smooth, amplitude-stratified random walk over the action box.

  The collector needs *exploration* that reaches both regimes: the quiet hold
  (where ``palm_contact`` and the cage counter live) and the violent end that
  actually drops the object. White noise spends its time at the corners of the
  action box and produces almost no grasp-preserving transitions, so the actions
  are low-pass filtered (an AR(1) with coefficient ``smooth``) and scaled per
  environment over ``groups`` amplitudes, exactly as the parity oracle's schedule
  does.

  Normalising by the AR(1)'s *stationary* standard deviation, ``sqrt((1-s)/(1+s))``,
  rather than by the realised one keeps this streaming: no pass over the
  schedule is needed, and an environment that resets mid-rollout does not change
  the scale of anyone else's actions.
  """

  def __init__(
    self,
    num_envs: int,
    action_dim: int,
    *,
    groups: int = 4,
    scale: float = 0.8,
    smooth: float = 0.9,
    low: float = 0.15,
    high: float = 1.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
  ):
    self.num_envs = int(num_envs)
    self.action_dim = int(action_dim)
    self.smooth = float(smooth)
    self.device = torch.device(device)
    self._noise = torch.Generator().manual_seed(int(seed))
    self._state = torch.zeros(self.num_envs, self.action_dim)
    groups = max(int(groups), 1)
    fraction = (torch.arange(self.num_envs) % groups).float() / max(groups - 1, 1)
    amplitude = low + (high - low) * fraction
    stationary = ((1.0 - self.smooth) / (1.0 + self.smooth)) ** 0.5
    self._gain = (scale * amplitude / stationary)[:, None]

  def reset(self, env_ids: torch.Tensor) -> None:
    """Zero the filter for environments that just restarted."""
    self._state[env_ids.cpu()] = 0.0

  def __call__(self, obs: dict | None = None) -> torch.Tensor:
    noise = torch.randn(self.num_envs, self.action_dim, generator=self._noise)
    self._state = self.smooth * self._state + (1.0 - self.smooth) * noise
    return (self._state * self._gain).clamp(-1.0, 1.0).to(self.device)


@dataclass(frozen=True)
class CollectSpec:
  """The fixed shapes of a collection run."""

  dynamics: DynamicsLayout
  reader: ReaderSpec
  max_outside_steps: int


class Collector:
  """One control step at a time, appending rows to a :class:`ReplayBuffer`.

  Use as ``Collector.from_env(env, buffer, policy)``, then :meth:`reset` once,
  then :meth:`run`. :meth:`close` uninstalls the reward hook; a collector that
  raised leaves the environment usable if the caller closes it.
  """

  def __init__(self, env, buffer: ReplayBuffer, policy: Callable, spec: CollectSpec):
    self.env = env
    self.buffer = buffer
    self.policy = policy
    self.spec = spec
    self.layout = spec.dynamics.state
    self.reader = SimReader(spec.reader, env)
    self.context = torch.zeros(
      (env.num_envs, spec.dynamics.context_dim), device=env.device
    )
    self._previous_contact = torch.zeros(
      (env.num_envs, spec.reader.contact.width), device=env.device
    )
    self.reader.install(env)

  @classmethod
  def from_env(
    cls,
    env,
    buffer: ReplayBuffer,
    policy: Callable,
    *,
    task=None,
    context=None,
  ) -> Collector:
    """Probe the task, the reader and the startup context off a live env."""
    task = probe_task_spec(env) if task is None else task
    context = probe_context_spec(env) if context is None else context
    dynamics = DynamicsLayout(
      state=StateLayout(num_joints=task.num_joints), context_dim=context.width
    )
    reader = probe_reader_spec(
      env,
      state_layout=dynamics.state,
      context=context,
      palm_body_id=task.cage.palm_body_id,
    )
    return cls(
      env,
      buffer,
      policy,
      CollectSpec(
        dynamics=dynamics,
        reader=reader,
        max_outside_steps=_max_outside_steps(env),
      ),
    )

  # -- lifecycle -------------------------------------------------------------

  def reset(self, seed: int | None = None) -> None:
    """Start every environment, then snapshot what only reset can change.

    The startup context is drawn by the startup events, so reading it before the
    first reset returns the *authored* model (``env`` does not reset in its
    constructor) -- plausible-looking numbers that are identical across every
    environment.
    """
    self.env.reset(seed=seed)
    self.context[:] = self.reader.context(self.env)
    self._previous_contact[:] = self.reader.contact(self.env)

  def close(self) -> None:
    self.reader.remove(self.env)

  def __enter__(self) -> Collector:
    return self

  def __exit__(self, *exc) -> None:
    self.close()

  # -- the loop --------------------------------------------------------------

  def step(self) -> dict[str, torch.Tensor]:
    """One control step for the whole batch; returns the row that was stored."""
    env = self.env
    state = self.reader.state(env)
    auxiliary_input = auxiliary(env)
    action = self.policy(env.obs_buf)
    _, _, terminated, truncated, _ = env.step(action.to(env.device))
    snapshot = self.reader.take()
    # After ``sim.forward`` and the interval events: the only instant at which
    # the impulse the model is told about has actually been applied.
    pushed = self.reader.state(env)
    push = difference(self.layout, snapshot.state, pushed)

    counter = _cage_counter(env)
    flags = transition_strata(
      self.layout,
      snapshot.state,
      snapshot.contact,
      self._previous_contact,
      drop=snapshot.cage_drop,
      cage=counter,
      max_outside_steps=self.spec.max_outside_steps,
    )
    done = terminated | truncated
    row = {
      "x": state,
      "x1": snapshot.state,
      "push": push,
      "u": snapshot.action,
      "aux": auxiliary_input,
      "contact": snapshot.contact,
      "reward": snapshot.reward,
      # Booleans, because ``ReplayBuffer`` folds ``done`` and ``valid`` into the
      # window mask with ``~x``; a float 0/1 would raise there.
      "cage_drop": snapshot.cage_drop,
      "done": done,
      "terminated": snapshot.cage_drop | snapshot.nan,
      "valid": torch.isfinite(snapshot.state).all(-1) & torch.isfinite(push).all(-1),
      "stratum": stratum_index(flags),
    }
    self.buffer.add({key: value.detach() for key, value in row.items()})
    self._previous_contact[:] = snapshot.contact
    self._reset_done(done)
    return row

  def run(self, steps: int) -> int:
    """Collect ``steps`` transitions; returns how many were written."""
    if steps > self.buffer.capacity:
      # The ring keeps only the last ``capacity`` steps and window sampling
      # reads the whole buffer, so a longer run silently drops its beginning.
      raise ValueError(
        f"asked for {steps} steps into a buffer of capacity "
        f"{self.buffer.capacity}: the ring would overwrite the start"
      )
    for _ in range(int(steps)):
      self.step()
    return int(steps)

  def _reset_done(self, done: torch.Tensor) -> None:
    ids = done.nonzero(as_tuple=False).squeeze(-1)
    if not ids.numel():
      return
    self.env.reset(env_ids=ids)
    self.context[ids] = self.reader.context(self.env)[ids]
    # The contact channels at the first step of the new episode come from a
    # fresh ``sim.forward``; reusing the previous episode's last reading would
    # label the first transition of every episode as a contact switch.
    self._previous_contact[ids] = self.reader.contact(self.env)[ids]
    reset = getattr(self.policy, "reset", None)
    if reset is not None:
      reset(ids)


def _cage_counter(env) -> torch.Tensor | None:
  from stella_reorientation.tasks.pose_reach.mdp.cage import (
    read_cage_penalty_counter,
  )

  counter = read_cage_penalty_counter(env)
  if counter is None:
    return torch.zeros(env.num_envs, device=env.device)
  return counter.detach()


def _max_outside_steps(env) -> int:
  from stella_reorientation.tasks.pose_reach.mdp.cage import (
    CAGE_DROP_MAX_OUTSIDE_STEPS,
  )

  cfg = env.reward_manager.get_term_cfg("cage_escape")
  return int(cfg.params.get("max_outside_steps", CAGE_DROP_MAX_OUTSIDE_STEPS))
