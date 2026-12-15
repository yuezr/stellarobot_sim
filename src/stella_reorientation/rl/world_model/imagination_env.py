# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""A tensor-backed stand-in for ``ManagerBasedRlEnv``, for imagination.

The point of this file is that **it does not implement the MDP**. Reward terms
and observation terms are the task's own functions, called through the task's own
managers; the managers call ``self._env``, so re-pointing that one attribute at
this object runs the real pipeline -- noise, clipping, scaling, history and delay
buffers included -- on a predicted state instead of a simulated one. A second
implementation of "what the actor sees" or "what the reward pays" would be a
second thing to keep in step with a config that is edited often.

What is *not* borrowed is the part whose inputs are synthetic in imagination: the
goal is drawn rather than observed and the action has an EMA target, so those
come from :mod:`task_model` and are exposed here through
:attr:`ImaginationEnv.command_manager` and :attr:`ImaginationEnv.action_manager`.

**Only the reads whose value depends on the physical state are overridden;
everything else is delegated to the live environment.** Delegation keeps this
file small -- the alternative is copying mjlab's ``EntityData`` surface -- but it
is also the hazard: a state-dependent read that falls through returns a
stale-but-plausible number, and nothing raises. The guard is
``tests/test_imagination_env.py``, which binds this object to a *recorded* state
whose reward and observations are known while the live environment sits at a
different state, so a missed override shows up as a wrong number rather than as a
missing attribute.

The surface below is the union of what the registered terms read, taken from
``pose_reach_terms.build_pose_reach_rewards`` / ``build_pose_reach_observations``
rather than guessed:

  =====================  =======================================================
  read                   where it comes from
  =====================  =======================================================
  ``robot.data``         predicted ``q``/``qd`` through differentiable FK
  ``sim.data.xpos``      the object's world pose, scattered into per-env rows
  ``sim.data.cvel``      its world velocity, in ``compute_velocity_from_cvel`` form
  ``scene[*]``           contact sensors, synthesised from the predicted channels
  ``action_manager``     the action model's raw/processed history
  ``command_manager``    the command model's goal and counters
  ``curriculum_manager`` Python floats, refreshed per policy update
  ``sim.model``, ``scene.env_origins``, ``robot.indexing``
                         delegated: the compiled model and the origin table
  =====================  =======================================================

Two cadences are the task's, not this file's: the reward is computed at the
*pre-command-update* state, and the cage counter is advanced by the
``cage_escape`` reward term itself. Both are reproduced by calling the real
managers in the real order -- which is the whole point.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Any

import torch

from stella_reorientation.rl.world_model.rotations import (
  matrix_from_quat,
  quat_from_matrix,
)
from stella_reorientation.rl.world_model.state import (
  PhysicalState,
  StateLayout,
  palm_frame,
  to_world,
  unpack,
)

__all__ = ["ImaginationEnv"]


def _cage_term(env):
  """The class-based ``cage_escape`` reward term, or ``None`` if not registered.

  Found by identity of type rather than by name: the term's name is config, and
  a rename would silently leave the live episode's penalty counter being advanced
  by imagination.
  """
  from stella_reorientation.tasks.pose_reach.mdp.cage import CageEscapePenalty

  for term_cfg in env.reward_manager._class_term_cfgs:
    if isinstance(term_cfg.func, CageEscapePenalty):
      return term_cfg.func
  return None


class _SimData:
  """``sim.data``: the live arrays, with the held object's rows overwritten.

  Everything that reads the object goes through ``active_object``'s
  ``xpos[rows, body]`` / ``xquat`` / ``cvel`` / ``subtree_com`` gathers, so the
  predicted pose and velocity have to appear *there*: a separate getter would be
  a different code path from the one the real terms use, and running that one is
  the whole point.

  The non-object rows are copied once -- during an episode only the object is
  imagined, and the hand's own ``xpos`` rows are read by nothing registered.
  ``subtree_com`` is set equal to ``xpos`` for the object row, which makes
  ``compute_velocity_from_cvel``'s lever-arm term vanish and its output exactly
  the world velocity written here. ``subtree_com`` has no other reader for the
  object.
  """

  def __init__(self, owner: ImaginationEnv):
    self._owner = owner
    real = owner._real_sim.data
    self.xpos = real.xpos.detach().clone()
    self.xquat = real.xquat.detach().clone()
    self.cvel = real.cvel.detach().clone()
    self.subtree_com = real.subtree_com.detach().clone()

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._real_sim.data, name)


class _Sim:
  def __init__(self, owner: ImaginationEnv):
    self._owner = owner
    self.data = _SimData(owner)

  def forward(self) -> None:
    """A no-op: the predicted state is already the answer.

    The real command term calls this after writing ``qpos`` so its sampler sees
    the current object pose. There is no sampler here on that path, and leaving
    the live ``forward`` reachable would re-derive the simulated pose underneath
    the rollout.
    """

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._real_sim, name)


class _RobotData:
  """``robot.data`` for one imagined state; the rest is the live entity's."""

  def __init__(self, owner: ImaginationEnv):
    self._owner = owner

  @property
  def joint_pos(self) -> torch.Tensor:
    return self._owner._state.joint_pos

  @property
  def joint_vel(self) -> torch.Tensor:
    return self._owner._state.joint_vel

  @property
  def qfrc_actuator(self) -> torch.Tensor:
    """The actuator law's force, not the solver's -- see ``TorqueModel``."""
    return self._owner._torque

  @property
  def body_link_pose_w(self) -> torch.Tensor:
    return self._owner._body_pose_w

  @property
  def body_link_pos_w(self) -> torch.Tensor:
    return self._owner._body_pose_w[..., :3]

  @property
  def body_link_quat_w(self) -> torch.Tensor:
    return self._owner._body_pose_w[..., 3:]

  @property
  def root_link_pose_w(self) -> torch.Tensor:
    return self._owner.root_link_pose_w

  @property
  def root_link_quat_w(self) -> torch.Tensor:
    return self._owner.root_link_pose_w[:, 3:7]

  @property
  def site_pos_w(self) -> torch.Tensor:
    return self._owner._site_pos_w

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._robot.data, name)


class _Robot:
  def __init__(self, owner: ImaginationEnv):
    self._owner = owner
    self.data = _RobotData(owner)

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._robot, name)


class _SensorData:
  """A contact sensor's ``.data``, from the predicted contact channels.

  The eight recorded channels are the *reduced* quantities the consumers read --
  seven booleans and one already-normalised force -- so reconstruction is exact
  where it matters (``.any(-1)`` of the palm and distal sensors, the per-finger
  tips, and the norm of the palm force) and arbitrary only in the per-primary
  splits no consumer looks at.
  """

  def __init__(self, owner: ImaginationEnv, name: str):
    self._owner = owner
    self._name = name

  @property
  def found(self) -> torch.Tensor | None:
    width, has_found, _ = self._owner.sensor_shapes[self._name]
    if not has_found:
      return None
    return self._owner._found(self._name, width)

  @property
  def force(self) -> torch.Tensor | None:
    width, _, has_force = self._owner.sensor_shapes[self._name]
    if not has_force:
      return None
    return self._owner._force(width)

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._real_sensor(self._name).data, name)


class _Sensor:
  def __init__(self, owner: ImaginationEnv, name: str):
    self._owner = owner
    self._name = name
    self.cfg = owner._real_sensor(name).cfg
    self.data = _SensorData(owner, name)

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._real_sensor(self._name), name)


class _Scene(dict):
  """``env.scene``: the robot and the contact sensors, by name.

  A ``dict`` subclass because the consumers index (``scene["robot"]``) and
  iterate (``scene.sensors.items()``); everything else falls through to the live
  scene. ``device`` is served here because ``Scene`` has no such attribute, and
  the observation terms reach for it behind their noise guard.
  """

  def __init__(self, owner: ImaginationEnv):
    super().__init__()
    self._owner = owner
    self["robot"] = _Robot(owner)
    for name in owner.sensor_shapes:
      self[name] = _Sensor(owner, name)

  @property
  def device(self) -> torch.device:
    return self._owner.device

  @property
  def sensors(self) -> dict[str, _Sensor]:
    return {
      name: sensor
      for name, sensor in self.items()
      if name in self._owner.sensor_shapes
    }

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._real_scene, name)


class _ActionTerm:
  """``action_manager.get_term("joint_pos")`` as the observation terms read it."""

  def __init__(self, owner: ImaginationEnv, name: str):
    self._owner = owner
    self._name = name

  @property
  def processed_action(self) -> torch.Tensor:
    """The EMA target actually applied -- read off the model, not passed in."""
    return self._owner.action_model.prev_target

  @property
  def target_ids(self) -> torch.Tensor:
    return self._owner.action_model._target_ids

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._real_action_manager.get_term(self._name), name)


class _ActionManager:
  """The raw-action history the ``action_rate`` term differentiates.

  Kept here rather than in ``ActionModel`` because it is not part of the action
  pipeline: the real manager keeps ``action``/``prev_action``/``prev_prev_action``
  for the reward, and the reward is the only reader.
  """

  def __init__(self, owner: ImaginationEnv, width: int):
    self._owner = owner
    self._width = int(width)
    zero = torch.zeros(owner.num_envs, self._width, device=owner.device)
    self._history = [zero, zero.clone(), zero.clone()]

  @property
  def action(self) -> torch.Tensor:
    return self._history[0]

  @property
  def prev_action(self) -> torch.Tensor:
    return self._history[1]

  @property
  def prev_prev_action(self) -> torch.Tensor:
    return self._history[2]

  def push(self, action: torch.Tensor) -> None:
    """Advance the history, exactly like ``ActionManager.process_action``.

    Called once per imagined instant, by :meth:`ImaginationEnv.bind`. It shifts
    rather than sets, so the history it produces depends on the one it was seeded
    with -- see :meth:`ImaginationEnv.seed_from_env` for why that seed is one
    step behind the live head.
    """
    self._history = [action, self._history[0], self._history[1]]

  def get_term(self, name: str) -> _ActionTerm:
    return _ActionTerm(self._owner, name)

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._real_action_manager, name)


class _CommandTerm:
  """The command term as the reward and observation terms read it.

  The model's fields are served explicitly; everything else -- and there is a
  lot: goal limits, thresholds, ``cfg`` -- is delegated to the live term, because
  those are per-episode curriculum state that imagination does not simulate. The
  goal itself *is* imagined, so it comes from the model.
  """

  def __init__(self, owner: ImaginationEnv, name: str):
    self._owner = owner
    self._name = name

  @property
  def goal_pos(self) -> torch.Tensor:
    return self._owner._goal_pos

  @property
  def goal_quat(self) -> torch.Tensor:
    return self._owner._goal_quat

  @property
  def hold_counter(self) -> torch.Tensor:
    return self._owner.command_model.hold_counter

  @property
  def goal_reach_count(self) -> torch.Tensor:
    return self._owner.command_model.goal_reach_count

  @property
  def reward_window_timer(self) -> torch.Tensor:
    return self._owner.command_model.reward_window_timer

  @property
  def within_threshold(self) -> torch.Tensor:
    return self._owner.command_model.within_threshold

  @property
  def success_achieved(self) -> torch.Tensor:
    return self._owner.command_model.success_achieved

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._real_command_manager.get_term(self._name), name)


class _CommandManager:
  def __init__(self, owner: ImaginationEnv):
    self._owner = owner

  def get_term(self, name: str) -> _CommandTerm:
    return _CommandTerm(self._owner, name)

  def __getattr__(self, name: str) -> Any:
    return getattr(self._owner._real_command_manager, name)


class _CurriculumManager:
  """Curriculum scalars as **Python floats**, refreshed once per update.

  ``utils/curriculum.get_curriculum_value`` reads
  ``env.curriculum_manager._curriculum_state[name]`` and, finding a tensor,
  calls ``value.mean().item()`` -- a GPU sync per scaled term per step. Finding a
  float it returns it directly. The state is therefore copied as floats, on the
  one call per update where a sync is free; nothing is invented, so a term the
  live manager has not computed yet stays ``None`` and the reader's default
  applies, exactly as it would against the real manager.
  """

  def __init__(self, state: dict[str, Any] | None = None):
    self._curriculum_state: dict[str, Any] = dict(state or {})

  def refresh(self, manager) -> None:
    """Copy the live manager's scalars, in one host read per policy update."""
    state = getattr(manager, "_curriculum_state", {}) or {}
    self._curriculum_state = {
      name: _scalar(value) for name, value in state.items()
    }


def _scalar(value: Any) -> Any:
  """A curriculum state entry as a Python float, or ``None`` if not yet computed."""
  if value is None:
    return None
  if isinstance(value, torch.Tensor):
    return float(value.mean()) if value.numel() else None
  if isinstance(value, dict):
    first = next(iter(value.values()), None)
    return _scalar(first)
  return float(value)


class ImaginationEnv:
  """One imagined rollout's environment.

  Construct once per training run -- everything fixed here is the *task*, not the
  state -- then :meth:`bind` it to each predicted instant.
  """

  def __init__(
    self,
    env,
    *,
    task,
    action_model,
    command_model,
    kinematics,
    contact_layout,
    device: torch.device | str | None = None,
  ):
    self._real = env
    self._real_scene = env.scene
    self._real_sim = env.sim
    self._real_action_manager = env.action_manager
    self._real_command_manager = env.command_manager
    self._robot = env.scene["robot"]
    self.task = task
    self.action_model = action_model
    self.command_model = command_model
    self.kinematics = kinematics
    self.contact_layout = contact_layout
    self.num_envs = int(env.num_envs)
    self.device = torch.device(device or env.device)
    self.step_dt = float(env.step_dt)
    self.physics_dt = float(env.physics_dt)
    self.max_episode_length = int(env.max_episode_length)
    self.episode_length_buf = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )
    self._layout = StateLayout(num_joints=int(task.num_joints))
    self._state: PhysicalState | None = None
    self._torque: torch.Tensor | None = None
    self._body_pose_w: torch.Tensor | None = None
    self._site_pos_w: torch.Tensor | None = None
    # The goal is authored in the *palm* frame and re-expressed into the world
    # every step by the command term itself (``_express_goal_in_world``, called
    # from ``_update_command``). Both halves are kept here: the palm-frame copy is
    # what survives a moving palm, and the world copy is what the reward reads.
    self._goal_pos_palm: torch.Tensor | None = None
    self._goal_quat_palm: torch.Tensor | None = None
    self._goal_pos: torch.Tensor | None = None
    self._goal_quat: torch.Tensor | None = None
    self._contact: torch.Tensor | None = None
    self._cage_counter: torch.Tensor | None = None
    # The observation history window the imagined rollout accumulates in. It is
    # this object's own, seeded from the live env, and never the live one: see
    # :meth:`seed_from_env` and :meth:`use`.
    self._obs_history: dict[str, Any] | None = None
    self._obs_buffer: dict[str, Any] | None = None

    # A fixed base does not move during an episode -- but a reset re-draws its
    # pitch (``RESET_PITCH_RANGE``), so the root's world pose is per-episode
    # state rather than a property of the environment: captured here for the
    # first episode and re-read by every ``seed_from_env``.
    self.root_link_pose_w = self._robot.data.root_link_pose_w.detach().clone()
    self._root_pos = self.root_link_pose_w[:, :3]
    self._root_rot = matrix_from_quat(self.root_link_pose_w[:, 3:7])
    # ``CageSpec.palm_body_id`` is an *entity-local* index, the same one
    # ``mdp/cage.py`` uses on ``robot.data.body_link_pose_w``.
    self._palm_body = int(task.cage.palm_body_id)
    self._object_body = self._object_body_ids(env)

    self.sensor_shapes = self._probe_sensors(env, contact_layout)
    self.scene = _Scene(self)
    self.sim = _Sim(self)
    self.action_manager = _ActionManager(self, int(task.action_dim))
    self.command_manager = _CommandManager(self)
    self.curriculum_manager = _CurriculumManager()

  # -- construction ----------------------------------------------------------

  @classmethod
  def from_env(cls, env, task, *, kinematics=None, contact_layout=None, **kw):
    """Probe the fixed pieces off a live env, and build the stateful models.

    ``env`` must already have been reset *and stepped*: contact sensors have no
    buffers before their first update, and the shapes needed here are the ones
    the compiled model actually has.
    """
    from stella_reorientation.rl.world_model.kinematics import HandKinematics
    from stella_reorientation.rl.world_model.sim_reader import probe_contact_layout
    from stella_reorientation.rl.world_model.task_model import (
      ActionModel,
      CommandModel,
    )

    if contact_layout is None:
      contact_layout = probe_contact_layout(env)
    if kinematics is None:
      # Site names, not the contact sensor's primary names: the two are
      # different lists (a sensor matches geoms on links, a site is where the
      # critic's fingertip feature reads).
      sites = tuple(n for n in env.scene["robot"].site_names if n.endswith("_tip"))
      if not sites:
        raise ValueError(
          "no '*_tip' sites on the robot; pass kinematics= explicitly, since "
          f"its sites are {list(env.scene['robot'].site_names)}"
        )
      kinematics = HandKinematics.from_env(env, sites)
    action_model = ActionModel(task.action, env.num_envs, device=env.device)
    action_model.bind_episode(float(env.step_dt))
    command_model = CommandModel(task.command, env.num_envs, device=env.device)
    return cls(
      env,
      task=task,
      action_model=action_model,
      command_model=command_model,
      kinematics=kinematics,
      contact_layout=contact_layout,
      **kw,
    )

  @staticmethod
  def _probe_sensors(env, layout) -> dict[str, tuple[int, bool, bool]]:
    """The four contact sensors the terms read -> ``(width, has_found, has_force)``.

    Only these four: the scene also carries one child sensor per resolved
    primary, and those have no buffers of their own -- they exist so the parent's
    slots can be inspected, and no reward or observation term reads them. Every
    other name delegates to the live scene rather than being reconstructed.

    The width comes from the live buffers rather than the config, because it is
    how many primaries survived name resolution -- a fact about the compiled
    model that the config does not state.
    """
    names = (layout.tip_sensor, layout.palm_sensor, layout.distal_sensor, layout.force_sensor)
    out = {}
    for name in names:
      sensor = env.scene.sensors[name]
      found = getattr(sensor.data, "found", None)
      force = getattr(sensor.data, "force", None)
      if found is None and force is None:
        raise RuntimeError(
          f"sensor {name!r} has no buffers yet; step the environment once "
          "before building the imagination env"
        )
      width = found.shape[-1] if found is not None else force.shape[-2]
      out[name] = (int(width), found is not None, force is not None)
    return out

  @staticmethod
  def _object_body_ids(env) -> torch.Tensor:
    """``(num_envs,)`` model-global body id of each env's held object."""
    from stella_reorientation.tasks.pose_reach import mdp

    return mdp.active_body_id(env).long()

  # -- binding ---------------------------------------------------------------

  def bind(
    self,
    x: torch.Tensor,
    *,
    contact: torch.Tensor,
    torque: torch.Tensor | None = None,
    action: torch.Tensor | None = None,
    episode_length: torch.Tensor | None = None,
  ) -> None:
    """Point every state-dependent read at this predicted instant.

    ``action`` is the raw action this instant's reward reads, and binding it
    **advances** the history -- so bind once per instant, in order. A caller that
    binds the same instant twice reads a history that has shifted twice.

    The world-frame goal is re-expressed here rather than held fixed: the goal is
    authored against the palm, so a predicted wrist pose carries it along, exactly
    as ``_express_goal_in_world`` does on every real step. A world goal pinned at
    seed time would hold still while the object it is measured against rotated
    away from it, and the error is a rigid rotation of the whole target -- large,
    smooth, and indistinguishable from a world model that cannot turn the object.
    """
    if x.shape[-1] != self._layout.dim:
      raise ValueError(
        f"state has {x.shape[-1]} numbers, the layout expects {self._layout.dim}"
      )
    state = unpack(self._layout, x.to(self.device))
    kin = self.kinematics.forward(state.joint_pos, state.joint_vel)
    world = self.kinematics.place(kin, self._root_pos, self._root_rot)
    self._state = state
    self._body_pose_w = torch.cat((world.pos, quat_from_matrix(world.rot)), -1)
    self._site_pos_w = self.kinematics.tips(world).pos
    self._write_object(state)
    self.set_control(action=action, torque=torque)
    self._express_goal()
    self.bind_contact(contact)
    if episode_length is not None:
      self.episode_length_buf = episode_length.to(self.device)

  def _express_goal(self) -> None:
    """The palm-frame goal in world coordinates, for the state just bound."""
    if self._goal_pos_palm is None or self._goal_quat_palm is None:
      return
    pos, quat, _, _ = to_world(
      self.palm_frame(),
      self._goal_pos_palm,
      matrix_from_quat(self._goal_quat_palm),
      torch.zeros_like(self._goal_pos_palm),
      torch.zeros_like(self._goal_pos_palm),
    )
    self._goal_pos = pos
    self._goal_quat = quat

  def set_control(
    self,
    *,
    action: torch.Tensor | None = None,
    torque: torch.Tensor | None = None,
  ) -> None:
    """Install this instant's control, for a caller that needs two phases.

    A rollout has a chicken-and-egg between the two halves of the control: the
    policy's observation is read from the bound state *before* the action is
    chosen, and the action is what produces the torque. So the state is bound
    first, the action is chosen, and the pair is installed here -- one push per
    instant, which is what ``action_rate`` needs (see :meth:`bind`).
    """
    if torque is not None:
      self._torque = torque
    if action is not None:
      self.action_manager.push(action.to(self.device))

  def _write_object(self, state: PhysicalState) -> None:
    """Scatter the predicted object pose and velocity into ``sim.data``."""
    palm = self.palm_frame()
    pos, quat, lin, ang = to_world(
      palm, state.obj_pos, state.obj_rot, state.obj_lin_vel, state.obj_ang_vel
    )
    rows = torch.arange(self.num_envs, device=self.device)
    body = self._object_body
    data = self.sim.data
    # Detached first, because these four are *persistent* buffers and the write
    # below is in place. Writing a predicted pose into a tensor that still hangs
    # off the previous instant's graph makes this instant a child of it: the
    # reward at step j would carry a dependency on x_{j-1} that does not exist,
    # and -- the reason this was found -- a second rollout's backward reaches
    # tensors the first rollout's backward has already freed ("Trying to
    # backward through the graph a second time"). Only the object row is ever
    # written, so dropping the whole buffer's gradient history loses nothing.
    data.xpos = data.xpos.detach()
    data.xquat = data.xquat.detach()
    data.subtree_com = data.subtree_com.detach()
    data.cvel = data.cvel.detach()
    data.xpos[rows, body] = pos
    data.xquat[rows, body] = quat
    # Equal to ``xpos`` so the lever-arm term of ``compute_velocity_from_cvel``
    # is zero and the linear-velocity accessor returns ``cvel[..., 3:6]``.
    data.subtree_com[rows, body] = pos
    data.cvel[rows, body, 0:3] = ang
    data.cvel[rows, body, 3:6] = lin

  @property
  def state(self) -> PhysicalState:
    """The physical state this object is bound to."""
    if self._state is None:
      raise RuntimeError("a state read before bind()")
    return self._state

  @property
  def goal_pos(self) -> torch.Tensor:
    if self._goal_pos is None:
      raise RuntimeError("a goal read before bind() or seed_from_env()")
    return self._goal_pos

  @property
  def goal_quat(self) -> torch.Tensor:
    if self._goal_quat is None:
      raise RuntimeError("a goal read before bind() or seed_from_env()")
    return self._goal_quat

  @property
  def layout(self) -> StateLayout:
    """The state layout, so a caller can decode ``x`` without reaching inside."""
    return self._layout

  def cage_counter(self) -> torch.Tensor | None:
    """The cage penalty counter as the reward term is holding it right now.

    Read off the term rather than from :mod:`task_model`'s ``CageModel``: the
    ``cage_escape`` reward advances this counter while it computes, so it is the
    counter the termination will read on this very step, and a parallel copy
    would be the thing that drifts.
    """
    term = _cage_term(self._real)
    if term is None:
      return None
    counter = term._penalty_counter
    return None if counter is None else counter

  def palm_frame(self):
    """The palm's world pose: the frame the state's object blocks are expressed in."""
    pose = self._body_pose_w[:, self._palm_body]
    return palm_frame(pose[:, :3], pose[:, 3:])

  # -- seeding from a live env -----------------------------------------------

  def seed_from_env(self, env) -> None:
    """Adopt the live env's per-episode state, so a step here matches a step there.

    Everything copied is a state machine the model reproduces but cannot observe:
    the action's EMA target and warmup pose, the raw-action history the
    ``action_rate`` term differentiates, the goal and its counters, the cage
    penalty counter and the episode length. Without this, an imagined step from
    the same ``x`` would use *this object's* zeros instead of the episode's
    values, and the difference would look like a world-model error.

    The tensors are cloned, not aliased: the model must be able to advance them
    without writing into the environment it is standing in for.
    """
    term = env.action_manager.get_term(self.task.action.term_name)
    self.action_model.prev_target = term.processed_action.detach().clone()
    self.action_model.warmup_target = term._warmup_target.detach().clone()
    # The raw-action history is seeded **verbatim**, because the first thing a
    # rollout pushes is *not* ``a_T`` -- the action the live head holds -- but
    # the new action the policy has yet to choose. Seeded verbatim, that push
    # lands on ``[a_{T+1}, a_T, a_{T-1}]``, exactly the triple the environment
    # would hold. Seeding "one step behind" instead (the right thing for a
    # caller that binds the *current* instant with ``a_T``, and what this code
    # used to do) skips ``a_T`` in the first push: ``[a_{T+1}, a_{T-1},
    # a_{T-2}]``. ``action_rate`` differentiates that history, so the reward is
    # plausible and wrong for the first two steps of every window.
    manager = env.action_manager
    self.action_manager._history = [
      manager.action.detach().clone(),
      manager.prev_action.detach().clone(),
      manager.prev_prev_action.detach().clone(),
    ]

    command = env.command_manager.get_term(self.task.command.term_name)
    # The *palm-frame* goal, not the world one: the world copy is re-derived from
    # whichever palm pose the rollout binds (see :meth:`_express_goal`), and
    # seeding the world copy would freeze the target in place.
    self._goal_pos_palm = command.goal_pos_palm.detach().clone()
    self._goal_quat_palm = command.goal_quat_palm.detach().clone()
    self._goal_pos = None
    self._goal_quat = None
    model = self.command_model
    model.hold_counter = command.hold_counter.detach().clone().float()
    model.goal_reach_count = command.goal_reach_count.detach().clone().float()
    model.reward_window_timer = command.reward_window_timer.detach().clone().float()
    model.within_threshold = command.within_threshold.detach().clone()
    model.success_achieved = command.success_achieved.detach().clone()
    self.episode_length_buf = env.episode_length_buf.detach().clone()

    # The root's world pose is drawn at reset, so it belongs to the episode and
    # not to this object. A fake built once and then seeded episode after
    # episode would otherwise keep the pitch of the episode it was constructed
    # in: every object position, the cage and the palm frame would be expressed
    # in a frame the hand no longer stands in, and nothing in the rollout would
    # say so.
    self.root_link_pose_w = self._robot.data.root_link_pose_w.detach().clone()
    self._root_pos = self.root_link_pose_w[:, :3]
    self._root_rot = matrix_from_quat(self.root_link_pose_w[:, 3:7])

    from stella_reorientation.tasks.pose_reach.mdp.cage import (
      read_cage_penalty_counter,
    )

    counter = read_cage_penalty_counter(env)
    self._cage_counter = (
      None if counter is None else counter.detach().clone().float()
    )

    # Captured here rather than when ``use`` is entered: the window belongs to
    # the instant being bound, and the live env is free to keep stepping between
    # the two. A deep copy taken at ``use`` would be a window from a *later*
    # state -- and for any env reset in between, a row of zeros.
    self._obs_history = copy.deepcopy(
      env.observation_manager._group_obs_term_history_buffer
    )
    self._obs_buffer = None

  # -- running the real managers on imagined state ---------------------------

  @contextmanager
  def use(self, env):
    """Point ``env``'s managers at this object; restore everything on exit.

    Three things are swapped, and the second and third are the ones that bite if
    forgotten:

    * ``_env`` on the reward and observation managers -- what makes the real
      terms read imagined state.
    * the ``cage_escape`` term's penalty counter. The term instance is the live
      env's, so running it here would advance the *real* episode's counter, and
      the corruption would only show up later as an episode that ends early.
    * the observation manager's history buffers and its output cache, in favour
      of this object's own. Appending to the live buffers would shift the live
      env's own observation window by one step per rollout; and copying the live
      buffers here, on entry, would install whatever window the live env has
      reached *now* rather than the one this rollout started from. The copies
      are made in :meth:`seed_from_env` and stay here between rollouts, so
      successive imagined steps accumulate an imagined window.

    Terminations are deliberately *not* run through the manager: ``nan_detection``
    reads ``sim.data``, which still holds the simulator's arrays. Termination in
    imagination is :class:`~...task_model.CageModel` and ``EpisodeModel``.
    """
    from stella_reorientation.tasks.pose_reach.mdp.cage import (
      _CAGE_COUNTER_ATTR,
      read_cage_penalty_counter,
    )

    managers = (env.reward_manager, env.observation_manager)
    originals = [manager._env for manager in managers]
    observation = env.observation_manager
    history = observation._group_obs_term_history_buffer
    cache = observation._obs_buffer
    rewards = env.reward_manager
    # All three are written **in place** by ``RewardManager.compute``
    # (``_reward_buf[:] = 0``, ``+= value``, ``_step_reward[:, i] = value``), so
    # after one worked rollout they are graph nodes. Imagining into them again
    # would make the second rollout's reward a child of the first one's graph,
    # and the actor's backward then reaches tensors the first backward freed
    # ("Trying to backward through the graph a second time"). Swapping them for
    # zeros bounds the graph to one rollout and leaves the live env's own
    # buffers -- which its logging reads -- untouched.
    episode_sums = rewards._episode_sums
    step_reward = rewards._step_reward
    reward_buf = rewards._reward_buf
    cage_term = _cage_term(env)
    cage_saved = None if cage_term is None else cage_term._penalty_counter
    live_counter = read_cage_penalty_counter(env)

    if self._obs_history is None:
      # No seed has been taken; fall back to the window as it stands, so an
      # unseeded rollout is still internally consistent.
      self._obs_history = copy.deepcopy(history)
    observation._group_obs_term_history_buffer = self._obs_history
    observation._obs_buffer = self._obs_buffer
    rewards._episode_sums = {
      name: torch.zeros_like(value) for name, value in episode_sums.items()
    }
    rewards._step_reward = torch.zeros_like(step_reward)
    rewards._reward_buf = torch.zeros_like(reward_buf)
    if cage_term is not None and self._cage_counter is not None:
      cage_term._penalty_counter = self._cage_counter
    for manager in managers:
      manager._env = self
    try:
      yield self
    finally:
      for manager, original in zip(managers, originals, strict=True):
        manager._env = original
      observation._group_obs_term_history_buffer = history
      self._obs_buffer = observation._obs_buffer
      observation._obs_buffer = cache
      rewards._episode_sums = episode_sums
      rewards._step_reward = step_reward
      rewards._reward_buf = reward_buf
      if cage_term is not None:
        if self._cage_counter is not None:
          self._cage_counter = cage_term._penalty_counter.detach().clone()
        cage_term._penalty_counter = cage_saved
        if live_counter is not None:
          setattr(env, _CAGE_COUNTER_ATTR, live_counter)

  # -- contact ---------------------------------------------------------------

  def bind_contact(self, contact: torch.Tensor) -> None:
    if contact.shape[-1] != self.contact_layout.width:
      raise ValueError(
        f"contact has {contact.shape[-1]} channels, the layout has "
        f"{self.contact_layout.width}"
      )
    self._contact = contact.to(self.device)

  def _channels(self) -> dict[str, torch.Tensor]:
    if self._contact is None:
      raise RuntimeError("a contact read before bind()")
    count = len(self.contact_layout.tip_names)
    return {
      "tips": self._contact[:, :count],
      "palm": self._contact[:, count : count + 1],
      "distal": self._contact[:, count + 1 : count + 2],
      "force": self._contact[:, count + 2 : count + 3],
    }

  def _found(self, name: str, width: int) -> torch.Tensor:
    channels = self._channels()
    layout = self.contact_layout
    if name == layout.tip_sensor:
      return channels["tips"]
    if name == layout.palm_sensor:
      # One channel for every primary: the head predicts "the palm touches", and
      # the consumers only ever take ``.any(-1)`` of it.
      return channels["palm"].expand(-1, width)
    if name == layout.distal_sensor:
      return channels["distal"].expand(-1, width)
    # A sensor the head does not read: "no contact" is the honest answer, rather
    # than the live environment's reading, which describes a different state.
    return torch.zeros((self.num_envs, width), device=self.device)

  def _force(self, width: int) -> torch.Tensor:
    """``(num_envs, width, 3)`` whose *summed* norm is the predicted force.

    ``palm_contact_penalty`` does ``norm(force, -1).sum(-1)`` over the slot axis,
    so the predicted total has to land on exactly one slot: spreading it would
    multiply it by the width, and that error is invisible -- a scalar of the
    right sign and the wrong scale. The model predicts
    ``min(|F| / F_ref, 1)``, the clamped number the reward consumes, so the
    round trip is the multiply below.
    """
    force = torch.zeros((self.num_envs, width, 3), device=self.device)
    force[:, 0, 0] = self._channels()["force"][:, 0] * self.contact_layout.force_ref_n
    return force

  # -- delegation ------------------------------------------------------------

  def _real_sensor(self, name: str):
    return self._real_scene.sensors[name]

  def __getattr__(self, name: str) -> Any:
    return getattr(self._real, name)

  def __repr__(self) -> str:  # pragma: no cover - debugging aid
    return f"ImaginationEnv(num_envs={self.num_envs}, bound={self._state is not None})"
