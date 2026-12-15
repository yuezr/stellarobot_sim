# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Everything the world model needs to know about the task, probed from the env.

A second copy of a constant is a second thing that can drift. Every number in
here is read off the live ``ManagerBasedRlEnv`` -- reward weights from
``reward_manager.get_term_cfg``, the command recursion from the command term's
own attributes, the action pipeline from the action term, the cage constants
from ``mdp/cage.py``'s defaults -- so editing the task config moves the world
model with it instead of leaving a stale literal behind.

The spec is *data*: frozen dataclasses of tensors and floats, no behavior, no
``mjlab`` import at module level (the probe imports the task package lazily, so
importing this module stays cheap for tests that only need the dataclasses).
``save``/``load`` write it as JSON so a recording run can be diffed against the
config it came from.

Two things this deliberately does **not** do:

  * It does not restate term *order*. ``reward_terms`` is the manager's own
    order, and that order is load-bearing -- ``cage_escape`` publishes the
    counter ``goal_completion`` reads, so ``reward/step_reward``'s column
    ``i`` is term ``i`` and nothing else.
  * It does not decide which terms matter. ``weights`` is recorded whole; the
    world model consumes whichever terms the config registers.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

SPEC_VERSION = 1


@dataclass(frozen=True)
class ActionSpec:
  """The action pipeline: ``default + a*scale``, soft limits, EMA, warmup hold.

  Mirrors ``JointPositionOffsetEMAAction.process_actions`` exactly; see
  ``task_model.ActionModel`` for the recurrence and its parity proof.
  """

  term_name: str
  joint_names: tuple[str, ...]
  target_joint_ids: tuple[int, ...]
  action_scale: torch.Tensor
  """``(1, num_targets)``. A scalar in the cfg, a tensor here, so a per-joint
  scale needs no code change."""
  ema_alpha: torch.Tensor
  """``(1, num_targets)`` -- per-joint lag (the real hand's calibration)."""
  warmup_time_s: float
  max_target_delta: float | torch.Tensor | None
  reset_reference: bool
  default_joint_pos: torch.Tensor
  lower_limits: torch.Tensor
  upper_limits: torch.Tensor

  @property
  def num_targets(self) -> int:
    return len(self.target_joint_ids)


@dataclass(frozen=True)
class CageSpec:
  """The AABB cage and its penalty counter.

  ``margin`` and ``z_upper_margin`` come from the reward term / module default,
  so the cage is exactly the one the reward pays on rather than a re-tuned copy.
  """

  term_name: str
  body_names: tuple[str, ...]
  body_ids: tuple[int, ...]
  palm_body_id: int
  margin: float
  z_upper_margin: float
  max_outside_steps: int
  counter_decay_rate: float
  counter_max: float


@dataclass(frozen=True)
class CommandSpec:
  """The goal state machine (``InHandPoseReachCommand._update_command``).

  ``ori_threshold``/``pos_threshold`` are what ``within_threshold`` is defined
  against; they are fixed constants of the task (10 deg / 10 mm), not stage
  limits, which is what makes success rates comparable across curriculum
  stages -- and what makes it legitimate to carry them in a spec that is
  independent of ``num_envs``.

  The per-env ``rot_limit``/``trans_limit`` are deliberately **absent**: they
  are curriculum state that changes mid-run, and they influence only goal
  *sampling*, which is exogenous to this model. A snapshot here would be a
  second copy of a live quantity.
  """

  term_name: str
  axes: tuple[str, ...]
  success_hold_steps: int
  goal_switch_delay: int
  goal_switch_timeout: float
  min_goal_interval: float
  ori_threshold: float
  pos_threshold: float


@dataclass(frozen=True)
class ActuatorSpec:
  """The XML ``<position>`` actuators, whose law produces ``qfrc_actuator``.

  ``actuator_force = gainprm[0]*ctrl + biasprm[0] + biasprm[1]*qpos
  + biasprm[2]*qvel``, clamped to ``forcerange`` and projected by ``gear``. The
  ``torque`` reward reads the projection, so reproducing ``qfrc_actuator`` is
  reproducing that reward term.

  The three coefficients are **not** here, because they are per env:
  ``pd_gains`` is a ``mode="startup"`` domain-randomisation event
  (``pose_reach_terms.py:719``), so ``kp``/``kd`` are drawn once per environment
  and never change within one. They arrive as :class:`ActuatorGains`, which in
  imagination is a slice of the world model's startup context -- the same data,
  in the same role. The bounds and the gear ratio are not randomised, so they
  belong to the task description and are checked env-invariant here.
  """

  actuator_ids: tuple[int, ...]
  force_min: torch.Tensor
  """``(1, num_actuators)``."""
  force_max: torch.Tensor
  ctrl_min: torch.Tensor
  ctrl_max: torch.Tensor
  gear: torch.Tensor
  bias0: torch.Tensor

  @property
  def num_actuators(self) -> int:
    return len(self.actuator_ids)


@dataclass(frozen=True)
class ActuatorGains:
  """The per-env actuator parameters the driver needs but the spec cannot hold.

  Two unrelated things live here, and both for the same reason -- they are drawn
  per environment by a ``startup`` event, so they are context rather than task:

  * ``gain0``/``bias1``/``bias2``, the affine coefficients of the force law;
  * ``encoder_bias``, which is not part of the law at all. It sits between the
    action term and the actuator: ``apply_actions`` writes
    ``ctrl = processed_action - encoder_bias`` (mjlab
    ``envs/mdp/actions/actions.py``), because the policy commands the *measured*
    joint angle and the simulator needs the true one. Omitting it leaves a
    per-``(env, joint)`` constant offset of ``gain0 * encoder_bias`` -- up to
    8.8e-3 N m on the parity recording, which no per-step average would flag.

  All four are ``(num_envs, num_actuators)`` after :meth:`from_startup`; a
  ``(1, num_actuators)`` row is broadcast, which is what a spec probed from a
  single-aperture recording wants.
  """

  gain0: torch.Tensor
  bias1: torch.Tensor
  bias2: torch.Tensor
  encoder_bias: torch.Tensor

  @property
  def kp(self) -> torch.Tensor:
    """Effective stiffness. Equal to ``-bias1`` for a position actuator."""
    return -self.bias1

  @property
  def kd(self) -> torch.Tensor:
    """Effective damping. Equal to ``-bias2``."""
    return -self.bias2

  @classmethod
  def from_startup(cls, startup: dict[str, torch.Tensor]) -> ActuatorGains:
    """Build from a recording's ``startup`` block (``parity_oracle``)."""
    return cls(
      gain0=startup["actuator/gain0"],
      bias1=startup["actuator/bias1"],
      bias2=startup["actuator/bias2"],
      encoder_bias=startup["actuator/encoder_bias"],
    )


@dataclass(frozen=True)
class EpisodeSpec:
  step_dt: float
  physics_dt: float
  decimation: int
  max_episode_length: int


@dataclass(frozen=True)
class TaskSpec:
  """A complete, serializable description of the MDP the WM has to imitate."""

  version: int
  episode: EpisodeSpec
  action: ActionSpec
  actuator: ActuatorSpec
  cage: CageSpec
  command: CommandSpec
  reward_terms: tuple[str, ...]
  reward_weights: tuple[float, ...]
  num_bodies: int
  num_joints: int
  action_dim: int
  observation_terms: dict[str, tuple[str, ...]]
  observation_dims: dict[str, tuple[int, ...]]
  contact_sensors: dict[str, dict[str, Any]]

  # -- serialization ---------------------------------------------------------

  def to_dict(self) -> dict[str, Any]:
    def encode(value: Any) -> Any:
      if isinstance(value, torch.Tensor):
        return {"__tensor__": value.detach().cpu().tolist()}
      if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
      if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
      return value

    return json.loads(json.dumps(encode(asdict(self))))

  def save(self, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))
    return path

  @classmethod
  def load(cls, path: str | Path) -> dict[str, Any]:
    """Return the JSON form. Round-trips tensor leaves back to tensors."""
    payload = json.loads(Path(path).read_text())

    def decode(value: Any) -> Any:
      if isinstance(value, dict):
        if set(value) == {"__tensor__"}:
          return torch.tensor(value["__tensor__"])
        return {key: decode(item) for key, item in value.items()}
      if isinstance(value, list):
        return [decode(item) for item in value]
      return value

    if payload.get("version") != SPEC_VERSION:
      raise ValueError(
        f"task spec version {payload.get('version')} != {SPEC_VERSION}; "
        "re-probe it with probe_task_spec()."
      )
    return decode(payload)


# -- probing -----------------------------------------------------------------


def _as_1xn(value: Any, num_targets: int) -> torch.Tensor:
  """Normalize a scalar-or-sequence cfg value to a ``(1, num_targets)`` tensor."""
  if isinstance(value, torch.Tensor):
    tensor = value.detach().float().cpu()
    return tensor.reshape(1, -1) if tensor.numel() > 1 else tensor.reshape(1, 1)
  if isinstance(value, (int, float)):
    return torch.full((1, num_targets), float(value))
  return torch.tensor(list(value), dtype=torch.float32).reshape(1, -1)


def _action_spec(env) -> ActionSpec:
  manager = env.action_manager
  terms = manager.active_terms
  if len(terms) != 1:
    raise ValueError(f"expected exactly one action term, found {list(terms)}")
  name = terms[0]
  term = manager.get_term(name)
  cfg = term.cfg
  num = int(term._target_ids.numel())
  max_delta = term._max_target_delta
  if isinstance(max_delta, torch.Tensor):
    max_delta = max_delta.detach().cpu()
  entity = term._entity
  # Row 0 only: ``default_joint_pos`` is the model's ``qpos0`` and the soft
  # limits are ``jnt_range``, neither of which domain randomisation touches, so
  # the value is env-invariant and the spec must not carry a ``num_envs`` axis
  # it would have to agree with the consuming rollout.
  return ActionSpec(
    term_name=name,
    joint_names=tuple(entity.joint_names[i] for i in term._target_ids),
    target_joint_ids=tuple(int(i) for i in term._target_ids.detach().cpu()),
    action_scale=_as_1xn(cfg.action_scale, num),
    ema_alpha=term._ema_alpha.detach().float().cpu().clone(),
    warmup_time_s=float(term._warmup_time_s),
    max_target_delta=max_delta,
    reset_reference=bool(cfg.reset_reference),
    default_joint_pos=term._default_joint_pos.detach().float().cpu()[0:1].clone(),
    lower_limits=term._lower_limits.detach().float().cpu()[0:1].clone(),
    upper_limits=term._upper_limits.detach().float().cpu()[0:1].clone(),
  )


def _cage_spec(env, term_name: str) -> CageSpec:
  from stella_reorientation.tasks.pose_reach.mdp import cage as cage_module

  cfg = env.reward_manager.get_term_cfg(term_name)
  params = cfg.params
  robot_cfg = params.get("robot_cfg")
  if robot_cfg is None:
    raise ValueError(
      f"{term_name} has no robot_cfg; the cage spec cannot be probed from it."
    )
  body_ids = tuple(
    int(i)
    for i in (
      robot_cfg.body_ids.detach().cpu()
      if isinstance(robot_cfg.body_ids, torch.Tensor)
      else robot_cfg.body_ids
    )
  )
  # ``CageEscapePenalty`` never passes ``max_count``, so the module default is
  # the live value; read it from the function rather than restating it.
  counter_max = inspect.signature(
    cage_module.update_cage_penalty_counter
  ).parameters["max_count"].default
  return CageSpec(
    term_name=term_name,
    body_names=tuple(robot_cfg.body_names or ()),
    body_ids=body_ids,
    palm_body_id=int(body_ids[0]),
    margin=float(params.get("margin", 0.01)),
    z_upper_margin=float(cage_module._CAGE_Z_UPPER_MARGIN),
    max_outside_steps=int(
      params.get("max_outside_steps", cage_module.CAGE_DROP_MAX_OUTSIDE_STEPS)
    ),
    counter_decay_rate=float(params.get("counter_decay_rate", 0.5)),
    counter_max=float(counter_max),
  )


def _constant(value: torch.Tensor, name: str) -> float:
  """Reduce a per-env tensor to a scalar, refusing to paper over a spread.

  ``ori_threshold_env``/``pos_threshold_env`` are the task's fixed success
  criterion, so they must be identical across envs; a spec that silently took
  ``[0]`` would hide it if a config change made them env-dependent.
  """
  flat = value.detach().float().cpu().flatten()
  if flat.numel() and not torch.allclose(flat, flat[0].expand_as(flat)):
    raise ValueError(
      f"{name} varies across envs ({flat.min():g}..{flat.max():g}); the spec "
      "can only carry a scalar, and a varying criterion means the task changed."
    )
  return float(flat[0]) if flat.numel() else float("nan")


def _command_spec(env, term_name: str) -> CommandSpec:
  from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import AXES

  term = env.command_manager.get_term(term_name)
  cfg = term.cfg
  return CommandSpec(
    term_name=term_name,
    axes=tuple(AXES),
    success_hold_steps=int(cfg.success_hold_steps),
    goal_switch_delay=int(cfg.goal_switch_delay),
    goal_switch_timeout=float(cfg.goal_switch_timeout),
    min_goal_interval=float(getattr(cfg, "min_goal_interval", 0.0)),
    ori_threshold=_constant(term.ori_threshold_env, "ori_threshold_env"),
    pos_threshold=_constant(term.pos_threshold_env, "pos_threshold_env"),
  )


def _actuator_spec(env) -> ActuatorSpec:
  """Bounds and gear from the expanded model; coefficients are per env.

  Read from ``env.sim.model`` -- the world-expanded view, shape
  ``(num_envs, num_actuators, ...)`` -- and not from ``env.sim.mj_model``, the
  single authored model. Both carry the same *bounds*, but only the expanded one
  carries the ``pd_gains`` draw, and reading the authored gains is how a torque
  model ends up tens of percent off while looking plausible.
  """
  robot = env.scene["robot"]
  ctrl_ids = robot.indexing.ctrl_ids.long()
  model = env.sim.model
  force = model.actuator_forcerange[:, ctrl_ids]
  ctrl = model.actuator_ctrlrange[:, ctrl_ids]

  def invariant(value: torch.Tensor, name: str) -> torch.Tensor:
    flat = value.detach().float().cpu().reshape(-1, value.shape[-1])
    if flat.shape[0] > 1 and not torch.equal(flat, flat[0:1].expand_as(flat)):
      raise ValueError(
        f"{name} varies across envs; it is part of the task description, so a "
        "per-env value means the task randomises something this spec cannot "
        "carry. Add it to ActuatorGains instead."
      )
    return flat[0:1].clone()

  return ActuatorSpec(
    actuator_ids=tuple(int(i) for i in ctrl_ids.detach().cpu()),
    force_min=invariant(force[..., 0], "forcerange[0]"),
    force_max=invariant(force[..., 1], "forcerange[1]"),
    ctrl_min=invariant(ctrl[..., 0], "ctrlrange[0]"),
    ctrl_max=invariant(ctrl[..., 1], "ctrlrange[1]"),
    gear=invariant(model.actuator_gear[:, ctrl_ids, 0], "gear"),
    bias0=invariant(model.actuator_biasprm[:, ctrl_ids, 0], "biasprm[0]"),
  )


def probe_encoder_bias(env) -> torch.Tensor:
  """``(num_envs, num_actuators)`` encoder bias, permuted into actuator order.

  Read from the action term rather than from ``data.encoder_bias`` directly,
  because the term is the thing that knows which bias belongs to which target:
  ``apply_actions`` subtracts ``encoder_bias[:, self._target_ids]`` from its
  processed target, and ``_target_ids`` is in *target* order. Actuator order is
  usually the same on this robot (all three id vectors are ``0..20``), but the
  action term's docstring already relies on the two orders being allowed to
  differ, so the permutation is applied rather than assumed away -- and a
  genuine mismatch raises here instead of silently shifting every joint's
  stiffness.
  """
  robot = env.scene["robot"]
  term = env.action_manager.get_term(env.action_manager.active_terms[0])
  target_ids = term._target_ids.long()
  ctrl_ids = robot.indexing.ctrl_ids.long()
  bias = robot.data.encoder_bias[:, target_ids].detach().float().cpu().clone()
  if torch.equal(target_ids, ctrl_ids):
    return bias
  if sorted(target_ids.tolist()) != sorted(ctrl_ids.tolist()):
    raise ValueError(
      "the action term's targets and the actuators are different sets, so the "
      "encoder bias cannot be reordered into actuator space; resolve the two "
      "indexing conventions here rather than guessing."
    )
  # Column k of the result is the bias of actuator ``ctrl_ids[k]``, found at
  # whatever position that id occupies in ``target_ids``.
  sorted_ids, sorted_positions = torch.sort(target_ids)
  positions = sorted_positions[torch.searchsorted(sorted_ids, ctrl_ids)]
  return bias[:, positions]


def probe_actuator_gains(env) -> ActuatorGains:
  """The per-env affine coefficients, one row per environment.

  Separate from :func:`probe_task_spec` because these are context, not task:
  they vary per env by design, so folding them into the (env-invariant) spec
  would be wrong, and the world model consumes them as input precisely because
  it must predict the same ``x`` differently under different gains.
  """
  robot = env.scene["robot"]
  ctrl_ids = robot.indexing.ctrl_ids.long()
  model = env.sim.model
  return ActuatorGains(
    gain0=model.actuator_gainprm[:, ctrl_ids, 0].detach().float().cpu().clone(),
    bias1=model.actuator_biasprm[:, ctrl_ids, 1].detach().float().cpu().clone(),
    bias2=model.actuator_biasprm[:, ctrl_ids, 2].detach().float().cpu().clone(),
    encoder_bias=probe_encoder_bias(env),
  )


def _contact_sensors(env) -> dict[str, dict[str, Any]]:
  """Sensor name -> {kind, reduce, shape, body/geom names}.

  ``ContactSensor`` and ``BuiltinSensor`` differ only in what ``.data`` holds,
  so the kind is recorded rather than inferred later.
  """
  out: dict[str, dict[str, Any]] = {}
  for name, sensor in env.scene.sensors.items():
    cfg = sensor.cfg
    entry: dict[str, Any] = {
      "kind": type(sensor).__name__,
      "cfg": type(cfg).__name__,
    }
    for attr in ("reduce", "num_slots", "track_air_time", "clip"):
      if hasattr(cfg, attr):
        value = getattr(cfg, attr)
        if isinstance(value, (int, float, bool, str)) or value is None:
          entry[attr] = value
    for attr in ("entity_cfg", "sensor_cfg"):
      entity_cfg = getattr(cfg, attr, None)
      if entity_cfg is None:
        continue
      if getattr(entity_cfg, "primary_name", None) is not None:
        entry["primary"] = entity_cfg.primary_name
      for key in ("body_names", "geom_names", "site_names"):
        value = getattr(entity_cfg, key, None)
        if value:
          entry[key] = tuple(value)
    out[name] = entry
  return out


def probe_task_spec(
  env,
  *,
  cage_term: str = "cage_escape",
  command_term: str = "pose_reach_command",
  observation_dims: dict[str, list[int]] | None = None,
) -> TaskSpec:
  """Read the whole spec off a live ``ManagerBasedRlEnv``.

  Observation term widths come from ``observation_manager._group_obs_term_dim``
  -- the per-term shapes mjlab builds by calling every term once on a throwaway
  env (``group_obs_dim`` is the *flattened* group shape and is deliberately not
  used). That is a side effect this module is happy to borrow but not to own:
  pass ``observation_dims`` to override it, e.g. from a recorded run.
  """
  reward_manager = env.reward_manager
  term_names = tuple(reward_manager.active_terms)
  weights = tuple(float(reward_manager.get_term_cfg(n).weight) for n in term_names)

  manager = env.observation_manager
  groups = manager.active_terms
  obs_names = {g: tuple(v) for g, v in groups.items()}
  if observation_dims is None:
    term_dims = manager._group_obs_term_dim
    # ``_group_obs_term_dim`` holds each term's shape *tuple* (mjlab drops the
    # leading batch axis, so a scalar term is ``()``). The width is the product,
    # not the tuple's length -- the two agree only for one-axis terms, and
    # ``numel()`` of a tensor built from a shape tuple is always 1.
    observation_dims = {
      group: [int(np.prod(dims)) for dims in term_dims[group]]
      for group in obs_names
    }
  obs_dims = {g: tuple(int(d) for d in dims) for g, dims in observation_dims.items()}
  missing = set(obs_names) - set(obs_dims)
  if missing:
    raise ValueError(f"observation_dims missing groups {sorted(missing)}")
  unexpected = set(obs_dims) - set(obs_names)
  if unexpected:
    raise ValueError(f"observation_dims has unknown groups {sorted(unexpected)}")
  for group, dims in obs_dims.items():
    if len(dims) != len(obs_names[group]):
      raise ValueError(
        f"group {group}: {len(dims)} dims for {len(obs_names[group])} terms"
      )

  robot = env.scene["robot"]
  return TaskSpec(
    version=SPEC_VERSION,
    episode=EpisodeSpec(
      step_dt=float(env.step_dt),
      physics_dt=float(env.physics_dt),
      decimation=int(env.cfg.decimation),
      max_episode_length=int(env.max_episode_length),
    ),
    action=_action_spec(env),
    actuator=_actuator_spec(env),
    cage=_cage_spec(env, cage_term),
    command=_command_spec(env, command_term),
    reward_terms=term_names,
    reward_weights=weights,
    num_bodies=len(robot.body_names),
    num_joints=len(robot.joint_names),
    action_dim=int(env.action_manager.total_action_dim),
    observation_terms=obs_names,
    observation_dims=obs_dims,
    contact_sensors=_contact_sensors(env),
  )
