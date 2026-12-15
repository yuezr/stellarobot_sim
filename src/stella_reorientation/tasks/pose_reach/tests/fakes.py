# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

import re
from types import SimpleNamespace

import torch

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  TRAINED_CUBE_FAMILY,
  family_of,
  shape_ids_for,
)
from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  get_active_object_layout,
)


def _noop_forward() -> None:
  """Stand-in for ``Simulation.forward``; see :func:`install_fake_objects`."""


def install_fake_objects(
  sim,
  *,
  num_envs: int,
  device: torch.device,
  families: tuple[str, ...] = (TRAINED_CUBE_FAMILY,),
) -> None:
  """Attach the object half of ``sim`` that :mod:`...mdp.active_object` reads.

  The accessor resolves ``shape_id -> global body/geom/free-joint index`` from
  ``sim.mj_model`` and then gathers state out of ``sim.data``, so any fake env
  that exercises an object-facing term needs both. This installs exactly those
  and nothing else -- the names follow the registry's ``"<entity>/<name>"``
  convention, which is the contract the accessor depends on, so a fake that
  agreed with the accessor by coincidence rather than by naming would be no test
  at all.

  It also installs the no-op ``forward``. That one is not about the object: the
  command term forwards once before drawing a goal, because every world pose it
  reads (``body_link_pose_w``, the object's ``xpos``) is only refreshed by a
  forward and the reset events that place the grasp run earlier in
  ``_reset_idx``. Fakes write ``xpos`` directly and model no kinematics, so there
  is nothing to recompute -- the method exists so every fake sim keeps the shape
  a real one has. It lives here rather than on each fake because every fake sim
  in this suite is built by this function.

  Families the caller does not pass are simply **absent** from the fake model, so
  ``present`` is False for them, exactly as in a K=1 scene. Passing a ``shape_id``
  for one of those is then the error the accessor is supposed to raise.
  """
  fams = tuple(family_of(name) for name in families)
  state = getattr(sim, "data", None)
  if state is None:
    state = SimpleNamespace()
    sim.data = state

  # One body, one collision geom and one free joint per family, numbered in
  # family order. A free joint occupies 7 qpos / 6 qvel slots.
  bodies = [f"{f.entity_name}/{f.body_name}" for f in fams]
  geoms = [f"{f.entity_name}/{f.collision_geom_name}" for f in fams]
  joints = [f"{f.entity_name}/{f.free_joint_name}" for f in fams]
  sim.mj_model = SimpleNamespace(
    nbody=len(bodies),
    ngeom=len(geoms),
    njnt=len(joints),
    body=lambda i: SimpleNamespace(name=bodies[i]),
    geom=lambda i: SimpleNamespace(name=geoms[i]),
    joint=lambda i: SimpleNamespace(name=joints[i]),
    jnt_qposadr=torch.tensor([7 * i for i in range(len(fams))], dtype=torch.long),
    jnt_dofadr=torch.tensor([6 * i for i in range(len(fams))], dtype=torch.long),
    # Faked purely for *provenance*: the values are not the compiled radii (there
    # is no compiled geometry here), but they differ per family, so a test can
    # tell which family's radius was read rather than only that one was.
    geom_rbound=torch.tensor([0.01 * (i + 1) for i in range(len(fams))]),
  )

  k = len(fams)
  state.qpos = torch.zeros((num_envs, 7 * k), device=device)
  state.qvel = torch.zeros((num_envs, 6 * k), device=device)
  state.xpos = torch.zeros((num_envs, k, 3), device=device)
  state.xquat = torch.zeros((num_envs, k, 4), device=device)
  state.xquat[:, :, 0] = 1.0  # identity, so a quat comparison starts meaningful
  state.cvel = torch.zeros((num_envs, k, 6), device=device)
  state.subtree_com = torch.zeros((num_envs, k, 3), device=device)

  # See the docstring: the command term forwards once before drawing a goal.
  sim.forward = _noop_forward


#: The scene key the fake scene files its object under. Not a literal ``"object"``:
#: production stopped shipping one, so a test that still reached for it would be
#: exercising a scene shape that no longer exists.
FAKE_OBJECT_ENTITY: str = family_of(TRAINED_CUBE_FAMILY).entity_name


def fake_active_shape_ids(
  num_envs: int, families: tuple[str, ...] = (TRAINED_CUBE_FAMILY,)
) -> list[int]:
  """``env.active_shape_ids`` for a fake env holding ``families``."""
  return shape_ids_for(num_envs, families)


class FakeAsset:
  """A stand-in for an mjlab ``Entity``.

  ``fixed_base_mocap`` selects which family of entity this is, and the two
  families answer to *different* write APIs -- that is the whole reason the flag
  exists. GaiaPro is a fixed-base mocap body, so its pose goes to ``mocap_pos``/
  ``mocap_quat``; a floating-base entity (the cube) answers to the root-state
  writers. Asking a fixed-base entity to write a root pose raises in mjlab
  (``Cannot write root pose for fixed-base entity.``) and raises here too: a fake
  that quietly accepted both would let a reset that writes the wrong API pass
  its tests and then place every hand at the world origin in the real sim.
  """

  def __init__(
    self,
    *,
    num_envs: int,
    geom_offset: int,
    num_geoms: int = 3,
    body_offset: int,
    num_bodies: int = 2,
    joint_offset: int,
    num_joints: int = 4,
    device: torch.device,
    fixed_base_mocap: bool = False,
  ) -> None:
    self.device = device
    self.num_bodies = num_bodies
    self.is_fixed_base = bool(fixed_base_mocap)
    self.is_mocap = bool(fixed_base_mocap)
    self._joint_names = [f"finger_{joint_id}" for joint_id in range(min(num_joints, 2))]
    self._joint_names.extend(
      f"thumb_{joint_id}"
      for joint_id in range(max(0, num_joints - len(self._joint_names)))
    )
    self._geom_names = [f"geom_{geom_id}" for geom_id in range(num_geoms)]
    self._body_names = [f"body_{body_id}" for body_id in range(num_bodies)]
    self.indexing = SimpleNamespace(
      geom_ids=torch.arange(geom_offset, geom_offset + num_geoms, device=device),
      body_ids=torch.arange(body_offset, body_offset + num_bodies, device=device),
      joint_v_adr=torch.arange(joint_offset, joint_offset + num_joints, device=device),
      mocap_id=0 if fixed_base_mocap else None,
    )
    root_link_quat_w = torch.zeros((num_envs, 4), device=device)
    root_link_quat_w[:, 0] = 1.0
    default_root_state = torch.zeros((num_envs, 13), device=device)
    default_root_state[:, 3] = 1.0
    root_link_pose_w = torch.zeros((num_envs, 7), device=device)
    root_link_pose_w[:, 3] = 1.0
    # One mocap body per world, as in mjlab's ``Data``: (nworld, nmocap, 3|4).
    mocap_quat = torch.zeros((num_envs, 1, 4), device=device)
    mocap_quat[:, :, 0] = 1.0
    self.data = SimpleNamespace(
      default_root_state=default_root_state,
      mocap_pos=torch.zeros((num_envs, 1, 3), device=device),
      mocap_quat=mocap_quat,
      root_link_pos_w=torch.zeros((num_envs, 3), device=device),
      root_link_quat_w=root_link_quat_w,
      root_link_pose_w=root_link_pose_w,
      root_link_vel_w=torch.zeros((num_envs, 6), device=device),
      default_joint_pos=torch.zeros((num_envs, num_joints), device=device),
      default_joint_vel=torch.zeros((num_envs, num_joints), device=device),
      joint_pos=torch.zeros((num_envs, num_joints), device=device),
      joint_vel=torch.zeros((num_envs, num_joints), device=device),
      soft_joint_pos_limits=torch.stack(
        (
          torch.full((num_envs, num_joints), -1.0, device=device),
          torch.full((num_envs, num_joints), 1.0, device=device),
        ),
        dim=-1,
      ),
      soft_joint_vel_limits=torch.full((num_envs, num_joints), 2.0, device=device),
      joint_vel_limits=torch.full((num_envs, num_joints), 2.5, device=device),
    )
    self.last_written_root_pose = None
    self.last_written_root_velocity = None
    self.last_written_mocap_pose = None
    self.last_written_joint_state = None

  def find_joints(self, joint_name: str) -> tuple[list[int], list[str]]:
    if not joint_name:
      return [], []
    pattern = re.compile(joint_name)
    matched = [
      (idx, name)
      for idx, name in enumerate(self._joint_names)
      if pattern.fullmatch(name)
    ]
    if not matched:
      return [], []
    joint_ids, names = zip(*matched, strict=False)
    return list(joint_ids), list(names)

  def find_joints_by_actuator_names(
    self, actuator_names: str | tuple[str, ...]
  ) -> tuple[list[int], list[str]]:
    """Resolve actuator patterns the way ``ActionTerm._find_targets`` does.

    The fake gives every joint its own actuator, named after the joint, so a
    pattern that matches all joints -- ``(".*",)``, what the action terms use --
    resolves to every joint in order. A narrower pattern is refused rather than
    quietly answered with the full list: a fake that returns all joints for
    ``("index_.*",)`` would let a wrong target selection pass a test.
    """
    patterns = (
      (actuator_names,) if isinstance(actuator_names, str) else tuple(actuator_names)
    )
    for pattern in patterns:
      regex = re.compile(pattern)
      if not all(regex.fullmatch(name) for name in self._joint_names):
        raise NotImplementedError(
          f"FakeAsset models one actuator per joint, so it can only resolve a "
          f"pattern matching every joint; got {pattern!r} against "
          f"{self._joint_names}."
        )
    return list(range(len(self._joint_names))), list(self._joint_names)

  def find_geoms(self, geom_name: str) -> tuple[list[int], list[str]]:
    if not geom_name:
      return [], []
    if geom_name in (".*palm_.*", ".*finger.*_col"):
      geom_ids = list(range(len(self._geom_names)))
      return geom_ids, [self._geom_names[idx] for idx in geom_ids]
    if geom_name == "cube" and self._geom_names:
      return [0], [self._geom_names[0]]
    pattern = re.compile(geom_name)
    matched = [
      (idx, name)
      for idx, name in enumerate(self._geom_names)
      if pattern.fullmatch(name)
    ]
    if not matched:
      return [], []
    geom_ids, names = zip(*matched, strict=False)
    return list(geom_ids), list(names)

  def find_bodies(self, body_name: str) -> tuple[list[int], list[str]]:
    if not body_name:
      return [], []
    if body_name == "cube" and self._body_names:
      return [0], [self._body_names[0]]
    pattern = re.compile(body_name)
    matched = [
      (idx, name)
      for idx, name in enumerate(self._body_names)
      if pattern.fullmatch(name)
    ]
    if not matched:
      return [], []
    body_ids, names = zip(*matched, strict=False)
    return list(body_ids), list(names)

  def write_root_link_pose_to_sim(
    self, pose: torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    if self.is_fixed_base:
      raise ValueError("Cannot write root pose for fixed-base entity.")
    env_ids = _normalize_env_ids(
      self.data.root_link_pose_w.shape[0], env_ids, self.device
    )
    self.data.root_link_pose_w[env_ids] = pose
    self.data.root_link_pos_w[env_ids] = pose[:, :3]
    self.data.root_link_quat_w[env_ids] = pose[:, 3:7]
    self.last_written_root_pose = (pose.clone(), env_ids.clone())  # type: ignore[union-attr]

  def write_root_link_velocity_to_sim(
    self, velocity: torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    if self.is_fixed_base:
      raise ValueError("Cannot write root velocity for fixed-base entity.")
    env_ids = _normalize_env_ids(
      self.data.root_link_vel_w.shape[0], env_ids, self.device
    )
    self.data.root_link_vel_w[env_ids] = velocity
    self.last_written_root_velocity = (velocity.clone(), env_ids.clone())  # type: ignore[union-attr]

  def write_mocap_pose_to_sim(
    self, pose: torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    """The fixed-base mocap path: pose lands in ``mocap_pos``/``mocap_quat``.

    The trailing singleton dimension is mjlab's, not a convenience here -- a mocap
    pose is indexed ``[world, mocap_body]`` and grading a row axis with fewer dims
    than the real thing is how a wrong-shape write would slip through.
    """
    if self.indexing.mocap_id is None:
      raise ValueError("Cannot write mocap pose for non-mocap entity.")
    env_ids = _normalize_env_ids(self.data.mocap_pos.shape[0], env_ids, self.device)
    # mjlab writes ``mocap_pos[env_ids, mocap_id] = pose[:, :3].unsqueeze(1)``,
    # over a warp-backed array whose ``vec3`` elements carry the trailing axis.
    # The same *state* lands either way; a plain tensor cannot reproduce that
    # subscript's dimension-keeping, so the fake writes the row instead.
    self.data.mocap_pos[env_ids] = pose[:, 0:3].unsqueeze(1)
    self.data.mocap_quat[env_ids] = pose[:, 3:7].unsqueeze(1)
    self.last_written_mocap_pose = (pose.clone(), env_ids.clone())  # type: ignore[union-attr]

  def write_joint_state_to_sim(
    self,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    env_ids: torch.Tensor | None = None,
  ) -> None:
    env_ids = _normalize_env_ids(
      self.data.default_joint_pos.shape[0], env_ids, self.device
    )
    self.data.joint_pos[env_ids] = joint_pos
    self.data.joint_vel[env_ids] = joint_vel
    self.last_written_joint_state = (
      joint_pos.clone(),
      joint_vel.clone(),
      env_ids.clone(),  # type: ignore[union-attr]
    )


class FakeScene(dict):
  def __init__(self, *, num_envs: int, device: torch.device) -> None:
    robot = FakeAsset(
      num_envs=num_envs,
      geom_offset=0,
      body_offset=0,
      joint_offset=0,
      device=device,
      # GaiaPro is a fixed-base mocap body, and the fake says so: a root-pose
      # write aimed at it raises here exactly as it does in the sim.
      fixed_base_mocap=True,
    )
    obj = FakeAsset(
      num_envs=num_envs,
      geom_offset=robot.indexing.geom_ids.numel(),
      body_offset=robot.indexing.body_ids.numel(),
      joint_offset=robot.indexing.joint_v_adr.numel(),
      num_geoms=1,
      num_bodies=1,
      num_joints=0,
      device=device,
    )
    super().__init__({"robot": robot, FAKE_OBJECT_ENTITY: obj})
    self.env_origins = torch.zeros((num_envs, 3), device=device)


def read_fake_object_pose(env, env_id: int | None = None) -> torch.Tensor:
  """The held object's ``[pos, quat]`` as the *sim* now holds it -- ``(7,)`` or
  ``(N, 7)``.

  Read out of ``sim.data.qpos`` at the family's own addresses rather than off a
  recorded write: the accessor writes qpos, so this is the thing under test. A
  fake that reported the last call it saw would pass even if the address were
  wrong.
  """
  layout = get_active_object_layout(env)
  q_adr = layout.q_adr[layout.shape_ids if env_id is None else layout.shape_ids[env_id]]
  qpos = env.sim.data.qpos
  if env_id is None:
    return qpos[torch.arange(qpos.shape[0], device=qpos.device)[:, None], q_adr]
  return qpos[env_id, q_adr]


class FakeSim:
  def __init__(self, *, num_envs: int, scene: FakeScene, device: torch.device) -> None:
    total_geoms = sum(asset.indexing.geom_ids.numel() for asset in scene.values())
    total_bodies = sum(asset.indexing.body_ids.numel() for asset in scene.values())
    total_joint_adrs = sum(
      asset.indexing.joint_v_adr.numel() for asset in scene.values()
    )
    self.per_world_default_fields: tuple[str, ...] = ("geom_friction",)
    self._default_fields = {
      "geom_friction": torch.ones((num_envs, total_geoms, 3), device=device),
      "geom_size": torch.full((total_geoms, 3), 0.05, device=device),
      "body_mass": torch.ones((total_bodies,), device=device),
      "body_inertia": torch.ones((total_bodies, 3), device=device),
      "geom_solref": torch.ones((total_geoms, 2), device=device),
      "geom_solimp": torch.ones((total_geoms, 3), device=device),
      "dof_damping": torch.ones((total_joint_adrs,), device=device),
      "dof_armature": torch.ones((total_joint_adrs,), device=device),
      "dof_frictionloss": torch.ones((total_joint_adrs,), device=device),
      "body_ipos": torch.zeros((total_bodies, 3), device=device),
    }
    self.model = SimpleNamespace(
      geom_friction=self._default_fields["geom_friction"].clone(),
      geom_size=self._default_fields["geom_size"]
      .unsqueeze(0)
      .repeat(num_envs, 1, 1)
      .clone(),
      geom_rbound=torch.ones((num_envs, total_geoms), device=device),
      geom_aabb=torch.zeros((num_envs, total_geoms, 6), device=device),
      body_mass=self._default_fields["body_mass"]
      .unsqueeze(0)
      .repeat(num_envs, 1)
      .clone(),
      body_inertia=self._default_fields["body_inertia"]
      .unsqueeze(0)
      .repeat(num_envs, 1, 1)
      .clone(),
      geom_solref=self._default_fields["geom_solref"]
      .unsqueeze(0)
      .repeat(num_envs, 1, 1)
      .clone(),
      geom_solimp=self._default_fields["geom_solimp"]
      .unsqueeze(0)
      .repeat(num_envs, 1, 1)
      .clone(),
      body_ipos=self._default_fields["body_ipos"]
      .unsqueeze(0)
      .repeat(num_envs, 1, 1)
      .clone(),
      dof_damping=self._default_fields["dof_damping"]
      .unsqueeze(0)
      .repeat(num_envs, 1)
      .clone(),
      dof_armature=self._default_fields["dof_armature"]
      .unsqueeze(0)
      .repeat(num_envs, 1)
      .clone(),
      dof_frictionloss=self._default_fields["dof_frictionloss"]
      .unsqueeze(0)
      .repeat(num_envs, 1)
      .clone(),
    )

    # The object half of the model/state, kept separate from the tensor fields
    # above: those describe the robot's DR surface, these describe the objects the
    # accessor resolves.
    install_fake_objects(sim=self, num_envs=num_envs, device=device)

  def get_default_field(self, field: str) -> torch.Tensor:
    return self._default_fields[field]


def make_fake_event_env(num_envs: int = 4, device: str = "cpu") -> SimpleNamespace:
  """Build a lightweight scaffold for pose_reach event-focused tests."""
  torch_device = torch.device(device)
  scene = FakeScene(num_envs=num_envs, device=torch_device)
  sim = FakeSim(num_envs=num_envs, scene=scene, device=torch_device)
  return SimpleNamespace(
    num_envs=num_envs,
    device=torch_device,
    scene=scene,
    sim=sim,
    active_shape_ids=fake_active_shape_ids(num_envs),
    episode_length_buf=torch.zeros(num_envs, dtype=torch.long, device=torch_device),
    step_dt=0.02,
    max_episode_length=500,
    common_step_counter=0,
    curriculum_manager=SimpleNamespace(_curriculum_state={}),
    termination_manager=SimpleNamespace(
      _term_dones={},
      terminated=torch.zeros(num_envs, dtype=torch.bool, device=torch_device),
    ),
  )


def make_command_manager(term) -> SimpleNamespace:
  """Wrap an object so it behaves like a CommandManager exposing one term."""
  return SimpleNamespace(get_term=lambda _name: term)


def _normalize_env_ids(
  num_envs: int,
  env_ids: torch.Tensor | None,
  device: torch.device,
) -> torch.Tensor:
  if env_ids is None:
    return torch.arange(num_envs, device=device)
  return env_ids.to(device=device, dtype=torch.long)
