# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The single place that reads or writes *the object an env is currently holding*.

pose_reach used to have exactly one object entity, keyed ``"object"``, and every
consumer reached for it by name: ``env.scene["object"].data.root_link_pos_w``, or
a ``SceneEntityCfg("object")`` default kwarg. That does not survive the
nine-family scene, where each env holds one of nine geometries and the other
eight are parked.

Two ways to adapt those consumers, and the choice matters:

  * Keep a ``"object"`` alias pointing at the *active* family. Every consumer then
    works unchanged -- and ``env.scene["object"]`` would have to mean something
    different per env, which mjlab's ``Scene`` cannot express (entities are
    scene-wide, not per-env).
  * One accessor that resolves ``shape_id -> body/geom/qpos address`` per env and
    does it as a **gather**, so it costs O(num_envs) rather than a Python loop
    over nine families.

This module is the second one, and it is deliberately the *only* module allowed
to name an object entity (``tests/test_no_direct_object_literal.py`` enforces
that). A consumer that still says ``"object"`` raises ``KeyError`` loudly instead
of silently reading family 0's state for every env.

**Indices are registry-indexed, not scene-indexed.** ``shape_ids`` holds indices
into ``SHAPE_NAMES`` (all nine families), while the layout only resolves the ones
the scene actually contains. So a run with one family and a run with nine address
the same channel the same way, and the BPS table rows stay in lockstep with
``shape_ids`` across the K=1 -> K=9 switch. An env whose ``shape_id`` names an
absent family is an error, not a fallback.

Velocity note: ``read_active_root_lin_vel_w`` is **not** ``qvel``. mjlab's
``root_link_lin_vel_w`` goes through ``compute_velocity_from_cvel``
(``mjlab/entity/data.py:20``), which corrects from the body frame to the subtree
COM; used as a critic observation, a different formula here would be a silently
different input rather than an error.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.entity.data import compute_velocity_from_cvel
from mjlab.utils.lab_api.math import quat_apply_inverse

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  NUM_SHAPES,
  SHAPE_FAMILIES,
  SHAPE_NAMES,
)

_LAYOUT_ATTR = "_active_object_layout"
_ABSENT = -1

#: The startup event that owns ``env.active_shape_ids``. Named here because the
#: layout has to be able to run it early -- see ``_publish_shape_ids``.
_SHAPE_SAMPLER_EVENT = "shape_sampler"


@dataclass(frozen=True, slots=True)
class ActiveObjectLayout:
  """Where each family's object lives in the compiled model.

  Per-family arrays are length ``NUM_SHAPES`` and indexed by ``shape_id``;
  entries for families the scene does not contain are ``-1``.
  """

  body_ids: torch.Tensor
  """(NUM_SHAPES,) global body index of each family's root body."""

  collision_geom_ids: torch.Tensor
  """(NUM_SHAPES,) global geom index of each family's collision geom -- the one
  the BPS descriptor is computed in the frame of, and the one ``dr.geom_size``
  addresses for the primitive families."""

  collision_radii: torch.Tensor
  """(NUM_SHAPES,) bounding-sphere radius of each family's collision geom.

  Read off the compiled model (``geom_rbound``, the sphere MuJoCo's own
  broadphase uses) rather than kept as a registry constant, which would be a
  second hand-maintained copy of the same number -- and one a size variant could
  silently keep. Absent families are 0.0; nothing gathers them (a ``shape_id``
  naming one is already an error)."""

  q_adr: torch.Tensor
  """(NUM_SHAPES, 7) absolute ``qpos`` addresses of each family's free joint."""

  v_adr: torch.Tensor
  """(NUM_SHAPES, 6) absolute ``qvel`` addresses of each family's free joint."""

  present: tuple[bool, ...]
  """(NUM_SHAPES,) which families the scene actually contains."""

  shape_ids: torch.Tensor
  """(num_envs,) registry index of the family each env holds."""

  @property
  def active_index(self) -> torch.Tensor:
    """(num_envs,) index into the per-family arrays -- == ``shape_ids``.

    Named separately because it reads better at the call sites that gather with
    it, and because it is the one thing that must stay in registry space.
    """
    return self.shape_ids

  def family_of(self, env_id: int) -> str:
    return SHAPE_NAMES[int(self.shape_ids[env_id])]


def _find(name_to_id: dict[str, int], name: str) -> int:
  return name_to_id.get(name, _ABSENT)


def _publish_shape_ids(env) -> torch.Tensor | None:
  """Run the ``shape_sampler`` startup event early; ``None`` if there is none.

  mjlab evaluates **every observation term once while constructing the
  observation manager**, to learn its width (``ObservationManager._prepare_terms``
  -- ``obs_dims = tuple(term_cfg.func(self._env, ...).shape)``), and
  ``load_managers()`` runs before the ``EventManager.apply(mode="startup")`` at
  the end of ``ManagerBasedRlEnv.__init__``. So an accessor reached from an
  observation term happens *before* the startup event publishes
  ``active_shape_ids`` -- without this, the task cannot be constructed at all.

  Running the event's own function (rather than re-deriving the assignment here)
  keeps ``families`` owned by the event cfg, and leaves the real startup pass
  idempotent: it recomputes the same ids and reassigns them.

  ``verbose`` is forced off because the genuine startup pass still happens and
  does the printing; two identical lines would read as two samplings.
  """
  events = getattr(getattr(env, "cfg", None), "events", None) or {}
  term_cfg = events.get(_SHAPE_SAMPLER_EVENT)
  if term_cfg is None or getattr(term_cfg, "mode", None) != "startup":
    return None
  params = dict(term_cfg.params)
  if "verbose" in params:
    params["verbose"] = False
  term_cfg.func(env, **params)
  return getattr(env, "active_shape_ids", None)


def _build_layout(env) -> ActiveObjectLayout:
  """Resolve the per-family addresses from the compiled model.

  Addresses come from the **model**, not from ``env.scene``: the model is the
  thing that actually has a body/joint/geom index, and reading it here means the
  layout cannot disagree with the sim about which slot a family occupies.
  """
  model = env.sim.mj_model
  body_by_name = {model.body(i).name: i for i in range(model.nbody)}
  joint_by_name = {model.joint(i).name: i for i in range(model.njnt)}
  geom_by_name = {model.geom(i).name: i for i in range(model.ngeom)}

  body_ids, geom_ids, q_adr, v_adr, present, radii = [], [], [], [], [], []
  for family in SHAPE_FAMILIES:
    prefix = family.entity_name
    bid = _find(body_by_name, f"{prefix}/{family.body_name}")
    gid = _find(geom_by_name, f"{prefix}/{family.collision_geom_name}")
    jid = _find(joint_by_name, f"{prefix}/{family.free_joint_name}")
    body_ids.append(bid)
    geom_ids.append(gid)
    radii.append(float(model.geom_rbound[gid]) if gid != _ABSENT else 0.0)
    present.append(bid != _ABSENT)
    if jid == _ABSENT:
      q_adr.append([0] * 7)
      v_adr.append([0] * 6)
    else:
      q = int(model.jnt_qposadr[jid])
      v = int(model.jnt_dofadr[jid])
      q_adr.append([q + k for k in range(7)])
      v_adr.append([v + k for k in range(6)])

  shape_ids = getattr(env, "active_shape_ids", None)
  if shape_ids is None:
    shape_ids = _publish_shape_ids(env)
  if shape_ids is None:
    raise AttributeError(
      "env.active_shape_ids is not set, and no `shape_sampler` startup event is "
      "registered to write it. Without it there is no way to know which family "
      "each env holds, and guessing (e.g. 'family 0 for everyone') would "
      "silently train on the wrong object."
    )
  shape_ids = torch.as_tensor(shape_ids, device=env.device, dtype=torch.long)
  if shape_ids.shape != (env.num_envs,):
    raise ValueError(
      f"active_shape_ids has shape {tuple(shape_ids.shape)}, expected "
      f"({env.num_envs},)"
    )

  layout = ActiveObjectLayout(
    body_ids=torch.tensor(body_ids, device=env.device, dtype=torch.long),
    collision_geom_ids=torch.tensor(geom_ids, device=env.device, dtype=torch.long),
    collision_radii=torch.tensor(radii, device=env.device, dtype=torch.float32),
    q_adr=torch.tensor(q_adr, device=env.device, dtype=torch.long),
    v_adr=torch.tensor(v_adr, device=env.device, dtype=torch.long),
    present=tuple(present),
    shape_ids=shape_ids,
  )

  # Fail here, once, rather than at every gather: a shape_id naming a family the
  # scene does not contain means the scene and the sampler disagree.
  used = sorted({int(s) for s in shape_ids})
  missing = [SHAPE_NAMES[s] for s in used if not layout.present[s]]
  if missing:
    present_names = [n for n, p in zip(SHAPE_NAMES, layout.present, strict=True) if p]
    raise KeyError(
      f"shape_ids reference families that are not in the scene: {missing}. "
      f"Present: {present_names}. The scene built by the env cfg and the "
      f"`families` list given to `shape_sampler` must agree."
    )
  return layout


def get_active_object_layout(env) -> ActiveObjectLayout:
  """Cached :class:`ActiveObjectLayout` for ``env``.

  Cached on the env because it is pure index bookkeeping that cannot change after
  the scene compiles, and every observation term wants it (lazily built on first
  use, like ``grasp_cache.get_grasp_cache_state``).
  """
  layout = getattr(env, _LAYOUT_ATTR, None)
  if layout is None:
    layout = _build_layout(env)
    setattr(env, _LAYOUT_ATTR, layout)
  return layout


def invalidate_active_object_layout(env) -> None:
  """Drop the cached layout (tests that swap the scene out from under an env)."""
  if hasattr(env, _LAYOUT_ATTR):
    delattr(env, _LAYOUT_ATTR)


def _gather(tensor: torch.Tensor, env) -> torch.Tensor:
  """``tensor[shape_id]`` per env -- one gather, O(num_envs)."""
  return tensor[get_active_object_layout(env).active_index]


def active_body_id(env) -> torch.Tensor:
  """(num_envs,) global body index of each env's held object."""
  return _gather(get_active_object_layout(env).body_ids, env)


def active_collision_geom_id(env) -> torch.Tensor:
  """(num_envs,) global geom index of each env's held object's collision geom."""
  return _gather(get_active_object_layout(env).collision_geom_ids, env)


def active_q_adr(env) -> torch.Tensor:
  """(num_envs, 7) absolute ``qpos`` addresses of each env's held object."""
  return _gather(get_active_object_layout(env).q_adr, env)


def active_v_adr(env) -> torch.Tensor:
  """(num_envs, 6) absolute ``qvel`` addresses of each env's held object."""
  return _gather(get_active_object_layout(env).v_adr, env)


def active_collision_radius(env) -> torch.Tensor:
  """(num_envs,) bounding-sphere radius of each env's held object.

  The radius of the sphere MuJoCo collides with (``geom_rbound``) -- what the goal
  sampler needs to keep the object clear of the hand base rather than just its
  centre. Read from the family's *primary* collision geom (``collision_geom_name``),
  so on an object that splits its collision mesh into several hulls -- the hammer
  is three pieces today -- this bounds one piece, not the object, and the sampler
  is correspondingly permissive. See ``positions_are_admissible``. Per env,
  because the nine families differ in size.
  """
  layout = get_active_object_layout(env)
  return layout.collision_radii[layout.active_index]


def active_size_scale(env) -> torch.Tensor:
  """(num_envs,) the size scale each env's family was built at.

  This is the *baked* scale, not the per-env DR jitter: the registry bakes a size
  into each family's spec, and ``dr.geom_size`` adds a small per-env multiplier on
  top for the primitive families.
  """
  scales = torch.tensor(
    [f.size_scale for f in SHAPE_FAMILIES], device=env.device, dtype=torch.float32
  )
  return scales[get_active_object_layout(env).active_index]


def family_entity(env, index: int):
  """The ``Entity`` family ``index``'s object belongs to, or ``None`` if absent.

  The escape hatch for the few terms that need more than a body/geom index and
  cannot be served by a gather, because what they read is a *per-entity* buffer:
  ``data.default_root_state`` and ``indexing.geom_ids`` are the two that exist
  today. They still do not name an entity literally -- the registry resolves it --
  so the "one place that knows object entity names" rule holds
  (``tests/test_no_direct_object_literal.py``).

  Callers are expected to loop: ``for index, family in present_families(env)``,
  then select the envs whose ``shape_id`` is ``index``. A caller that ignores the
  loop and uses family 0 for everyone is the bug this module exists to prevent.
  """
  try:
    return env.scene[SHAPE_FAMILIES[index].entity_name]
  except KeyError:
    return None


def present_families(env) -> list[tuple[int, object]]:
  """``[(registry_index, ShapeFamily), ...]`` for the families this scene built."""
  layout = get_active_object_layout(env)
  return [
    (i, f) for i, f in enumerate(SHAPE_FAMILIES) if layout.present[i]
  ]


def active_default_root_state(
  env, env_ids: torch.Tensor | None = None
) -> torch.Tensor:
  """``(len(env_ids), 13)`` authored default root state of each env's own object.

  Assembled family by family out of each entity's own ``default_root_state``
  rather than from one gather: that buffer is per-*entity*, so on a mixed-family
  batch there is no single tensor to index. Each family's rows are taken for the
  envs that hold it, which keeps whatever per-env variation the buffer has.

  Callers that then add ``env.scene.env_origins`` are adding it exactly once --
  mjlab's ``default_root_state`` carries no origin offset (see
  ``reset_object_orientation``, the main consumer).
  """
  ids = _rows(env) if env_ids is None else env_ids
  out = torch.zeros((len(ids), 13), device=env.device, dtype=torch.float32)
  if len(ids) == 0:
    return out
  active = get_active_object_layout(env).shape_ids[ids]
  for index, _family in present_families(env):
    sel = ids[active == index]
    if len(sel) == 0:
      continue
    out[active == index] = family_entity(env, index).data.default_root_state[sel]
  return out


def _rows(env) -> torch.Tensor:
  return torch.arange(env.num_envs, device=env.device, dtype=torch.long)


def read_active_root_pos_w(env) -> torch.Tensor:
  """(num_envs, 3) held object root position, world frame.

  Matches ``EntityData.root_link_pos_w`` exactly: a plain ``xpos`` read with no
  env-origin offset (``mjlab/entity/data.py:245``).
  """
  return env.sim.data.xpos[_rows(env), active_body_id(env)]


def read_active_root_quat_w(env) -> torch.Tensor:
  """(num_envs, 4) held object root orientation (wxyz), world frame."""
  return env.sim.data.xquat[_rows(env), active_body_id(env)]


def read_active_root_pose_w(env) -> torch.Tensor:
  """(num_envs, 7) held object root pose ``[pos, quat]``, world frame."""
  return torch.cat([read_active_root_pos_w(env), read_active_root_quat_w(env)], dim=-1)


def read_active_root_lin_vel_w(env) -> torch.Tensor:
  """(num_envs, 3) held object root linear velocity, world frame.

  ``compute_velocity_from_cvel`` rather than ``qvel``, to match
  ``EntityData.root_link_lin_vel_w`` (``mjlab/entity/data.py:252``).
  """
  ids = _rows(env)
  body = active_body_id(env)
  return compute_velocity_from_cvel(
    env.sim.data.xpos[ids, body],
    env.sim.data.subtree_com[ids, body],
    env.sim.data.cvel[ids, body],
  )[:, :3]


def read_active_root_ang_vel_w(env) -> torch.Tensor:
  """(num_envs, 3) held object root angular velocity, world frame.

  Matches ``EntityData.root_link_ang_vel_w`` (``mjlab/entity/data.py:463``), which
  is ``cvel[..., 0:3]`` directly -- not the ``[3:6]`` slice.
  """
  return env.sim.data.cvel[_rows(env), active_body_id(env), 0:3]


def write_active_root_pose(
  env, pose: torch.Tensor, env_ids: torch.Tensor | None = None
) -> None:
  """Write held-object root poses, one row per env in ``env_ids``.

  The per-env address is what makes this different from
  ``EntityData.write_root_pose``: that one is bound to a single entity's
  ``free_joint_q_adr``, so calling it on a mixed-family scene would write every
  env's row into one family's slot -- silently, since the shapes still line up.
  """
  layout = get_active_object_layout(env)
  ids = _rows(env) if env_ids is None else env_ids
  adr = layout.q_adr[layout.active_index[ids]]  # (len(ids), 7)
  env.sim.data.qpos[ids[:, None], adr] = pose


def write_active_root_velocity(
  env, velocity: torch.Tensor, env_ids: torch.Tensor | None = None
) -> None:
  """Write held-object root velocities, converting world angular velocity to body.

  mjlab stores the angular part of a free joint's ``qvel`` in the **body** frame
  while ``write_root_velocity`` takes it in world; mirroring that conversion
  (``mjlab/entity/data.py:105``) keeps this callable interchangeable with it.
  """
  layout = get_active_object_layout(env)
  ids = _rows(env) if env_ids is None else env_ids
  q_adr = layout.q_adr[layout.active_index[ids]]
  v_adr = layout.v_adr[layout.active_index[ids]]
  quat_w = env.sim.data.qpos[ids[:, None], q_adr[:, 3:7]]
  ang_vel_b = quat_apply_inverse(quat_w, velocity[:, 3:])
  env.sim.data.qvel[ids[:, None], v_adr] = torch.cat(
    [velocity[:, :3], ang_vel_b], dim=-1
  )


def clear_active_root_velocity(
  env, env_ids: torch.Tensor | None = None
) -> None:
  """Zero the held object's velocities.

  Separate from :func:`write_active_root_velocity` because resets need exactly
  this and computing it as "write a zero vector" through the quaternion rotation
  is a needless round trip.
  """
  layout = get_active_object_layout(env)
  ids = _rows(env) if env_ids is None else env_ids
  adr = layout.v_adr[layout.active_index[ids]]
  env.sim.data.qvel[ids[:, None], adr] = 0.0


__all__ = [
  "ActiveObjectLayout",
  "NUM_SHAPES",
  "active_body_id",
  "active_collision_geom_id",
  "active_collision_radius",
  "active_default_root_state",
  "active_q_adr",
  "active_size_scale",
  "active_v_adr",
  "clear_active_root_velocity",
  "family_entity",
  "get_active_object_layout",
  "invalidate_active_object_layout",
  "present_families",
  "read_active_root_ang_vel_w",
  "read_active_root_lin_vel_w",
  "read_active_root_pos_w",
  "read_active_root_pose_w",
  "read_active_root_quat_w",
  "write_active_root_pose",
  "write_active_root_velocity",
]
