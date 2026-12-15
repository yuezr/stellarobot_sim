# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for ``mdp/active_object.py`` -- the only object accessor.

Two families of claim are pinned here.

**Mechanism.** Once the scene holds nine families and each env holds one, "the
object's pose" is a per-env quantity, and the accessor is the only thing that
knows how to resolve it. The failure it exists to prevent -- one env's read
returning another family's state -- is *silent*: the shapes line up, nothing
raises, and the policy trains on a mixture that no longer means anything. So
these tests use a two-family model with distinct state per family and assert each
env sees its own. One family would pass every one of them by accident.

**Equivalence with the entity reads it replaced.** The migration's whole
justification is that the accessor is a drop-in for
``scene["object"].data.root_link_*``. The tests below therefore compare it
against mjlab's *documented formulas* written out longhand from the source lines
(``mjlab/entity/data.py``), not against itself. The near-miss they guard is real:
``root_link_ang_vel_w`` is ``cvel[..., 0:3]``, and ``[..., 3:6]`` is the spelling
a reader would guess -- the mutation is asserted against explicitly.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from mjlab.entity.data import compute_velocity_from_cvel
from mjlab.utils.lab_api.math import quat_apply_inverse

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  SHAPE_FAMILIES,
  TRAINED_CUBE_FAMILY,
  family_of,
)
from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  active_body_id,
  active_default_root_state,
  active_q_adr,
  active_size_scale,
  active_v_adr,
  clear_active_root_velocity,
  family_entity,
  get_active_object_layout,
  invalidate_active_object_layout,
  present_families,
  read_active_root_ang_vel_w,
  read_active_root_lin_vel_w,
  read_active_root_pos_w,
  read_active_root_pose_w,
  read_active_root_quat_w,
  write_active_root_pose,
  write_active_root_velocity,
)
from stella_reorientation.tasks.pose_reach.tests.fakes import install_fake_objects

DEVICE = torch.device("cpu")

#: Two families, and deliberately not the trained one twice: a cube and a
#: cylinder differ in every registry field the layout resolves (entity name,
#: collision geom name), so a layout that collapsed them would be caught.
FAMILY_A = TRAINED_CUBE_FAMILY
FAMILY_B = "cyl_51"
NUM_ENVS = 4


def _mixed_env() -> SimpleNamespace:
  """A four-env env whose envs 0/2 hold family A and 1/3 hold family B."""
  sim = SimpleNamespace()
  install_fake_objects(
    sim, num_envs=NUM_ENVS, device=DEVICE, families=(FAMILY_A, FAMILY_B)
  )
  # ``shape_ids`` is registry-indexed: the *second* family's rows carry the
  # registry index of ``cyl_51``, not 1 -- which is what keeps a K=2 run and a
  # K=9 run addressing the same channel.
  a = SHAPE_FAMILIES.index(family_of(FAMILY_A))
  b = SHAPE_FAMILIES.index(family_of(FAMILY_B))
  scene = {
    family_of(FAMILY_A).entity_name: _default_state_asset(0.0),
    family_of(FAMILY_B).entity_name: _default_state_asset(10.0),
  }
  return SimpleNamespace(
    num_envs=NUM_ENVS,
    device=DEVICE,
    scene=scene,
    sim=sim,
    active_shape_ids=torch.tensor([a, b, a, b], dtype=torch.long),
  )


def _default_state_asset(offset: float) -> SimpleNamespace:
  """A stub entity whose ``default_root_state`` is recognisable per family."""
  state = torch.zeros((NUM_ENVS, 13))
  state[:, :3] = offset
  state[:, 3] = 1.0
  return SimpleNamespace(data=SimpleNamespace(default_root_state=state))


def other_v_adr(env) -> torch.Tensor:
  """(num_envs, 6) the ``qvel`` slots of a family each env is *not* holding.

  The point of a mixed-family test is as much about what is left alone as about
  what is written, and this is how to ask that question: ``qvel`` is one shared
  ``6*k`` vector, so "the other family's slots" is a real, addressable place that
  a wrong write -- or a clear that quietly zeroed everything -- would touch.
  """
  layout = get_active_object_layout(env)
  present = [i for i, p in enumerate(layout.present) if p]
  if len(present) < 2:
    raise ValueError("other_v_adr needs a scene with at least two families")
  swapped = torch.empty(env.num_envs, dtype=torch.long)
  for index in present:
    swapped[layout.shape_ids == index] = next(j for j in present if j != index)
  return layout.v_adr[swapped]


# ── the gather: each env reads its own family ──────────────────────────────


def test_each_env_reads_its_own_familys_state() -> None:
  """The bug the module exists to prevent, stated as a test.

  Every family's row is given a distinct value, so an accessor that read family 0
  for everyone -- or that indexed the per-family arrays by scene position instead
  of registry index -- returns values that belong to another env's object.
  """
  env = _mixed_env()
  sim = env.sim
  sim.data.xpos[:, 0] = torch.tensor((1.0, 0.0, 0.0))
  sim.data.xpos[:, 1] = torch.tensor((0.0, 2.0, 0.0))
  sim.data.xquat[:, 0] = torch.tensor((0.0, 1.0, 0.0, 0.0))
  sim.data.xquat[:, 1] = torch.tensor((0.0, 0.0, 1.0, 0.0))

  # Compare by *name*, not by index: the model's numbering is the fake's, but the
  # property under test is that env 0 and env 1 reach different bodies, and that
  # each reaches the one its family's registry entry names.
  bodies = active_body_id(env)
  assert bodies[0] != bodies[1], "both families resolved to one body"
  model = env.sim.mj_model
  for env_id, name in ((0, FAMILY_A), (1, FAMILY_B)):
    family = family_of(name)
    expect = f"{family.entity_name}/{family.body_name}"
    assert model.body(int(bodies[env_id])).name == expect

  pos = read_active_root_pos_w(env)
  assert torch.equal(pos[0], torch.tensor((1.0, 0.0, 0.0)))
  assert torch.equal(pos[1], torch.tensor((0.0, 2.0, 0.0)))
  assert torch.equal(pos[2], pos[0])
  assert torch.equal(pos[3], pos[1])

  quat = read_active_root_quat_w(env)
  assert torch.equal(quat[0], torch.tensor((0.0, 1.0, 0.0, 0.0)))
  assert torch.equal(quat[1], torch.tensor((0.0, 0.0, 1.0, 0.0)))
  assert torch.equal(read_active_root_pose_w(env)[:, :3], pos)


def test_size_scale_is_gathered_per_family() -> None:
  env = _mixed_env()
  scales = active_size_scale(env)
  assert scales[0] == pytest.approx(family_of(FAMILY_A).size_scale, abs=1e-6)
  assert scales[1] == pytest.approx(family_of(FAMILY_B).size_scale, abs=1e-6)
  # The two families really do differ, so the assertion above is not vacuous.
  assert family_of(FAMILY_A).size_scale != family_of(FAMILY_B).size_scale


# ── equivalence with the entity reads the accessor replaced ────────────────


def test_root_pos_and_quat_match_the_xpos_xquat_read() -> None:
  """``EntityData.root_link_pos_w``/``quat_w`` are plain ``xpos``/``xquat`` reads
  with no env-origin offset (``mjlab/entity/data.py:245``)."""
  env = _mixed_env()
  env.sim.data.xpos[:] = torch.arange(NUM_ENVS * 2 * 3, dtype=torch.float32).reshape(
    NUM_ENVS, 2, 3
  )
  env.sim.data.xquat[:] = torch.arange(
    NUM_ENVS * 2 * 4, dtype=torch.float32
  ).reshape(NUM_ENVS, 2, 4)

  body = active_body_id(env)
  rows = torch.arange(NUM_ENVS)
  assert torch.equal(read_active_root_pos_w(env), env.sim.data.xpos[rows, body])
  assert torch.equal(read_active_root_quat_w(env), env.sim.data.xquat[rows, body])


def test_ang_vel_is_cvel_0_3_not_3_6() -> None:
  """``root_link_ang_vel_w`` reads the *first* three of ``cvel``.

  ``cvel`` packs angular first and linear second, so ``[3:6]`` is the linear part
  -- a plausible-looking slice that would feed the policy a velocity in the wrong
  units on the wrong axis, silently.
  """
  env = _mixed_env()
  env.sim.data.cvel[:] = torch.arange(
    NUM_ENVS * 2 * 6, dtype=torch.float32
  ).reshape(NUM_ENVS, 2, 6)
  body = active_body_id(env)
  rows = torch.arange(NUM_ENVS)

  got = read_active_root_ang_vel_w(env)
  assert torch.equal(got, env.sim.data.cvel[rows, body, 0:3])
  assert not torch.equal(got, env.sim.data.cvel[rows, body, 3:6])


def test_lin_vel_matches_compute_velocity_from_cvel() -> None:
  """``root_link_lin_vel_w`` is not ``qvel``: it corrects the body-frame ``cvel``
  to the subtree COM (``mjlab/entity/data.py:252``)."""
  env = _mixed_env()
  env.sim.data.xpos[:] = torch.rand((NUM_ENVS, 2, 3))
  env.sim.data.subtree_com[:] = torch.rand((NUM_ENVS, 2, 3))
  env.sim.data.cvel[:] = torch.rand((NUM_ENVS, 2, 6))
  body = active_body_id(env)
  rows = torch.arange(NUM_ENVS)

  expect = compute_velocity_from_cvel(
    env.sim.data.xpos[rows, body],
    env.sim.data.subtree_com[rows, body],
    env.sim.data.cvel[rows, body],
  )[:, :3]
  assert torch.equal(read_active_root_lin_vel_w(env), expect)


# ── writes land at each family's own addresses ─────────────────────────────


def test_write_lands_only_in_each_envs_own_qpos_slots() -> None:
  """A write that used one family's ``free_joint_q_adr`` for the whole batch.

  That is exactly what ``EntityData.write_root_pose`` does -- it is bound to a
  single entity -- so on a mixed batch it would put every env's row into one
  family's slot and leave the other family's rows untouched. Shapes line up, so
  nothing raises.
  """
  env = _mixed_env()
  env.sim.data.qpos[:] = -1.0
  pose = torch.zeros((NUM_ENVS, 7))
  pose[:, 0] = torch.arange(NUM_ENVS, dtype=torch.float32)
  pose[:, 3] = 1.0

  write_active_root_pose(env, pose)

  q_adr = active_q_adr(env)
  rows = torch.arange(NUM_ENVS)
  assert torch.equal(env.sim.data.qpos[rows[:, None], q_adr], pose)

  # Every other family slot is untouched -- so no env's row landed in a family it
  # is not holding.
  layout = get_active_object_layout(env)
  for index in range(len(SHAPE_FAMILIES)):
    if not layout.present[index]:
      continue
    sel = layout.shape_ids != index
    if sel.any():
      assert torch.all(env.sim.data.qpos[sel][:, layout.q_adr[index]] == -1.0)


def test_write_velocity_converts_world_angular_to_body_frame() -> None:
  """mjlab stores a free joint's ``qvel`` angular part in the **body** frame
  while ``write_root_velocity`` takes world (``mjlab/entity/data.py:105``)."""
  env = _mixed_env()
  quat = torch.tensor((0.5, 0.5, 0.5, 0.5), dtype=torch.float32)
  rows = torch.arange(NUM_ENVS)
  env.sim.data.qpos[rows[:, None], active_q_adr(env)[:, 3:7]] = quat
  velocity = torch.zeros((NUM_ENVS, 6))
  velocity[:, :3] = torch.tensor((1.0, 2.0, 3.0))
  velocity[:, 3:] = torch.tensor((0.5, -0.25, 0.75))

  write_active_root_velocity(env, velocity)

  v_adr = active_v_adr(env)
  got = env.sim.data.qvel[rows[:, None], v_adr]
  assert torch.allclose(got[:, :3], velocity[:, :3])
  assert torch.allclose(
    got[:, 3:], quat_apply_inverse(quat.expand(NUM_ENVS, 4), velocity[:, 3:])
  )


def test_clear_velocity_zeroes_without_touching_the_pose() -> None:
  env = _mixed_env()
  env.sim.data.qpos[:] = 3.0
  env.sim.data.qvel[:] = 7.0

  clear_active_root_velocity(env)

  rows = torch.arange(NUM_ENVS)
  v_adr = active_v_adr(env)
  assert torch.all(env.sim.data.qvel[rows[:, None], v_adr] == 0.0)
  # ...and only the held family's slots: the other family's rows keep their
  # values, which is what "per-env" has to mean on a shared 6*k vector.
  assert torch.all(env.sim.data.qvel[rows[:, None], other_v_adr(env)] == 7.0)
  assert torch.all(env.sim.data.qpos == 3.0)


# ── the per-entity escape hatch ────────────────────────────────────────────


def test_default_root_state_is_assembled_per_family() -> None:
  """``default_root_state`` is a per-*entity* buffer, so it is the one thing the
  gather cannot serve; it is assembled family by family instead."""
  env = _mixed_env()
  got = active_default_root_state(env)
  assert got.shape == (NUM_ENVS, 13)
  # The stub's rows are ``[offset, 0, 0, 1, 0, ...]``: position followed by an
  # identity quaternion.
  assert torch.equal(got[0], torch.tensor((0.0, 0.0, 0.0, 1.0) + (0.0,) * 9))
  assert got[1, 0] == pytest.approx(10.0)  # family B's offset
  assert torch.equal(got[2], got[0])
  assert torch.equal(got[3], got[1])


def test_default_root_state_honours_an_env_id_subset() -> None:
  env = _mixed_env()
  ids = torch.tensor([3, 0], dtype=torch.long)
  got = active_default_root_state(env, ids)
  assert got.shape == (2, 13)
  assert got[0, 0] == pytest.approx(10.0)
  assert got[1, 0] == pytest.approx(0.0)


def test_present_families_and_family_entity_follow_the_scene() -> None:
  env = _mixed_env()
  names = [f.name for _, f in present_families(env)]
  assert names == [FAMILY_A, FAMILY_B]
  assert family_entity(env, SHAPE_FAMILIES.index(family_of(FAMILY_A))).data is not None
  # A family the scene does not contain is ``None``, not a made-up stand-in.
  absent = SHAPE_FAMILIES.index(family_of("nailong"))
  assert family_entity(env, absent) is None


# ── loud failures instead of guessed defaults ──────────────────────────────


def test_shape_id_naming_an_absent_family_raises() -> None:
  env = _mixed_env()
  env.active_shape_ids = torch.tensor([0, 1, 2, SHAPE_FAMILIES.index(family_of("nailong"))])
  invalidate_active_object_layout(env)
  with pytest.raises(KeyError, match="not in the scene"):
    read_active_root_pos_w(env)


def test_missing_active_shape_ids_raises_rather_than_assuming_family_zero() -> None:
  """The dangerous default: "everyone holds family 0" is a working scene.

  It would train on the wrong object with no error at all, so the accessor
  refuses to guess.
  """
  env = _mixed_env()
  del env.active_shape_ids
  invalidate_active_object_layout(env)
  with pytest.raises(AttributeError, match="active_shape_ids"):
    read_active_root_pos_w(env)


def test_shape_ids_of_the_wrong_length_raise() -> None:
  env = _mixed_env()
  env.active_shape_ids = torch.zeros(NUM_ENVS + 1, dtype=torch.long)
  invalidate_active_object_layout(env)
  with pytest.raises(ValueError, match="expected"):
    read_active_root_pos_w(env)


# ── the migrated terms still read the object ───────────────────────────────


class _RobotStub:
  """Just enough robot for the palm frame the tag-frame observations need."""

  def __init__(self, num_envs: int, device: torch.device) -> None:
    self._names = ["right_palm_link", "right_thumb_link_3"]
    pose = torch.zeros((num_envs, 2, 7), device=device)
    pose[:, :, 3] = 1.0
    self.data = SimpleNamespace(body_link_pose_w=pose)

  def find_bodies(self, pattern, preserve_order: bool = False):
    import re

    regex = re.compile(pattern[0] if isinstance(pattern, (tuple, list)) else pattern)
    ids = [i for i, n in enumerate(self._names) if regex.fullmatch(n)]
    return ids, [self._names[i] for i in ids]


def _term_env(num_envs: int) -> SimpleNamespace:
  env = _mixed_env()
  env.num_envs = num_envs
  env.scene = {"robot": _RobotStub(num_envs, DEVICE)}
  env.command_manager = SimpleNamespace(
    get_term=lambda _name: SimpleNamespace(goal_quat=_identity_quat(num_envs))
  )
  env.sim.data.xpos = torch.zeros((num_envs, 2, 3))
  env.sim.data.xquat = torch.zeros((num_envs, 2, 4))
  env.sim.data.xquat[:, :, 0] = 1.0
  env.sim.data.cvel = torch.zeros((num_envs, 2, 6))
  env.sim.data.subtree_com = torch.zeros((num_envs, 2, 3))
  # Everyone holds family A: this section is about the *values* the terms return,
  # not about the per-env routing the tests above cover.
  env.active_shape_ids = torch.full(
    (num_envs,), SHAPE_FAMILIES.index(family_of(FAMILY_A)), dtype=torch.long
  )
  invalidate_active_object_layout(env)
  return env


def _identity_quat(num_envs: int) -> torch.Tensor:
  q = torch.zeros(num_envs, 4, device=DEVICE)
  q[:, 0] = 1.0
  return q


def test_tag_frame_observations_track_the_live_object_state() -> None:
  """The two policy-facing object observations read the sim, not a stale source.

  Both are compared against their pre-migration formula evaluated on the object
  state, and the object is then moved. A term still reading the entity it used to
  -- or reading nothing at all -- returns the same value either way.
  """
  from stella_reorientation.tasks.pose_reach.mdp.observations import (
    cube_pos_in_tag,
    goal_rot_err_6d,
    root_ang_vel_w,
    root_lin_vel_w,
  )

  env = _term_env(NUM_ENVS)
  body = active_body_id(env)
  rows = torch.arange(NUM_ENVS)
  target = torch.tensor((0.11, -0.04, 0.07))
  env.sim.data.xpos[rows, body] = target
  env.sim.data.xquat[rows, body] = torch.tensor((0.5, 0.5, 0.5, 0.5))
  env.sim.data.cvel[rows, body] = torch.tensor(
    (0.3, -0.2, 0.1, 1.5, 2.5, -3.5)
  )

  # Put the palm somewhere off the origin, so a term that dropped the tag frame
  # entirely (and returned the world position) is distinguishable from one that
  # applied it.
  palm = torch.tensor((0.03, -0.02, 0.5))
  env.scene["robot"].data.body_link_pose_w[:, 0, :3] = palm
  tag_pos, tag_quat = _tag_frame(env)
  expect_pos = quat_apply_inverse(tag_quat, target - tag_pos)
  got_pos = cube_pos_in_tag(env)
  assert torch.allclose(got_pos, expect_pos.expand(NUM_ENVS, 3))
  assert not torch.allclose(got_pos, target.expand(NUM_ENVS, 3))

  # ``root_link_ang_vel_w`` is ``cvel[..., 0:3]`` -- angular first, and a term
  # that read the linear half would return (1.5, 2.5, -3.5) here instead.
  assert torch.allclose(
    root_ang_vel_w(env), torch.tensor((0.3, -0.2, 0.1)).expand(NUM_ENVS, 3)
  )
  assert root_lin_vel_w(env).shape == (NUM_ENVS, 3)

  err = goal_rot_err_6d(env, command_name="pose_reach_command")
  assert err.shape == (NUM_ENVS, 6)
  # The goal is identity, so the error is the cube's own rotation in tag frame:
  # turning the cube must move it, and the 6D slice must stay 6 wide.
  before = err.clone()
  env.sim.data.xquat[rows, body] = torch.tensor((0.0, 1.0, 0.0, 0.0))
  after = goal_rot_err_6d(env, command_name="pose_reach_command")
  assert after.shape == (NUM_ENVS, 6)
  assert not torch.allclose(after, before)


def _tag_frame(env):
  """The tag pose the observations derive from the palm, computed independently.

  ``_palm_pose_to_tag_pose`` is the term's own helper, so this is the transform
  rather than a second implementation of it -- what is under test is that the term
  feeds it the *object's* live world position, which is asserted against it.
  """
  from stella_reorientation.tasks.pose_reach.mdp.observations import (
    _palm_pose_to_tag_pose,
  )

  palm = env.scene["robot"].data.body_link_pose_w[:, 0]
  return _palm_pose_to_tag_pose(palm[:, :3], palm[:, 3:7])
