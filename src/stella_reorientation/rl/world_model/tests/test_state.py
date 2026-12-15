# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the state vector and its SO(3) delta.

The state is the world model's entire notion of "where things are", so the
properties pinned here are the ones a wrong convention would still satisfy
plausibly: the ``integrate``/``difference`` pair must be an exact inverse (a
transposed rotation would still round-trip through *itself* only if both sides
were wrong), and the palm-frame conversion is checked against mjlab's own
quaternion helpers rather than against this module's matrix algebra.
"""

from __future__ import annotations

import pytest
import torch

from stella_reorientation.rl.world_model.rotations import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
  so3_exp,
  so3_log,
)
from stella_reorientation.rl.world_model.state import (
  PalmFrame,
  PhysicalState,
  StateLayout,
  difference,
  integrate,
  pack,
  palm_frame,
  to_palm,
  to_world,
  unpack,
)

_LAYOUT = StateLayout(num_joints=21)


def test_the_layout_is_sixty_and_fifty_four():
  """The widths the networks are built around, at this hand's joint count."""
  assert _LAYOUT.dim == 60
  assert _LAYOUT.delta_dim == 54
  # The five contiguous blocks must tile ``x`` with no gap and no overlap.
  blocks = [
    _LAYOUT.joint_pos,
    _LAYOUT.joint_vel,
    _LAYOUT.obj_pos,
    _LAYOUT.obj_rot,
    _LAYOUT.obj_lin_vel,
    _LAYOUT.obj_ang_vel,
  ]
  assert [b.start for b in blocks] == [0, 21, 42, 45, 54, 57]
  assert [b.stop for b in blocks] == [21, 42, 45, 54, 57, 60]


def _random_state(batch: int = 16, seed: int = 0) -> torch.Tensor:
  gen = torch.Generator().manual_seed(seed)
  axis = torch.nn.functional.normalize(torch.randn(batch, 3, generator=gen), dim=-1)
  angle = torch.rand(batch, 1, generator=gen) * 3.0
  rot = so3_exp(axis * angle)
  return pack(
    _LAYOUT,
    PhysicalState(
      joint_pos=torch.randn(batch, 21, generator=gen),
      joint_vel=torch.randn(batch, 21, generator=gen),
      obj_pos=torch.randn(batch, 3, generator=gen),
      obj_rot=rot,
      obj_lin_vel=torch.randn(batch, 3, generator=gen),
      obj_ang_vel=torch.randn(batch, 3, generator=gen),
    ),
  )


def test_pack_and_unpack_round_trip():
  x = _random_state()
  state = unpack(_LAYOUT, x)
  assert torch.equal(pack(_LAYOUT, state), x)
  assert state.obj_rot.shape == (16, 3, 3)
  # ``obj_rot`` is a rotation matrix, not 9 arbitrary numbers.
  eye = torch.eye(3).expand_as(state.obj_rot)
  assert torch.allclose(state.obj_rot.transpose(-1, -2) @ state.obj_rot, eye, atol=1e-5)


def test_integrate_and_difference_are_inverses():
  """Both directions, because each catches a different mistake.

  ``integrate(x, difference(x, t)) == t`` fails if the rotation delta is composed
  in the wrong frame; ``difference(x, integrate(x, d)) == d`` fails if the log is
  not the exact inverse of the exp on the poses actually visited.
  """
  x = _random_state(seed=0)
  target = _random_state(seed=1)
  delta = difference(_LAYOUT, x, target)
  assert delta.shape == (16, 54)
  assert torch.allclose(integrate(_LAYOUT, x, delta), target, atol=1e-5)

  d = torch.randn(16, 54, generator=torch.Generator().manual_seed(2)) * 0.1
  assert torch.allclose(difference(_LAYOUT, x, integrate(_LAYOUT, x, d)), d, atol=1e-5)


def test_a_zero_delta_leaves_the_state_alone():
  """``so3_exp(0)`` is the identity, and its gradient there is finite."""
  x = _random_state()
  x = x.clone().requires_grad_(True)
  moved = integrate(_LAYOUT, x, torch.zeros(16, 54))
  assert torch.allclose(moved, x.detach(), atol=0)
  moved.sum().backward()
  assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("scale", [1e-7, 1e-4, 1e-2, 1.0, 3.0])
def test_so3_exp_log_round_trip(scale):
  """Including the small-angle branch and the approach to a half turn."""
  gen = torch.Generator().manual_seed(7)
  axis = torch.nn.functional.normalize(torch.randn(64, 3, generator=gen), dim=-1)
  rotvec = axis * (torch.rand(64, 1, generator=gen) * scale)
  assert torch.allclose(so3_log(so3_exp(rotvec)), rotvec, atol=1e-5)


@pytest.mark.parametrize("angle", [0.0, torch.pi])
def test_the_so3_log_gradient_is_finite_where_the_angle_saturates(angle):
  """At the identity and at a half turn, ``sin(theta)`` vanishes -- the log must
  still have a finite derivative there.

  ``acos`` is infinitely steep at both ends and ``torch.where`` does not mask
  it, so the naive implementation returns a finite value and a NaN gradient.
  A world model trained to predict *small* corrections lands on the identity
  constantly, so this is the common case rather than a corner.
  """
  axis = torch.tensor([0.0, 0.0, 1.0])
  rot = so3_exp(axis * angle).clone().requires_grad_(True)
  assert torch.isfinite(so3_log(rot)).all()
  so3_log(rot).sum().backward()
  assert torch.isfinite(rot.grad).all()


def test_so3_log_handles_a_half_turn():
  """``sin(theta) -> 0`` at pi: the axis must come from ``R + I`` instead."""
  axes = torch.eye(3)
  rotvec = torch.cat((axes, -axes), 0) * torch.pi
  rot = so3_exp(rotvec)
  recovered = so3_exp(so3_log(rot))
  assert torch.allclose(recovered, rot, atol=1e-4)


@pytest.mark.slow
def test_the_palm_frame_matches_mjlab_quaternions(palm_env):
  """``to_palm`` against the quaternion algebra the task's own code uses.

  An independent path: ``quat_apply_inverse`` and a quaternion product, versus
  this module's matrix transposes. A transposed palm rotation passes every
  round-trip test above and fails this one.
  """
  from stella_reorientation.tasks.pose_reach import mdp

  env, palm_body_id = palm_env
  pose = env.scene["robot"].data.body_link_pose_w[:, palm_body_id]
  frame = palm_frame(pose[:, :3], pose[:, 3:7])
  obj_qpos = env.sim.data.qpos.gather(1, mdp.active_q_adr(env).long())
  obj_qvel = env.sim.data.qvel.gather(1, mdp.active_v_adr(env).long())
  pos, rot, lin, ang = to_palm(
    frame, obj_qpos[:, :3], obj_qpos[:, 3:7], obj_qvel[:, :3], obj_qvel[:, 3:6]
  )

  expected_pos = quat_apply_inverse(pose[:, 3:7], obj_qpos[:, :3] - pose[:, :3])
  assert torch.allclose(pos, expected_pos, atol=1e-5)
  palm_quat = quat_conjugate(pose[:, 3:7])
  expected_rot = matrix_from_quat(quat_mul(palm_quat, obj_qpos[:, 3:7]))
  assert torch.allclose(rot, expected_rot, atol=1e-5)
  expected_lin = quat_apply_inverse(pose[:, 3:7], obj_qvel[:, :3])
  assert torch.allclose(lin, expected_lin, atol=1e-5)


@pytest.mark.slow
def test_to_world_inverts_to_palm(palm_env):
  """The round trip back to the world frame, including the quaternion."""
  from stella_reorientation.tasks.pose_reach import mdp

  env, palm_body_id = palm_env
  pose = env.scene["robot"].data.body_link_pose_w[:, palm_body_id]
  frame = palm_frame(pose[:, :3], pose[:, 3:7])
  obj_qpos = env.sim.data.qpos.gather(1, mdp.active_q_adr(env).long())
  obj_qvel = env.sim.data.qvel.gather(1, mdp.active_v_adr(env).long())
  palm = to_palm(
    frame, obj_qpos[:, :3], obj_qpos[:, 3:7], obj_qvel[:, :3], obj_qvel[:, 3:6]
  )
  pos_w, quat_w, lin_w, ang_w = to_world(frame, *palm)
  assert torch.allclose(pos_w, obj_qpos[:, :3], atol=1e-5)
  assert torch.allclose(lin_w, obj_qvel[:, :3], atol=1e-5)
  assert torch.allclose(ang_w, obj_qvel[:, 3:6], atol=1e-5)
  # ``q`` and ``-q`` are the same rotation; compare the matrices.
  assert torch.allclose(
    matrix_from_quat(quat_w), matrix_from_quat(obj_qpos[:, 3:7]), atol=1e-5
  )


def test_a_frame_shift_moves_the_state():
  """The same world state in two different palm frames is two different ``x``.

  This is why the context carries the palm attitude: the world model cannot
  infer the frame from ``x`` alone, and the task re-draws the pitch every
  episode.
  """
  obj_pos = torch.tensor([[0.0, 0.0, 0.1]])
  obj_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  zero = torch.zeros(1, 3)
  level = PalmFrame(pos=zero, rot=torch.eye(3).unsqueeze(0))
  pitched = palm_frame(
    zero, torch.tensor([[0.9238795, 0.0, -0.3826834, 0.0]])
  )
  a = to_palm(level, obj_pos, obj_quat, zero, zero)[0]
  b = to_palm(pitched, obj_pos, obj_quat, zero, zero)[0]
  assert not torch.allclose(a, b)


@pytest.fixture(scope="module")
def palm_env():
  """A small real env, reset once, plus the palm body id resolved from the task."""
  from stella_reorientation.rl.world_model.parity_oracle import (
    OracleConfig,
    build_env,
  )
  from stella_reorientation.rl.world_model.task_spec import probe_task_spec

  built = build_env(OracleConfig(num_envs=8, steps=1, seed=0))
  # ``ManagerBasedRlEnv.__init__`` does not reset, so ``qpos`` would still be
  # zero and every body pose the authored one -- and a zero quaternion has no
  # rotation matrix at all.
  built.reset(seed=0)
  try:
    yield built, probe_task_spec(built).cage.palm_body_id
  finally:
    built.close()
