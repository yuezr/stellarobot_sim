# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the differentiable forward kinematics.

The fast tests build a three-link chain by hand and compare against MuJoCo's own
``mj_kinematics`` on the same model -- an independent implementation of the same
arithmetic, so this catches a wrong anchor, a wrong composition order or a
sign error, all of which produce poses that look plausible.

Velocities are checked by differentiating the positions rather than against a
second analytic formula: ``lin_vel`` must be ``d pos / dq . qd``, and a
finite-difference check pins that without restating the recursion. It is the
only way to test a velocity that is defined as "the derivative of the thing next
to it".

The slow test runs the same comparison on the real hand, where the root is a
mocap body and the joint order comes from the entity's own indexing rather than
from the order the joints happen to appear in the model.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stella_reorientation.rl.world_model.kinematics import HandKinematics
from stella_reorientation.rl.world_model.rotations import matrix_from_quat, so3_log

_CHAIN = """
<mujoco>
  <worldbody>
    <body name="root" pos="0.1 0.2 0.3" quat="0.9 0.1 0.2 0.3">
      <body name="l1" pos="0.05 0 0.01" quat="0.98 0.1 0 0.05">
        <joint name="j1" type="hinge" axis="0 0 1" pos="0 0.02 0"/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <body name="l2" pos="0.04 0 0.01" quat="1 0 0.2 0">
          <joint name="j2" type="hinge" axis="1 0 0" pos="0 0 0.01"/>
          <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
          <body name="l3" pos="0.03 0 0">
            <joint name="j3" type="hinge" axis="0 1 0"/>
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <site name="tip" pos="0.02 0 0.01"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

#: Body ids in the authored model: worldbody is 0, then the chain in order.
_BODIES = (1, 2, 3, 4)
_JOINTS = (0, 1, 2)

_TIPS = (
  "right_thumb_tip",
  "right_index_tip",
  "right_middle_tip",
  "right_ring_tip",
  "right_little_tip",
)


def _chain():
  import mujoco

  model = mujoco.MjModel.from_xml_string(_CHAIN)
  data = mujoco.MjData(model)
  kin = HandKinematics(model, _BODIES, _JOINTS, (0,))
  return mujoco, model, data, kin


def _root_pose(model):
  return (
    torch.as_tensor(model.body_pos[_BODIES[0]], dtype=torch.float32),
    matrix_from_quat(torch.as_tensor(model.body_quat[_BODIES[0]], dtype=torch.float32)),
  )


def test_body_positions_match_mujoco():
  mujoco, model, data, kin = _chain()
  q = torch.tensor([[0.3, -0.5, 0.2], [1.1, 0.4, -0.9]])
  world = HandKinematics.place(kin.forward(q, torch.zeros_like(q)), *_root_pose(model))
  for row in range(q.shape[0]):
    data.qpos[:] = q[row].numpy()
    mujoco.mj_kinematics(model, data)
    for local, body in enumerate(_BODIES):
      expected = data.xpos[body]
      actual = world.pos[row, kin.body_position(local)].numpy()
      np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_body_orientations_match_mujoco():
  mujoco, model, data, kin = _chain()
  q = torch.tensor([[0.7, -1.2, 0.4]])
  world = HandKinematics.place(kin.forward(q, torch.zeros_like(q)), *_root_pose(model))
  data.qpos[:] = q[0].numpy()
  mujoco.mj_kinematics(model, data)
  for local, body in enumerate(_BODIES):
    expected = matrix_from_quat(
      torch.as_tensor(data.xquat[body].copy(), dtype=torch.float32)
    )
    actual = world.rot[0, kin.body_position(local)]
    assert torch.allclose(actual, expected, atol=1e-6), (
      f"body {body}: {actual.tolist()} vs {expected.tolist()}"
    )


def test_a_per_env_root_pose_places_each_row_on_its_own_root():
  """``place`` must accept a root pose per batch row, not only one for the batch.

  Imagination binds a whole batch of predicted states at once, so the root frame
  arrives as ``(B, 3, 3)``. The failure without the extra axis is an einsum that
  puts ``B`` and ``(B, L)`` in the same ellipsis slot and raises -- which is
  loud, but only at the call site that has a batch; the single-root tests above
  would stay green.
  """
  _, model, _, kin = _chain()
  q = torch.tensor([[0.3, -0.5, 0.2], [1.1, 0.4, -0.9]])
  root_pos, root_rot = _root_pose(model)
  batched_pos = torch.stack((root_pos, root_pos + 0.25))
  batched_rot = torch.stack((root_rot, root_rot @ matrix_from_quat(
    torch.tensor([0.9238795, 0.0, 0.3826834, 0.0])
  )))

  states = kin.forward(q, torch.zeros_like(q))
  together = HandKinematics.place(states, batched_pos, batched_rot)
  for row in range(q.shape[0]):
    alone = HandKinematics.place(
      states[row : row + 1], batched_pos[row], batched_rot[row]
    )
    torch.testing.assert_close(together.pos[row], alone.pos[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(together.rot[row], alone.rot[0], rtol=0, atol=1e-6)


def test_tip_sites_match_mujoco():
  mujoco, model, data, kin = _chain()
  q = torch.tensor([[0.3, -0.5, 0.2]])
  kin_state = kin.forward(q, torch.zeros_like(q))
  root_pos, root_rot = _root_pose(model)
  tips = kin.tips(kin_state)
  world = torch.einsum("ij,bkj->bki", root_rot, tips.pos) + root_pos
  data.qpos[:] = q[0].numpy()
  mujoco.mj_kinematics(model, data)
  np.testing.assert_allclose(world[0, 0].numpy(), data.site_xpos[0], atol=1e-6)


def test_linear_velocity_is_the_derivative_of_the_position():
  _, _, _, kin = _chain()
  q = torch.tensor([[0.4, -0.6, 0.3]])
  qd = torch.tensor([[1.0, -2.0, 0.7]])
  step = 1e-3
  state = kin.forward(q, qd)
  plus = kin.forward(q + step * qd, qd)
  minus = kin.forward(q - step * qd, qd)
  finite_difference = (plus.pos - minus.pos) / (2 * step)
  assert torch.allclose(state.lin_vel, finite_difference, atol=1e-4, rtol=1e-2)


def test_angular_velocity_is_the_derivative_of_the_rotation():
  _, _, _, kin = _chain()
  q = torch.tensor([[0.4, -0.6, 0.3]])
  qd = torch.tensor([[1.0, -2.0, 0.7]])
  step = 1e-3
  state = kin.forward(q, qd)
  plus = kin.forward(q + step * qd, qd)
  minus = kin.forward(q - step * qd, qd)
  # ``log(R(t-h)^T R(t+h)) / 2h`` is the *body-frame* angular velocity; the
  # recursion reports it in the root frame, alongside ``rot``, so rotate it out.
  body_frame = so3_log(minus.rot.transpose(-1, -2) @ plus.rot) / (2 * step)
  finite_difference = torch.einsum("...ij,...j->...i", state.rot, body_frame)
  assert torch.allclose(state.ang_vel, finite_difference, atol=1e-4, rtol=1e-2)


def test_forward_returns_entity_local_order():
  """``forward``'s body axis is the entity's id order, not the depth order.

  Levels are grouped by depth so each recursion level is one batched operation,
  which reorders bodies on the way through; ``forward`` undoes that with
  ``restore`` before returning, because every consumer (``body_link_pose_w``,
  cage, tips) speaks entity-local ids. So ``restore`` is a permutation and
  ``body_position`` -- the translation to the returned axis -- is the identity.
  The MuJoCo comparison below is what pins that each row is the *right* body.
  """
  _, _, _, kin = _chain()
  assert sorted(kin.restore) == list(range(len(_BODIES)))
  assert [kin.body_position(i) for i in range(len(_BODIES))] == list(
    range(len(_BODIES))
  )
  with pytest.raises(IndexError, match="outside the entity"):
    kin.body_position(len(_BODIES))


def test_in_frame_puts_the_reference_body_at_the_origin():
  _, _, _, kin = _chain()
  q = torch.tensor([[0.4, -0.6, 0.3]])
  state = kin.forward(q, torch.zeros_like(q))
  for index in (0, 3):
    local = kin.in_frame(state, index)
    slot = kin.body_position(index)
    assert torch.allclose(local.pos[..., slot, :], torch.zeros(3), atol=1e-6)
    assert torch.allclose(
      local.rot[..., slot, :, :], torch.eye(3), atol=1e-6
    )


def test_a_body_off_the_subtree_is_refused():
  """A body hanging off something outside the entity would be silently dropped."""
  import mujoco

  model = mujoco.MjModel.from_xml_string(_CHAIN)
  # l3's parent is l2, which is not in this entity.
  with pytest.raises(ValueError, match="outside the entity"):
    HandKinematics(model, (2, 4), (0, 1, 2), ())


@pytest.mark.slow
def test_the_real_hand_matches_mujoco_forward_kinematics():
  """The mocap root and the entity's own joint order, on live qpos."""
  import mujoco

  from stella_reorientation.rl.world_model.parity_oracle import (
    OracleConfig,
    build_env,
  )

  env = build_env(OracleConfig(num_envs=2, steps=1, seed=0))
  try:
    env.reset(seed=0)
    robot = env.scene["robot"]
    kin = HandKinematics.from_env(env, _TIPS)
    q = env.sim.data.qpos[:, robot.indexing.joint_q_adr.long()].detach().cpu()
    qd = env.sim.data.qvel[:, robot.indexing.joint_v_adr.long()].detach().cpu()
    qpos = env.sim.data.qpos.detach().cpu().numpy()
    qvel = env.sim.data.qvel.detach().cpu().numpy()
    mocap_pos = env.sim.data.mocap_pos.detach().cpu().numpy()
    mocap_quat = env.sim.data.mocap_quat.detach().cpu().numpy()

    model = env.sim.mj_model
    data = mujoco.MjData(model)
    world = kin.forward(q, qd)
    body_ids = robot.indexing.body_ids.tolist()
    root = body_ids[0]
    for row in range(len(q)):
      data.qpos[:] = qpos[row]
      data.qvel[:] = qvel[row]
      data.mocap_pos[:] = mocap_pos[row]
      data.mocap_quat[:] = mocap_quat[row]
      mujoco.mj_kinematics(model, data)
      placed = HandKinematics.place(
        world[row : row + 1],
        torch.as_tensor(data.xpos[root].copy(), dtype=torch.float32),
        matrix_from_quat(
          torch.as_tensor(data.xquat[root].copy(), dtype=torch.float32)
        ),
      )
      for local, body in enumerate(body_ids):
        slot = kin.body_position(local)
        np.testing.assert_allclose(
          placed.pos[0, slot].numpy(), data.xpos[body], atol=1e-5,
          err_msg=f"env {row} body {body}",
        )
        expected = matrix_from_quat(
          torch.as_tensor(data.xquat[body].copy(), dtype=torch.float32)
        )
        assert torch.allclose(placed.rot[0, slot], expected, atol=1e-5)
      tips = kin.tips(world[row : row + 1])
      root_rot = placed.rot[0, kin.body_position(0)]
      recovered = torch.einsum("ij,bkj->bki", root_rot, tips.pos) + placed.pos[
        0, kin.body_position(0)
      ]
      for index, name in enumerate(_TIPS):
        site = robot.indexing.site_ids[robot.site_names.index(name)]
        np.testing.assert_allclose(
          recovered[0, index].numpy(), data.site_xpos[int(site)], atol=1e-5,
          err_msg=f"env {row} site {name}",
        )
  finally:
    env.close()
