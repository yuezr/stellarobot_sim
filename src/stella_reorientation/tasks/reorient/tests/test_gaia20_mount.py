# SPDX-License-Identifier: Apache-2.0
"""Assembly and kinematics checks only. No environment rollouts or device access."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.scene import Scene

from stella_reorientation.assets.robots.gaiahand20_right.tag_mount import (
  BASE_NAME,
  BOLT_CENTER,
  MOUNT_JOINTS,
  Mount,
)
from stella_reorientation.tasks.reorient.config.gaia20_hand.env_cfgs import (
  gaia20_hand_reorient_env_cfg,
)
from stella_reorientation.tasks.reorient.tooling.gaia20_backlash import (
  ORIGINAL_JOINTS,
  configure_passive_play,
)


def _assembly(mount, finger_gap=0.0):
  cfg = gaia20_hand_reorient_env_cfg(play=True)
  cfg.scene.num_envs = 1
  configure_passive_play(cfg, finger_gap, mount=mount, level=True)
  assert cfg.sim.mujoco.timestep * cfg.decimation == pytest.approx(0.05)
  scene = Scene(cfg.scene, device="cpu")
  model = scene.compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  return cfg, scene, model, data


def test_rigid_stand_preserves_dynamics_and_contacts_at_reset():
  _, _, bare, a = _assembly(None)
  _, _, rigid, b = _assembly(Mount(0))
  assert rigid.nq == bare.nq == 27
  assert rigid.nu == bare.nu == 16
  assert rigid.ngeom == bare.ngeom + 1
  assert a.ncon == b.ncon
  for field in ("qpos", "qvel", "qacc", "ctrl", "xpos", "xquat", "qfrc_bias"):
    np.testing.assert_allclose(getattr(a, field), getattr(b, field), atol=1e-10)
  geom = rigid.geom("robot/stand_visual")
  assert geom.contype[0] == geom.conaffinity[0] == 0
  mesh = rigid.mesh("robot/" + BASE_NAME)
  stand = b.geom(geom.id)
  start = rigid.mesh_vertadr[mesh.id]
  verts = rigid.mesh_vert[start : start + rigid.mesh_vertnum[mesh.id]]
  vertices = verts @ stand.xmat.reshape(3, 3).T + stand.xpos
  np.testing.assert_allclose(vertices[:, 2].min(), 0, atol=1e-6)
  np.testing.assert_allclose(
    np.ptp(vertices, axis=0), (0.22578, 0.25, 0.151), atol=1e-6
  )


@pytest.mark.parametrize("finger_gap", [0, 4])
def test_tilt_moves_hand_about_flange_and_keeps_tag_fixed(finger_gap):
  cfg, scene, model, data = _assembly(Mount(2), finger_gap)
  assert model.nu == 16
  assert model.nq == 29 + (10 if finger_gap else 0)
  assert cfg.commands["reorient_command"].palm_body_pattern == BASE_NAME
  policy = cfg.observations["policy"].terms
  for name in ("cube_pos_in_tag", "cube_ori_error"):
    ref = policy[name].params["robot_cfg"]
    ref.resolve(scene)
    assert ref.body_ids == [0]
  encoders = policy["noisy_joint_angles"].params["asset_cfg"]
  encoders.resolve(scene)
  names = scene["robot"].joint_names
  assert tuple(names[i] for i in encoders.joint_ids) == ORIGINAL_JOINTS
  tip = data.body("robot/right_index_link_4")
  palm = data.body("robot/right_palm_link")
  base = data.body("robot/" + BASE_NAME)
  neutral = tip.xpos.copy()
  fixed = base.xmat.copy()
  center = base.xpos + fixed.reshape(3, 3) @ BOLT_CENTER
  for name in MOUNT_JOINTS:
    joint = model.joint("robot/" + name)
    assert joint.id not in model.actuator_trnid[:, 0]
    np.testing.assert_allclose(joint.range, np.deg2rad([-1.0, 1.0]))
    assert joint.stiffness[0] == Mount.stiffness
    assert model.dof_damping[joint.dofadr[0]] == Mount.damping
    data.joint(joint.id).qpos[0] = np.deg2rad(1.0)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(base.xmat, fixed)
    np.testing.assert_allclose(
      palm.xpos + palm.xmat.reshape(3, 3) @ BOLT_CENTER, center, atol=1e-10
    )
    assert np.linalg.norm(tip.xpos - neutral) > 0.001
    data.joint(joint.id).qpos[0] = 0.0


def test_level_mount_does_not_change_original_initial_state():
  cfg = gaia20_hand_reorient_env_cfg(play=True)
  robot = cfg.scene.entities["robot"].init_state
  old_robot_pos = robot.pos
  old_cube_pos = cfg.scene.entities["object"].init_state.pos
  configure_passive_play(cfg, 0, mount=Mount(2), level=True)
  assert cfg.events["reset_robot_pose"].params["pose_range"] == {}
  fresh = gaia20_hand_reorient_env_cfg(play=True)
  assert fresh.scene.entities["robot"].init_state.pos == old_robot_pos
  assert fresh.scene.entities["object"].init_state.pos == old_cube_pos
  assert fresh.events["reset_robot_pose"].params["pose_range"]["pitch"]
  assert fresh.scene.entities["robot"].spec_fn().body(BASE_NAME) is None


def test_fingertip_load_reaches_both_mount_axes():
  _, _, model, data = _assembly(Mount(2))
  force = np.array([0.1, 0.5, -1.0])
  point = data.site("robot/right_index_tip").xpos
  torques = np.zeros(model.nv)
  mujoco.mj_applyFT(
    model,
    data,
    force,
    np.zeros(3),
    point,
    model.body("robot/right_index_link_4").id,
    torques,
  )
  for name in MOUNT_JOINTS:
    j = model.joint("robot/" + name)
    moment = np.cross(point - data.xanchor[j.id], force)
    expected = np.dot(moment, data.xaxis[j.id])
    assert abs(expected) > 1e-3
    assert torques[j.dofadr[0]] == pytest.approx(expected)


def test_fixed_cube_stays_fixed_in_tag_while_critic_sees_tilt():
  cfg, scene, model, data = _assembly(Mount(2))
  cube = data.body("object/cube")
  robot = SimpleNamespace()
  obj = SimpleNamespace(
    root_link_pos_w=torch.tensor(cube.xpos[None], dtype=torch.float32)
  )
  env = SimpleNamespace(
    scene={"robot": SimpleNamespace(data=robot), "object": SimpleNamespace(data=obj)}
  )
  tag = cfg.observations["critic"].terms["cube_pos_in_tag_clean"]
  palm = cfg.observations["critic"].terms["palm_rot_6d"]
  tag.params["robot_cfg"].resolve(scene)
  palm.params["asset_cfg"].resolve(scene)
  ids = [model.body("robot/" + name).id for name in scene["robot"].body_names]

  def read():
    poses = np.column_stack((data.xpos[ids], data.xquat[ids]))
    robot.body_link_pose_w = torch.tensor(poses[None], dtype=torch.float32)
    robot.root_link_quat_w = robot.body_link_pose_w[:, 0, 3:]
    return tag.func(env, **tag.params), palm.func(env, **palm.params)

  pos, rot = read()
  data.joint("robot/mount_tilt_y").qpos[0] = np.deg2rad(1)
  mujoco.mj_forward(model, data)
  tilted_pos, tilted_rot = read()
  torch.testing.assert_close(pos, tilted_pos)
  assert not torch.allclose(rot, tilted_rot)
