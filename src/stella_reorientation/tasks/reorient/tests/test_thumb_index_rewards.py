# SPDX-License-Identifier: Apache-2.0
"""Deterministic tests for the two Gaia20 rewards, without policy rollouts."""

from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply

import stella_reorientation.tasks  # noqa: F401
from stella_reorientation.assets.robots.gaiahand20_right.tag_mount import Mount
from stella_reorientation.tasks.reorient.mdp import rewards
from stella_reorientation.tasks.reorient.tooling.gaia20_backlash import (
  configure_passive_play,
)

TASK = "Gaia20Hand_Reorient_ThumbIndex"
TERMS = ("thumb_index_outward_speed", "thumb_index_support_loss")
HAND = NS(name="robot", body_ids=[0, 1, 2], site_ids=[0, 1])


def _fixture(n):
  # Palm aligned to world. The two fingers bound an opening in Y=40 mm.
  poses = torch.zeros(n, 3, 7)
  poses[..., 3] = 1
  poses[:, 1:, :3] = torch.tensor([[0.0, 0.04, 0.05], [0.0, 0.04, 0.13]])
  tips = poses[:, 1:, :3].clone()
  tips[:, :, 0] = 0.08
  hand = NS(
    body_link_pose_w=poses, site_pos_w=tips, body_link_vel_w=torch.zeros(n, 3, 6)
  )
  cube = NS(
    root_link_pos_w=torch.tensor([[0.05, 0.035, 0.09]]).repeat(n, 1),
    root_link_lin_vel_w=torch.tensor([[0.0, 0.40, 0.0]]).repeat(n, 1),
  )
  scene = {
    "robot": NS(data=hand),
    "object": NS(data=cube),
    "palm_object_found": NS(data=NS(found=torch.zeros(n, 11))),
    "distal_finger_object_found": NS(data=NS(found=torch.zeros(n, 10))),
  }
  return NS(scene=scene), hand, cube


def _terms(env):
  return torch.stack([getattr(rewards, name)(env, HAND) for name in TERMS], dim=1)


def test_direction_speed_and_locality():
  env, hand, cube = _fixture(11)
  cube.root_link_lin_vel_w[:6, 1] = torch.tensor([0.0, -0.5, 0.05, 0.25, 0.40, 1.0])
  cube.root_link_lin_vel_w[6] = torch.tensor([1.0, 0.0, -0.5])
  cube.root_link_pos_w[7, 2] = 0.18  # Beyond index.
  cube.root_link_pos_w[8, 0] = 0.12  # Above tips.
  cube.root_link_pos_w[9, 1] = -0.04  # Opposite edge.
  cube.root_link_pos_w[10, 1] = 0.08  # Already through.
  result = _terms(env)
  assert result.shape == (11, 2)
  assert (result[[0, 1, 6, 7, 8, 9, 10]] == 0).all()
  assert result[2, 0] == 0 < result[3, 0] < result[4, 0] <= 1
  assert result[2, 1] > 0
  torch.testing.assert_close(result[4], result[5])
  # Same cube, but the opening moves away with the fingers.
  hand.site_pos_w[:, :, 1] += 0.08
  assert _terms(env)[4, 1] == 0
  hand.site_pos_w[:] = hand.body_link_pose_w[:, 1:2, :3]
  hand.body_link_pose_w[:, 2] = hand.body_link_pose_w[:, 1]
  assert torch.isfinite(_terms(env)).all()


def test_support_is_counted_per_finger_and_only_near_the_exit():
  env, _, cube = _fixture(6)
  proximal = env.scene["palm_object_found"].data.found
  distal = env.scene["distal_finger_object_found"].data.found
  distal[1, 0] = 1  # One thumb link.
  proximal[2, 1:3] = distal[2, :2] = 1  # Same thumb across four links.
  distal[3, [0, 2]] = 1  # Thumb + index.
  proximal[4, 0] = distal[4, 2] = 1  # Palm + index.
  cube.root_link_pos_w[5, 1] = 0.0  # Still 40 mm inside.
  speed, loss = _terms(env).unbind(1)
  assert (speed > 0).all()
  assert loss[0] > 0
  torch.testing.assert_close(loss[1:3], loss[0].expand(2) / 2)
  assert (loss[3:] == 0).all()


def test_ignores_rigid_palm_motion_including_tilt():
  env, hand, cube = _fixture(2)
  before = _terms(env)
  q = torch.tensor([[0.5, 0.5, -0.5, 0.5]]).repeat(2, 1)
  translation = torch.tensor([0.35, 0.20, 0.45])
  for points in (hand.body_link_pose_w[..., :3], hand.site_pos_w):
    points[:] = (
      quat_apply(q[:, None].expand(-1, points.shape[1], -1), points) + translation
    )
  hand.body_link_pose_w[:, 0, 3:] = q
  hand.body_link_vel_w[:, 0] = torch.tensor([0.4, 0.3, 0.1, 3.0, -4.0, 1.0])
  v = hand.body_link_vel_w[:, 0]
  offset = quat_apply(q, cube.root_link_pos_w)
  cube.root_link_pos_w = translation + offset
  cube.root_link_lin_vel_w = v[:, :3] + torch.linalg.cross(v[:, 3:], offset)
  cube.root_link_lin_vel_w[0] += quat_apply(q[:1], torch.tensor([[0.0, 0.4, 0.0]]))[0]
  after = _terms(env)
  torch.testing.assert_close(after[0], before[0])
  torch.testing.assert_close(after[1], torch.zeros(2), atol=1e-5, rtol=0)


@pytest.mark.parametrize("play,mounted", [(False, False), (True, False), (True, True)])
def test_registration_and_real_sensor_order(play, mounted):
  cfg = load_env_cfg(TASK, play=play)
  base = load_env_cfg("Gaia20Hand_Reorient", play=play)
  assert not set(TERMS).intersection(base.rewards)
  assert set(cfg.rewards) == set(base.rewards).union(TERMS)
  assert tuple(cfg.observations["policy"].terms) == tuple(
    base.observations["policy"].terms
  )
  assert all(cfg.rewards[k].weight < 0 for k in TERMS)
  if mounted:
    configure_passive_play(cfg, 4, mount=Mount(2), level=True)
  cfg.scene.num_envs = 1
  scene = Scene(cfg.scene, device="cpu")
  model = scene.compile()
  assert model.nu == 16
  assert model.nq == (39 if mounted else 27)
  for name in TERMS:
    robot_cfg = cfg.rewards[name].params["robot_cfg"]
    robot_cfg.resolve(scene)
    assert [scene["robot"].site_names[i] for i in robot_cfg.site_ids] == [
      "right_thumb_tip",
      "right_index_tip",
    ]
    assert [scene["robot"].body_names[i] for i in robot_cfg.body_ids] == [
      "right_palm_link",
      "right_thumb_link_2",
      "right_index_link_2",
    ]
  for key, links in (
    ("palm_object_found", (1, 2)),
    ("distal_finger_object_found", (3, 4)),
  ):
    bodies = ["right_palm_link"] if links[0] == 1 else []
    bodies += [
      f"right_{finger}_link_{link}"
      for finger in ("thumb", "index", "middle", "ring", "little")
      for link in links
    ]
    sensor_names = [model.sensor(i).name for i in range(model.nsensor)]
    assert [n for n in sensor_names if n.startswith(key + "_")] == [
      f"{key}_{body}_found" for body in bodies
    ]
