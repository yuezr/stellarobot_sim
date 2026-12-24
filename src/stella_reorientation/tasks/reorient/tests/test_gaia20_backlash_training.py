# SPDX-License-Identifier: Apache-2.0
"""Mechanical and reset invariants. No policy rollout or training here."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from stella_reorientation.assets.robots.gaiahand20_right.tag_mount import MOUNT_JOINTS
from stella_reorientation.tasks.reorient.tooling.gaia20_backlash import (
  ORIGINAL_JOINTS,
  PLAY_JOINTS,
)

TASK = "Gaia20Hand_Reorient_Backlash"


def test_backlash_checkpoint_interval_is_task_specific():
  assert load_rl_cfg(TASK).save_interval == 500
  assert load_rl_cfg("Gaia20Hand_Reorient").save_interval == 50
  assert load_rl_cfg("Gaia20Hand_Reorient_ThumbIndex").save_interval == 50


@pytest.fixture(scope="module")
def assembly():
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 1
  scene = Scene(cfg.scene, device="cpu")
  return cfg, scene, scene.compile()


def test_training_contract(assembly):
  cfg, scene, model = assembly
  assert cfg.sim.mujoco.timestep * cfg.decimation == pytest.approx(0.05)
  assert model.nq == 39 and model.nu == 16
  assert cfg.rewards["thumb_index_outward_speed"].weight == -3
  assert cfg.rewards["thumb_index_support_loss"].weight == -6
  for name in (
    "encoder_bias",
    "robot_dof_damping",
    "robot_dof_armature",
    "robot_dof_frictionloss",
  ):
    asset = cfg.events[name].params["asset_cfg"]
    asset.resolve(scene)
    assert tuple(asset.joint_names) == ORIGINAL_JOINTS
  assert "backlash" not in load_env_cfg(TASK, play=True).events
  for task in ("Gaia20Hand_Reorient", "Gaia20Hand_Reorient_ThumbIndex"):
    other = load_env_cfg(task)
    assert "backlash" not in other.events
    assert other.sim.mujoco.timestep == 0.01
    assert type(cfg.actions["joint_pos"]) is type(other.actions["joint_pos"])


def test_partial_reset_changes_only_the_requested_world_and_hinges(assembly):
  cfg, scene, model = assembly
  event = cfg.events["backlash"]
  selection = event.params["asset_cfg"]
  selection.resolve(scene)
  assert tuple(selection.joint_names) == PLAY_JOINTS + MOUNT_JOINTS
  assert "jnt_range" in event.func.model_fields
  joint_ids = torch.tensor(
    [model.joint("robot/" + name).id for name in scene["robot"].joint_names]
  )
  passive = joint_ids[selection.joint_ids]
  default = torch.tensor(model.jnt_range, dtype=torch.float32)
  limits = default.repeat(4, 1, 1)
  env = SimpleNamespace(
    device="cpu",
    num_envs=4,
    scene={"robot": SimpleNamespace(indexing=SimpleNamespace(joint_ids=joint_ids))},
    sim=SimpleNamespace(
      model=SimpleNamespace(jnt_range=limits), get_default_field=lambda name: default
    ),
  )
  ids = torch.tensor([3, 1])
  event.func(env, ids, selection, nominal_fraction=1.0)
  expected = default.repeat(4, 1, 1)
  expected[ids[:, None], passive] = 0
  torch.testing.assert_close(limits, expected)
  event.func(env, ids[:1], selection, nominal_fraction=0.0)
  torch.testing.assert_close(limits[:3], expected[:3])
  widths = torch.rad2deg(limits[3, passive, 1] - limits[3, passive, 0])
  assert 0 < widths[0] <= 6 and 0 < widths[-1] <= 2
  torch.testing.assert_close(
    widths[:10] / widths[0],
    torch.tensor([1.0, 1.0, 0.75, 0.5, 0.25]).repeat_interleave(2),
  )
  torch.testing.assert_close(limits[3, passive, 0], -limits[3, passive, 1])


@pytest.mark.parametrize("finger", ["thumb", "index"])
def test_same_lash_allows_free_tip_travel_and_reversal(assembly, finger):
  _, _, model = assembly
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  motor = data.joint(f"robot/right_{finger}_joint_2")
  hinge = model.joint(f"robot/play_{finger}_2")
  assert hinge.id not in model.actuator_trnid[:, 0]
  np.testing.assert_allclose(np.rad2deg(hinge.range), [-3, 3])
  free = data.joint(hinge.id)
  tip = data.site(f"robot/right_{finger}_tip")
  free.qpos[0] = hinge.range[0]
  mujoco.mj_forward(model, data)
  start = tip.xpos.copy()
  # With shaft fixed, an external load has leverage on the output hinge.
  jac = np.zeros((3, model.nv))
  mujoco.mj_jacSite(model, data, jac, None, tip.id)
  assert np.linalg.norm(jac[:, hinge.dofadr[0]]) > 0.01
  free.qpos[0] = hinge.range[1]
  mujoco.mj_forward(model, data)
  assert np.linalg.norm(tip.xpos - start) > 0.001
  # The shaft can traverse the same clearance while output remains stationary.
  motor.qpos[0] -= np.deg2rad(6)
  mujoco.mj_forward(model, data)
  np.testing.assert_allclose(tip.xpos, start, atol=1e-9)
