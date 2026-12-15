# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from stella_reorientation.tasks.pose_reach.mdp.event_impl.curriculum import (
  apply_friction_curriculum,
)
from stella_reorientation.tasks.pose_reach.mdp.event_impl.randomization import (
  randomize_field,
)
from stella_reorientation.tasks.pose_reach.tests.fakes import (
  FAKE_OBJECT_ENTITY,
  make_fake_event_env,
)


def test_randomize_field_is_noop_for_empty_env_ids():
  env = make_fake_event_env(num_envs=2)
  snapshot = env.sim.model.body_mass.clone()

  randomize_field(
    env,
    env_ids=torch.tensor([], dtype=torch.long),
    field="body_mass",
    ranges=(0.5, 1.5),
    operation="scale",
  )

  assert torch.equal(env.sim.model.body_mass, snapshot)


def test_apply_friction_curriculum_reuses_startup_snapshot():
  env = make_fake_event_env(num_envs=2)
  env.curriculum_manager._curriculum_state["friction_curriculum"] = {"value": 0.5}
  env_ids = torch.tensor([0, 1], dtype=torch.long)

  object_cfg = SceneEntityCfg(FAKE_OBJECT_ENTITY)

  apply_friction_curriculum(env, env_ids, object_cfg)
  initial_robot_friction = env.sim.model.geom_friction[:, :3, 0].clone()

  env.sim.model.geom_friction[:, :, 0] = 7.0
  apply_friction_curriculum(env, env_ids, object_cfg)

  assert torch.equal(env.sim.model.geom_friction[:, :3, 0], initial_robot_friction)
