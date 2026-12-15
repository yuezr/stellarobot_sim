# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Pantheon15Q Hand reorient task registration."""

from mjlab.tasks.registry import register_mjlab_task

from stella_reorientation.rl.runner import StellaOnPolicyRunner

from .env_cfgs import pantheon15q_hand_reorient_env_cfg
from .rsl_rl.ppo import pantheon15q_hand_reorient_ppo_runner_cfg

register_mjlab_task(
  task_id="Pantheon15QHand_Reorient",
  env_cfg=pantheon15q_hand_reorient_env_cfg(num_envs=8192),
  play_env_cfg=pantheon15q_hand_reorient_env_cfg(play=True),
  rl_cfg=pantheon15q_hand_reorient_ppo_runner_cfg(max_iterations=5000),
  runner_cls=StellaOnPolicyRunner,
)
