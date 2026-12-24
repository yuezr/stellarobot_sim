# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 Hand reorient task registration."""

from mjlab.tasks.registry import register_mjlab_task

from stella_reorientation.rl.runner import StellaOnPolicyRunner

from .env_cfgs import (
  gaia20_backlash_env_cfg,
  gaia20_backlash_v2_env_cfg,
  gaia20_hand_reorient_env_cfg,
)
from .rsl_rl.ppo import gaia20_hand_reorient_ppo_runner_cfg

register_mjlab_task(
  task_id="Gaia20Hand_Reorient",
  env_cfg=gaia20_hand_reorient_env_cfg(num_envs=8192),
  play_env_cfg=gaia20_hand_reorient_env_cfg(play=True),
  rl_cfg=gaia20_hand_reorient_ppo_runner_cfg(max_iterations=5000),
  runner_cls=StellaOnPolicyRunner,
)

register_mjlab_task(
  task_id="Gaia20Hand_Reorient_ThumbIndex",
  env_cfg=gaia20_hand_reorient_env_cfg(thumb_index_rewards=True),
  play_env_cfg=gaia20_hand_reorient_env_cfg(play=True, thumb_index_rewards=True),
  rl_cfg=gaia20_hand_reorient_ppo_runner_cfg(run_name="Reorient_ThumbIndex"),
  runner_cls=StellaOnPolicyRunner,
)

register_mjlab_task(
  task_id="Gaia20Hand_Reorient_Backlash",
  env_cfg=gaia20_backlash_env_cfg(),
  play_env_cfg=gaia20_backlash_env_cfg(play=True),
  rl_cfg=gaia20_hand_reorient_ppo_runner_cfg(
    run_name="Reorient_Backlash", save_interval=500
  ),
  runner_cls=StellaOnPolicyRunner,
)

register_mjlab_task(
  task_id="Gaia20Hand_Reorient_BacklashV2",
  env_cfg=gaia20_backlash_v2_env_cfg(),
  play_env_cfg=gaia20_backlash_v2_env_cfg(play=True),
  rl_cfg=gaia20_hand_reorient_ppo_runner_cfg(
    run_name="Reorient_BacklashV2", save_interval=500
  ),
  runner_cls=StellaOnPolicyRunner,
)

register_mjlab_task(
  task_id="Gaia20Hand_Reorient_Light",
  env_cfg=gaia20_hand_reorient_env_cfg(num_envs=4096),
  play_env_cfg=gaia20_hand_reorient_env_cfg(play=True),
  rl_cfg=gaia20_hand_reorient_ppo_runner_cfg(
    run_name="Reorient_Light", max_iterations=7500
  ),
  runner_cls=StellaOnPolicyRunner,
)
