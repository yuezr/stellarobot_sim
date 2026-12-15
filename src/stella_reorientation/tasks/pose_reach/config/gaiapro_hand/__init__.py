# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""GaiaPro Hand pose_reach task registration.

pose_reach 链路目前**只注册 GaiaPro**（GaiaPro_Right 手）。Gaia20 / Pantheon15Q 的
任务在 ``tasks/reorient`` 里仍是完整的、可用的；pose_reach 这边不再保留它们的 binding。
"""

from mjlab.tasks.registry import register_mjlab_task

from stella_reorientation.rl.runner import StellaOnPolicyRunner
from stella_reorientation.rl.world_model.runner import (
  WorldModelRunner,
  WorldModelRunnerCfg,
)
from stella_reorientation.tasks.pose_reach.config.pose_reach_config import (
  MAX_ITERATIONS,
  MAX_ITERATIONS_LIGHT,
  NUM_ENVS,
  NUM_ENVS_LIGHT,
)

from .env_cfgs import gaiapro_hand_pose_reach_env_cfg
from .rsl_rl.ppo import gaiapro_hand_pose_reach_ppo_runner_cfg

# ``defer_cache_validation=True`` on all four: these cfgs are built **here**, at
# import, and the manifest check they would otherwise run reads the shipped cache.
# A cache that fails it -- stale after a schema change, edited, qualified under
# older thresholds -- would then make ``stella_reorientation.tasks`` unimportable,
# which takes out every tool including ``validate_lightning_paper_gate.py``, the
# one script that can write a manifest the check accepts. So the check waits for
# the first reset instead, where ``get_grasp_cache_state`` runs the identical call
# before a single training step. Nothing about the *regime* is deferred: whether a
# manifest exists is knowable without trusting it, so a deferred cache still
# builds with ``cache_validation="qualified"`` and the reset reference on.
register_mjlab_task(
  task_id="GaiaproHand_PoseReach",
  env_cfg=gaiapro_hand_pose_reach_env_cfg(
    num_envs=NUM_ENVS, defer_cache_validation=True
  ),
  play_env_cfg=gaiapro_hand_pose_reach_env_cfg(
    play=True, defer_cache_validation=True
  ),
  rl_cfg=gaiapro_hand_pose_reach_ppo_runner_cfg(max_iterations=MAX_ITERATIONS),
  runner_cls=StellaOnPolicyRunner,
)

register_mjlab_task(
  task_id="GaiaproHand_PoseReach_Light",
  env_cfg=gaiapro_hand_pose_reach_env_cfg(
    num_envs=NUM_ENVS_LIGHT, defer_cache_validation=True
  ),
  play_env_cfg=gaiapro_hand_pose_reach_env_cfg(
    play=True, defer_cache_validation=True
  ),
  rl_cfg=gaiapro_hand_pose_reach_ppo_runner_cfg(
    run_name="PoseReach_Light", max_iterations=MAX_ITERATIONS_LIGHT
  ),
  runner_cls=StellaOnPolicyRunner,
)

# The world-model path: same scene, same reward, different learner. The env
# builder is **called**, not copied -- a second literal would be a second place
# to edit every time a reward or a randomization changes, and the whole point of
# this port is that imagination reuses the task's own managers rather than a
# re-implementation of them.
#
# Only ``scripts/train/train_wm.py`` can consume this id. ``train_rsl_rl.py``
# loads ``rl_cfg`` and reads ``cfg.agent``, which a ``WorldModelRunnerCfg`` does
# not have -- deliberately: the WM runner wants the bare ``ManagerBasedRlEnv``
# with ``auto_reset=False``, and wrapping it in ``RslRlVecEnvWrapper`` (which is
# what that script does) both auto-resets and re-shapes the interface.
register_mjlab_task(
  task_id="GaiaproHand_PoseReach_WM",
  env_cfg=gaiapro_hand_pose_reach_env_cfg(
    num_envs=NUM_ENVS, defer_cache_validation=True
  ),
  play_env_cfg=gaiapro_hand_pose_reach_env_cfg(
    play=True, defer_cache_validation=True
  ),
  rl_cfg=WorldModelRunnerCfg(),
  runner_cls=WorldModelRunner,
)
