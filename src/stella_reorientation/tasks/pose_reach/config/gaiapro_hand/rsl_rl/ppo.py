# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""RL configuration for the GaiaPro Hand pose reaching task.

与 Gaia20 的 PPO 配方逐项相同（同样的网络宽度、SoftplusGaussian、学习率、mini-batch
划分）—— 换手只换资产与绑定，不动优化器。改的是 experiment/wandb 命名，避免两套实验
在 wandb 上混在一起。
"""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

from stella_reorientation.tasks.pose_reach.config.pose_reach_config import (
  ACTOR_HIDDEN_DIMS,
  CLIP_PARAM,
  CRITIC_HIDDEN_DIMS,
  ENTROPY_COEF,
  GAMMA,
  INIT_STD,
  LAM,
  LEARNING_RATE,
  MAX_GRAD_NORM,
  MAX_ITERATIONS,
  MIN_STD,
  NUM_LEARNING_EPOCHS,
  NUM_MINI_BATCHES,
  NUM_STEPS_PER_ENV,
  SAVE_INTERVAL,
  VALUE_LOSS_COEF,
)


def gaiapro_hand_pose_reach_ppo_runner_cfg(
  run_name: str = "PoseReach",
  max_iterations: int = MAX_ITERATIONS,
) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    obs_groups={"actor": ("policy",), "critic": ("critic",)},
    actor=RslRlModelCfg(
      hidden_dims=ACTOR_HIDDEN_DIMS,
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "SoftplusGaussianDistribution",
        "init_std": INIT_STD,
        # This is an asymptotic floor, not a present one -- do not expect it to
        # show up in a short run. ``SoftplusGaussianDistribution`` computes
        # ``std = softplus(scale_raw) + min_std``, so ``min_std`` is a hard
        # lower bound on the exploration noise, and stage 1's 2.5 deg threshold
        # is reachable only if ``sigma`` can get low enough to allow it.
        #
        # The end of that story: ``sigma`` sat at 0.44 through iteration 19 of
        # *both* the min_std = 0.2 run and the min_std = 0.05 run, decaying at
        # ~0.6 %/iteration -- so 0.2 was never reached (it was ~85 iterations
        # out) and lowering it to 0.05 changed nothing measurable in 20. That is
        # expected, and it is why this value has to be judged on where the run
        # ends up, not on 20 iterations.
        #
        # Why 0.05 rather than the old 0.2 anyway: ``err / sigma`` settles near
        # 47 deg per unit, so a 2.5 deg goal needs ``sigma <= 0.053``. A floor of
        # 0.2 would cap the mean error near 9 deg and make the first stage
        # unreachable no matter how good the policy got. 0.05 leaves the target
        # just barely in range, so treat this as a deliberate near-threshold
        # choice: raising it back silently re-blocks stage 1, and the symptom (a
        # curriculum that never advances) shows up nowhere near this file.
        #
        # The floor is *per-joint*, so this also lowers the risk that a policy
        # collapses and stops exploring; ``init_std`` is left at 0.5 so early
        # exploration is unchanged.
        "min_std": MIN_STD,
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=CRITIC_HIDDEN_DIMS,
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=VALUE_LOSS_COEF,
      use_clipped_value_loss=False,
      clip_param=CLIP_PARAM,
      entropy_coef=ENTROPY_COEF,
      num_learning_epochs=NUM_LEARNING_EPOCHS,
      num_mini_batches=NUM_MINI_BATCHES,
      learning_rate=LEARNING_RATE,
      schedule="fixed",
      gamma=GAMMA,
      lam=LAM,
      max_grad_norm=MAX_GRAD_NORM,
    ),
    experiment_name="gaiapro_pose_reach",
    logger="wandb",
    wandb_project="gaiapro_pose_reach_mjlab",
    run_name=run_name,
    save_interval=SAVE_INTERVAL,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=max_iterations,
  )
