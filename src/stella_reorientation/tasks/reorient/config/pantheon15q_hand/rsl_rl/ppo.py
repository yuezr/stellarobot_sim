# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""RL configuration for the Pantheon15Q Hand Reorient task.

Identical to Gaia20 V3 / Gaia20 PPO hyperparameters.
"""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def pantheon15q_hand_reorient_ppo_runner_cfg(
  run_name: str = "Reorient",
  max_iterations: int = 5000,
) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    obs_groups={"actor": ("policy",), "critic": ("critic",)},
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "SoftplusGaussianDistribution",
        "init_std": 0.5,
        "min_std": 0.25,
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=0.5,
      use_clipped_value_loss=False,
      clip_param=0.2,
      entropy_coef=0.003,
      num_learning_epochs=4,
      num_mini_batches=32,
      learning_rate=5.0e-5,
      schedule="fixed",
      gamma=0.99,
      lam=0.95,
      max_grad_norm=1.0,
    ),
    experiment_name="pantheon15q_reorient",
    logger="wandb",
    wandb_project="pantheon15q_reorient_mjlab",
    run_name=run_name,
    save_interval=50,
    num_steps_per_env=40,
    max_iterations=max_iterations,
  )
