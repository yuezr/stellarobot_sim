# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""RL configuration for the Gaia20 nailong tip-spin task."""

from dataclasses import asdict

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def gaia20_nailong_tip_z_ppo_runner_cfg(
  run_name: str = "TipSpinZ",
  max_iterations: int = 8000,
  experiment_name: str = "gaia20_nailong_tip_z",
) -> RslRlOnPolicyRunnerCfg:
  """PPO config, mirroring the reorient Gaia20 setup with two changes.

  - ``entropy_coef`` 0.001 -> 0.004. Reorient's discrete goal switching supplies its
    own exploration pressure (each new goal is a fresh problem); a stationary spin
    objective does not, and the policy must keep exploring to discover a gait
    rather than settling on "hold still and collect the regularization rewards".
  - ``max_iterations`` 5000 -> 8000. The policy is blind, so it has to learn an
    open-loop gait first and only then refine it from contact feedback -- expected
    to be slower to take off than the reorient task.
  """
  return RslRlOnPolicyRunnerCfg(
    obs_groups={"actor": ("policy",), "critic": ("critic",)},
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "SoftplusGaussianDistribution",
        "init_std": 0.5,
        "min_std": 0.2,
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
      entropy_coef=0.004,
      num_learning_epochs=4,
      num_mini_batches=32,
      learning_rate=5.0e-5,
      schedule="fixed",
      gamma=0.99,
      lam=0.95,
      max_grad_norm=1.0,
    ),
    experiment_name=experiment_name,
    logger="wandb",
    wandb_project="gaia20_tip_spin_mjlab",
    run_name=run_name,
    save_interval=50,
    num_steps_per_env=40,
    max_iterations=max_iterations,
  )


def gaia20_nailong_tip_hora_ppo_runner_cfg(
  run_name: str = "TipSpinZSlowHora",
  max_iterations: int = 4000,
  experiment_name: str = "gaia20_nailong_tip_z_slow_hora",
  stage: str = "stage1",
  history_length: int = 30,
  actor_frames: int = 5,
  priv_mlp_units: tuple[int, ...] = (256, 128, 8),
  teacher_checkpoint: str = "",
) -> RslRlOnPolicyRunnerCfg:
  """PPO config for the HORA two-stage tip-spin task.

  Starts from the shared tip-spin config above and changes exactly what the
  two-stage setup requires:

  - ``actor`` becomes a ``HoraActor`` (via ``class_name``), so the policy input
    is ``actor_frames`` of proprioception plus an 8-dim extrinsics latent. Note
    ``actor_frames`` (5) and ``history_length`` (30) are different on purpose:
    the actor reads the recent frames, the adaptation module reads the long
    window. Hidden dims, activation and the action distribution are unchanged,
    so the policy head is the same network the +Z_slow checkpoints use and its
    input is the same width plus 8.
  - ``obs_groups["actor"]`` gains ``priv_info``. The critic is untouched -- it
    already saw privileged state, and its group is the same 556 dims as the
    ``_slow`` tasks (see ``HORA_CRITIC_HISTORY_LENGTH``).
  - stage 2 swaps in ``HoraStage2``, whose ``update()`` fits the adaptation
    module instead of running the PPO surrogate. Every other algorithm setting
    is left in place: they are inert under that update, and stripping them would
    make a later stage-3 fine-tune a config rewrite rather than a class swap.

  ``max_iterations`` defaults to 4000 rather than the +Z task's 8000. MEASURED
  at ~2 h per 1000 iterations on one 4090 at 4096 envs, so this is an 8 h budget
  with checkpoints every 50 to read progress against, rather than a 16 h
  commitment made before the first result is in.
  """
  from stella_reorientation.rl.hora.cfg import HoraModelCfg, HoraStage2AlgorithmCfg

  cfg = gaia20_nailong_tip_z_ppo_runner_cfg(    run_name=run_name,
    max_iterations=max_iterations,
    experiment_name=experiment_name,
  )
  cfg.obs_groups = {"actor": ("policy", "priv_info"), "critic": ("critic",)}
  cfg.actor = HoraModelCfg(
    hidden_dims=cfg.actor.hidden_dims,
    activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization,
    distribution_cfg=dict(cfg.actor.distribution_cfg or {}),
    stage=stage,
    priv_mlp_units=priv_mlp_units,
    history_length=history_length,
    actor_frames=actor_frames,
  )
  if stage == "stage2":
    # Rebuild the algorithm cfg as the subclass, carrying every tuned PPO value
    # across. Those values are inert under the distillation update, but keeping
    # them means a later stage-3 fine-tune is a class swap rather than a config
    # rewrite.
    cfg.algorithm = HoraStage2AlgorithmCfg(
      **asdict(cfg.algorithm)
      | {
        "class_name": HoraStage2AlgorithmCfg.class_name,
        "teacher_checkpoint": teacher_checkpoint,
      }
    )
  return cfg
