# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 nailong tip-spin task registration."""

from mjlab.tasks.registry import register_mjlab_task

from stella_reorientation.rl.hora.runner import HoraStage2Runner
from stella_reorientation.rl.runner import StellaOnPolicyRunner
from stella_reorientation.tasks.tip_spin.tip_spin_hora_constants import (
  HORA_ACTOR_FRAMES,
  HORA_CRITIC_HISTORY_LENGTH,
  HORA_EMA_ALPHA,
  HORA_FRICTION_SCALE,
  HORA_HAND_COUPLING,
  HORA_HISTORY_LENGTH,
  HORA_MAX_TARGET_DELTA,
  HORA_OVERSPEED_SLOPE,
  HORA_PRIV_MLP_UNITS,
  HORA_SPIN_SPEED_END,
)
from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
  SLOW_EMA_ALPHA,
  SLOW_FRICTION_SCALE,
  SLOW_OVERSPEED_SLOPE,
  SLOW_PROFILES,
)

# 自转物体 HORA 的全部可调旋钮（域随机化/时间延迟/奖励/自转目标/训练轮次/命令轴系）
# 都收在这里。run 名按物体收在 spin_object 注册表；训练轮次是一份共享值。
from .spin_hora_config import (
  HORA_AXIS_BY_OBJECT,
  SPIN_STAGE1_MAX_ITERATIONS,
  SPIN_STAGE2_MAX_ITERATIONS,
  spin_hora_extra_kwargs,
)

from stella_reorientation.assets.objects.inhand_object.spin_object import (
  SPIN_CHAIN_OBJECTS,
  get_spin_object,
)

from .env_cfgs import (
  gaia20_agility_ball_tip_spin_env_cfg,
  gaia20_agility_ball_tip_z_env_cfg,
  gaia20_cube_tip_spin_env_cfg,
  gaia20_cube_tip_z_env_cfg,
  gaia20_cylinder_tip_spin_env_cfg,
  gaia20_cylinder_tip_z_env_cfg,
  gaia20_dodecahedron_tip_spin_env_cfg,
  gaia20_dodecahedron_tip_z_env_cfg,
  gaia20_nailong_tip_spin_env_cfg,
  gaia20_nailong_tip_z_env_cfg,
  gaia20_strawberry_tip_spin_env_cfg,
  gaia20_strawberry_tip_z_env_cfg,
)
from .rsl_rl.ppo import (
  gaia20_nailong_tip_hora_ppo_runner_cfg,
  gaia20_nailong_tip_z_ppo_runner_cfg,
)

# Main task. 4096 rather than reorient's 8192: this task collides the hand's
# collision meshes against the nailong's convex hull instead of a box, which is
# materially more expensive in MJWarp.
register_mjlab_task(
  task_id="gaia20_nailong_tip_z",
  env_cfg=gaia20_nailong_tip_z_env_cfg(num_envs=4096),
  play_env_cfg=gaia20_nailong_tip_z_env_cfg(play=True),
  rl_cfg=gaia20_nailong_tip_z_ppo_runner_cfg(max_iterations=8000),
  runner_cls=StellaOnPolicyRunner,
)

# Low-memory variant for smaller GPUs / smoke tests.
register_mjlab_task(
  task_id="gaia20_nailong_tip_z_light",
  env_cfg=gaia20_nailong_tip_z_env_cfg(num_envs=2048),
  play_env_cfg=gaia20_nailong_tip_z_env_cfg(play=True),
  rl_cfg=gaia20_nailong_tip_z_ppo_runner_cfg(
    run_name="TipSpinZ_Light", max_iterations=12000
  ),
  runner_cls=StellaOnPolicyRunner,
)

# Spin about the object's own +X / +Y instead. The axis is a task parameter, so
# these differ from +Z only in which of the object's body axes is commanded.
#
# MEASURED, scored in each axis's own reference environment (+Y: 1500 iterations
# x 3 seeds; +X: 800 iterations at two wrist ranges). See
# docs/tasks/gaia20-nailong-tip-xy.md.
#
#   +Y  objective 1.109 +/- 0.041, 100 % of envs within 30 deg of the commanded
#       axis, coherence 0.624 -- on par with the +Z baseline. Released, with a
#       checkpoint and ONNX under releases/gaia20_nailong_tip_y/.
#   +X  FAILS. It posts the highest raw spin rate of the three, but only ~30 % of
#       envs rotate within 30 deg of the commanded axis (coherence 0.26 against
#       ~0.59 for the two working axes), i.e. the rate is collected from motion
#       scattered across axes rather than a directed spin. Wrist angle, object
#       scale (1.70-2.70) and cage margin were each swept and none of them moves
#       that number, and it plateaued for 500+ iterations with the curriculum
#       stuck on its first rung, so more iterations are not the missing piece.
#       No pre-training measurement currently separates +X from +Y; the failure
#       is not explained.
#
# +X is kept registered anyway: it is the entry point for testing a purpose-built
# grasp, which is the one untried lever. Do not read its spin_rate as progress --
# check scripts/measure_spin_axis.py first.
#
# Separate experiment_name so runs do not land in the +Z log directory alongside
# the runs behind the shipped +Z checkpoint.
for _axis in ("x", "y"):
  register_mjlab_task(
    task_id=f"gaia20_nailong_tip_{_axis}",
    env_cfg=gaia20_nailong_tip_spin_env_cfg(
      num_envs=4096, spin_axis=f"+{_axis.upper()}"
    ),
    play_env_cfg=gaia20_nailong_tip_spin_env_cfg(
      play=True, spin_axis=f"+{_axis.upper()}"
    ),
    rl_cfg=gaia20_nailong_tip_z_ppo_runner_cfg(
      run_name=f"TipSpin{_axis.upper()}",
      max_iterations=8000,
      experiment_name=f"gaia20_nailong_tip_{_axis}",
    ),
    runner_cls=StellaOnPolicyRunner,
  )

# Slower, lower-friction variants of the two axes that work, for hardware.
#
# Three independent changes against the fast tasks, all in
# ``tip_spin_slow_constants`` with the measurements behind them:
#   * hand speed  -- ema_alpha 0.5 -> 0.32 plus a per-step target cap, targeting
#     65 % of the measured baseline. action_scale stays 0.70 so reachable travel,
#     and with it the release-reposition-reengage gait, is unchanged.
#   * spin speed  -- curriculum ceiling at 65 % of the measured rate, with an
#     overspeed penalty so the ceiling actually binds (without it the reward
#     saturates at the target and the released policies overshoot it by ~35 %).
#   * friction    -- all three components x0.8, modelling a real object less
#     grippy than the mu 1.6 the grasp was calibrated against.
#
# Built through the general function rather than ``gaia20_nailong_tip_z_env_cfg``:
# that entry point is the shipped +Z task by definition and refuses a spin_axis.
#
# The objective of a slow policy is NOT comparable to a fast one -- it is
# proportional to spin rate (tooling/objective.py), so a 65 % rate scores ~65 %.
# Judge these on axis coherence, hold rate and whether they land in the target
# speed band; see docs/tasks/gaia20-nailong-tip-slow.md.
for _axis in ("y", "z"):
  _profile = SLOW_PROFILES[f"+{_axis.upper()}"]
  _slow_kwargs = dict(
    spin_axis=f"+{_axis.upper()}",
    ema_alpha=SLOW_EMA_ALPHA,
    max_target_delta=_profile["max_target_delta"],
    spin_speed_end=_profile["spin_speed_end"],
    overspeed_slope=SLOW_OVERSPEED_SLOPE,
    friction_scale=SLOW_FRICTION_SCALE,
  )
  register_mjlab_task(
    task_id=f"gaia20_nailong_tip_{_axis}_slow",
    env_cfg=gaia20_nailong_tip_spin_env_cfg(num_envs=4096, **_slow_kwargs),
    play_env_cfg=gaia20_nailong_tip_spin_env_cfg(play=True, **_slow_kwargs),
    rl_cfg=gaia20_nailong_tip_z_ppo_runner_cfg(
      run_name=f"TipSpin{_axis.upper()}Slow",
      max_iterations=8000,
      experiment_name=f"gaia20_nailong_tip_{_axis}_slow",
    ),
    runner_cls=StellaOnPolicyRunner,
  )

# --- HORA two-stage, +Z, on the tendon hand -------------------------------
#
# Three changes against ``gaia20_nailong_tip_z_slow``, each with its own
# justification in ``tip_spin_hora_constants``:
#
#   * the actor gains an explicit extrinsics latent (stage 1 reads it from
#     ``priv_info``, stage 2 estimates it from 30 frames of proprioception);
#   * the spin target drops 1.47 -> 1.0 rad/s;
#   * the hand uses the TENDON joint_3 -> joint_4 linkage.
#
# The tendon change alone means checkpoints do NOT transfer either way: MEASURED,
# the two linkages put joint_4 up to 14 deg apart at large joint_3. The equality
# tasks above are left registered precisely so the two can be compared.
#
# Stage 2's ``teacher_checkpoint`` is empty at registration -- it is a path that
# does not exist until stage 1 has run. The runner refuses to start without it
# rather than defaulting, so the omission cannot go unnoticed:
#   agent.algorithm.teacher_checkpoint=logs/rsl_rl/<stage1 run>/model_3999.pt
_HORA_KWARGS = dict(
  spin_axis="+Z",
  history_length=HORA_HISTORY_LENGTH,
  critic_history_length=HORA_CRITIC_HISTORY_LENGTH,
  ema_alpha=HORA_EMA_ALPHA,
  max_target_delta=HORA_MAX_TARGET_DELTA,
  spin_speed_end=HORA_SPIN_SPEED_END,
  overspeed_slope=HORA_OVERSPEED_SLOPE,
  friction_scale=HORA_FRICTION_SCALE,
  hand_coupling=HORA_HAND_COUPLING,
  with_priv_info=True,
)

for _stage, _suffix, _runner in (
  ("stage1", "", StellaOnPolicyRunner),
  ("stage2", "_s2", HoraStage2Runner),
):
  _task_id = f"gaia20_nailong_tip_z_slow_hora{_suffix}"
  register_mjlab_task(
    task_id=_task_id,
    env_cfg=gaia20_nailong_tip_spin_env_cfg(num_envs=4096, **_HORA_KWARGS),
    play_env_cfg=gaia20_nailong_tip_spin_env_cfg(play=True, **_HORA_KWARGS),
    rl_cfg=gaia20_nailong_tip_hora_ppo_runner_cfg(
      run_name=f"TipSpinZSlowHora{_stage[-1]}",
      max_iterations=4000 if _stage == "stage1" else 1500,
      experiment_name=_task_id,
      stage=_stage,
      history_length=HORA_HISTORY_LENGTH,
      actor_frames=HORA_ACTOR_FRAMES,
      priv_mlp_units=HORA_PRIV_MLP_UNITS,
    ),
    runner_cls=_runner,
  )

# --- 方块 / 敏捷球：标准化自转链（由 spin_object 注册表驱动） ----------------
#
# 自转物体走同一条自转训练链，任务注册、run 名从 spin_object.SpinObjectSpec 派生，
# 命令轴系 + 训练轮次从 spin_hora_config 派生 —— 在 spin_object 加一条 spec（几何
# 工厂 / 质量）+ HORA_AXIS_BY_OBJECT 补一行轴系，再在下面的
# _SPIN_BUILDERS 补一行 builder 映射，即可训练新物体，训练脚本
# scripts/train/train_hora_two_stage.sh --object <name> 不用改。
#
# 两条链共享：
#   * _HORA_KWARGS —— tendon 手（joint_3 -> joint_4 联动）、priv_info、摩擦/时间延迟
#     等与 nailong HORA 共享的键（改一个动两个，故意留在一起，见上方 nailong HORA 注释）；
#   * _HORA_EXTRA_KWARGS —— spin_hora_config.spin_hora_extra_kwargs() 那一整套
#     域随机化 / per-joint 时延 / 奖励 / 自转目标的配方，在球上调试、各物体共用。
#
# 唯一因物体而异的只有「命令自转轴系」（spin_hora_config.HORA_AXIS_BY_OBJECT）和各
# builder 内部绑定的 grasp npy / 碰撞几何名（env_cfgs 里按物体写死）：
#   * 球 `axis_frame="palm"` + `spin_axis="+X"`：无特征球体的 body 轴在滚动下翻滚无意义，
#     命令 palm +X（掌面法线）作自转轴，反翻滚靠 SpinRateReward 内的 cos_tilt 与配方里的
#     object_z_palm_x 对齐项。
#   * 方块 `axis_frame="object"` + `spin_axis="+Z"`：体轴明确，与 nailong 同义。
#
# 每个物体的 reset 守在各自的 grasp npy（pose_editor C 键 → cache/<name>_initial_state.npy）。
# 注意配方里的几何阈值（palm_clear_z / fingertip_floor_z / object_z_palm_x_* /
# object_tilt_range）是在球上量出来的，方块继承为起点、应重测 —— 它们走同一个 term builder。
#
# nailong 的 HORA 链在上方独立注册（gaia20_nailong_tip_z_slow_hora，守着已发布
# checkpoint），不并入本分派，以免双注册 / 覆盖其 run 目录。
_SPIN_BUILDERS = {
  "agility_ball": (
    gaia20_agility_ball_tip_spin_env_cfg,
    gaia20_agility_ball_tip_z_env_cfg,
  ),
  "cube": (gaia20_cube_tip_spin_env_cfg, gaia20_cube_tip_z_env_cfg),
  "cylinder": (gaia20_cylinder_tip_spin_env_cfg, gaia20_cylinder_tip_z_env_cfg),
  "dodecahedron": (
    gaia20_dodecahedron_tip_spin_env_cfg,
    gaia20_dodecahedron_tip_z_env_cfg,
  ),
  "strawberry": (
    gaia20_strawberry_tip_spin_env_cfg,
    gaia20_strawberry_tip_z_env_cfg,
  ),
}

_HORA_EXTRA_KWARGS = spin_hora_extra_kwargs()

for _name in SPIN_CHAIN_OBJECTS:
  _spec = get_spin_object(_name)
  if _name not in _SPIN_BUILDERS:
    raise ValueError(
      f"spin_object 注册了 {_name!r}，但 __init__._SPIN_BUILDERS 没有它的 builder；"
      "在此补一行映射即可。"
    )
  if _name not in HORA_AXIS_BY_OBJECT:
    raise ValueError(
      f"spin_object 注册了 {_name!r}，但 spin_hora_config.HORA_AXIS_BY_OBJECT "
      "没有它的自转轴系；在此补一行即可。"
    )
  _spin_builder, _tip_z_builder = _SPIN_BUILDERS[_name]

  # --- 非-HORA 基线：gaia20_<name>_tip_z（固定 +Z） ----------------------
  # 独立 experiment_name，run 落在 logs/rsl_rl/gaia20_<name>_tip_z/，不与 HORA 混。
  _z_task = f"gaia20_{_name}_tip_z"
  register_mjlab_task(
    task_id=_z_task,
    env_cfg=_tip_z_builder(num_envs=4096),
    play_env_cfg=_tip_z_builder(play=True),
    rl_cfg=gaia20_nailong_tip_z_ppo_runner_cfg(
      run_name=_spec.tip_z_run_name,
      max_iterations=8000,
      experiment_name=_z_task,
    ),
    runner_cls=StellaOnPolicyRunner,
  )

  # --- HORA 两阶段：gaia20_<name>_tip_z_slow_hora{,_s2} ------------------
  # hand_coupling 由 spin_hora_config.SPIN_HAND_COUPLING 经 _HORA_EXTRA_KWARGS
  # 覆盖 _HORA_KWARGS 的 tendon（tendon/equality 二选一，默认 tendon）；不跟
  # spec.hand_coupling（那是非-HORA 基线的默认耦合，逐 spec 指定）。
  _axis = HORA_AXIS_BY_OBJECT[_name]
  _obj_kwargs = {
    **_HORA_KWARGS,
    **_HORA_EXTRA_KWARGS,
    "axis_frame": _axis["axis_frame"],
    "spin_axis": _axis["spin_axis"],
    **_spec.recipe_overrides,
  }
  for _stage, _suffix, _runner in (
    ("stage1", "", StellaOnPolicyRunner),
    ("stage2", "_s2", HoraStage2Runner),
  ):
    _task_id = f"gaia20_{_name}_tip_z_slow_hora{_suffix}"
    register_mjlab_task(
      task_id=_task_id,
      env_cfg=_spin_builder(num_envs=4096, **_obj_kwargs),
      play_env_cfg=_spin_builder(play=True, **_obj_kwargs),
      rl_cfg=gaia20_nailong_tip_hora_ppo_runner_cfg(
        run_name=f"{_spec.hora_run_name}{_stage[-1]}",
        max_iterations=(
          SPIN_STAGE1_MAX_ITERATIONS
          if _stage == "stage1"
          else SPIN_STAGE2_MAX_ITERATIONS
        ),
        experiment_name=_task_id,
        stage=_stage,
        history_length=HORA_HISTORY_LENGTH,
        actor_frames=HORA_ACTOR_FRAMES,
        priv_mlp_units=HORA_PRIV_MLP_UNITS,
      ),
      runner_cls=_runner,
    )
