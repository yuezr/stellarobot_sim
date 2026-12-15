# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Configuration contracts for the HORA two-stage tip-spin tasks.

Companion to ``test_tip_spin_cfg.py``, which owns the same contracts for the
five equality-linkage tasks. Split out rather than folded in because almost
every assertion here is about how the HORA tasks DIFFER, and mixing them would
blur which properties belong to the shared task and which to this variant.
"""

from __future__ import annotations

import pytest

import stella_reorientation.tasks.tip_spin.config.gaia20_hand  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from stella_reorientation.tasks.tip_spin.config.gaia20_hand.env_cfgs import (
  gaia20_nailong_tip_z_env_cfg,
)
from stella_reorientation.tasks.tip_spin.tip_spin_constants import HISTORY_LENGTH
from stella_reorientation.tasks.tip_spin.tip_spin_hora_constants import (
  HORA_ACTOR_FRAMES,
  HORA_CRITIC_HISTORY_LENGTH,
  HORA_EMA_ALPHA,
  HORA_HISTORY_LENGTH,
  HORA_MAX_TARGET_DELTA,
  HORA_SPIN_SPEED_END,
)
from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
  SLOW_EMA_ALPHA,
  SLOW_PROFILES,
)

STAGE1 = "gaia20_nailong_tip_z_slow_hora"
STAGE2 = "gaia20_nailong_tip_z_slow_hora_s2"
HORA_TASKS = (STAGE1, STAGE2)
EQUALITY_TASKS = (
  "gaia20_nailong_tip_x",
  "gaia20_nailong_tip_y",
  "gaia20_nailong_tip_z",
  "gaia20_nailong_tip_z_light",
  "gaia20_nailong_tip_y_slow",
  "gaia20_nailong_tip_z_slow",
)


# --- observation groups ---------------------------------------------------


@pytest.mark.parametrize("task", HORA_TASKS)
def test_hora_adds_a_priv_info_group_and_leaves_the_others_alone(task):
  cfg = load_env_cfg(task)

  assert set(cfg.observations) == {"policy", "critic", "priv_info"}
  # 3 (object position in the palm frame) + 6 (DR parameter ratios).
  assert set(cfg.observations["priv_info"].terms) == {
    "object_pos_in_palm",
    "dr_params",
  }
  # Ground truth by construction, and training-only: corrupting it would be
  # modelling a sensor that does not exist.
  assert cfg.observations["priv_info"].enable_corruption is False
  assert all(
    term.history_length == 0 for term in cfg.observations["priv_info"].terms.values()
  )


@pytest.mark.parametrize("task", EQUALITY_TASKS)
def test_the_existing_tasks_gain_nothing(task):
  """The five shipped tasks must be untouched by the HORA work."""
  assert set(load_env_cfg(task).observations) == {"policy", "critic"}
  assert "priv_info" not in load_rl_cfg(task).obs_groups["actor"]


@pytest.mark.parametrize("task", HORA_TASKS)
def test_the_policy_group_stays_blind(task):
  """The same contract ``test_tip_spin_cfg`` enforces for the other tasks.

  HORA changes what the ACTOR NETWORK reads, not what the policy observation
  group contains: ``priv_info`` is a separate group consumed by the extrinsics
  branch, and the stage-2 product still runs on proprioception alone.
  """
  terms = load_env_cfg(task).observations["policy"].terms
  assert set(terms) == {"noisy_joint_angles", "qpos_error", "action_history"}
  banned = ("object", "cube", "spin", "tag", "palm", "tip", "cage")
  for name in terms:
    assert not any(word in name for word in banned), name


@pytest.mark.parametrize("task", HORA_TASKS)
def test_the_actor_window_is_long_and_the_critic_window_is_not(task):
  """A 30-frame critic would cost 2.05 GB of rollout buffer for nothing.

  ``history_length`` applies per term, so raising it for the actor raises it for
  the critic's six history-stacked terms too. MEASURED, that takes the critic
  group 556 -> 3131 dims. The long window exists so the stage-2 conv can infer
  extrinsics; the critic reads privileged state directly and has no such
  problem.
  """
  cfg = load_env_cfg(task)
  for term in cfg.observations["policy"].terms.values():
    assert term.history_length == HORA_HISTORY_LENGTH

  critic = cfg.observations["critic"].terms
  stacked = [t for t in critic.values() if t.history_length > 0]
  assert stacked, "the critic should still stack some terms"
  assert all(t.history_length == HORA_CRITIC_HISTORY_LENGTH for t in stacked)


# --- speed and contact ----------------------------------------------------


@pytest.mark.parametrize("task", HORA_TASKS)
def test_only_the_object_speed_drops_not_the_hand_speed(task):
  """The requested change was to the OBJECT's rotation.

  The hand-speed limits were measured for hardware and are unchanged, so they
  must still equal the `_slow` values rather than having drifted.
  """
  cfg = load_env_cfg(task)
  action = cfg.actions["joint_pos"]

  assert cfg.rewards["spin_rate"].params["overspeed_reference"] == HORA_SPIN_SPEED_END
  assert cfg.curriculum["spin_speed"].params["speed_end"] == HORA_SPIN_SPEED_END
  assert HORA_SPIN_SPEED_END < SLOW_PROFILES["+Z"]["spin_speed_end"]

  assert action.ema_alpha == HORA_EMA_ALPHA == SLOW_EMA_ALPHA
  assert action.max_target_delta == HORA_MAX_TARGET_DELTA
  assert action.max_target_delta == SLOW_PROFILES["+Z"]["max_target_delta"]
  # Travel is what lets a finger leave the grasp and return, i.e. what the gait
  # is built on. It stays at the shipped value.
  assert action.action_scale == 0.70


@pytest.mark.parametrize("task", HORA_TASKS)
def test_the_overspeed_penalty_actually_binds(task):
  """Lowering the ceiling alone does nothing -- the reward saturates at target.

  Documented at length in ``tip_spin_slow_constants``; the HORA tasks inherit
  both the slope and the fixed reference.
  """
  assert load_env_cfg(task).rewards["spin_rate"].params["overspeed_slope"] > 0.0


# --- the hand model -------------------------------------------------------


@pytest.mark.parametrize("task", HORA_TASKS)
def test_hora_tasks_use_the_tendon_hand(task):
  """``spec_fn`` is a partial over the XML path, and that partial is the ONLY
  readable trace of the coupling on a built cfg -- ``params/env.yaml`` does not
  record it, which is why the ONNX sidecar publishes it separately."""
  robot = load_env_cfg(task).scene.entities["robot"]
  assert robot.spec_fn.args[0].name == "gaiahand20_right_tendon.xml"


@pytest.mark.parametrize("task", EQUALITY_TASKS)
def test_the_existing_tasks_keep_the_equality_hand(task):
  """MEASURED, the two linkages put joint_4 up to 14 deg apart, so silently
  moving a shipped task onto the tendon model would invalidate its checkpoint."""
  robot = load_env_cfg(task).scene.entities["robot"]
  assert robot.spec_fn.args[0].name == "gaiahand20_right.xml"


def test_the_shipped_z_task_refuses_the_new_knobs():
  """``gaia20_nailong_tip_z_env_cfg`` is the shipped task by definition.

  Its checkpoints were trained under the equality linkage with no priv_info
  group, so accepting either knob here would silently redefine what that task
  means -- the same reasoning that already makes it refuse ``spin_axis``.
  """
  for kwarg in ("hand_coupling", "with_priv_info"):
    with pytest.raises(TypeError, match=kwarg):
      gaia20_nailong_tip_z_env_cfg(**{kwarg: "tendon" if "coup" in kwarg else True})


# --- hand actuator torque (effort-limit) randomization --------------------


@pytest.mark.parametrize(
  "task",
  [
    "gaia20_agility_ball_tip_z_slow_hora",
    "gaia20_agility_ball_tip_z_slow_hora_s2",
    "gaia20_cube_tip_z_slow_hora",
    "gaia20_cube_tip_z_slow_hora_s2",
  ],
)
def test_ball_cube_hora_randomizes_hand_torque(task):
  """扭矩 DR 只开在球/方块 HORA 链：每集把 forcerange 乘 log_uniform[1,3]。

  跟 pd_gains（改 kp/kv 刚度）正交——一个改 saturation 上限、一个改软硬。以
  gaiahand20_right_tendon.xml 的名义 forcerange 为中心（scale 读默认字段）。
  """
  from stella_reorientation.tasks.tip_spin import mdp

  ev = load_env_cfg(task).events["effort_limits"]
  assert ev.func is mdp.dr.effort_limits
  assert ev.mode == "startup"
  assert ev.params["effort_limit_range"] == (1.0, 3.0)
  assert ev.params["distribution"] == "log_uniform"
  assert ev.params["operation"] == "scale"
  assert ev.params["asset_cfg"].name == "robot"


@pytest.mark.parametrize(
  "task",
  [
    "gaia20_agility_ball_tip_z_slow_hora",
    "gaia20_agility_ball_tip_z_slow_hora_s2",
    "gaia20_cube_tip_z_slow_hora",
    "gaia20_cube_tip_z_slow_hora_s2",
  ],
)
def test_ball_cube_hora_widens_stiffness_randomization(task):
  """刚度 DR 也拉宽到 [1,3]：复用已有的 pd_gains 事件，只把 kp 范围从 [0.75,1.5]
  提到 [1,3]；kd（阻尼）保持 0.5-2.0 不动（STIFFNESS_SCALE 注释里 kv 故意不动）。"""
  ev = load_env_cfg(task).events["pd_gains"]
  assert ev.params["kp_range"] == (1.0, 3.0)
  assert ev.params["kd_range"] == (0.5, 2.0)


@pytest.mark.parametrize(
  "task",
  [
    "gaia20_nailong_tip_z",
    "gaia20_nailong_tip_y",
    "gaia20_nailong_tip_z_slow",
    "gaia20_nailong_tip_z_slow_hora",
    "gaia20_nailong_tip_z_slow_hora_s2",
    "gaia20_agility_ball_tip_z",
    "gaia20_cube_tip_z",
  ],
)
def test_stiffness_randomization_unchanged_outside_ball_cube_hora(task):
  """球/方块 HORA 之外，pd_gains 的 kp 保持老的 [0.75,1.5]（byte-identical）。"""
  ev = load_env_cfg(task).events["pd_gains"]
  assert ev.params["kp_range"] == (0.75, 1.5)
  assert ev.params["kd_range"] == (0.5, 2.0)


@pytest.mark.parametrize(
  "task",
  [
    # 已发布的 nailong 链（equality 手 + 已发布 checkpoint）
    "gaia20_nailong_tip_z",
    "gaia20_nailong_tip_y",
    "gaia20_nailong_tip_z_slow",
    "gaia20_nailong_tip_z_slow_hora",
    "gaia20_nailong_tip_z_slow_hora_s2",
    # 球/方块非-HORA +Z 基线
    "gaia20_agility_ball_tip_z",
    "gaia20_cube_tip_z",
  ],
)
def test_no_torque_randomization_outside_the_ball_cube_hora_chain(task):
  """球/方块 HORA 之外的任务训练时都不开扭矩 DR，保持 byte-identical。"""
  assert "effort_limits" not in load_env_cfg(task).events


def test_play_mode_strips_torque_randomization():
  """跟其它 startup DR 事件一样，play 全剥——评估跑名义物理。"""
  cfg = load_env_cfg("gaia20_agility_ball_tip_z_slow_hora", play=True)
  assert "effort_limits" not in cfg.events


# --- the agent config -----------------------------------------------------


@pytest.mark.parametrize("task", HORA_TASKS)
def test_the_actor_reads_both_groups_and_the_critic_does_not(task):
  cfg = load_rl_cfg(task)
  assert tuple(cfg.obs_groups["actor"]) == ("policy", "priv_info")
  assert tuple(cfg.obs_groups["critic"]) == ("critic",)


@pytest.mark.parametrize("task", HORA_TASKS)
def test_the_actor_is_a_hora_actor_configured_for_this_env(task):
  """A model history_length that disagrees with the env's would un-flatten the
  observation into the wrong frames -- right shape, wrong semantics, no error."""
  actor = load_rl_cfg(task).actor
  assert actor.class_name.endswith(":HoraActor")
  assert actor.history_length == HORA_HISTORY_LENGTH
  assert actor.num_proprio_terms == len(
    load_env_cfg(task).observations["policy"].terms
  )
  assert actor.priv_group == "priv_info"
  # Same policy head as the +Z_slow checkpoints; only the input differs.
  assert actor.hidden_dims == (512, 256, 128)


@pytest.mark.parametrize("task", HORA_TASKS)
def test_the_actor_window_is_short_and_the_estimator_window_is_long(task):
  """The two must not be the same number.

  MEASURED: giving the actor all 30 frames inflates its first layer 5.8x and
  trains to incoherent agitation (43 % aligned, coherence 0.261 at iteration
  250, against 100 % / 0.591 for +Z_slow). The reference keeps them separate --
  a 3-frame ``obs_buf`` for the actor, a 30-frame buffer for ``adapt_tconv``.
  """
  actor = load_rl_cfg(task).actor
  assert actor.actor_frames == HORA_ACTOR_FRAMES
  assert actor.actor_frames < actor.history_length
  # The actor sees exactly the baseline's window, plus the latent.
  assert actor.actor_frames == HISTORY_LENGTH


def test_the_two_stages_differ_only_in_stage_and_algorithm():
  s1, s2 = load_rl_cfg(STAGE1), load_rl_cfg(STAGE2)

  assert s1.actor.stage == "stage1"
  assert s2.actor.stage == "stage2"
  assert s1.algorithm.class_name == "PPO"
  assert s2.algorithm.class_name.endswith(":HoraStage2")
  # The tuned PPO values carry across, so a later stage-3 fine-tune is a class
  # swap rather than a config rewrite.
  for field in ("learning_rate", "num_learning_epochs", "num_mini_batches", "gamma"):
    assert getattr(s1.algorithm, field) == getattr(s2.algorithm, field), field


def test_stage2_ships_without_a_teacher_and_the_runner_refuses_to_start():
  """The path does not exist until stage 1 has run, so it cannot be registered.

  Distilling from randomly initialized stage-1 weights trains without error and
  produces a policy that never learned anything, so the omission has to fail
  loudly rather than default.
  """
  from mjlab.tasks.registry import load_runner_cls
  from stella_reorientation.rl.hora.runner import HoraStage2Runner

  assert load_rl_cfg(STAGE2).algorithm.teacher_checkpoint == ""
  assert load_runner_cls(STAGE2) is HoraStage2Runner


def test_the_two_stages_log_to_separate_experiments():
  """Sharing a directory would mix a PPO run and a distillation run whose
  reward curves are not comparable."""
  assert load_rl_cfg(STAGE1).experiment_name == STAGE1
  assert load_rl_cfg(STAGE2).experiment_name == STAGE2
