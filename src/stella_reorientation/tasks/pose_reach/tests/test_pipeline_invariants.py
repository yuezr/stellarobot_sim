# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Pipeline invariant tests for the pose_reach task.

These tests verify critical pipeline invariants via config inspection and
behavior-level assertions (driving real task terms with fake assets) without
spinning up a MuJoCo environment.
"""

from __future__ import annotations

import math
import re
from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_error_magnitude,
  quat_from_angle_axis,
  quat_mul,
)

from stella_reorientation.assets.objects.inhand_object.hammer_cfg import (
  HAMMER_HANDLE_AXIS_LOCAL,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  NUM_SHAPES,
  TRAINED_CUBE_FAMILY,
  family_of,
  index_of,
)
from stella_reorientation.tasks.pose_reach.config.pose_reach_config import (
  GOAL_MIN_HANDLE_OFF_WRIST_Z_DEG,
)
from stella_reorientation.tasks.pose_reach.mdp import commands as commands_mdp
from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  active_body_id,
  active_collision_radius,
  read_active_root_pos_w,
  read_active_root_quat_w,
)
from stella_reorientation.tasks.pose_reach.mdp.commands import (
  InHandPoseReachCommand,
  InHandPoseReachCommandCfg,
)
from stella_reorientation.tasks.pose_reach.mdp.curriculums import AdaptiveGoalCurriculum
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  AXES,
  BUCKET_AT_LIMIT,
  ROT_LIMIT_MAX_RAD,
  ROT_LIMIT_START_RAD,
  ROT_LIMIT_STEP_RAD,
  TRANS_LIMIT_MAX_M,
  TRANS_LIMIT_START_M,
  GoalWorkspace,
  bucket_counter_attrs,
  handle_off_wrist_z_deg,
  positions_are_admissible,
)
from stella_reorientation.tasks.pose_reach.pose_reach_constants import (
  TAG_IN_PALM_POS,
  TAG_IN_PALM_QUAT_WXYZ,
)
from stella_reorientation.tasks.pose_reach.pose_reach_env_cfg import (
  make_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.tests.fakes import (
  fake_active_shape_ids,
  install_fake_objects,
  make_command_manager,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


#: A second family, so per-family behaviour is tested with two families rather
#: than with one family and an assertion that cannot tell them apart.
_OTHER_FAMILY = "cyl_42"


def _train_cfg():
  return make_pose_reach_env_cfg()


def _play_cfg():
  return gaiapro_hand_pose_reach_env_cfg(play=True)


# ---------------------------------------------------------------------------
# 1. Disturbance scheduling: interval-based, not every-step
# ---------------------------------------------------------------------------


@pytest.mark.pipeline
class TestDisturbanceScheduling:
  """Disturbance events must use interval-based scheduling so forces are
  applied intermittently, not on every simulation step."""

  def test_object_disturbance_force_uses_interval_mode(self):
    cfg = _train_cfg()
    event = cfg.events["object_disturbance_force"]
    assert event.mode == "interval", (
      f"object_disturbance_force must use 'interval' mode, got '{event.mode}'"
    )

  def test_object_disturbance_force_has_nonzero_interval(self):
    cfg = _train_cfg()
    event = cfg.events["object_disturbance_force"]
    lo, hi = event.interval_range_s
    assert lo > 0 and hi > 0, f"interval_range_s must be positive, got ({lo}, {hi})"
    assert hi >= lo, "interval upper bound must be >= lower bound"

  def test_no_disturbance_events_use_step_mode(self):
    """No event with 'disturbance' in its name should run every step."""
    cfg = _train_cfg()
    for name, event in cfg.events.items():
      if "disturbance" in name and "reset" not in name:
        assert event.mode != "step", (
          f"Event '{name}' should not use 'step' mode for disturbances"
        )

  def test_the_interval_leaves_room_for_a_success_hold(self):
    """The shortest gap between two kicks must outlast the hold window.

    Success is "inside 10 deg / 10 mm for ``success_hold_steps`` consecutive
    steps", so it is a statement about a *window* of quiet steps -- and this
    event ends that quiet at random. A kick displaces the object several mm at
    any speed the event can draw, which is a large fraction of the 10 mm bound,
    so a window that does not fit between two kicks is a window the criterion
    cannot award.

    This is a design rule, not a physical impossibility: a light enough kick
    might leave the object inside the bound and the hold alive through it. The
    rule is what stops the schedule from being *built* so that no draw can ever
    fit -- which is what the shipped (0.6, 1.8) s was, 0.6 s of floor against a
    1.0 s window. Both numbers are read off the config rather than written here,
    so changing either has to bring the other along.
    """
    cfg = _train_cfg()
    event = cfg.events["object_disturbance_force"]
    command = cfg.commands["pose_reach_command"]

    control_dt = cfg.sim.mujoco.timestep * cfg.decimation
    hold_window = command.success_hold_steps * control_dt
    lo, _hi = event.interval_range_s

    assert lo > hold_window, (
      f"the shortest disturbance interval ({lo} s) does not outlast the "
      f"{command.success_hold_steps}-step hold window ({hold_window} s), so the "
      "schedule admits draws where no hold can fit between two kicks"
    )


# ---------------------------------------------------------------------------
# 2. Play config overrides: DR events disabled
# ---------------------------------------------------------------------------


@pytest.mark.pipeline
class TestPlayConfigOverrides:
  """Play (evaluation) config must disable domain randomization so that
  policy evaluation uses nominal physics parameters."""

  # DR event keys that must be removed in play mode
  _DR_EVENTS = [
    "object_com",
    "robot_friction",
    "robot_geom_size",
    "contact_params",
    "object_size",
    "object_mass",
    "pd_gains",
    "robot_dof_damping",
    "robot_dof_armature",
    "robot_dof_frictionloss",
    "encoder_bias",
    "robot_link_inertia",
    "robot_link_mass",
  ]

  def test_dr_events_removed_in_play_config(self):
    cfg = _play_cfg()
    remaining = [k for k in self._DR_EVENTS if k in cfg.events]
    assert remaining == [], f"Play config still contains DR events: {remaining}"

  def test_disturbance_events_removed_in_play_config(self):
    cfg = _play_cfg()
    remaining = [k for k in cfg.events if "disturbance" in k and "reset" not in k]
    assert remaining == [], (
      f"Play config still contains disturbance events: {remaining}"
    )

  def test_observation_corruption_disabled_in_play_config(self):
    cfg = _play_cfg()
    policy_group = cfg.observations["policy"]
    assert policy_group.enable_corruption is False, (
      "Play config must disable observation corruption for policy group"
    )

  def test_curriculum_cleared_in_play_config(self):
    cfg = _play_cfg()
    assert len(cfg.curriculum) == 0, (
      f"Play config must have empty curriculum, got {list(cfg.curriculum.keys())}"
    )

  def test_train_config_has_dr_events(self):
    """Sanity check: training config should contain the DR events."""
    cfg = _train_cfg()
    present = [k for k in self._DR_EVENTS if k in cfg.events]
    assert len(present) >= 10, (
      f"Training config should have most DR events, only found {len(present)}"
    )


# ---------------------------------------------------------------------------
# 3. Observation encoding: goal orientation uses 6D representation
# ---------------------------------------------------------------------------


@pytest.mark.pipeline
class TestObservationEncoding:
  """Goal orientation error must use 6D rotation encoding, not scalar or
  quaternion, to avoid representation discontinuities."""

  def test_cube_ori_error_uses_6d_function(self):
    cfg = _train_cfg()
    policy_terms = cfg.observations["policy"].terms
    ori_term = policy_terms["cube_ori_error"]
    func_name = ori_term.func.__name__
    assert func_name == "goal_rot_err_6d", (
      f"cube_ori_error must use goal_rot_err_6d, got '{func_name}'"
    )

  def test_critic_ori_error_uses_6d_function(self):
    cfg = _train_cfg()
    critic_terms = cfg.observations["critic"].terms
    ori_term = critic_terms["cube_ori_error"]
    func_name = ori_term.func.__name__
    assert func_name == "goal_rot_err_6d", (
      f"critic cube_ori_error must use goal_rot_err_6d, got '{func_name}'"
    )

  def test_goal_rot_err_6d_returns_6_columns(self):
    """Behavior contract: goal_rot_err_6d returns a (num_envs, 6) tensor."""
    from stella_reorientation.tasks.pose_reach.mdp.observations import goal_rot_err_6d

    num_envs = 3
    env = _make_obs_env(num_envs=num_envs)
    result = goal_rot_err_6d(env, command_name="pose_reach_command")
    assert result.shape == (num_envs, 6), (
      f"goal_rot_err_6d must return shape (N, 6), got {tuple(result.shape)}"
    )


# ---------------------------------------------------------------------------
# 4. Command success counting: goal_reach_count incremented on hold_complete
# ---------------------------------------------------------------------------


@pytest.mark.pipeline
class TestCommandSuccessCounting:
  """goal_reach_count must be incremented exactly when success_achieved fires
  (after success_hold_steps consecutive within-threshold steps).

  These tests drive a real InHandPoseReachCommand backed by fake entities and
  assert observable state changes, instead of pattern-matching against the
  method source.
  """

  def test_within_threshold_for_hold_steps_increments_goal_reach_count(self):
    """Holding within threshold for success_hold_steps ticks increments
    goal_reach_count by exactly 1 and fires success_achieved on that step."""
    cmd = _make_pose_reach_command(num_envs=1)
    # Force "within threshold" by aligning object quat with goal quat.
    _align_object_with_goal(cmd)

    success_hold_steps = cmd.cfg.success_hold_steps
    assert cmd.goal_reach_count.item() == 0

    for tick in range(success_hold_steps):
      cmd._update_command()
      if tick < success_hold_steps - 1:
        assert cmd.goal_reach_count.item() == 0, (
          f"goal_reach_count incremented prematurely at tick {tick}"
        )
        assert not cmd._success_achieved.any()

    assert cmd.goal_reach_count.item() == 1, (
      "goal_reach_count must increment by 1 after success_hold_steps "
      "consecutive within-threshold ticks"
    )
    assert cmd._success_achieved.all(), "success_achieved must fire on the success step"

  def test_goal_switches_after_goal_switch_delay_in_success_window(self):
    """After entering the success window, holding for ``goal_switch_delay``
    ticks must trigger ``_goal_switched`` and resample the goal quaternion.

    Once the switch fires, the state machine resets to the approaching
    phase: ``in_success_window`` clears and ``window_timer`` returns to 0.
    """
    cmd = _make_pose_reach_command(num_envs=1)
    _align_object_with_goal(cmd)

    success_hold_steps = cmd.cfg.success_hold_steps
    goal_switch_delay = cmd.cfg.goal_switch_delay

    for _ in range(success_hold_steps):
      cmd._update_command()
    assert cmd.in_success_window.all()
    goal_before_switch = cmd.goal_quat_w.clone()

    # After ``success_hold_steps`` ticks, window_timer == 1. We need
    # ``goal_switch_delay - 1`` more ticks for window_timer to reach
    # goal_switch_delay and trigger the switch on that same tick.
    extra_ticks_until_switch = goal_switch_delay - 1
    for _ in range(extra_ticks_until_switch):
      cmd._update_command()

    assert cmd._goal_switched.all(), (
      "_goal_switched must fire on the step window_timer reaches goal_switch_delay"
    )
    # New goal sampled (vanishing probability of an exact match).
    assert not torch.allclose(cmd.goal_quat_w, goal_before_switch, atol=1e-3)
    # State machine resets back to approaching.
    assert not cmd.in_success_window.any()
    assert cmd.window_timer.item() == 0

  def test_two_phase_state_machine_progression(self):
    """Both APPROACHING and SUCCESS_WINDOW phases must be reachable: from
    out-of-window the env transitions into in_success_window after
    success_hold_steps consecutive within-threshold ticks."""
    cmd = _make_pose_reach_command(num_envs=2)
    _align_object_with_goal(cmd)

    assert not cmd.in_success_window.any(), "must start in approaching phase"

    for _ in range(cmd.cfg.success_hold_steps):
      cmd._update_command()

    assert cmd.in_success_window.all(), (
      "must transition to success window after holding within threshold"
    )

  def test_goal_reach_count_not_incremented_while_in_success_window(self):
    """While already in the success window, additional within-threshold
    ticks must not bump goal_reach_count (it only increments on the
    approaching→success transition)."""
    cmd = _make_pose_reach_command(num_envs=1)
    _align_object_with_goal(cmd)

    for _ in range(cmd.cfg.success_hold_steps):
      cmd._update_command()
    assert cmd.goal_reach_count.item() == 1
    assert cmd.in_success_window.all()

    # Stay in success window for a few ticks (still < goal_switch_delay).
    extra_ticks = max(1, cmd.cfg.goal_switch_delay // 2)
    for _ in range(extra_ticks):
      cmd._update_command()

    assert cmd.goal_reach_count.item() == 1, (
      "goal_reach_count must not increment while already in success window"
    )


# ---------------------------------------------------------------------------
# 4a. The goal's frame: POISE Eq. (1) is palm-relative, and the world pair is
#     the per-step cache everything downstream reads
# ---------------------------------------------------------------------------


def _rig_carry(num_envs: int) -> tuple[torch.Tensor, torch.Tensor]:
  """A world rigid transform, as ``(pos, quat)``, wide enough to be unmissable.

  Both halves sit well outside the criterion -- 0.15 m is 15x the 10 mm bar and
  60 deg is 6x the 10 deg one -- so a goal left behind in the world while the
  hand moved cannot be mistaken for one that moved with it. The quat is already
  expanded to ``(num_envs, 4)``: ``quat_mul`` in ``lab_api`` raises on a shape
  mismatch rather than broadcasting.
  """
  quat = quat_from_angle_axis(
    torch.tensor(math.radians(60.0)), torch.tensor([1.0, 0.0, 0.0])
  )
  return torch.tensor([0.15, 0.0, 0.0]), quat.expand(num_envs, 4).contiguous()


def _carry_the_rig(cmd: InHandPoseReachCommand) -> None:
  """Move the palm **and** the object by the same world rigid transform.

  This is the arm moving: the wrist is what a real deployment drives, and the
  hand-object configuration is what it carries along with it. Nothing else in
  this suite can produce that motion -- GaiaPro's base is a fixed mocap body
  with no wrist actuator (``auto_wrap_fixed_base_mocap``), so in both the fake
  and the real sim the palm's pose is a constant and the difference between a
  palm-anchored goal and a world-anchored one is invisible.
  """
  env = cmd._env
  pos, quat = _rig_carry(env.num_envs)

  robot_pose = env.scene["robot"].data.body_link_pose_w
  palm = robot_pose[:, cmd.palm_body_id].clone()
  robot_pose[:, cmd.palm_body_id, :3] = quat_apply(quat, palm[:, :3]) + pos
  robot_pose[:, cmd.palm_body_id, 3:] = quat_mul(quat, palm[:, 3:7])

  # The object is reached the same way ``_align_object_with_goal`` reaches it --
  # through ``[rows, active_body_id]`` -- rather than through a ``[:, body]``
  # slice, which would broadcast over the body axis and land on the right element
  # only while there is exactly one family.
  rows = torch.arange(env.num_envs, device=env.device)
  body = active_body_id(env)
  object_pos = env.sim.data.xpos[rows, body].clone()
  object_quat = env.sim.data.xquat[rows, body].clone()
  env.sim.data.xpos[rows, body] = quat_apply(quat, object_pos) + pos
  env.sim.data.xquat[rows, body] = quat_mul(quat, object_quat)


#: How many control steps to run after carrying the rig. One would be enough to
#: prove the per-step refresh; two is kept, and no more, because a switch inside
#: the window would re-draw the goal -- which re-expresses it from the new palm
#: pose on any implementation, repairing a stale cache and hiding the regression
#: this is here to catch.
_CARRY_TICKS = 2


def _step(cmd: InHandPoseReachCommand) -> None:
  """Advance the command term's own state machine, without an env to step."""
  for _ in range(_CARRY_TICKS):
    cmd._update_command()


def _reach_errors(cmd: InHandPoseReachCommand) -> tuple[torch.Tensor, torch.Tensor]:
  """The two Eq. (1) errors, read off the cached goal exactly as the criterion does.

  Deliberately *not* via ``_express_goal_in_world``: these tests ask whether the
  pipeline keeps that cache current, so a helper that refreshed it first would
  answer its own question.
  """
  env = cmd._env
  return (
    quat_error_magnitude(read_active_root_quat_w(env), cmd.goal_quat_w),
    cmd._position_error(),
  )


def _assert_the_world_goal_is_the_palm_goal_expressed(
  cmd: InHandPoseReachCommand,
) -> None:
  """``goal_*_w`` is Eq. (1)'s palm pose read into the world, to the bit.

  Bitwise rather than approximately: both sides are the same two torch ops on
  the same two inputs, so anything above zero is a second, subtly different
  expression of the goal rather than float noise.
  """
  pose = cmd.robot.data.body_link_pose_w[:, cmd.palm_body_id]
  palm_pos_w, palm_quat_w = pose[:, :3], pose[:, 3:7]

  assert torch.equal(cmd.goal_quat_w, quat_mul(palm_quat_w, cmd.goal_quat_palm)), (
    "goal_quat_w is not the palm-relative goal expressed from the palm's pose"
  )
  assert torch.equal(
    cmd.goal_pos_w, palm_pos_w + quat_apply(palm_quat_w, cmd.goal_pos_palm)
  ), "goal_pos_w is not the palm-relative goal expressed from the palm's pose"


@pytest.mark.pipeline
class TestGoalFrameAnchoring:
  """The goal is a pose *in the palm frame*; the world pair is a cache.

  POISE Eq. (1) defines the task against ``^H T_O`` -- the object relative to the
  hand -- so ``goal_quat_palm`` / ``goal_pos_palm`` are the goal and
  ``goal_quat_w`` / ``goal_pos_w`` are what that goal looks like from the world
  *this* step. Everything downstream (observations, the reward, the ghost, the
  eval tooling) reads the world pair, which is why the cache exists at all.

  On this rig the two are numerically identical within an episode, and no other
  test in the suite can tell them apart: the palm never moves. That is exactly
  what makes the anchoring worth pinning here -- the property is invisible until
  the day the arm moves, and then it is the difference between commanding an
  object pose and commanding a point in the room.
  """

  def test_the_world_goal_is_the_palm_goal_re_expressed_every_step(self):
    """The *expression* itself, to the bit, on both of the paths that write it.

    A draw and a step are two different write sites (``_sample_goal_in_palm``
    and ``_update_command``), and a wrong composition -- the operands swapped,
    the tag frame used instead of the palm -- is invisible on this rig, where
    both frames coincide with the world. It is compared bitwise because it is
    the *same two torch ops on the same two inputs*: anything above zero is a
    second, subtly different expression of the goal rather than float noise.

    What this cannot see is a cache that is never refreshed at all -- with the
    palm fixed, a stale world goal and a current one are the same tensor. That
    is the next test's job.
    """
    cmd = _make_pose_reach_command(num_envs=4)
    _assert_the_world_goal_is_the_palm_goal_expressed(cmd)

    for _ in range(3):
      cmd._update_command()
    _assert_the_world_goal_is_the_palm_goal_expressed(cmd)

  def test_the_goal_rides_the_wrist_and_the_palm_relative_goal_does_not_move(self):
    """Carrying the hand moves the world goal by *exactly* the same rigid motion.

    ``goal_pos_palm`` / ``goal_quat_palm`` are the goal; a moved wrist must leave
    them alone and re-state the world pair. A goal whose world pose were written
    once at the draw would instead sit still while the hand moved under it, i.e.
    the hand would be asked for a different object pose than the one commanded.

    The carry is followed by *stepping the pipeline* rather than by calling
    ``_express_goal_in_world`` here. A helper that refreshed the cache itself
    would repair the very thing under test: the regression this forbids is a
    cache that is only written at the draw, and a test that writes it again by
    hand passes against that regression and against the fix alike.
    """
    cmd = _make_pose_reach_command(num_envs=3)
    goal_quat_palm_before = cmd.goal_quat_palm.clone()
    goal_pos_palm_before = cmd.goal_pos_palm.clone()
    goal_quat_w_before = cmd.goal_quat_w.clone()
    goal_pos_w_before = cmd.goal_pos_w.clone()

    _carry_the_rig(cmd)
    _step(cmd)

    assert torch.equal(cmd.goal_quat_palm, goal_quat_palm_before)
    assert torch.equal(cmd.goal_pos_palm, goal_pos_palm_before)

    _, quat = _rig_carry(cmd.num_envs)
    pos = torch.tensor([0.15, 0.0, 0.0])
    # Rotation compared as an angle rather than component-wise: a quaternion and
    # its negation are the same rotation, and the two association orders of this
    # composition can land on either.
    assert (
      float(
        quat_error_magnitude(cmd.goal_quat_w, quat_mul(quat, goal_quat_w_before)).max()
      )
      < 1e-6
    )
    assert (
      float(
        (cmd.goal_pos_w - (quat_apply(quat, goal_pos_w_before) + pos))
        .norm(dim=-1)
        .max()
      )
      < 1e-6
    )
    # ...and the carry was big enough to have been visible, so the assertions
    # above are not satisfied by a goal that simply did not move.
    assert float((cmd.goal_pos_w - goal_pos_w_before).norm(dim=-1).min()) > 0.1

  def test_a_reach_survives_carrying_the_whole_rig(self):
    """Hand and object carried together: a reach stays a reach.

    Eq. (1)'s errors are invariants of a rigid transform applied to both poses at
    once -- that is what makes the goal a *relative* one. So a configuration that
    was on target has to still be on target after the arm carries it elsewhere,
    with the object undisturbed relative to the hand.

    This is the deploy-relevant statement and the one that fails loudest if the
    goal is ever pinned to the world: the goal would stay put, the object would
    ride the hand, and a perfect grasp would read as a 0.15 m miss.
    """
    cmd = _make_pose_reach_command(num_envs=3)
    _align_object_with_goal(cmd)

    ori_before, pos_before = _reach_errors(cmd)
    assert float(ori_before.max()) == 0.0
    assert float(pos_before.max()) == 0.0

    _carry_the_rig(cmd)
    _step(cmd)
    ori_after, pos_after = _reach_errors(cmd)

    # 1e-6 rad is ~6e-5 deg: the float32 noise of composing two quaternions
    # (measured at 1.8e-7 here), four orders below the 10 deg / 10 mm criterion.
    assert float(ori_after.max()) < 1e-6, (
      "carrying the rig moved the object relative to a palm-anchored goal"
    )
    assert float(pos_after.max()) < 1e-6, (
      "carrying the rig moved the object relative to a palm-anchored goal"
    )


@pytest.mark.pipeline
class TestGoalSwitchDelay:
  """Why ``goal_switch_delay`` is 2: the smallest dwell that pays the 45.

  POISE Sec. III has no dwell -- "A new target is *then* sampled without
  resetting the hand-object state" -- so the value is not a task parameter but
  the length of the shortest window in which Eq. (7)'s ``45 c_t`` survives being
  handed from the command term to the reward. ``goal_completion_reward`` reads
  ``success_achieved`` one control step stale (``reward_manager.compute`` runs
  before ``command_manager.compute``), and the command term clears that flag on
  the step it retires the goal. Below 2 the bonus is set and erased inside the
  same step, and the term the paper weighs 90x the per-step hold pays nothing.
  """

  def test_the_shipped_task_dwells_for_exactly_two_steps(self):
    """The value the run actually trains under, and not just the ones it could.

    The tests below prove what each delay *does*; this pins which one is shipped,
    so moving it is a decision someone makes on purpose. The binding layer passes
    it explicitly (``build_pose_reach_commands``), so the default alone would not
    be enough to notice; the four-way parity table in
    ``test_pose_reach_criterion`` keeps the eval tooling in step with whichever
    value this is.
    """
    shipped = gaiapro_hand_pose_reach_env_cfg().commands["pose_reach_command"]

    assert shipped.goal_switch_delay == 2

  def test_a_reach_retires_the_goal_exactly_one_step_after_the_success_step(self):
    """The switch is *after* the reach, never on it.

    On the success step ``window_timer`` is zeroed and incremented to 1 in the
    same call, so the switch is due the moment the hold completes -- and the
    state machine deliberately holds one step past it. Both halves are asserted:
    a switch on the success step would erase the bonus, and a switch any later
    would rebuild the second 0.5-per-step phase the delay exists to remove.
    """
    cmd = _make_pose_reach_command(
      num_envs=1, success_hold_steps=3, goal_switch_delay=2
    )
    _align_object_with_goal(cmd)

    goal_before = cmd.goal_quat_w.clone()
    for _ in range(cmd.cfg.success_hold_steps - 1):
      cmd._update_command()

    assert not cmd.success_achieved.any(), "the reach came early"
    assert not cmd.goal_switched.any(), "the goal was retired before it was reached"

    cmd._update_command()
    assert cmd.success_achieved.all(), (
      "the reach did not fire on the hold-complete tick"
    )
    assert not cmd.goal_switched.any(), (
      "the goal was retired on the success step -- the 45 is read one step stale "
      "and would never have been seen"
    )
    assert cmd.goal_reach_count.item() == 1
    assert torch.equal(cmd.goal_quat_w, goal_before), "the goal moved before the switch"

    cmd._update_command()
    assert cmd.goal_switched.all(), (
      "the goal must be retired on the step after the reach"
    )
    assert not cmd.success_achieved.any(), "a retired goal's verdict must be cleared"
    assert cmd.goal_reach_count.item() == 1

  @pytest.mark.parametrize(
    "goal_switch_delay, expected_payments", [(2, 1), (1, 0), (0, 0)]
  )
  def test_only_a_dwell_of_two_lets_the_completion_bonus_be_read(
    self, goal_switch_delay: int, expected_payments: int
  ):
    """Read the flag in the manager's order, and count what the reward would pay.

    ``reward_manager.compute()`` runs before ``command_manager.compute()``
    (``manager_based_rl_env.py:433`` vs ``:449``), so the sequence the reward
    actually sees is the flag read *before* each tick -- read after ticking and
    this would count the set sequence, which is one step early and would call
    every delay correct.
    """
    cmd = _make_pose_reach_command(
      num_envs=1, success_hold_steps=3, goal_switch_delay=goal_switch_delay
    )
    _align_object_with_goal(cmd)

    # Six steps is structurally enough to contain the whole cycle and too few to
    # contain a second one: after the switch the hold restarts from zero, so a
    # repeat reach could not be read before step 8.
    #
    # ``goal_switched`` is sampled inside the loop rather than after it: it is a
    # per-tick flag that the next tick overwrites, so reading it once at the end
    # reads the last tick -- False for every delay here -- and the test would
    # pass on a goal that was never retired at all.
    paid = []
    switched = []
    for _ in range(6):
      paid.append(bool(cmd.success_achieved.item()))
      cmd._update_command()
      switched.append(bool(cmd.goal_switched.item()))

    assert any(switched), "no switch happened, so nothing was measured"
    assert sum(paid) == expected_payments, (
      f"goal_switch_delay={goal_switch_delay} paid the 45 {sum(paid)} times, "
      f"expected {expected_payments} (paid sequence: {paid})"
    )


# ---------------------------------------------------------------------------
# 4b. 6D goal contract: one limit per rollout, a dual criterion, per-bucket
#     evidence
# ---------------------------------------------------------------------------


def _pin_goal_limits(monkeypatch, rot, trans) -> None:
  """Make the command term read fixed per-family stage limits at reset.

  Patched where the command term *looks the name up* rather than on
  :mod:`...mdp.curriculums`: the import is a name binding, so patching the
  defining module would leave the command term's own reference on the real
  curriculum and the test would quietly assert against the full range.
  """
  rot_t = torch.as_tensor(rot, dtype=torch.float32)
  trans_t = torch.as_tensor(trans, dtype=torch.float32)

  def _limits(_env):
    return rot_t.clone(), trans_t.clone()

  monkeypatch.setattr(commands_mdp, "get_goal_limits", _limits)


#: Replayed before each object orientation in the anchoring test, so the drawn
#: increments are the *same* quaternions across orientations and the invariance
#: under test becomes a float comparison rather than a distribution argument.
_ANCHOR_SEED = 20260921


def _full_range_limits() -> tuple[torch.Tensor, torch.Tensor]:
  return (
    torch.full((NUM_SHAPES,), ROT_LIMIT_MAX_RAD),
    torch.full((NUM_SHAPES,), TRANS_LIMIT_MAX_M),
  )


@pytest.mark.pipeline
class TestGoalRolloutContract:
  """The 6D goal: one limit per rollout, a dual criterion, per-bucket evidence.

  POISE Sec. IV-C schedules the *amplitude*, so the limit a rollout draws against
  is fixed at the episode reset while the goal itself is redrawn many times
  before that rollout ends. Each test here guards a failure that is silent:

    * a limit re-read at every goal advance looks exactly like a working
      curriculum and destroys "一次 rollout 同一个限制";
    * a threshold that moves inside a rollout makes "hold for N steps" mean N
      steps of a predicate that changed;
    * a criterion that checks only one half reports success for a goal the object
      never reached.
  """

  NUM_ENVS = 2

  # ``success_hold_steps=1, goal_switch_delay=1``: one within-threshold tick both
  # awards the goal and advances it, so a test can reach the advance path in a
  # single ``_update_command``.
  FAST_STAGE = dict(success_hold_steps=1, goal_switch_delay=1)

  def _rollout(self, monkeypatch, num_envs, rot, trans, **kwargs):
    """A command term with this rollout's limits pinned, already reset."""
    cmd = _make_pose_reach_command(num_envs, **kwargs)
    _pin_goal_limits(monkeypatch, rot, trans)
    cmd.reset(torch.arange(num_envs))
    return cmd

  # -- the rollout's limits ---------------------------------------------------

  def test_without_a_curriculum_the_rollout_samples_the_full_range(self):
    """``cfg.curriculum.clear()`` is what play and eval do, so a run without the
    curriculum term must sample 180 deg / 30 mm -- not the 5 deg first stage, and
    not fail."""
    cmd = _make_pose_reach_command(self.NUM_ENVS)
    cmd.reset(torch.arange(self.NUM_ENVS))
    assert torch.allclose(
      cmd.rot_limit_env, torch.full((self.NUM_ENVS,), ROT_LIMIT_MAX_RAD)
    )
    assert torch.allclose(
      cmd.trans_limit_env, torch.full((self.NUM_ENVS,), TRANS_LIMIT_MAX_M)
    )

  def test_each_env_adopts_its_own_familys_limits(self, monkeypatch):
    """Per-object progress: with two families in the scene, each env draws
    against *its* family's limit. One shared scalar would pass every aggregate
    assertion in this file and still be the wrong curriculum."""
    cube = index_of(TRAINED_CUBE_FAMILY)
    other = index_of(_OTHER_FAMILY)
    rot, trans = _full_range_limits()
    rot[cube], trans[cube] = 0.1, 0.01
    rot[other], trans[other] = 0.3, 0.02

    cmd = self._rollout(
      monkeypatch,
      2,
      rot,
      trans,
      families=(TRAINED_CUBE_FAMILY, _OTHER_FAMILY),
    )

    assert cmd.rot_limit_env.tolist() == pytest.approx([0.1, 0.3])
    assert cmd.trans_limit_env.tolist() == pytest.approx([0.01, 0.02])

  def test_a_mid_rollout_goal_advance_does_not_reread_the_limits(self, monkeypatch):
    """Risk 4, directly: the goal is redrawn inside the rollout, and re-reading
    the curriculum there would let a bump another env of the same family earned
    move this env's limit mid-episode -- exactly what "one rollout, one limit"
    forbids. The limits *and* the thresholds derived from them must hold."""
    rot, trans = _full_range_limits()
    rot[:] = ROT_LIMIT_START_RAD
    trans[:] = TRANS_LIMIT_START_M
    cmd = self._rollout(monkeypatch, 8, rot, trans, **self.FAST_STAGE)
    limits_before = (cmd.rot_limit_env.clone(), cmd.trans_limit_env.clone())
    thresholds_before = (cmd.ori_threshold_env.clone(), cmd.pos_threshold_env.clone())

    # A curriculum that has since grown this family -- read again, it would
    # replace everything above.
    _pin_goal_limits(monkeypatch, *_full_range_limits())

    _align_object_with_goal(cmd)
    cmd._update_command()
    assert cmd.goal_switched.all(), (
      "the goal must have advanced for this assertion to mean anything"
    )

    assert torch.equal(cmd.rot_limit_env, limits_before[0])
    assert torch.equal(cmd.trans_limit_env, limits_before[1])
    assert torch.equal(cmd.ori_threshold_env, thresholds_before[0])
    assert torch.equal(cmd.pos_threshold_env, thresholds_before[1])

  def test_the_drawn_amplitude_never_exceeds_the_rollout_limit(self, monkeypatch):
    """The limit bounds the *draw*, on both axes, over many goals.

    The mixture puts 10% of the mass exactly at the limit, so a run of draws
    whose maximum stays well below it would mean the amplitude is scaled by
    something other than this rollout's stage."""
    num_envs = 16
    rot, trans = _full_range_limits()
    rot[:] = ROT_LIMIT_START_RAD
    trans[:] = TRANS_LIMIT_START_M
    cmd = self._rollout(monkeypatch, num_envs, rot, trans)

    # Measured from the *object*, which is what both halves are anchored to. A
    # regression back to a tag-frame rotation anchor shows up here immediately:
    # the object sits ~17 deg from that frame, so the amplitude would blow past
    # the stage limit on the first draw.
    object_quat_w = read_active_root_quat_w(cmd._env)
    object_pos_w = read_active_root_pos_w(cmd._env)

    rot_amp, pos_amp = [], []
    for _ in range(200):
      cmd._resample_command(torch.arange(num_envs))
      rot_amp.append(quat_error_magnitude(cmd.goal_quat_w, object_quat_w))
      pos_amp.append(torch.linalg.vector_norm(cmd.goal_pos_w - object_pos_w, dim=-1))
    rot_amp = torch.stack(rot_amp)
    pos_amp = torch.stack(pos_amp)

    assert (rot_amp <= ROT_LIMIT_START_RAD + 1e-5).all(), (
      f"rotation amplitude {float(rot_amp.max())} exceeded the stage limit"
    )
    assert (pos_amp <= TRANS_LIMIT_START_M + 1e-6).all(), (
      f"translation amplitude {float(pos_amp.max())} exceeded the stage limit"
    )
    # ...and the frontier is actually being probed, not merely never reached.
    assert float(rot_amp.max()) > 0.5 * ROT_LIMIT_START_RAD
    assert float(pos_amp.max()) > 0.5 * TRANS_LIMIT_START_M

  def test_the_rotation_is_anchored_to_the_object_not_to_a_frame_of_the_wrist(
    self, monkeypatch
  ):
    """``goal_quat = object_quat * q(axis, amp)`` -- drawn off the object itself.

    ``amp`` being a difficulty schedule rests entirely on this: a 5 deg stage has
    to mean the goal is 5 deg from where the object already is. Anchored to the
    tag frame instead -- a fixed orientation welded to the wrist that sits a
    median 16.8 deg off the grasped object -- the label and the difficulty become
    two different quantities, and the earliest stage ends up the hardest in the
    whole schedule.

    The measurement is made exact, rather than statistical, by **replaying the
    same RNG seed** for each object orientation. Under object anchoring the drawn
    increment is then literally the same quaternion ``q`` every time, and

        err_O = angle(O * q, O) = angle(q, identity) = amp

    is independent of ``O`` by construction -- so the per-orientation error
    sequences must come out *elementwise identical*, not merely similar in mean.
    That makes the invariance a float comparison instead of a distribution test
    that would need a sample-size argument to be trustworthy.

    Two things are asserted, catching different regressions:

      * the bound (``<= L``) fails the moment the anchor moves to a wrist frame:
        the object then sits tens of degrees from the goal's anchor, so the first
        draw blows past a 5 deg stage (measured: 95 deg);
      * the elementwise equality fails for an anchor that is *mostly* right --
        one that tracks the object but still lets the tag leak in, which the
        bound alone would sail past whenever the leak stayed under ``L``.
    """
    num_envs = 4
    rot, trans = _full_range_limits()
    rot[:] = ROT_LIMIT_START_RAD
    trans[:] = TRANS_LIMIT_START_M
    cmd = self._rollout(monkeypatch, num_envs, rot, trans)

    env = cmd._env
    ids = torch.arange(num_envs, device=env.device)
    rows = torch.arange(num_envs, device=env.device)
    body = active_body_id(env)

    # Far apart from each other, so "how far the object sits from any wrist-fixed
    # frame" differs a lot between them.
    orientations = [
      ((0.0, 0.0, 1.0), 0.0),
      ((1.0, 0.0, 0.0), math.pi / 2),
      ((0.0, 0.0, 1.0), math.pi / 2),
      ((0.0, 1.0, 0.0), math.pi),
    ]

    sequences = []
    for axis, angle in orientations:
      quat = (
        quat_from_angle_axis(
          torch.tensor(angle, device=env.device),
          torch.tensor(axis, device=env.device),
        )
        .expand(num_envs, 4)
        .contiguous()
      )
      env.sim.data.xquat[rows, body] = quat

      # The fake sim's ``forward`` is a no-op (``tests/fakes.py``), which is what
      # lets this write survive to the sampler -- in the real env a forward would
      # recompute ``xquat`` from ``qpos`` and discard it. Check the orientation
      # actually took, because if it ever stops taking, every iteration below
      # becomes the same run and the invariance assertions pass *vacuously*.
      observed = read_active_root_quat_w(env)
      assert quat_error_magnitude(observed, quat).max() < 1e-5, (
        "the object's orientation did not take; this test would otherwise "
        "compare four identical runs and pass for the wrong reason"
      )

      torch.manual_seed(_ANCHOR_SEED)
      errs = []
      for _ in range(200):
        cmd._resample_command(ids)
        errs.append(quat_error_magnitude(read_active_root_quat_w(env), cmd.goal_quat_w))
      sequences.append(torch.stack(errs))

    worst = max(float(s.max()) for s in sequences)
    assert worst <= ROT_LIMIT_START_RAD + 1e-5, (
      f"the drawn rotation reached {worst:.4f} rad against a stage limit of "
      f"{ROT_LIMIT_START_RAD:.4f}; the goal is not anchored to the object "
      f"(per-orientation maxima: "
      f"{[round(float(s.max()), 4) for s in sequences]})"
    )
    for i, (axis, angle) in enumerate(orientations[1:], start=1):
      assert torch.allclose(sequences[0], sequences[i], atol=1e-5), (
        f"the demand on a motionless policy moves with the object's orientation "
        f"(rotating the object by {angle:.3f} rad about {axis} changed it); "
        f"something other than the object is anchoring the rotation"
      )

  def test_a_zero_amplitude_goal_is_the_objects_own_position(self, monkeypatch):
    """At zero amplitude the goal is exactly where the object is -- both halves.

    That is what makes the first stage a real (if tiny) motion rather than a
    teleport, and it is the defining property of object anchoring: ``amp`` is the
    distance from the object on *both* halves. The tag frame is still where the
    goal is *expressed* (``goal_pos_tag`` / ``ref_pos_tag`` coincide), but it is
    no longer what the rotation is drawn against.

    **Read the name as "when the object's own position is a legal goal".** It is
    the anchor that is drawn from, and the anchor is the object's position only
    while that position is admissible -- see the two tests below for what happens
    when it is not. This fixture's workspace is wide enough that it always is.
    """
    cmd = self._rollout(
      monkeypatch, 3, torch.zeros(NUM_SHAPES), torch.zeros(NUM_SHAPES)
    )
    object_pos_w = read_active_root_pos_w(cmd._env)
    object_quat_w = read_active_root_quat_w(cmd._env)
    assert torch.allclose(cmd.goal_pos_w, object_pos_w, atol=1e-6)
    assert torch.allclose(cmd.goal_pos_tag, cmd.ref_pos_tag, atol=1e-6)
    assert quat_error_magnitude(cmd.goal_quat_w, object_quat_w).max() < 1e-6

  def test_an_illegal_anchor_is_projected_before_the_offset_is_drawn(
    self, monkeypatch
  ):
    """The anchor is repaired **first**, and the goal is measured from the repair.

    This is the whole change, and the order is the part that is easy to get
    backwards. Offsets are drawn *from* the anchor, so projecting after the draw
    would give ``raw + offset + repair`` -- a different point, and one whose
    tag-frame image no longer matches ``ref_pos_tag``, which is what the
    observations and deploy read. Both halves of that are asserted here: the tag
    moved off the object, and the goal's *offset from the tag* is still inside the
    amplitude.

    The base is a plane 2 mm below the fake palm and the object's radius is 10 mm,
    so the object's own position is inside the base's sphere: an illegal anchor
    with a repair the sampler could never have found by redrawing.
    """
    cmd = self._rollout(
      monkeypatch,
      4,
      torch.zeros(NUM_SHAPES),
      torch.full((NUM_SHAPES,), TRANS_LIMIT_MAX_M),
      base_plane_z=-0.002,
    )
    env = cmd._env
    radius = active_collision_radius(env)
    workspace = cmd._workspace()

    palm_pose_w = env.scene["robot"].data.body_link_pose_w[:, 0]
    object_pos_w = read_active_root_pos_w(env)
    raw = quat_apply_inverse(
      palm_pose_w[:, 3:7], object_pos_w - palm_pose_w[:, :3]
    )
    assert not positions_are_admissible(raw, radius, workspace).any(), (
      "the fixture is not testing anything unless the object's own position is "
      "illegal"
    )

    anchor = _anchor_in_palm(cmd)
    assert positions_are_admissible(anchor, radius, workspace).all()
    assert not torch.allclose(anchor, raw), (
      "the anchor must be the repair, not the object's position -- otherwise "
      "nothing was projected and the goal is the old one"
    )
    # The repair is one convex step: up until the ball clears the plane.
    assert anchor[:, :2].abs().max() < 1e-6
    assert float(anchor[0, 2]) == pytest.approx(0.0081, abs=1e-3)

    # And the goal is that anchor plus a draw, within the stage's amplitude.
    offset = cmd.goal_pos_palm - anchor
    assert torch.linalg.vector_norm(offset, dim=-1).max() <= TRANS_LIMIT_MAX_M + 1e-6

  def test_a_zero_amplitude_goal_is_the_projected_anchor(self, monkeypatch):
    """Zero amplitude, illegal anchor: the goal is the *repair*, not the object.

    The deliberate semantic change, stated as a test. The goal now carries a
    constant position bias equal to the projection distance -- one the fingers
    cannot move away, because the goal does not move with them -- so
    ``e_p`` is non-zero at a stage whose amplitude is zero. That is the intended
    trade: it turns "the object is buried in the palm" into "leave the palm",
    which is a demand no redraw could ever have expressed.
    """
    cmd = self._rollout(
      monkeypatch,
      4,
      torch.zeros(NUM_SHAPES),
      torch.zeros(NUM_SHAPES),
      base_plane_z=-0.002,
    )
    env = cmd._env
    object_pos_w = read_active_root_pos_w(env)

    assert not torch.allclose(cmd.goal_pos_w, object_pos_w, atol=1e-3), (
      "at zero amplitude the goal is the anchor, and the anchor is the repair"
    )
    assert torch.allclose(cmd.goal_pos_tag, cmd.ref_pos_tag, atol=1e-6), (
      "the tag still rides with the anchor: a zero draw means the two coincide"
    )
    # What the goal now demands, in the world frame, is the projection distance.
    bias = torch.linalg.vector_norm(cmd.goal_pos_w - object_pos_w, dim=-1)
    assert torch.allclose(
      bias, torch.full_like(bias, float(bias[0])), atol=1e-6
    ), "one workspace, one repair, the same bias for every env"
    assert float(bias[0]) == pytest.approx(0.0081, abs=1e-3)

  # -- thresholds -------------------------------------------------------------

  def test_thresholds_are_the_caps_at_full_range(self, monkeypatch):
    """The curriculum must not perturb the criterion at full range.

    The buffers stay per-env -- ``within_threshold``, the metrics and the
    policy-status report all read ``ori_threshold_env`` / ``pos_threshold_env`` --
    but as of the POISE rewrite they are filled with the caps rather than with
    ``min(cap, frac * L)``, so ``_enter_rollout`` writes the same number at every
    stage. (``approx`` because they land in a float32 tensor; 0.01 is not
    representable.)"""
    cmd = self._rollout(monkeypatch, 1, *_full_range_limits())
    assert cmd.ori_threshold_env.item() == pytest.approx(cmd.cfg.success_threshold)
    assert cmd.pos_threshold_env.item() == pytest.approx(cmd.cfg.pos_success_threshold)

  def test_the_thresholds_are_the_same_caps_at_the_first_stage(self, monkeypatch):
    """The criterion is fixed, so the first stage does **not** loosen it.

    This is the inverse of what the term used to do. It carried
    ``min(cap, 0.5 * L)``, which at the first stage put the rotation bar at
    2.5 deg -- below the residual error the hand actually settles at, so stage 1
    was not trivial there but *unreachable*, and the measured consequence was a
    run frozen at stage 1 for 1200 iterations.

    POISE Sec. V-A fixes the criterion at 10 deg / 10 mm with no stage scaling and
    takes the opposite route to a passable first stage: it draws the **goals**
    small rather than lowering the bar. At the shipped 5 deg / 10 mm start every
    draw is inside the criterion, so stage 1 is satisfiable by a hand that has
    barely learned to move -- that is the bootstrap, and the run starts earning a
    meaningful frontier rate at the stage whose boundary is past 10 deg. That
    front-loading lives in ``goal_sampling.amplitude_buckets``, which has no floor
    on purpose, not here.

    Worth keeping as a test precisely because it looks like a bug: a reader who
    knows the curriculum tightens over time will want to re-add the scaling.
    """
    rot, trans = _full_range_limits()
    rot[:] = ROT_LIMIT_START_RAD
    trans[:] = TRANS_LIMIT_START_M
    cmd = self._rollout(monkeypatch, 1, rot, trans)

    assert cmd.ori_threshold_env.item() == pytest.approx(
      cmd.cfg.success_threshold, abs=1e-6
    )
    assert cmd.pos_threshold_env.item() == pytest.approx(
      cmd.cfg.pos_success_threshold, abs=1e-9
    )

    # The caps here are this file's own (0.5 rad), so the *shipped* pair is read
    # off the real config: a 10 deg / 10 mm radius is what "reached" means, at
    # stage 1 and at full range alike.
    shipped = _train_cfg().commands["pose_reach_command"]
    assert math.degrees(shipped.success_threshold) == pytest.approx(10.0)
    assert shipped.pos_success_threshold == pytest.approx(0.010)
    assert shipped.success_hold_steps == 20

  def test_the_criterion_survives_the_reset_that_starts_the_episode(self):
    """The criterion is per-episode state, so the reset that *opens* the episode
    must not erase it.

    ``compute()`` is what publishes the metrics, and mjlab's ``CommandTerm.reset``
    zeroes every entry of ``self.metrics`` **in place**
    (``command_manager.py``:101-104). A metric that aliases a live buffer is
    therefore a write-through: the reset clears the buffer. Zeroing the two
    thresholds makes the episode's predicate ``err < 0``, which a vector norm can
    never satisfy -- so every episode of every env is unwinnable, ``hold_counter``
    never ticks, and the run reports zero successes while the *mean* error sits
    inside the criterion.

    Two assertions, on purpose:

    * the buffers hold the caps after the reset -- the failure a reader would
      eventually notice;
    * no metric shares storage with either buffer -- the failure that comes
      *back* the next time someone publishes live state, checked by ``data_ptr``
      rather than by value so a coincidentally-equal 0.0 cannot pass.

    The second is why this test exists. Nothing else in the suite calls
    ``compute()``, so everywhere else ``self.metrics`` still holds the
    ``torch.zeros`` placeholders installed in ``__init__`` and the in-place
    zeroing lands on a throwaway.
    """
    num_envs = self.NUM_ENVS
    cmd = _make_pose_reach_command(num_envs)

    cmd.compute(dt=0.02)
    cmd.reset(torch.arange(num_envs))

    assert cmd.ori_threshold_env.tolist() == pytest.approx(
      [cmd.cfg.success_threshold] * num_envs
    ), "the reset erased the orientation criterion"
    assert cmd.pos_threshold_env.tolist() == pytest.approx(
      [cmd.cfg.pos_success_threshold] * num_envs
    ), "the reset erased the position criterion"

    for buffer_name in ("ori_threshold_env", "pos_threshold_env"):
      buffer = getattr(cmd, buffer_name)
      aliased = [
        key
        for key, value in cmd.metrics.items()
        if value.data_ptr() == buffer.data_ptr()
      ]
      assert aliased == [], (
        f"metrics {aliased} alias the live {buffer_name}; CommandTerm.reset "
        "zeroes metrics in place, so publishing a buffer hands the reset a "
        "write-through into it"
      )

  # -- the dual criterion -----------------------------------------------------

  def test_a_goal_is_reached_only_with_both_halves(self):
    """Probed one half at a time: the other half is satisfied and the criterion
    still says no. A single-half criterion would report success in both cases."""
    delta = 0.05  # 10x the position cap, 4x the orientation cap
    # ``goal_switch_timeout=0``: this test wants the window held open forever, and
    # a 20 s window at dt=0.02 would otherwise outlive the expiry by design.
    cmd = _make_pose_reach_command(
      1, success_hold_steps=1, goal_switch_delay=1000, goal_switch_timeout=0.0
    )

    _align_object_with_goal(cmd)
    cmd._update_command()
    assert cmd.within_threshold.all(), "aligned on both halves must be within"

    # Position off, orientation exact.
    offset = torch.tensor([[delta, 0.0, 0.0]])
    _align_object_with_goal(cmd, pos_offset=offset)
    cmd._update_command()
    assert not cmd.within_threshold.any(), (
      "a goal the object never moved to must not count as reached"
    )
    assert (
      quat_error_magnitude(read_active_root_quat_w(cmd._env), cmd.goal_quat_w).item()
      < cmd.ori_threshold_env.item()
    ), "the orientation half was satisfied, so the failure has to be the position"

    # Orientation off, position exact.
    tilted = quat_mul(cmd.goal_quat_w, _rotation_about_x(1.0, 1))
    _align_object_with_goal(cmd, quat=tilted)
    cmd._update_command()
    assert not cmd.within_threshold.any()
    assert (
      torch.linalg.vector_norm(
        read_active_root_pos_w(cmd._env) - cmd.goal_pos_w, dim=-1
      )
      < cmd.pos_threshold_env
    ).all(), "the position half was satisfied, so the failure has to be the rotation"

  # -- per-bucket evidence ----------------------------------------------------

  def test_bucket_evidence_accumulates_per_goal_and_clears_at_the_reset(
    self,
  ):
    """The curriculum reads these counters at the episode boundary, so they have
    to cover the *whole* episode (not one goal), be credited to the bucket the
    reached goal came from (not the one drawn after it), and be cleared at the
    start of the next episode -- and only there."""
    num_envs = 32
    cmd = _make_pose_reach_command(num_envs, **self.FAST_STAGE)
    cmd.reset(torch.arange(num_envs))
    for axis in AXES:
      attempts_attr, _ = bucket_counter_attrs(axis)
      attempts = getattr(cmd, attempts_attr)
      assert (attempts.sum(dim=0) == 1).all(), "one attempt per axis per goal drawn"

    reached_rot = cmd.rot_bucket.clone()
    reached_trans = cmd.trans_bucket.clone()

    _align_object_with_goal(cmd)
    cmd._update_command()
    assert cmd.goal_switched.all(), "the goal must have advanced"

    rows = torch.arange(num_envs)
    for axis, reached in (("rot", reached_rot), ("trans", reached_trans)):
      attempts_attr, successes_attr = bucket_counter_attrs(axis)
      attempts = getattr(cmd, attempts_attr)
      successes = getattr(cmd, successes_attr)
      assert (attempts.sum(dim=0) == 2).all(), "the advanced goal adds an attempt"
      assert (successes.sum(dim=0) == 1).all(), "each env reached exactly one goal"
      assert (successes[reached, rows] == 1).all(), (
        "the success belongs to the bucket of the goal that was reached, not to "
        "the bucket of the goal drawn in its place"
      )

    cmd.reset(torch.arange(num_envs))
    for axis in AXES:
      attempts_attr, successes_attr = bucket_counter_attrs(axis)
      assert getattr(cmd, successes_attr).sum() == 0.0, "a new episode starts unproven"
      assert (getattr(cmd, attempts_attr).sum(dim=0) == 1).all(), (
        "and with exactly this episode's first goal"
      )

  def test_the_redraw_count_is_visible_in_the_metrics(self):
    """An inadmissible goal is accepted after a bounded number of redraws, so a
    workspace (or margin) set too tight degrades **quietly**: this count is the
    only early warning before a run just "looks strange".

    The cage sits 5 m away, which is far outside the projection's cap as well --
    4.5*sqrt(3) m of clamp against a 10 mm radius -- so both repairs refuse, every
    draw is refused, and the behaviour here is bitwise what it was before the
    projection existed. That is the point of the pairing: the *reject* counters
    are unchanged, and the new ones below say separately that the anchor was
    abandoned rather than quietly repaired.
    """
    ok_cmd = _make_pose_reach_command(4)
    ok_cmd.reset(torch.arange(4))
    ok_cmd._update_metrics()
    assert (ok_cmd.metrics["goal_draws"] == 1.0).all(), "one draw, first try"
    assert (ok_cmd.metrics["goal_inadmissible_frac"] == 0.0).all()
    assert (ok_cmd.metrics["anchor_projected_frac"] == 0.0).all()

    # Same scene, but the cage box sits 5 m away, so every draw is refused.
    stuck_cmd = _make_pose_reach_command(4, cage_center=5.0)
    stuck_cmd.reset(torch.arange(4))
    stuck_cmd._update_metrics()
    assert (
      stuck_cmd.metrics["goal_draws"] == float(stuck_cmd.cfg.max_goal_sample_attempts)
    ).all(), "the retry budget is spent, and then the draw is accepted anyway"
    assert (stuck_cmd.metrics["goal_inadmissible_frac"] == 1.0).all()
    assert (stuck_cmd.metrics["goal_redraws_exhausted_frac"] == 1.0).all()
    # 5 m away: the clamp is metres past a 10 mm cap, so the anchor is abandoned,
    # not repaired, and the goal keeps the sampler's last draw.
    assert (stuck_cmd.metrics["anchor_projected_frac"] == 0.0).all()
    assert (stuck_cmd.metrics["anchor_projection_cap_blocked_frac"] == 1.0).all()
    assert (stuck_cmd.metrics["anchor_projection_blocked_frac"] == 0.0).all()

  def test_a_repaired_anchor_is_not_an_inadmissible_goal(self):
    """The pair whose readings differ, and the reason they are two keys.

    The anchor here is illegal -- the base plane sits 2 mm under the fake palm
    and the object's radius is 10 mm -- so ``anchor_projected_frac`` is 1. But the
    goal handed to the policy is legal, so ``goal_inadmissible_frac`` is 0.
    Published under one name, the second number would have hidden the first: this
    is exactly the case that says "the workspace is fine, the object's own pose
    was not".

    The goal is legal because of the redraws and the backstop behind them: the
    repair lifts the anchor clear of the plane by a couple of millimetres, half
    the draws from it go back down, and the ones that drop further than the 10 mm
    projection cap are what the redraws are for. Measured over 500 resets: no
    illegal goal, ``goal_draws`` 1.8 of the 16.

    **Why the fixture is the base plane and not the cage corner.** It used to be
    the corner -- the box 5 mm off the palm, so the repair landed on it -- and
    that made this assertion a coin flip instead of a test. A draw of up to 30 mm
    from a box corner lands back inside about an eighth of the time, so the 16
    redraws get spent and the last draw is accepted anyway: over 200 resets
    ``goal_draws`` averaged 12.4 and the goal was left illegal in **27 % of
    resets**, which is a test that holds three runs in four. It went red on
    2026-10-12 on a change to which *rotation* axis the goals use -- and it is not
    that change's fault: with the uniform axis restored it still fails 4 runs in
    12. Read it as "a repaired anchor does not by itself make the goal legal"; the
    corner fixture was asserting the opposite of what it said.
    """
    cmd = _make_pose_reach_command(4, base_plane_z=-0.002)
    cmd.reset(torch.arange(4))
    cmd._update_metrics()
    metrics = cmd.metrics
    assert (metrics["anchor_projected_frac"] == 1.0).all(), "the anchor was repaired"
    assert (metrics["anchor_projection_cap_blocked_frac"] == 0.0).all()
    assert (metrics["goal_inadmissible_frac"] == 0.0).all(), "the goal is legal"

  def test_the_projection_counters_clear_at_the_episode_boundary(self):
    """Per-episode counters, cleared by ``_enter_rollout`` -- every one of them.

    A missing reset accumulates across episodes and reads as a workspace that gets
    worse the longer a run goes, which is the opposite of a diagnosis. The two
    episodes are given *opposite* readings on purpose: repaired in one, abandoned
    in the other. Cleared, episode two reads 1.0; carrying episode one, it would
    read 0.5 and look like a workspace that repairs half the time.
    """
    cmd = _make_pose_reach_command(4, cage_center=5.0)
    rows = torch.arange(4)
    cmd.reset(rows)
    cmd._update_metrics()
    assert (cmd.metrics["anchor_projection_cap_blocked_frac"] == 1.0).all()

    # Same term, a second episode, against a workspace that repairs the anchor.
    _install_fake_goal_workspace(cmd._env, center=0.505)
    cmd.reset(rows)
    cmd._update_metrics()
    assert (cmd.metrics["anchor_projected_frac"] == 1.0).all()
    assert (cmd.metrics["anchor_projection_cap_blocked_frac"] == 0.0).all()

  def test_the_command_term_satisfies_the_curriculum_contract(self):
    """The two modules meet on the bucket-counter **names**.

    ``AdaptiveGoalCurriculum._validate_command`` refuses to construct against a
    term that does not publish them, and the only thing that proves the real term
    does is constructing one against it -- the curriculum's own tests use a
    stand-in whose attribute names are written out by hand.
    """
    num_envs = 8
    cmd = _make_pose_reach_command(num_envs)
    env = cmd._env
    env.command_manager = make_command_manager(cmd)
    env.curriculum_manager = SimpleNamespace()

    # A short window: this test is about the shared counter names, not the pace
    # (``_run_until_bumped`` drives at most ten computes).
    term = AdaptiveGoalCurriculum(
      SimpleNamespace(params={"stage_window_steps": 3}), env
    )
    cube = index_of(TRAINED_CUBE_FAMILY)
    start = float(term.rot_limit[cube])

    for axis in AXES:
      attempts_attr, successes_attr = bucket_counter_attrs(axis)
      getattr(cmd, attempts_attr)[BUCKET_AT_LIMIT] = 20.0
      getattr(cmd, successes_attr)[BUCKET_AT_LIMIT] = 20.0  # a perfect frontier rate

    # Three computes, not one: a bump costs a whole window of evidence.
    log = _run_until_bumped(term, env)

    assert float(term.rot_limit[cube]) == pytest.approx(start + ROT_LIMIT_STEP_RAD)
    assert log["rot_bumped"] == 1.0

  # -- the goal timeout --------------------------------------------------------

  #: dt is 0.02 in the fake env, so this is ~10 steps -- comfortably past the
  #: 3 + 4 = 7-step successful cycle and far short of an episode.
  TIGHT_TIMEOUT = 0.2

  def test_a_goal_that_is_never_reached_expires_and_is_redrawn(self, monkeypatch):
    """The success window is the only other exit from a goal and it only opens on
    success, so without an expiry a goal the hand cannot reach is not merely
    missed -- it is the rest of the episode, and the only gradient left is one
    stuck alignment kernel growing more hopeless every step."""
    rot, trans = _full_range_limits()
    cmd = self._rollout(
      monkeypatch, 3, rot, trans, goal_switch_timeout=self.TIGHT_TIMEOUT
    )
    max_steps = cmd._max_goal_steps()
    assert 7 < max_steps < 20, (
      f"{max_steps} steps is not a short goal lifetime; this test would pass "
      f"without ever reaching the expiry"
    )
    _push_the_object_off_its_goal(cmd)
    goal_before = cmd.goal_quat_w.clone()

    for _ in range(max_steps - 1):
      cmd._update_command()
    assert not cmd._success_achieved.any(), (
      "the premise: a goal that was reached would take the window path instead"
    )
    assert not cmd._goal_switched.any(), "the goal must survive to its last step"

    cmd._update_command()
    assert cmd._goal_switched.all(), "an unreached goal must expire"
    assert cmd.goal_timer.max().item() == 0, "and the new goal starts its own clock"
    assert not torch.allclose(cmd.goal_quat_w, goal_before, atol=1e-3)

  def test_an_expiry_is_not_a_reach(self, monkeypatch):
    """``goal_reach_count`` and the per-bucket success counters have to mean
    reaches. Counting an expiry would hand the curriculum a frontier success rate
    that no policy produced.

    The object is pushed clear of its goal rather than left where the draw put it:
    an unreached goal used to be the sampler's guarantee, and it no longer is --
    see :func:`_push_the_object_off_its_goal`."""
    rot, trans = _full_range_limits()
    cmd = self._rollout(
      monkeypatch, 4, rot, trans, goal_switch_timeout=self.TIGHT_TIMEOUT
    )
    _push_the_object_off_its_goal(cmd)
    for _ in range(cmd._max_goal_steps()):
      cmd._update_command()

    assert cmd._goal_switched.all(), "an expiry is what this test is measuring"
    assert cmd.goal_reach_count.sum() == 0.0
    assert not cmd._success_achieved.any()
    for axis in AXES:
      _, successes_attr = bucket_counter_attrs(axis)
      assert getattr(cmd, successes_attr).sum() == 0.0

  def test_a_timeout_inside_the_successful_cycle_is_refused(self):
    """The two numbers live in different configs, so no single-file review sees
    the conflict: at dt=0.02 this is 20 steps against a 25-step cycle, and the
    symptom would be ``goal_reach_count`` silently mixing reaches with expiries."""
    with pytest.raises(ValueError, match="successful cycle"):
      _make_pose_reach_command(
        1, success_hold_steps=5, goal_switch_delay=20, goal_switch_timeout=0.4
      )

  def test_the_shipped_timeout_is_off(self):
    """Pins the shipped *value*, and why it is off rather than on.

    Off is POISE Sec. III's own behaviour: a target is retired by being
    *reached* -- "A new target is *then* sampled without resetting the
    hand-object state" -- and nothing in the paper retires one that was not.

    It was on at 5.0 s from 2026-09-22 to 2026-09-24, and that was not a
    misreading. The argument (a goal the hand cannot reach is otherwise the whole
    episode, so ``goal_reach_count`` counts only the goals the policy could
    already reach) and the 195-iteration measurement behind it are both recorded
    on ``InHandPoseReachCommandCfg.goal_switch_timeout``, together with the two
    diagnostics that would say to put it back. This test does not restate them --
    it pins which side of that trade the shipped config is on, so flipping it is
    a deliberate edit rather than a silent one.

    The cycle guard in ``__init__`` is exercised by
    ``test_a_timeout_inside_the_successful_cycle_is_refused``; it is a no-op at
    ``0`` by construction, so nothing here checks the relation between the two.
    """
    command = _train_cfg().commands["pose_reach_command"]
    assert command.goal_switch_timeout == 0.0, (
      "the shipped goal timeout is on again: training then retires goals the "
      "policy never reached, which POISE Sec. III does not do. If that is "
      "deliberate, update this test and the eval-side note in "
      "tooling/scene_builder.py."
    )

  def test_the_episode_boundary_is_what_re_draws_the_goal_now(self):
    """With the timeout off, ``reset`` is the goal's *only* other exit -- so it
    has to re-draw there, and nothing inside the episode may.

    The two halves are one decision, which is why they are one test. A goal that
    survives ``_update_command`` forever is only acceptable because the episode
    boundary ends it: a reset that kept the old goal would leave every env on a
    single goal for the whole run, and a reset that re-drew without re-anchoring
    would leave it on the pose the object had an ``episode_length`` ago.

    This is the shipped path again as of 2026-09-24 (the timeout is off, so
    ``_update_command`` never re-draws), but the test still builds its own cfg
    rather than reading the shipped one, because it needs a 3-step hold and a
    4-step delay to make the boundary observable at all. The ``0.0`` here is the
    contract the shipped value now satisfies, not a stand-in for it.

    Note what the 0.5 m displacement is *not* testing. It lands the object exactly
    on the fake cage's face, and the cage test is inclusive, so the anchor stays
    legal and the projection is a no-op here -- the goal is ``object + offset`` and
    the assertion below is the old one. A displacement past the face would make
    this a projection test; it is deliberately the boundary instead, so that the
    distance asserted is the amplitude and nothing else.
    """
    num_envs = 16
    cmd = _make_pose_reach_command(
      num_envs, success_hold_steps=3, goal_switch_delay=4, goal_switch_timeout=0.0
    )
    rows = torch.arange(num_envs)
    env = cmd._env
    cmd.reset(rows)

    # Move the object a long way -- 0.5 m against the 30 mm full-range limit --
    # *after* the draw and *without* a reset. That is what the timeout used to
    # undo every 100 steps and no longer does.
    env.sim.data.xpos[rows, active_body_id(env)] += 0.5
    goals = cmd.goal_quat_w.clone()

    for _ in range(200):  # twice the 100 steps the 5 s timeout allowed
      cmd._update_command()

    assert torch.equal(cmd.goal_quat_w, goals), (
      "goal_switch_timeout=0 means nothing inside an episode re-draws the goal"
    )
    assert int(cmd.goal_timer.max()) == 200, "and the goal lives the whole episode"
    assert (
      torch.linalg.vector_norm(read_active_root_pos_w(env) - cmd.goal_pos_w, dim=-1)
      > 0.4
    ).all(), "the surviving goal is the stranded one -- that is the point of 0"

    # Now reset. A new goal, anchored to where the object is *now*.
    cmd.reset(rows)

    assert (
      torch.linalg.vector_norm(read_active_root_pos_w(env) - cmd.goal_pos_w, dim=-1)
      <= cmd.trans_limit_env + 1e-6
    ).all(), "the reset goal must be re-anchored, not inherited"
    assert (
      quat_error_magnitude(cmd.goal_quat_w, read_active_root_quat_w(env))
      <= cmd.rot_limit_env + 1e-6
    ).all()
    assert not cmd.goal_timer.any(), "and the episode's clock starts over with it"


def _run_until_bumped(term, env, max_steps: int = 10) -> dict[str, float]:
  """Compute until the curriculum bumps something, and return that step's log.

  A bump costs a full ``stage_window_steps`` window of evidence
  (:class:`AdaptiveGoalCurriculum`), so callers build the term with a window of
  ``max_steps`` and let this drive it; driving a fixed number of steps here would
  silently encode that constant.
  """
  log: dict[str, float] = {}
  for _ in range(max_steps):
    # The window is a duration, so the fake env's clock has to advance with it.
    env.common_step_counter = getattr(env, "common_step_counter", 0) + 1
    log = term(env)
    if log["rot_bumped"] or log["trans_bumped"]:
      return log
  raise AssertionError(f"no limit was bumped in {max_steps} computes; last log: {log}")


def _rotation_about_x(angle: float, num_envs: int) -> torch.Tensor:
  return torch.tensor(
    [math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0], dtype=torch.float32
  ).expand(num_envs, 4)


# ---------------------------------------------------------------------------
# 5. Curriculum data source: reads from command metrics, not stale buffers
# ---------------------------------------------------------------------------


@pytest.mark.pipeline
class TestEnvCfgTopLevelGroups:
  """make_pose_reach_env_cfg must expose the expected term groups so the
  thin assembler in pose_reach_env_cfg.py keeps the public contract intact."""

  def test_keeps_expected_top_level_groups(self):
    cfg = _train_cfg()
    assert set(cfg.observations) == {"policy", "critic"}
    assert "pose_reach_command" in cfg.commands
    assert "object_disturbance_force" in cfg.events
    assert "pose_reach" in cfg.rewards
    assert "goal_curriculum" in cfg.curriculum
    assert "joint_pos" in cfg.actions
    assert "time_out" in cfg.terminations


@pytest.mark.pipeline
class TestCurriculumGroup:
  """One curriculum term, and it is the paper's.

  ``pose_reach`` shipped three. The two that went were not merely redundant:

    * ``success_curriculum`` was a pure logger -- nothing read the attribute it
      wrote, and the stage limits the sampler obeys come from
      ``AdaptiveGoalCurriculum`` via ``get_goal_limits``. It reported a quantity
      nothing acted on, which reads in a training log exactly like a curriculum
      that is running.
    * ``adaptive_episode`` *was* load-bearing: it scaled the disturbance force
      by episode length against ``target_steps = 800``. With the paper's
      400-step episodes that pins it at ``min_scale``, i.e. training against 5 %
      of the intended disturbance while the log looks healthy -- so removing it
      is both safe and necessary, not a tidy-up.
  """

  def test_the_only_curriculum_term_is_the_goal_curriculum(self):
    cfg = _train_cfg()

    assert list(cfg.curriculum) == ["goal_curriculum"]

  def test_the_goal_curriculum_is_the_adaptive_one_and_names_its_command(self):
    cfg = _train_cfg()
    term = cfg.curriculum["goal_curriculum"]

    assert term.func is AdaptiveGoalCurriculum
    assert term.params["command_name"] == "pose_reach_command"

  def test_the_deleted_curriculums_are_not_importable(self):
    """Gone from the module, not just from the registration -- a helper left
    behind is an invitation to re-register it and re-derive the same bug."""
    from stella_reorientation.tasks.pose_reach.mdp import curriculums

    for gone in ("pose_reach_success_curriculum", "adaptive_episode_curriculum"):
      assert not hasattr(curriculums, gone), f"{gone} should have been deleted"

  def test_the_disturbance_event_no_longer_reads_an_adaptive_scale(self):
    """The parameter that made the disturbance schedule self-defeating.

    ``adaptive_curriculum_term`` pointed at ``adaptive_episode``, whose scale is
    now a constant 1.0 -- so the force is the configured force, at every step of
    every episode. This is the assertion that would have caught the original
    bug: at 400-step episodes the deleted term sat pinned at its floor.
    """
    cfg = _train_cfg()
    params = cfg.events["object_disturbance_force"].params

    assert "adaptive_curriculum_term" not in params


# ---------------------------------------------------------------------------
# Local helpers for the behavior-level assertions above
# ---------------------------------------------------------------------------


class _FakeEntity:
  """Minimal Entity-like stub: ``find_bodies`` + ``data`` namespace."""

  def __init__(self, body_names, pose_w, root_quat_w=None):
    self._body_names = list(body_names)
    self.data = SimpleNamespace(body_link_pose_w=pose_w)
    if root_quat_w is not None:
      self.data.root_link_quat_w = root_quat_w
      self.data.root_link_pos_w = torch.zeros(root_quat_w.shape[0], 3)

  def find_bodies(self, pattern, preserve_order: bool = False):
    patterns = pattern if isinstance(pattern, (tuple, list)) else (pattern,)
    regexes = [re.compile(p) for p in patterns]
    ids = [
      i for i, n in enumerate(self._body_names) if any(r.fullmatch(n) for r in regexes)
    ]
    return ids, [self._body_names[i] for i in ids]


def _identity_quat(num_envs: int) -> torch.Tensor:
  q = torch.zeros(num_envs, 4)
  q[:, 0] = 1.0
  return q


def _fake_object_sim(
  num_envs: int, families: tuple[str, ...] = (TRAINED_CUBE_FAMILY,)
) -> SimpleNamespace:
  """A ``sim`` carrying the object half ``mdp.active_object`` resolves and reads.

  The object is reached through the accessor, which resolves its body index out of
  ``sim.mj_model`` and reads its state out of ``sim.data`` -- so an env that wants
  object-facing terms needs a ``sim`` and an ``active_shape_ids``, and *not* an
  ``"object"`` scene key. That is the point: swapping the entity for a sim read is
  what let the scene key go away, and a fake that still had to provide one would
  not be testing the swap.
  """
  sim = SimpleNamespace()
  install_fake_objects(
    sim, num_envs=num_envs, device=torch.device("cpu"), families=families
  )
  return sim


def _fake_object_env(
  num_envs: int,
  families: tuple[str, ...] = (TRAINED_CUBE_FAMILY,),
  **extra,
) -> SimpleNamespace:
  return SimpleNamespace(
    num_envs=num_envs,
    device="cpu",
    sim=_fake_object_sim(num_envs, families),
    active_shape_ids=fake_active_shape_ids(num_envs, families),
    **extra,
  )


def _make_pose_reach_command(
  num_envs: int,
  success_hold_steps: int = 3,
  goal_switch_delay: int = 4,
  families: tuple[str, ...] = (TRAINED_CUBE_FAMILY,),
  cage_center: float = 0.0,
  goal_switch_timeout: float = 0.0,
  base_plane_z: float | None = None,
  handle_axis_local: tuple[float, float, float] | None = None,
  min_handle_off_wrist_z_deg: float = 30.0,
) -> InHandPoseReachCommand:
  """Build an InHandPoseReachCommand backed by fake entities (CPU)."""
  body_names = ["robot_palm_link", "finger1"]
  pose_w = torch.zeros(num_envs, len(body_names), 7)
  pose_w[:, :, 3] = 1.0  # identity quat for every body

  robot = _FakeEntity(body_names=body_names, pose_w=pose_w)
  family = family_of(TRAINED_CUBE_FAMILY)

  env = _fake_object_env(
    num_envs,
    families,
    scene={"robot": robot},
    step_dt=0.02,
  )

  _install_fake_goal_workspace(env, center=cage_center, base_plane_z=base_plane_z)

  cfg = InHandPoseReachCommandCfg(
    resampling_time_range=(1.0, 1.0),
    # A rendering detail, not an object reference: the goal ghost re-uses the
    # trained family's mesh entry, so it is a full "<entity>/<mesh>" path.
    visual_mesh_name=f"{family.entity_name}/{family.visual_mesh_name}",
    # The hand's own body patterns, which the real binding layer threads from
    # ``base_object_clearance_bodies``. They only reach ``build_goal_workspace``
    # -- which this env's seeded workspace short-circuits (see
    # ``_install_fake_goal_workspace``) -- so any pattern that resolves is fine
    # here; the geometry half is pinned by ``test_goal_sampling_contract``.
    base_body_patterns=(".*_palm_link",),
    robot_entity_name="robot",
    palm_body_pattern=".*_palm_link",
    success_threshold=0.5,
    success_hold_steps=success_hold_steps,
    goal_switch_delay=goal_switch_delay,
    goal_switch_timeout=goal_switch_timeout,
    min_goal_interval=0.0,
    handle_axis_local=handle_axis_local,
    min_handle_off_wrist_z_deg=min_handle_off_wrist_z_deg,
  )
  return InHandPoseReachCommand(cfg, env)


def _seeded_goal_workspace(env, **kwargs):
  """``get_goal_workspace`` for a fake env: return what the test seeded.

  Every workspace in this file is written by hand onto ``env._goal_workspace``
  (see ``_install_fake_goal_workspace``), because a fake model carries none of
  the compiled collision geometry the real builder reads. ``get_goal_workspace``
  keys its cache on the box so that a caller asking for a *different* region
  cannot silently be handed the first one's geometry -- which is the right check
  in production, where the box is a constant that no call site varies, and the
  wrong one here, where a box written for a synthetic palm at the origin can
  never equal the shipped literal. So the lookup is stubbed for this module: if a
  test has seeded a workspace, that is the workspace. The real key behaviour and
  the real geometry are both covered by ``test_goal_sampling_contract``.
  """
  seeded = getattr(env, "_goal_workspace", None)
  if seeded is not None:
    return seeded
  return _real_get_goal_workspace(env, **kwargs)


_real_get_goal_workspace = commands_mdp.get_goal_workspace
commands_mdp.get_goal_workspace = _seeded_goal_workspace


def _install_fake_goal_workspace(
  env,
  radius: float = 0.5,
  center: float = 0.0,
  base_plane_z: float | None = None,
) -> None:
  """Seed the cached palm-frame workspace with a box nothing falls outside of.

  The real one is *built* from compiled collision geometry (``body_geomadr`` /
  ``geom_rbound`` / ``geom_pos``), which the fake model does not carry -- see
  ``_seeded_goal_workspace`` for how the lookup is redirected onto what this
  writes. The box is centred on the fake palm (at the world origin), so every
  drawn offset is admissible and rejection never fires: this file tests the state
  machine, and rejection has its own tests.

  The base is parked far away for the same reason: a single triangle 10 m out is
  unreachable by a 30 mm offset. It is a triangle rather than a box because the
  base is a triangle soup now -- and one triangle is the smallest soup that still
  exercises the point-triangle query rather than short-circuiting it.

  ``center`` moves the box off the fake palm, which is the other half of the same
  idea: a box the object is *outside* of makes every draw inadmissible, so a test
  can drive rejection without building real geometry.

  ``base_plane_z`` is the third lever, and the one that makes an anchor illegal
  for a reason the *base* has to repair: a wide triangle in the plane ``z =
  base_plane_z``, with the fake object sitting at the origin. The intended value
  is a few millimetres below zero -- close enough that the object's bounding
  sphere overlaps the surface, far enough that the repair is a couple of steps
  rather than a degenerate one (a base exactly through the origin gives ``d = 0``,
  where the step direction is undefined by construction).
  """
  if base_plane_z is None:
    base = torch.tensor(
      [[[10.0, 10.0, 10.0], [11.0, 10.0, 10.0], [10.0, 11.0, 10.0]]]
    )
  else:
    z = float(base_plane_z)
    base = torch.tensor(
      [[[-1.0, -1.0, z], [1.0, -1.0, z], [0.0, 1.0, z]]], dtype=torch.float32
    )
  env._goal_workspace = GoalWorkspace(
    box_min=torch.full((3,), center - radius),
    box_max=torch.full((3,), center + radius),
    base_triangles=base,
    base_min=base.reshape(-1, 3).amin(dim=0),
    base_max=base.reshape(-1, 3).amax(dim=0),
    base_margin=0.0,
    palm_body="robot_palm_link",
  )


def _anchor_in_palm(cmd: InHandPoseReachCommand) -> torch.Tensor:
  """``ref_pos_tag`` back in the palm frame.

  The tag's pose *inside* the palm is a constant, so the expression is invertible
  and the anchor the draw was measured from is recoverable from what the term
  published. That matters because the anchor is not otherwise observable: it is a
  local computed inside ``_sample_goal_in_palm`` and never stored.
  """
  dtype = cmd.ref_pos_tag.dtype
  tag_quat = torch.tensor(TAG_IN_PALM_QUAT_WXYZ, dtype=dtype)
  tag_pos = torch.tensor(TAG_IN_PALM_POS, dtype=dtype)
  return quat_apply(tag_quat, cmd.ref_pos_tag) + tag_pos


def _align_object_with_goal(
  cmd: InHandPoseReachCommand,
  pos_offset: torch.Tensor | None = None,
  quat: torch.Tensor | None = None,
) -> None:
  """Put the cube *at* the goal -- both halves, so within_threshold==True.

  Position as well as orientation: the criterion is a 6D one now, and a helper
  that only aligned the rotation would leave every env failing on position while
  looking like it had satisfied the goal.

  ``pos_offset`` / ``quat`` override one half, which is how the dual criterion is
  probed -- satisfying only the rotation must still not count as a success.

  Written through the same ``[rows, active_body_id]`` indexing the reader uses
  rather than a ``[:, body]`` slice: the latter broadcasts over the body axis and
  happens to land on the right element only while there is exactly one family.
  """
  env = cmd._env
  rows = torch.arange(env.num_envs, device=env.device)
  body = active_body_id(env)
  env.sim.data.xquat[rows, body] = cmd.goal_quat_w.clone() if quat is None else quat
  env.sim.data.xpos[rows, body] = (
    cmd.goal_pos_w.clone() if pos_offset is None else cmd.goal_pos_w + pos_offset
  )


#: Far enough that the position half fails on its own: 30x the 10 mm threshold,
#: and well past the largest translation the sampler can draw (30 mm).
_CLEAR_OF_THE_GOAL_M = 0.3


def _push_the_object_off_its_goal(cmd: InHandPoseReachCommand) -> None:
  """Move the cube clear of the goal it has just been given, and leave it there.

  The expiry tests need a goal that *cannot* be reached, and they used to get one
  for free: the sampler guaranteed no draw landed inside the success threshold.
  That guarantee is retired by design -- the draw is un-floored, so a fresh goal
  may be born already satisfied -- and at 180 deg / 30 mm one often is, which is
  why ``test_an_expiry_is_not_a_reach`` was failing on the third of its four envs.
  A test about expiry *accounting* should not turn on how far a draw happened to
  land, so the premise is made a property of the test instead.

  Measured against the frozen goal rather than by re-anchoring it: the goal is
  drawn once and only redrawn on a switch, and nothing here moves the object
  again, so the error this creates is exactly ``_CLEAR_OF_THE_GOAL_M`` for as many
  steps as the test runs. The criterion is joint, so a 0.3 m position error fails
  at any rotation, and the rotation half never has to be arranged.
  """
  env = cmd._env
  rows = torch.arange(env.num_envs, device=env.device)
  body = active_body_id(env)
  env.sim.data.xpos[rows, body, 0] += _CLEAR_OF_THE_GOAL_M


class _FakeScene(dict):
  """Dict-based scene that also carries a ``device`` attribute."""

  def __init__(self, items, device: str = "cpu") -> None:
    super().__init__(items)
    self.device = device


def _make_obs_env(num_envs: int) -> SimpleNamespace:
  """Build an env scaffold sufficient for ``goal_rot_err_6d``."""
  body_names = ["robot_palm_link", "finger1"]
  palm_pose_w = torch.zeros(num_envs, len(body_names), 7)
  palm_pose_w[:, :, 3] = 1.0  # identity quat
  robot = _FakeEntity(body_names=body_names, pose_w=palm_pose_w)

  command = SimpleNamespace(goal_quat=_identity_quat(num_envs))
  return _fake_object_env(
    num_envs,
    scene=_FakeScene({"robot": robot}),
    command_manager=make_command_manager(command),
  )


# ---------------------------------------------------------------------------
# The handle-off-wrist-z constraint, at the command level
# ---------------------------------------------------------------------------


@pytest.mark.pipeline
class TestHandleOffWristZConstraint:
  """Every goal the term hands out must keep the handle off the fingers axis.

  The sampler-level contract lives in ``test_goal_handle_constraint``; this pins
  the wiring, which is where the constraint can still be silently absent: a cfg
  field nobody fills in, a family that carries the handle axis but whose value
  never reaches the command, or a threshold that is checked against the palm
  *normal* (``x``) instead of the fingers (``z``) and therefore never bites.

  The scene is the shipped geometry reduced to its essentials: the palm is at the
  identity and the hammer sits in it 88 deg off ``z``, which is what the cache
  holds (74-90 deg, median 88). The stage limit is the run's current 75 deg --
  the stage where nearly the whole near-boundary band falls inside the forbidden
  cone, so a constraint that is wired but not enforced shows up immediately.
  """

  NUM_ENVS = 64
  LIMIT_DEG = 75.0
  HELD_OFF_Z_DEG = 88.0

  def _held_quat(self, n: int) -> torch.Tensor:
    """The object's orientation in the palm frame, 88 deg off the fingers."""
    return quat_from_angle_axis(
      torch.tensor(math.radians(self.HELD_OFF_Z_DEG)), torch.tensor([1.0, 0.0, 0.0])
    ).expand(n, 4).contiguous()

  def _command(self, monkeypatch) -> InHandPoseReachCommand:
    cmd = _make_pose_reach_command(
      self.NUM_ENVS,
      handle_axis_local=HAMMER_HANDLE_AXIS_LOCAL,
      min_handle_off_wrist_z_deg=GOAL_MIN_HANDLE_OFF_WRIST_Z_DEG,
    )
    _pin_goal_limits(
      monkeypatch,
      torch.full((NUM_SHAPES,), math.radians(self.LIMIT_DEG)),
      torch.full((NUM_SHAPES,), TRANS_LIMIT_MAX_M),
    )
    env = cmd._env
    rows = torch.arange(self.NUM_ENVS, device=env.device)
    held = self._held_quat(self.NUM_ENVS)
    body = active_body_id(env)
    env.sim.data.xquat[rows, body] = held
    env.sim.data.qpos[rows, 3:7] = held
    cmd.reset(rows)
    return cmd

  def test_every_goal_clears_the_threshold_and_the_redraw_shows(self, monkeypatch):
    cmd = self._command(monkeypatch)
    cmd._update_metrics()

    angles = handle_off_wrist_z_deg(cmd.goal_quat_palm, HAMMER_HANDLE_AXIS_LOCAL)
    rejected = cmd.metrics["goal_handle_rejected_frac"]
    assert torch.all(angles[rejected <= 0.0] > GOAL_MIN_HANDLE_OFF_WRIST_Z_DEG - 1e-3)

    # At 75 deg the band is mostly inside the cone, so a working constraint has
    # to have redrawn: a value of exactly 1.0 means it never fired.
    assert float(cmd.metrics["goal_handle_redraws"].mean()) > 1.5
    # And the residue the budget could not fix stays small.
    assert float(rejected.mean()) < 0.05

  def test_without_the_handle_axis_nothing_is_redrawn(self, monkeypatch):
    """The other nine families must be untouched by the constraint.

    Same scene, same limits, no ``handle_axis_local``: the metric has to sit at
    exactly one draw per goal. Anything else means the sampler changed for the
    families that have no handle.
    """
    cmd = _make_pose_reach_command(self.NUM_ENVS)
    _pin_goal_limits(
      monkeypatch,
      torch.full((NUM_SHAPES,), math.radians(self.LIMIT_DEG)),
      torch.full((NUM_SHAPES,), TRANS_LIMIT_MAX_M),
    )
    env = cmd._env
    rows = torch.arange(self.NUM_ENVS, device=env.device)
    held = self._held_quat(self.NUM_ENVS)
    body = active_body_id(env)
    env.sim.data.xquat[rows, body] = held
    env.sim.data.qpos[rows, 3:7] = held
    cmd.reset(rows)
    cmd._update_metrics()

    assert torch.equal(
      cmd.metrics["goal_handle_redraws"], torch.ones(self.NUM_ENVS)
    )
    assert torch.equal(
      cmd.metrics["goal_handle_rejected_frac"], torch.zeros(self.NUM_ENVS)
    )
