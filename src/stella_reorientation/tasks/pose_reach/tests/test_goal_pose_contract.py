# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""G4 contracts: the 6D goal's **translation half** in obs and rewards.

``pose_reach`` grew a position goal on top of the orientation goal, and the two
ways that goes quietly wrong are:

  * **观测宽度漂移.** A term added or dropped, or a ``history_length`` flipped,
    changes the policy/critic widths. The runner fails loudly on a shape
    mismatch, but the *tooling* ``ObsBuilder`` maps terms by index and would
    export a silently misaligned ONNX policy. So the widths are summed here from
    the cfg's own terms -- against the compiled hand's joint count and matched
    fingertip count, never a literal per-term table -- and pinned to 225 / 440.
  * **位置那一半只挂在注册表上.** ``goal_pos_err_in_tag`` and
    ``pose_reach_reward`` must actually read the goal's *world* pose through the
    tag frame; a term that reads a value recorded at sample time, or the wrong
    frame, would return something plausible and train the wrong task.
  * **奖励不是论文的.** The reward half of this file pins POISE Eq. (3)-(7) --
    the two exponentials, the three-rung ``(alpha, sigma)`` ladder, and the
    ``0.5 s_t + 45 c_t`` goal term -- against hand-computed values, and pins that
    the MJX kernels it replaced are gone rather than merely outweighed.
"""

from __future__ import annotations

import inspect
import math
import re
from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_mul

from stella_reorientation.assets.robots.Gaiapro_Right import gaiapro_right_cfg
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand import env_cfgs
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.mdp.cage import (
  CAGE_DROP_MAX_OUTSIDE_STEPS,
  cage_drop,
)
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  ROT_LIMIT_MAX_RAD,
  ROT_LIMIT_START_RAD,
  TRANS_LIMIT_MAX_M,
  TRANS_LIMIT_START_M,
)
from stella_reorientation.tasks.pose_reach.mdp.observations import (
  _palm_pose_to_tag_pose,
  goal_pos_err_in_tag,
  goal_rot_err_6d,
)
from stella_reorientation.tasks.pose_reach.mdp.rewards import (
  DENSE_REWARD_SCALE,
  goal_completion_reward,
  pose_reach_reward,
)
from stella_reorientation.tasks.pose_reach.pose_reach_constants import (
  TAG_IN_PALM_QUAT_WXYZ,
)
from stella_reorientation.tasks.pose_reach.tests.fakes import (
  make_command_manager,
  make_fake_event_env,
)
from stella_reorientation.tasks.pose_reach.tooling.eval_core import ObsBuilder

# ---------------------------------------------------------------------------
# Observation widths
# ---------------------------------------------------------------------------

#: Terms whose width is the robot's joint count (one number per actuated joint).
#: ``action_history`` belongs here because pose_reach maps one actuator per joint.
_JOINT_WIDTH_TERMS = frozenset(
  {
    "noisy_joint_angles",
    "qpos_error",
    "joint_angles",
    "true_joint_pos",
    "true_joint_vel",
    "action_history",
  }
)

#: Terms whose width is fixed, listed explicitly so an added observation with no
#: entry here fails the test instead of being skipped.
_FIXED_WIDTH_TERMS = {
  "cube_pos_in_tag": 3,
  "cube_ori_error": 6,
  "goal_pos_err_in_tag": 3,
  "cube_pos_in_tag_clean": 3,
  "cube_ori_error_clean": 6,
  "goal_pos_err_clean": 3,
  "cube_linvel": 3,
  "cube_angvel": 3,
  "pert_dir": 3,
  "pert_velocity": 6,
  "state_progress": 4,
  "cage_counter": 1,
  "dr_params": 6,
  "palm_rot_6d": 6,
}

#: Width is ``3 * n_tips`` -- the matched fingertip bodies, not a literal 5.
_TIP_WIDTH_TERM = "fingertip_positions"

#: The translation half of the goal, in the same three places the rotation half
#: lives: policy (history), critic (history) and critic (no history).
_POSITION_GOAL_TERMS = ("goal_pos_err_in_tag", "goal_pos_err_clean")


def _model():
  """Compile the GaiaPro hand model (unprefixed names, as the asset defines them)."""
  return gaiapro_right_cfg._get_spec(
    gaiapro_right_cfg._resolve_gaiapro_hand_xml("right")
  ).compile()


def _matched_body_count(model, patterns: tuple[str, ...]) -> int:
  names = [
    n for i in range(model.nbody) if (n := model.body(i).name) is not None
  ]
  return sum(any(re.fullmatch(p, n) for p in patterns) for n in names)


def _term_width(term_name: str, n_joints: int, n_tips: int) -> int:
  if term_name in _JOINT_WIDTH_TERMS:
    return n_joints
  if term_name == _TIP_WIDTH_TERM:
    return 3 * n_tips
  return _FIXED_WIDTH_TERMS[term_name]


def _group_width(group_cfg, n_joints: int, n_tips: int) -> int:
  total = 0
  for name, term in group_cfg.terms.items():
    width = _term_width(name, n_joints, n_tips)
    total += width * (term.history_length or 1)
  return total


def test_policy_and_critic_observation_widths_are_pinned():
  """225 policy / 440 critic, summed from the cfg rather than asserted blindly.

  The per-term widths come from the cfg's own term list plus the compiled hand
  (21 joints, 5 fingertips), so a term added, dropped, or given a different
  ``history_length`` moves the sum and fails here -- the ObsBuilder mapping in
  ``tooling/scene_builder.py`` is index-based and would otherwise drift silently.
  """
  cfg = gaiapro_hand_pose_reach_env_cfg()
  model = _model()
  n_joints = model.njnt
  n_tips = _matched_body_count(model, env_cfgs._GAIAPRO_TIP_BODY_NAMES)
  assert (n_joints, n_tips) == (21, 5), "宽度表的两个输入漂了"

  policy = cfg.observations["policy"]
  critic = cfg.observations["critic"]

  # The table must cover exactly the terms the cfg builds: a stale row or a new
  # unnamed term is the drift this file exists to catch.
  covered = set(_JOINT_WIDTH_TERMS) | set(_FIXED_WIDTH_TERMS) | {_TIP_WIDTH_TERM}
  used = set(policy.terms) | set(critic.terms)
  assert used == covered, f"未登记的观测项: {sorted(used - covered)}"

  assert _group_width(policy, n_joints, n_tips) == 225
  assert _group_width(critic, n_joints, n_tips) == 440


#: cfg term name -> ``ObsBuilder`` term name. The builder names the raw joint
#: term after what it computes; the cfg names it after the noise it carries.
_EVAL_OBS_ALIASES = {"noisy_joint_angles": "joint_angles"}


def test_the_eval_obs_builder_mirrors_the_policy_group_term_for_term():
  """The eval tooling re-implements the policy obs group in numpy.

  ``ObsBuilder`` is index-based: a term added on the training side with no row
  here shifts every later block, and the only symptom is a success rate measured
  against misaligned numbers -- nothing crashes, the number is just wrong. So
  pin the term list, its order, each width and each history length against the
  cfg's own policy group.
  """
  cfg = gaiapro_hand_pose_reach_env_cfg()
  model = _model()
  n_joints = model.njnt
  n_tips = _matched_body_count(model, env_cfgs._GAIAPRO_TIP_BODY_NAMES)
  policy = cfg.observations["policy"]

  builder = ObsBuilder(history_length=3, num_joints=n_joints)

  assert list(builder.TERM_SPECS) == [
    _EVAL_OBS_ALIASES.get(name, name) for name in policy.terms
  ]
  for cfg_name, cfg_term in policy.terms.items():
    eval_name = _EVAL_OBS_ALIASES.get(cfg_name, cfg_name)
    width, history = builder.TERM_SPECS[eval_name]
    assert width == _term_width(cfg_name, n_joints, n_tips), cfg_name
    assert history == cfg_term.history_length, cfg_name

  assert builder.obs_size == _group_width(policy, n_joints, n_tips) == 225


def test_the_policy_group_and_the_history_terms_agree_on_one_history_length():
  """One ``history_length`` across the policy group; explicitly 3.

  A per-term flip is caught by the width sum, but only if nothing else cancels
  it out -- this says it directly.
  """
  cfg = gaiapro_hand_pose_reach_env_cfg()

  lengths = {t.history_length for t in cfg.observations["policy"].terms.values()}
  assert lengths == {3}


def test_the_position_goal_reaches_policy_critic_history_and_the_clean_critic_copy():
  """The translation half is wired the same three ways the rotation half is.

  ``goal_rot_err_6d`` appears as ``cube_ori_error`` (policy, history),
  ``cube_ori_error`` (critic, history) and ``cube_ori_error_clean`` (critic, no
  history). A position goal that only reaches the reward is invisible to the
  policy; one that reaches only the critic is not a goal at all.
  """
  cfg = gaiapro_hand_pose_reach_env_cfg()
  policy, critic = cfg.observations["policy"], cfg.observations["critic"]

  # 0, not None: ``ObservationTermCfg`` spells "no history" as a zero length.
  for group, term_name, history in (
    (policy, "goal_pos_err_in_tag", 3),
    (critic, "goal_pos_err_in_tag", 3),
    (critic, "goal_pos_err_clean", 0),
  ):
    term = group.terms[term_name]
    assert term.func is goal_pos_err_in_tag
    assert term.history_length == history
    assert term.params["command_name"] == "pose_reach_command"

  # Corrupted on the policy side (the deploy-time signal is noisy), uncorrupted
  # in the two critic copies -- matching the rotation pair. The corruption moved
  # out of the `noise=` model and into the term's own ``noise_halfwidth``
  # parameter, because the noise now follows the curriculum stage and
  # ``NoiseModel.__call__(data)`` never sees the env.
  assert policy.terms["goal_pos_err_in_tag"].params["noise_halfwidth"] > 0.0
  assert policy.terms["goal_pos_err_in_tag"].noise is None
  for group, name in ((critic, "goal_pos_err_in_tag"), (critic, "goal_pos_err_clean")):
    assert "noise_halfwidth" not in group.terms[name].params
    assert group.terms[name].noise is None


def test_the_goal_error_observations_noise_the_policy_only_and_at_the_registered_size():
  """Both goal-error pairs: policy noisy, both critic copies clean.

  This is the pair of the test above for the rotation half, and it also pins the
  **size** of each noise, because those numbers are load-bearing. The magnitudes
  are the ones the env used to apply through the noise model (0.05 std on the
  6D rotation error, 0.008 half-width on the position residual) -- unchanged at
  full range, scaled down with the stage below it. A silent retune here is a
  silent change to how much of the error the actor can actually see, which is
  the whole failure this pair of terms was rewritten to fix.
  """
  cfg = gaiapro_hand_pose_reach_env_cfg()
  policy, critic = cfg.observations["policy"], cfg.observations["critic"]

  for name in ("cube_ori_error", "goal_pos_err_in_tag"):
    assert policy.terms[name].noise is None
    assert critic.terms[name].noise is None

  assert policy.terms["cube_ori_error"].params["noise_std"] == 0.05
  assert policy.terms["goal_pos_err_in_tag"].params["noise_halfwidth"] == 0.008

  for name in ("cube_ori_error", "goal_pos_err_in_tag", "cube_ori_error_clean"):
    term = critic.terms[name]
    assert "noise_std" not in term.params, name
    assert "noise_halfwidth" not in term.params, name

  # ``cube_pos_in_tag`` keeps its own noise model: it is the absolute pose of the
  # cube, not an error against a goal, so there is no stage for it to follow.
  assert policy.terms["cube_pos_in_tag"].noise is not None


# ---------------------------------------------------------------------------
# The term itself
# ---------------------------------------------------------------------------


class _Scene(dict):
  """The obs terms read ``env.scene.device`` for the injection guard."""

  def __init__(self, robot, device: torch.device) -> None:
    super().__init__({"robot": robot})
    self.device = device


class _PalmRobotStub:
  """Just enough robot for the palm frame the tag-frame terms need."""

  def __init__(self, num_envs: int, palm_pos_w: torch.Tensor, palm_quat_w, device):
    self._names = ["right_palm_link", "right_thumb_link_3"]
    pose = torch.zeros((num_envs, 2, 7), device=device)
    pose[:, :, 3] = 1.0
    pose[:, 0, :3] = palm_pos_w
    pose[:, 0, 3:7] = palm_quat_w
    self.data = SimpleNamespace(body_link_pose_w=pose)

  def find_bodies(self, pattern, preserve_order: bool = False):
    regex = re.compile(pattern[0] if isinstance(pattern, (tuple, list)) else pattern)
    ids = [i for i, n in enumerate(self._names) if regex.fullmatch(n)]
    return ids, [self._names[i] for i in ids]


def _goal_env(
  num_envs: int,
  *,
  object_pos_w,
  goal_pos_w,
  palm_pos_w,
  palm_quat_w=None,
) -> SimpleNamespace:
  device = torch.device("cpu")
  env = make_fake_event_env(num_envs=num_envs, device=str(device))
  palm_pos_w = torch.as_tensor(palm_pos_w, dtype=torch.float32).expand(num_envs, 3)
  if palm_quat_w is None:
    palm_quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0])
  palm_quat_w = torch.as_tensor(palm_quat_w, dtype=torch.float32).expand(num_envs, 4)
  env.scene = _Scene(_PalmRobotStub(num_envs, palm_pos_w, palm_quat_w, device), device)
  env.command_manager = make_command_manager(
    SimpleNamespace(goal_pos=torch.as_tensor(goal_pos_w, dtype=torch.float32).expand(num_envs, 3))
  )
  # The held object's live world position, through the same accessor the term uses.
  env.sim.data.xpos[:, 0, :] = torch.as_tensor(object_pos_w, dtype=torch.float32)
  return env


def _tag_frame(env):
  """The tag pose derived independently from the stub's palm pose."""
  palm_pose = env.scene["robot"].data.body_link_pose_w[:, 0, :]
  return _palm_pose_to_tag_pose(palm_pose[:, :3], palm_pose[:, 3:7])


def test_goal_pos_err_in_tag_is_the_cube_minus_the_goal_in_the_tag_frame():
  """``cube_tag - goal_tag``, with a palm pose that makes the frame matter.

  Both positions are far from the origin and the palm is rotated, so a term that
  dropped the tag transform (returning a world-frame difference) cannot agree
  with the expected value by coincidence.
  """
  object_w = (0.20, -0.13, 0.55)
  goal_w = (0.24, -0.10, 0.58)
  palm_pos = (0.05, 0.02, 0.40)
  palm_quat = (0.5, 0.5, 0.5, 0.5)  # 120 deg about (1,1,1)
  env = _goal_env(
    3,
    object_pos_w=object_w,
    goal_pos_w=goal_w,
    palm_pos_w=palm_pos,
    palm_quat_w=palm_quat,
  )

  got = goal_pos_err_in_tag(env, command_name="pose_reach_command")
  assert got.shape == (3, 3)

  tag_pos, tag_quat = _tag_frame(env)
  world_diff = (torch.tensor(object_w) - torch.tensor(goal_w)).expand(3, 3)
  expect = quat_apply_inverse(tag_quat, world_diff)
  assert torch.allclose(got, expect, atol=1e-5)
  # And it is genuinely in the tag frame, not the world one.
  assert not torch.allclose(got, torch.tensor(object_w) - torch.tensor(goal_w))


def test_goal_pos_err_in_tag_is_zero_when_the_object_sits_at_the_goal():
  """At zero amplitude the goal is drawn at the object, so the error is zero.

  The sampler anchors the position goal on the object's grasp position, so this
  is the state every episode's first goal starts from.
  """
  env = _goal_env(
    2,
    object_pos_w=(0.20, -0.13, 0.55),
    goal_pos_w=(0.20, -0.13, 0.55),
    palm_pos_w=(0.05, 0.02, 0.40),
    palm_quat_w=(0.70710678, 0.0, 0.70710678, 0.0),
  )

  got = goal_pos_err_in_tag(env, command_name="pose_reach_command")

  assert torch.allclose(got, torch.zeros(2, 3), atol=1e-6)


def test_goal_pos_err_in_tag_is_expressed_in_the_current_tag_frame():
  """A wrist rotation re-expresses the *same* world goal; it does not leave it.

  The goal is world-anchored (see the sampler), so the error is the world-frame
  difference re-expressed in the tag frame -- and the tag frame rides the wrist,
  which is the joint that moves most in this task. A goal recorded in the tag
  frame when it was sampled would keep pointing at the old frame after a wrist
  rotation, and the policy would be chasing a goal in a frame the hand has left.

  Only the rotation is exercised, not a translation: with the goal world-anchored
  the tag *origin* cancels out of the difference, so sliding the wrist would move
  the error by exactly nothing under either implementation.
  """
  object_w = (0.20, -0.13, 0.55)
  goal_w = (0.24, -0.10, 0.58)
  env = _goal_env(
    1,
    object_pos_w=object_w,
    goal_pos_w=goal_w,
    palm_pos_w=(0.05, 0.02, 0.40),
  )
  world_diff = (torch.tensor(object_w) - torch.tensor(goal_w)).expand(1, 3)
  tag_in_palm = torch.tensor([TAG_IN_PALM_QUAT_WXYZ], dtype=torch.float32)

  before = goal_pos_err_in_tag(env, command_name="pose_reach_command")
  identity_palm = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  assert torch.allclose(
    before, quat_apply_inverse(quat_mul(identity_palm, tag_in_palm), world_diff)
  )

  # A quarter turn of the wrist, palm position unchanged.
  rotated = torch.tensor(
    [[math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]], dtype=torch.float32
  )
  env.scene["robot"].data.body_link_pose_w[:, 0, 3:7] = rotated
  after = goal_pos_err_in_tag(env, command_name="pose_reach_command")

  assert torch.allclose(
    after, quat_apply_inverse(quat_mul(rotated, tag_in_palm), world_diff), atol=1e-6
  )
  assert not torch.allclose(after, before)


def test_goal_pos_err_in_tag_injection_replaces_the_error_with_a_random_draw():
  """``injection_prob=1.0`` swaps in a uniform draw, as ``cube_pos_in_tag`` does."""
  env = _goal_env(
    64,
    object_pos_w=(0.20, -0.13, 0.55),
    goal_pos_w=(0.20, -0.13, 0.55),
    palm_pos_w=(0.05, 0.02, 0.40),
  )

  got = goal_pos_err_in_tag(
    env, command_name="pose_reach_command", injection_prob=1.0
  )

  # The true error is zero for every env, so anything non-zero came from the draw,
  # and the draw is bounded to [-0.5, 0.5]^3.
  assert got.shape == (64, 3)
  assert bool((got != 0).any())
  assert float(got.abs().max()) <= 0.5


# ---------------------------------------------------------------------------
# Stage-scaled observation noise
# ---------------------------------------------------------------------------


def _noise_env(num_envs: int, *, rot_limit: float, trans_limit: float) -> SimpleNamespace:
  """A goal env whose command term reports the curriculum's *live* limits.

  The two error terms read ``rot_limit_env`` / ``trans_limit_env`` off the
  command term to size their noise, so those are the only extra attributes the
  stub needs beyond what ``_goal_env`` already provides.
  """
  env = _goal_env(
    num_envs,
    object_pos_w=(0.0, 0.0, 0.0),
    goal_pos_w=(0.0, 0.0, 0.0),
    palm_pos_w=(0.0, 0.0, 0.5),
  )
  goal_quat = torch.zeros((num_envs, 4), dtype=torch.float32)
  goal_quat[:, 0] = 1.0
  env.command_manager = make_command_manager(
    SimpleNamespace(
      goal_pos=torch.zeros((num_envs, 3), dtype=torch.float32),
      goal_quat=goal_quat,
      rot_limit_env=torch.full((num_envs,), rot_limit, dtype=torch.float32),
      trans_limit_env=torch.full((num_envs,), trans_limit, dtype=torch.float32),
    )
  )
  return env


def _measured_noise_std(func, env, **noise_params) -> float:
  """Per-component std of the term's own noise: the noisy draw minus the clean one.

  Both calls see the same env state and neither injects (``injection_prob``
  defaults to 0), so the difference *is* the noise -- no need to know the shape
  of the underlying signal to measure how big the noise on it is.
  """
  clean = func(env, command_name="pose_reach_command")
  noisy = func(env, command_name="pose_reach_command", **noise_params)
  return float((noisy - clean).std())


def test_the_goal_error_noise_is_proportional_to_the_live_limit():
  """The scaling is ``noise * limit / max_limit`` on both axes, measured.

  A constant noise does not survive the curriculum: at the first stage the
  rotation threshold is 2.5 deg = 0.0436 rad, and the residual entries of
  ``goal_rot_err_6d`` carry roughly that magnitude, so a fixed 0.05 std puts the
  error the whole stage is about at an SNR of 0.87 -- below the noise. Scaling by
  the live limit keeps the noise-to-range ratio invariant instead, which is what
  these two measurements pin: one draw at the start limit and one at the max,
  and the ratio between them must be the ratio of the limits.
  """
  n = 20_000
  tol = 0.03  # 120k samples: the sample std is within ~0.3 % of the true one

  # Rotation: Gaussian, std = noise_std * limit / ROT_LIMIT_MAX_RAD.
  rot_start = _measured_noise_std(
    goal_rot_err_6d,
    _noise_env(n, rot_limit=ROT_LIMIT_START_RAD, trans_limit=TRANS_LIMIT_MAX_M),
    noise_std=0.05,
  )
  rot_max = _measured_noise_std(
    goal_rot_err_6d,
    _noise_env(n, rot_limit=ROT_LIMIT_MAX_RAD, trans_limit=TRANS_LIMIT_MAX_M),
    noise_std=0.05,
  )
  assert rot_max == pytest.approx(0.05, rel=tol)
  assert rot_start == pytest.approx(0.05 * ROT_LIMIT_START_RAD / ROT_LIMIT_MAX_RAD, rel=tol)
  assert rot_start < rot_max, "the early stages must be quieter than the full range"

  # Translation: uniform, half-width = noise_halfwidth * limit / TRANS_LIMIT_MAX_M,
  # so the std is half-width / sqrt(3).
  trans_start = _measured_noise_std(
    goal_pos_err_in_tag,
    _noise_env(n, rot_limit=ROT_LIMIT_MAX_RAD, trans_limit=TRANS_LIMIT_START_M),
    noise_halfwidth=0.008,
  )
  trans_max = _measured_noise_std(
    goal_pos_err_in_tag,
    _noise_env(n, rot_limit=ROT_LIMIT_MAX_RAD, trans_limit=TRANS_LIMIT_MAX_M),
    noise_halfwidth=0.008,
  )
  assert trans_max == pytest.approx(0.008 / math.sqrt(3.0), rel=tol)
  assert trans_start == pytest.approx(
    0.008 * TRANS_LIMIT_START_M / TRANS_LIMIT_MAX_M / math.sqrt(3.0), rel=tol
  )


def test_a_zero_limit_means_exactly_zero_noise():
  """The limit is a plain multiplier, so it must vanish at zero -- not floor out.

  A ``clamp_min`` on the scale (the obvious "guard" against a zero-limit stage)
  would leave the noise switched on at the very stage that needs it off, and it
  would do so invisibly. Exact equality, not a tolerance: the noise is added, so
  a zero multiplier gives back the clean value bit for bit.
  """
  env = _noise_env(256, rot_limit=0.0, trans_limit=0.0)

  for func, params in (
    (goal_rot_err_6d, {"noise_std": 0.05}),
    (goal_pos_err_in_tag, {"noise_halfwidth": 0.008}),
  ):
    clean = func(env, command_name="pose_reach_command")
    noisy = func(env, command_name="pose_reach_command", **params)
    assert torch.equal(clean, noisy), func.__name__


def test_the_noise_defaults_off_so_every_other_caller_is_unchanged():
  """``noise_std`` / ``noise_halfwidth`` default to 0.0 -- the critic path.

  The two critic copies and the eval tooling call these terms with no noise
  parameters at all, and a non-zero default would silently corrupt a privileged
  observation that is supposed to be clean.
  """
  env = _noise_env(64, rot_limit=ROT_LIMIT_MAX_RAD, trans_limit=TRANS_LIMIT_MAX_M)

  for func in (goal_rot_err_6d, goal_pos_err_in_tag):
    a = func(env, command_name="pose_reach_command")
    b = func(env, command_name="pose_reach_command")
    assert torch.equal(a, b), func.__name__


# ---------------------------------------------------------------------------
# The pose reward: POISE Eq. (3)-(6)
# ---------------------------------------------------------------------------


def _pose_env(ori_err_deg, pos_err_mm) -> SimpleNamespace:
  """One env per entry, each sitting a controlled ``(e_R, e_p)`` from the goal.

  The goal is identity at the origin, so the object's own pose *is* the error:
  rotated by ``e_R`` about z and displaced by ``e_p`` along x. Both land in the
  fake ``mjData`` directly -- the fake sim models no kinematics, so a ``qpos``
  write would never reach the accessor the term reads through.
  """
  num_envs = len(ori_err_deg)
  env = _goal_env(
    num_envs,
    object_pos_w=(0.0, 0.0, 0.0),
    goal_pos_w=(0.0, 0.0, 0.0),
    palm_pos_w=(0.0, 0.0, 0.5),
  )
  goal_quat = torch.zeros(num_envs, 4)
  goal_quat[:, 0] = 1.0
  env.command_manager = make_command_manager(
    SimpleNamespace(
      goal_quat=goal_quat,
      goal_pos=torch.zeros(num_envs, 3),
    )
  )
  env.sim.data.xpos[:, 0, 0] = (
    torch.as_tensor(pos_err_mm, dtype=torch.float32) * 1.0e-3
  )
  half = torch.deg2rad(torch.as_tensor(ori_err_deg, dtype=torch.float32)) / 2.0
  zeros = torch.zeros_like(half)
  env.sim.data.xquat[:, 0, :] = torch.stack(
    [torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1
  )
  return env


def test_the_pose_reward_is_eq_3_to_5_at_a_worked_error():
  """Hand-computed at 60 deg / 8 mm, which sits on the ``(0.15, 30 mm)`` rung.

  Evaluated here from ``math.exp`` rather than by re-calling the term's helpers:
  a test written against the same expression it grades proves only that the
  expression is deterministic.
  """
  env = _pose_env([60.0], [8.0])

  got = pose_reach_reward(env, command_name="pose_reach_command")

  expected = (1.0 / 6.0) * math.exp(-60.0 / 30.0) + (1.0 / 4.0) * 0.15 * math.exp(
    -8.0 / 30.0
  )
  assert float(got[0]) == pytest.approx(expected, abs=1e-6)


def test_the_rotation_kernel_is_an_exponential_in_degrees():
  """Eq. (3): ``exp(-e_R / 30 deg)`` -- and the 30 is in **degrees**.

  At 90 deg the rotation half is 0.0083 of its 1/6; a kernel fed radians returns
  0.158 there instead of 0.0458. That mix-up is the likeliest way to build a
  reward that reads like the paper's and behaves like a plateau.
  """
  env = _pose_env([90.0], [0.0])

  got = pose_reach_reward(env, command_name="pose_reach_command")

  expected = (1.0 / 6.0) * math.exp(-90.0 / 30.0) + (1.0 / 4.0) * 0.15
  assert float(got[0]) == pytest.approx(expected, abs=1e-6)
  assert float(got[0]) < 0.05


def test_the_rotation_kernel_has_no_dead_band():
  """Eq. (3) is nonzero and strictly decreasing at every error.

  This is the failure the term it replaced had: a linear kernel is *exactly*
  zero past its margin, so a policy 90 deg out got no gradient at all and the
  ``*_close_bonus`` terms sat pinned at 0.0000 for a whole 1200-iteration run.
  """
  errs = [0.0, 15.0, 30.0, 60.0, 90.0, 120.0, 180.0]
  env = _pose_env(errs, [0.0] * len(errs))

  got = pose_reach_reward(env, command_name="pose_reach_command")

  assert float(got[0]) == pytest.approx(1.0 / 6.0 + 1.0 / 4.0, abs=1e-6)
  assert float(got[-1]) > 0.0, "180 deg must still pay something"
  assert torch.all(torch.diff(got) < 0), "the kernel must fall at every step"


def test_the_ladder_is_the_paper_s_three_rungs_and_steps_at_25_and_45():
  """Eq. (6), including which side of each boundary the rung changes on.

  ``e_R > 45`` and ``e_R > 25`` are strict, so the rung changes just *above* the
  boundary: 25.0 deg is still the ``(1.00, 15 mm)`` rung, 25.1 is not. Read at
  ``e_p = 0``, where ``r^p`` is exactly alpha and the rung shows directly.
  """
  errs = [0.0, 24.9, 25.0, 25.1, 44.9, 45.0, 45.1, 90.0]
  alphas = [1.00, 1.00, 1.00, 0.40, 0.40, 0.40, 0.15, 0.15]
  env = _pose_env(errs, [0.0] * len(errs))

  got = pose_reach_reward(env, command_name="pose_reach_command")

  for err, alpha, value in zip(errs, alphas, got.tolist(), strict=True):
    expected = (1.0 / 6.0) * math.exp(-err / 30.0) + (1.0 / 4.0) * alpha
    assert value == pytest.approx(expected, abs=1e-6), f"at e_R = {err} deg"


def test_the_rung_sizes_the_translation_kernel_as_well_as_its_amplitude():
  """``sigma`` is the rung's: 15 / 20 / 30 mm, moving with ``alpha``.

  A ladder that stepped ``alpha`` but pinned ``sigma`` at 15 mm passes the test
  above -- ``e_p = 0`` cannot see sigma. Read at one 15 mm error on each rung, so
  the three answers differ only through the pair.
  """
  errs = [0.0, 30.0, 60.0]
  env = _pose_env(errs, [15.0] * len(errs))

  got = pose_reach_reward(env, command_name="pose_reach_command")

  for err, alpha, sigma_mm, value in zip(
    errs, (1.00, 0.40, 0.15), (15.0, 20.0, 30.0), got.tolist(), strict=True
  ):
    expected = (1.0 / 6.0) * math.exp(-err / 30.0) + (1.0 / 4.0) * alpha * math.exp(
      -15.0 / sigma_mm
    )
    assert value == pytest.approx(expected, abs=1e-6), f"at e_R = {err} deg"


def test_the_ladder_jumps_at_both_boundaries_and_pays_more_as_the_error_shrinks():
  """The rung is a step function, so it is read as a limit from each side.

  ``e_R > 45`` is strict, so 45.0 deg exactly is still the middle rung and
  45 deg + eps is the top one. At ``e_p = 0`` the position half *is* the rung's
  alpha, so extracting it isolates the discontinuity from the continuous rotation
  half sitting next to it: the term jumps by ``(1/4)(0.40 - 0.15)`` at 45 deg and
  ``(1/4)(1.00 - 0.40)`` at 25 deg, both upward as the error shrinks -- so
  crossing a rung is rewarded rather than punished. Eq. (6) is a step function in
  the paper and smoothing it would be a change; both rungs sit far outside the
  10 deg success criterion, so neither is a cliff a policy can hover on.
  """
  eps = 1.0e-3
  errs = [45.0 + eps, 45.0, 45.0 - eps, 25.0 + eps, 25.0, 25.0 - eps]
  alphas = [0.15, 0.40, 0.40, 0.40, 1.00, 1.00]
  env = _pose_env(errs, [0.0] * len(errs))

  got = pose_reach_reward(env, command_name="pose_reach_command").tolist()

  # ``abs=1e-6`` rather than machine epsilon: the error comes back through a
  # float32 quat round-trip (``_pose_env`` writes the rotation, the term reads it
  # back through ``quat_error_magnitude``), which costs ~1e-7 rad -- i.e. ~1e-7
  # here, three orders above the ladder's own steps but four below its rungs.
  extracted = [
    (value - (1.0 / 6.0) * math.exp(-err / 30.0)) * 4.0
    for err, value in zip(errs, got, strict=True)
  ]
  assert extracted == pytest.approx(alphas, abs=1e-6)
  assert alphas == sorted(alphas), "a smaller error must never pay less"
  assert extracted[2] - extracted[0] == pytest.approx(0.40 - 0.15, abs=1e-6)
  assert extracted[5] - extracted[3] == pytest.approx(1.00 - 0.40, abs=1e-6)


def test_the_pose_reward_is_finite_and_bounded_by_the_coefficient_sum():
  """The ceiling is ``1/6 + 1/4 = 0.4167``, not 1 -- and the sum is pinned.

  The two coefficients are the paper's normalization; "fixing" them to 0.6 / 0.4
  or 0.5 / 0.5 would move the term's scale 2.4x and change nothing else, which is
  the kind of silent change a bound is here to catch. The floor is strictly above
  zero at 180 deg / 200 mm, which is the same no-dead-band claim as above, read
  at the far corner of the grid.
  """
  errs = torch.linspace(0.0, 180.0, 37)
  poss = torch.linspace(0.0, 200.0, 37)
  env = _pose_env(errs.tolist(), poss.tolist())

  got = pose_reach_reward(env, command_name="pose_reach_command")

  assert torch.isfinite(got).all()
  assert float(got.min()) > 0.0
  assert float(got[0]) == pytest.approx(1.0 / 6.0 + 1.0 / 4.0, abs=1e-6)
  assert float(got.max()) == pytest.approx(1.0 / 6.0 + 1.0 / 4.0, abs=1e-6)


# ---------------------------------------------------------------------------
# The goal reward: POISE Eq. (7)
# ---------------------------------------------------------------------------


def _completion_env(within, achieved, counter=None) -> SimpleNamespace:
  """A fake env carrying only what Eq. (7) reads off the command term.

  ``counter`` is the shared cage counter that ``CageEscapePenalty`` publishes
  onto the env each step. Left ``None`` it is *absent*, which is the state before
  that term has ever run -- not the same thing as a counter of zero.
  """
  env = SimpleNamespace(num_envs=len(within), device=torch.device("cpu"))
  env.command_manager = make_command_manager(
    SimpleNamespace(
      within_threshold=torch.tensor(within, dtype=torch.bool),
      success_achieved=torch.tensor(achieved, dtype=torch.bool),
    )
  )
  if counter is not None:
    env._cage_penalty_counter = torch.tensor(counter, dtype=torch.float32)
  return env


def test_the_goal_reward_is_half_a_step_for_holding_and_45_for_achieving():
  """``0.5 s_t + 45 c_t``, on all four combinations.

  The two halves differ by 90x and both are *events*: a step that reaches the
  goal collects the 45 once, and the 0.5 is the per-step payment for still being
  there. The old ramp paid up to 228 per cycle against this 45, i.e. the episode
  was five times more interested in staying in the window than in arriving.
  """
  env = _completion_env(
    within=[False, True, False, True],
    achieved=[False, False, True, True],
  )

  got = goal_completion_reward(env, command_name="pose_reach_command")

  assert torch.allclose(got, torch.tensor([0.0, 0.5, 45.0, 45.5]))


def test_a_dropped_object_is_not_held_even_inside_the_tolerances():
  """``s_t``'s "retained" conjunct is load-bearing, and steps at the threshold.

  The pose tolerances alone do not imply the hand still has the object: a goal
  anchored to the palm is reachable by a pose the object can drift out through.
  One step below the drop counter the object still counts as held; at the
  counter exactly, it does not. (Retention gates ``s_t`` only -- ``c_t`` is the
  command's own one-shot achievement flag, which it clears on a goal switch.)
  """
  env = _completion_env(
    within=[True, True],
    achieved=[False, False],
    counter=[CAGE_DROP_MAX_OUTSIDE_STEPS - 1, CAGE_DROP_MAX_OUTSIDE_STEPS],
  )

  got = goal_completion_reward(env, command_name="pose_reach_command")

  assert float(got[0]) == pytest.approx(0.5)
  assert float(got[1]) == pytest.approx(0.0)


def test_a_missing_counter_reads_as_retained():
  """Before ``cage_escape`` has ever run there is nothing to say the object left.

  Read as retained rather than as dropped, because the alternative pays Eq. (7)
  nothing at all on the first step of every episode -- a silent one-step hole in
  the reward that no shape check would catch.
  """
  env = _completion_env(within=[True], achieved=[False])

  got = goal_completion_reward(env, command_name="pose_reach_command")

  assert float(got[0]) == pytest.approx(0.5)


def test_the_hold_and_the_termination_partition_the_steps():
  """``s_t`` and ``cage_drop`` are exact complements, counter for counter.

  Disagreeing would mean either that the step before a drop is *rewarded as a
  hold* -- a payment for the last instant of losing the object -- or that an
  episode ends on a step the reward still called settled. Both read the same
  counter against the same constant, so this pins the sharing as well as the
  behaviour: the reward's default must be *that* constant, not a copy of its
  value.
  """
  counters = [float(c) for c in range(16)]
  env = _completion_env(
    within=[True] * len(counters),
    achieved=[False] * len(counters),
    counter=counters,
  )

  settled = goal_completion_reward(env, command_name="pose_reach_command") > 0.0

  assert torch.equal(settled, ~cage_drop(env))
  assert (
    inspect.signature(goal_completion_reward)
    .parameters["max_outside_steps"]
    .default
    == CAGE_DROP_MAX_OUTSIDE_STEPS
    == inspect.signature(cage_drop).parameters["max_outside_steps"].default
  )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_the_registered_pose_rewards_share_one_dense_scale():
  """Both at ``DENSE_REWARD_SCALE`` -- 10.0, not the paper's implicit 1.0.

  At weight 1.0 the terms *are* Eq. (5)'s 0.4167 and Eq. (7)'s 0.5 / 45, with no
  hidden constant between the paper and the optimiser, and that is what this
  rewrite shipped. The shipped configuration is now a deliberate departure:
  ``mdp/rewards.py``'s ``DENSE_REWARD_SCALE`` docstring carries the measured
  consequences, of which the load-bearing one is that the palm tax on a maxed
  ``r^pose`` falls from 120 % to 12 % (it was 24 % while this was 5.0).

  What must still hold is that the *pair shares one scale*. Two different
  weights would re-normalise Eq. (5) against Eq. (7) -- a ratio the paper does
  fix, and one nothing in the reward's design argues for moving.
  """
  cfg = gaiapro_hand_pose_reach_env_cfg()

  assert cfg.rewards["pose_reach"].weight == pytest.approx(DENSE_REWARD_SCALE)
  assert cfg.rewards["goal_completion"].weight == pytest.approx(DENSE_REWARD_SCALE)
  assert (
    cfg.rewards["pose_reach"].weight == cfg.rewards["goal_completion"].weight
  ), "the dense pair must share one scale; see DENSE_REWARD_SCALE"
  for name in ("pose_reach", "goal_completion"):
    assert cfg.rewards[name].params["command_name"] == "pose_reach_command"


def test_every_registered_weight_is_the_config_knob_of_the_same_name():
  """``pose_reach_config`` §2 is the tuning surface; this is what makes it one.

  The weights were read from ``mdp/rewards.py``, which left the config's own
  reward section as a comment table -- the one thing in that file you could not
  actually change. ``build_pose_reach_rewards`` now reads the §2 constants, and
  this asserts each arrives at the registration unchanged, because a knob that is
  written but never read is worse than no knob at all: the next person tunes it
  and watches nothing happen.
  """
  from stella_reorientation.tasks.pose_reach.config import pose_reach_config

  rewards = gaiapro_hand_pose_reach_env_cfg().rewards

  assert rewards["pose_reach"].weight == pose_reach_config.POSE_REACH_WEIGHT
  assert (
    rewards["goal_completion"].weight == pose_reach_config.GOAL_COMPLETION_WEIGHT
  )
  assert rewards["torque"].weight == pose_reach_config.TORQUE_WEIGHT
  assert rewards["power"].weight == pose_reach_config.POWER_WEIGHT
  assert rewards["palm_contact"].weight == pose_reach_config.PALM_CONTACT_WEIGHT
  assert rewards["cage_escape"].weight == pose_reach_config.CAGE_ESCAPE_WEIGHT


def test_the_alignment_quartet_and_the_hold_ramp_are_gone():
  """Retired *and* unregistered, not merely outweighed.

  Every one of the seven had a successor at the same error scale, so leaving any
  of them registered would pay twice for the same error -- and the alignment
  quartet would keep its dead band in place underneath the exponential.
  ``object_held``'s *function* survives (the grasp collector calls it directly),
  which is why this checks the registration and not the module.
  """
  rewards = gaiapro_hand_pose_reach_env_cfg().rewards

  for gone in (
    "orientation_alignment",
    "orientation_close_bonus",
    "position_alignment",
    "position_close_bonus",
    "hold_escalation",
    "object_held",
    "fingertip_contact",
  ):
    assert gone not in rewards, f"{gone} was retired by the Eq. (3)-(7) rewrite"


def test_the_goal_reward_is_evaluated_after_the_counter_it_reads():
  """``cage_escape`` is registered first because ``s_t`` reads the counter it publishes.

  Registration order is evaluation order in the reward manager, so a swap would
  have ``goal_completion_reward`` read the previous step's counter -- or, on an
  episode's first step, no counter at all, which reads as retained.
  """
  names = list(gaiapro_hand_pose_reach_env_cfg().rewards)

  assert names.index("cage_escape") < names.index("goal_completion")
