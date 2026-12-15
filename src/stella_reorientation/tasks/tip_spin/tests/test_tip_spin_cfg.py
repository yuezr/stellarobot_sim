# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Config contracts for the tip-spin task.

Regression locks for decisions that are easy to undo by accident and expensive to
notice: the blind-policy observation contract, the physics timestep that keeps the
solver from diverging, and the reward-weight balance.

These build the cfg only (no simulation), so they run without a GPU.
"""

from __future__ import annotations

import pytest

from stella_reorientation.tasks.tip_spin.config.gaia20_hand.env_cfgs import (
  gaia20_nailong_tip_spin_env_cfg,
  gaia20_nailong_tip_z_env_cfg,
)
from stella_reorientation.tasks.tip_spin.tip_spin_constants import (
  DECIMATION,
  PHYSICS_TIMESTEP,
)


@pytest.fixture(scope="module")
def cfg():
  return gaia20_nailong_tip_z_env_cfg(num_envs=4)


# --------------------------------------------------------------------------- #
# The blind-policy contract (design decision A)
# --------------------------------------------------------------------------- #
_FORBIDDEN_POLICY_SUBSTRINGS = ("object", "cube", "spin", "tag", "palm", "tip", "cage")


def test_policy_observes_only_proprioception(cfg):
  """The policy must never see object state or exteroception.

  This is the deployment contract: joint encoders only -- no camera, no AprilTag,
  no arm FK. A regression here would not fail training, it would silently make the
  learned policy undeployable.
  """
  terms = cfg.observations["policy"].terms
  assert set(terms) == {"noisy_joint_angles", "qpos_error", "action_history"}
  for name in terms:
    lowered = name.lower()
    for bad in _FORBIDDEN_POLICY_SUBSTRINGS:
      assert bad not in lowered, f"policy obs term '{name}' looks exteroceptive"


def test_policy_joint_term_is_actuated_only(cfg):
  """16 driven joints, not all 20.

  The 4 non-thumb ``joint_4`` are MJCF equality polynomials of ``joint_3``: not
  readable on hardware and pure redundancy for the policy.
  """
  joint_names = (
    cfg.observations["policy"]
    .terms["noisy_joint_angles"]
    .params["asset_cfg"]
    .joint_names
  )
  assert joint_names is not None
  # Thumb j1-j4 plus non-thumb j1-j3; the pattern must exclude non-thumb joint_4.
  joined = " ".join(joint_names)
  assert "thumb_joint_[1-4]" in joined
  assert "joint_[1-3]" in joined


def test_critic_sees_privileged_object_state(cfg):
  """The critic must keep the object state the policy is denied."""
  terms = cfg.observations["critic"].terms
  for required in ("object_pos_in_palm", "object_rot_6d_in_palm", "spin_progress"):
    assert required in terms


# --------------------------------------------------------------------------- #
# Physics: the solver-divergence fix
# --------------------------------------------------------------------------- #
def test_physics_timestep_small_enough_for_mesh_contact(cfg):
  """2.5 ms, not reorient's 10 ms.

  Measured: at 10 ms the solver diverges to NaN within ~15-100 control steps even
  with all DR removed, because this task collides the hand's meshes against a
  1998-face convex hull on a 30 g object. Raising nconmax/njmax/iterations only
  delays it. Control rate stays 20 Hz via decimation.
  """
  assert cfg.sim.mujoco.timestep <= 0.0025
  assert cfg.sim.mujoco.timestep == PHYSICS_TIMESTEP
  assert cfg.decimation == DECIMATION
  control_dt = cfg.sim.mujoco.timestep * cfg.decimation
  assert control_dt == pytest.approx(0.05), "control rate must stay 20 Hz"


def test_contact_buffers_sized_for_mesh_pair(cfg):
  assert cfg.sim.nconmax >= 512
  assert cfg.sim.njmax >= 4000


# --------------------------------------------------------------------------- #
# Reward balance
# --------------------------------------------------------------------------- #
def test_cage_escape_weight_nonzero_and_not_dominant(cfg):
  """Non-zero (cage_drop reads its counter) but not swamping the task.

  ``RewardManager.compute`` skips zero-weight terms, which would freeze the
  counter ``cage_drop`` terminates on. At reorient's -300 the term peaks ~46x the
  max spin reward and the policy learns only "do not drop it".
  """
  w = cfg.rewards["cage_escape"].weight
  assert w != 0.0
  assert abs(w) <= 50.0, "cage_escape must not dominate the spin signal"


def test_spin_rate_weight_nonzero(cfg):
  """SpinRateReward also maintains the shared TipSpinState the obs/curriculum read."""
  assert cfg.rewards["spin_rate"].weight > 0.0


def test_no_goal_pose_command(cfg):
  """Continuous spin has no discrete goal; the axis comes from the palm frame."""
  assert not cfg.commands


def test_object_size_dr_absent(cfg):
  """``dr.geom_size`` raises on mesh geoms -- keeping it would crash at startup."""
  assert "object_size" not in cfg.events
  assert "robot_geom_size" not in cfg.events


def test_object_friction_dr_present(cfg):
  """Hand and object both have priority=1, so MuJoCo takes the element-wise max
  friction and reorient's ``robot_friction`` cannot affect hand<->object contact.
  Friction is the mechanism of in-hand spin, so the object's side must be
  randomized directly."""
  assert "object_friction" in cfg.events


def test_coupled_reset_replaces_independent_resets(cfg):
  """Either reorient reset event would overwrite the carried object pose."""
  assert "reset_hand_and_object_coupled" in cfg.events
  assert "reset_robot_pose" not in cfg.events
  assert "reset_object_pose" not in cfg.events


def test_coupled_reset_runs_first(cfg):
  """EventManager applies reset terms in dict insertion order."""
  reset_terms = [
    name for name, term in cfg.events.items() if getattr(term, "mode", None) == "reset"
  ]
  assert reset_terms[0] == "reset_hand_and_object_coupled"


# --------------------------------------------------------------------------- #
# Curriculum
# --------------------------------------------------------------------------- #
def test_adaptive_episode_target_below_episode_length(cfg):
  """Above ``max_episode_length`` the target is unreachable, so the curriculum
  decays monotonically to its floor and starves the disturbance schedule."""
  target = cfg.curriculum["adaptive_episode"].params["target_steps"]
  max_steps = cfg.episode_length_s / (cfg.sim.mujoco.timestep * cfg.decimation)
  assert target < max_steps


def test_spin_speed_curriculum_value_key_first():
  """``get_curriculum_value`` reads ``next(iter(dict.values()))``."""
  import inspect

  from stella_reorientation.tasks.tip_spin.mdp.curriculums import (
    spin_speed_curriculum,
  )

  src = inspect.getsource(spin_speed_curriculum)
  ret = src[src.rindex("return {") :]
  assert ret.index('"value"') < ret.index('"target_speed"')


# --------------------------------------------------------------------------- #
# Play mode
# --------------------------------------------------------------------------- #
def test_play_mode_disables_randomization_and_pins_top_speed():
  play = gaia20_nailong_tip_z_env_cfg(play=True)
  assert not play.observations["policy"].enable_corruption
  assert "object_friction" not in play.events
  assert not play.curriculum
  # With the curriculum cleared, the reward falls back to its default target.
  assert play.rewards["spin_rate"].params["default_target_speed"] == pytest.approx(2.0)


# --------------------------------------------------------------------------- #
# Anti-exploit: throw-and-catch
# --------------------------------------------------------------------------- #
def test_spin_reward_requires_contact(cfg):
  """Free-flight rotation must not be paid for.

  MEASURED on the 1500-iteration policy: it earned +0.227/step of spin reward while
  airborne against only -0.105/step of airborne penalty, so throwing the object
  NETTED +0.12/step. The result was a throw-and-catch gait with 20+ step flights,
  only 56% of which were caught -- and every single death had exactly 0.00
  fingertips in contact.
  """
  params = cfg.rewards["spin_rate"].params
  assert params.get("require_contact", True) is True


def test_airborne_penalty_present_but_not_a_tax_on_moving(cfg):
  """Flight must cost something, without making rotation itself unaffordable.

  Two failures bracket this weight, both measured:

  * Too weak (v1, -6): the policy earned +0.227/step of spin reward while airborne
    against -0.105/step of penalty, so throwing the object NETTED +0.12/step. It
    learned a throw-and-catch gait that dropped the object 44 % of the time.
  * Too strong (v2, -30): airborne became the largest single cost of rotating at
    all (-0.185/step for a smooth gait vs standing still), and the policy collapsed
    to holding still -- spin rate 0.407 -> 0.077 rad/s over 308 iterations.

  The gate on ``spin_rate`` (``require_contact``) is what actually removes the
  throw-and-catch incentive: free-flight rotation earns nothing regardless of this
  weight. This term only needs to discourage flight, not dominate the reward.
  """
  assert cfg.rewards["airborne"].weight < 0.0, "flight must still cost something"
  spin_w = cfg.rewards["spin_rate"].weight
  air_w = abs(cfg.rewards["airborne"].weight)
  assert air_w < spin_w * 0.5, (
    f"airborne {air_w} is large enough to outweigh rotating (spin {spin_w})"
  )
  # The real anti-exploit guarantee, independent of the weight above.
  assert cfg.rewards["spin_rate"].params.get("require_contact", True) is True


def test_static_rewards_are_gated_on_rotation(cfg):
  """Holding still must not pay.

  MEASURED on the v2 four-finger grasp: with these three terms ungated, a
  do-nothing policy collected +0.24/step (axis_align alone +0.263 -- the largest
  term in the set), and 187 iterations of training drove spin rate from 0.234 down
  to 0.043 rad/s while contacts and survival improved. A grasp that holds the
  object upright by construction makes every "is it still held / still upright"
  reward free money, so each must be scaled by delivered rotation.
  """
  for term in ("axis_align", "object_held", "pad_contact"):
    params = cfg.rewards[term].params
    assert params.get("require_spin") is True, f"{term} must be gated on rotation"


def test_env_cfg_defaults_match_terms_defaults(cfg):
  """Reward weights must not be shadowed by a stale duplicate default.

  ``make_tip_spin_env_cfg`` re-declares several weights and passes them down to
  ``build_tip_spin_rewards``, so an explicit value there silently overrides the
  builder's default. That is exactly what happened to torque_weight: it was changed
  to -4.0 in tip_spin_terms.py while tip_spin_env_cfg.py kept passing -12.0, so a
  tuning iteration measured no change and its +0.6% was noise.
  """
  import inspect

  from stella_reorientation.tasks.tip_spin import tip_spin_env_cfg, tip_spin_terms

  env_sig = inspect.signature(tip_spin_env_cfg.make_tip_spin_env_cfg).parameters
  builders = (
    tip_spin_terms.build_tip_spin_rewards,
    tip_spin_terms.build_tip_spin_events,
    tip_spin_terms.build_tip_spin_actions,
    tip_spin_terms.build_tip_spin_curriculum,
  )
  mismatches = []
  for fn in builders:
    for name, param in inspect.signature(fn).parameters.items():
      if name not in env_sig or param.default is inspect.Parameter.empty:
        continue  # required args carry no default to shadow
      if env_sig[name].default != param.default:
        mismatches.append(
          f"{fn.__name__}.{name}: env_cfg={env_sig[name].default!r} "
          f"terms={param.default!r}"
        )
  assert not mismatches, (
    "duplicated defaults disagree; the env_cfg value silently wins:\n  "
    + "\n  ".join(mismatches)
  )


# --------------------------------------------------------------------------- #
# Spin-axis parameterization
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("axis", ["+Z", "+X", "+Y", "-X"])
def test_reward_and_reset_agree_on_the_spin_axis(axis):
  """The reward's axis and the reset's free-spin axis must be the same one.

  The reset rotates the object by a uniform random angle about an axis, which is
  only legitimate because the task is SYMMETRIC in that angle -- it is the very
  axis the object is asked to spin about. Point the two at different axes and the
  "free data diversity" silently becomes a randomized re-aiming of the target on
  every reset, which is a different (and much harder) task than the one
  configured. Cheap to get wrong, invisible in training curves, so pinned here.
  """
  cfg = gaia20_nailong_tip_spin_env_cfg(num_envs=4, spin_axis=axis)
  reward_axis = cfg.rewards["spin_rate"].params["object_local_axis"]
  reset_axis = cfg.events["reset_hand_and_object_coupled"].params["spin_local_axis"]
  assert reward_axis == reset_axis == axis


def test_z_wrapper_matches_explicit_plus_z():
  """The shipped +Z task must be exactly the general task at spin_axis='+Z'."""
  wrapped = gaia20_nailong_tip_z_env_cfg(num_envs=4)
  explicit = gaia20_nailong_tip_spin_env_cfg(num_envs=4, spin_axis="+Z")
  assert (
    wrapped.rewards["spin_rate"].params["object_local_axis"]
    == explicit.rewards["spin_rate"].params["object_local_axis"]
    == "+Z"
  )
  assert set(wrapped.rewards) == set(explicit.rewards)
  assert set(wrapped.events) == set(explicit.events)


def test_z_wrapper_refuses_a_different_axis():
  """Asking the +Z entry point for another axis is a caller error, not a no-op."""
  with pytest.raises(TypeError, match="by definition"):
    gaia20_nailong_tip_z_env_cfg(num_envs=4, spin_axis="+X")


# --------------------------------------------------------------------------- #
# The _slow variants
# --------------------------------------------------------------------------- #
_SLOW_AXES = ("+Y", "+Z")


def _slow_cfg(axis: str, play: bool = False):
  from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
    SLOW_EMA_ALPHA,
    SLOW_FRICTION_SCALE,
    SLOW_OVERSPEED_SLOPE,
    SLOW_PROFILES,
  )

  profile = SLOW_PROFILES[axis]
  return gaia20_nailong_tip_spin_env_cfg(
    num_envs=4,
    play=play,
    spin_axis=axis,
    ema_alpha=SLOW_EMA_ALPHA,
    max_target_delta=profile["max_target_delta"],
    spin_speed_end=profile["spin_speed_end"],
    overspeed_slope=SLOW_OVERSPEED_SLOPE,
    friction_scale=SLOW_FRICTION_SCALE,
  )


def _nailong_friction(cfg) -> list[float]:
  """The compiled collision geom's friction triple."""
  spec = cfg.scene.entities["object"].spec_fn()
  geom = next(g for g in spec.geoms if g.name == "nailong")
  return [float(x) for x in geom.friction]


def test_fast_tasks_have_every_slow_knob_disabled(cfg):
  """The regression lock protecting the shipped +Y/+Z checkpoints.

  All four slow-variant knobs default to the value that reproduces the historical
  behaviour. If any of them acquires a non-neutral default, the released policies
  are silently evaluated -- and any retrain compared -- against different physics.
  """
  assert cfg.actions["joint_pos"].max_target_delta is None
  assert cfg.actions["joint_pos"].ema_alpha == pytest.approx(0.5)
  assert cfg.actions["joint_pos"].action_scale == pytest.approx(0.70)
  assert cfg.rewards["spin_rate"].params["overspeed_slope"] == pytest.approx(0.0)
  assert cfg.curriculum["spin_speed"].params["speed_end"] == pytest.approx(2.0)
  assert _nailong_friction(cfg) == pytest.approx([1.6, 0.10, 0.0001])


@pytest.mark.parametrize("axis", _SLOW_AXES)
def test_slow_cfg_carries_all_four_changes(axis):
  """Each knob bounds a different thing; a partial application is not "slower".

  Rate limit without a lower spin ceiling leaves the object spinning as fast as
  before, and a lower ceiling without the overspeed slope does not bind at all
  (the reward saturates at the target).
  """
  cfg = _slow_cfg(axis)
  action = cfg.actions["joint_pos"]
  assert action.max_target_delta is not None and action.max_target_delta > 0.0
  assert action.ema_alpha < 0.5
  assert cfg.rewards["spin_rate"].params["overspeed_slope"] > 0.0
  assert cfg.curriculum["spin_speed"].params["speed_end"] < 2.0
  assert _nailong_friction(cfg) == pytest.approx([1.28, 0.08, 0.00008])


@pytest.mark.parametrize("axis", _SLOW_AXES)
def test_slow_keeps_full_action_travel(axis):
  """``action_scale`` must NOT be the knob used to slow the hand.

  It sets reachable travel, and travel is what lets a finger leave the grasp and
  come back -- the release-reposition-reengage cycle the gait depends on
  (measured in ``scripts/check_grasp.py``: v2 had zero free fingers and learned a
  single stroke; v4 had four and learned a real gait).
  """
  assert _slow_cfg(axis).actions["joint_pos"].action_scale == pytest.approx(0.70)


@pytest.mark.parametrize("axis", _SLOW_AXES)
def test_slow_play_mode_pins_its_own_ceiling_not_the_module_constant(axis):
  """Play pinned ``default_target_speed`` to the module-level SPIN_SPEED_END.

  Left alone, every _slow evaluation would be scored against 2.0 rad/s -- a
  target the task was deliberately configured never to ask for -- and would
  report as failing to reach it.
  """
  from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
    SLOW_PROFILES,
  )

  play = _slow_cfg(axis, play=True)
  expected = SLOW_PROFILES[axis]["spin_speed_end"]
  assert play.rewards["spin_rate"].params["default_target_speed"] == pytest.approx(
    expected
  )
  assert play.observations["critic"].terms["spin_progress"].params[
    "default_target_speed"
  ] == pytest.approx(expected)
  assert expected < 2.0


@pytest.mark.parametrize("axis", _SLOW_AXES)
def test_slow_keeps_object_friction_randomization(axis):
  """Lowering the authored mu must not be confused with removing its DR.

  The trained band simply shifts (0.96-2.24 -> 0.77-1.79); dropping the event
  would train a single friction value and lose all robustness to it.
  """
  assert "object_friction" in _slow_cfg(axis).events


@pytest.mark.parametrize("axis", _SLOW_AXES)
def test_slow_still_agrees_on_the_spin_axis(axis):
  """The reward/reset axis contract must survive the extra parameters."""
  cfg = _slow_cfg(axis)
  assert (
    cfg.rewards["spin_rate"].params["object_local_axis"]
    == cfg.events["reset_hand_and_object_coupled"].params["spin_local_axis"]
    == axis
  )


def test_slow_profiles_cover_exactly_the_working_axes():
  """+X is excluded on purpose: it does not train (only ~30 % of envs align)."""
  from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
    SLOW_PROFILES,
  )

  assert set(SLOW_PROFILES) == {"+Y", "+Z"}


def test_slow_targets_sit_in_the_requested_speed_band():
  """The configured ceilings must be 60-70 % of the MEASURED baseline rates.

  Baselines from ``scripts/measure_hand_speed.py`` on the released checkpoints:
  +Z 2.26 rad/s, +Y 2.77 rad/s.
  """
  from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
    SLOW_PROFILES,
  )

  for axis, baseline in (("+Z", 2.26), ("+Y", 2.77)):
    frac = SLOW_PROFILES[axis]["spin_speed_end"] / baseline
    assert 0.60 <= frac <= 0.70, f"{axis}: {frac:.3f} outside the requested band"


@pytest.mark.parametrize(
  "task,expected",
  [
    ("gaia20_nailong_tip_z", 1.0),
    ("gaia20_nailong_tip_y", 1.0),
    ("gaia20_nailong_tip_y_slow", 0.8),
    ("gaia20_nailong_tip_z_slow", 0.8),
    # The two HORA ids are the reason this stopped being a suffix test: they
    # carry the slow contact model without ending in "_slow", so
    # ``.endswith("_slow")`` returned 1.0 for them -- mu 1.6 instead of 1.28 --
    # while ``infer_task`` resolved them correctly. The two disagreed.
    ("gaia20_nailong_tip_z_slow_hora", 0.8),
    ("gaia20_nailong_tip_z_slow_hora_s2", 0.8),
  ],
)
def test_friction_scale_recoverable_from_task_id(task, expected):
  """``evaluate_robustness`` REBUILDS the object to sweep size, and a rebuild
  resets unspecified arguments to their defaults -- restoring the authored mu 1.6.
  Every row where friction is not the swept variable would then measure a slow
  policy under the fast contact model."""
  from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
    friction_scale_for_task,
  )

  assert friction_scale_for_task(task) == pytest.approx(expected)


def test_rebuilt_object_keeps_the_slow_friction():
  """End-to-end on the actual call the sweep makes."""
  from stella_reorientation.assets.objects.inhand_object.nailong_cfg import (
    NAILONG_DEFAULT_MASS_KG,
    get_nailong_object_cfg,
  )
  from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
    friction_scale_for_task,
  )

  obj = get_nailong_object_cfg(
    mass_kg=NAILONG_DEFAULT_MASS_KG,
    size_scale=2.30,
    sliding_friction=None,
    friction_scale=friction_scale_for_task("gaia20_nailong_tip_y_slow"),
  )
  geom = next(g for g in obj.spec_fn().geoms if g.name == "nailong")
  assert [float(x) for x in geom.friction] == pytest.approx([1.28, 0.08, 0.00008])


