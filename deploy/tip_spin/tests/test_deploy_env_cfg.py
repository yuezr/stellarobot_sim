# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contracts for the tip-spin real-hand deploy config.

The deploy cfg is derived from the training cfg, so these tests mostly guard the
*trimming*: everything the real hand cannot provide must be gone, and everything
the policy reads must survive byte-identical.
"""

from __future__ import annotations

import pytest

from deploy.tip_spin.lib.deploy_env_cfg import make_tip_spin_deploy_env_cfg

_GOOD_SIDECAR = {
  "action_scale": 0.25,
  "ema_alpha": 0.5,
  "warmup_time_s": 0.4,
  "control_mode": "absolute",
  "ctrl_dt": 0.05,
  "history_len": 3,
  "policy_obs_terms": ["noisy_joint_angles", "qpos_error", "action_history"],
  "requires_vision": False,
  "requires_object_pose": False,
}


@pytest.fixture(scope="module")
def cfg():
  return make_tip_spin_deploy_env_cfg(policy_config=dict(_GOOD_SIDECAR))


def test_sim_only_managers_are_emptied(cfg):
  assert cfg.events == {}
  assert cfg.rewards == {}
  assert cfg.terminations == {}
  assert cfg.curriculum == {}
  assert cfg.metrics == {}
  assert cfg.scene.sensors == ()


def test_no_command_manager(cfg):
  """Unlike reorient, there is no goal to inject over ZMQ."""
  assert cfg.commands == {}


def test_only_policy_obs_survives(cfg):
  """Critic obs is privileged (object pose, spin state, DR params) and
  unobtainable on hardware."""
  assert list(cfg.observations) == ["policy"]
  assert list(cfg.observations["policy"].terms) == _GOOD_SIDECAR["policy_obs_terms"]


def test_control_rate_matches_checkpoint(cfg):
  assert cfg.decimation * cfg.sim.mujoco.timestep == pytest.approx(0.05)


def test_action_term_matches_checkpoint(cfg):
  assert cfg.actions["joint_pos"].action_scale == pytest.approx(0.25)
  # EMA smoothing is off by default: the real hand carries its own lag.
  assert cfg.actions["joint_pos"].ema_alpha == pytest.approx(1.0)


def test_action_ema_defaults_off_and_can_be_reenabled():
  off = make_tip_spin_deploy_env_cfg(policy_config=dict(_GOOD_SIDECAR))
  assert off.actions["joint_pos"].ema_alpha == pytest.approx(1.0)
  on = make_tip_spin_deploy_env_cfg(
    policy_config=dict(_GOOD_SIDECAR), disable_action_ema=False
  )
  assert on.actions["joint_pos"].ema_alpha == pytest.approx(0.5)


def test_per_joint_ema_survives_reenable_as_tuple():
  """The ball HORA per-joint τ table serialises to a JSON list; re-enabling the
  EMA must hand it back as a float tuple, not crash the scalar ``float()`` cast."""
  sidecar = dict(_GOOD_SIDECAR) | {"ema_alpha": [0.5] * 16}
  cfg = make_tip_spin_deploy_env_cfg(policy_config=sidecar, disable_action_ema=False)
  assert cfg.actions["joint_pos"].ema_alpha == tuple([0.5] * 16)


def test_single_env(cfg):
  assert cfg.scene.num_envs == 1


@pytest.mark.parametrize(
  "override",
  [
    {"requires_vision": True},
    {"requires_object_pose": True},
    {"control_mode": "relative"},
    {"policy_obs_terms": ["qpos_error", "action_history", "noisy_joint_angles"]},
  ],
)
def test_incompatible_checkpoint_is_rejected(override):
  """Fail loudly rather than deploy a mismatched policy.

  A permuted obs order or an exteroceptive checkpoint would not crash on
  hardware -- it would just drive the hand from garbage inputs.
  """
  bad = dict(_GOOD_SIDECAR) | override
  with pytest.raises(ValueError):
    make_tip_spin_deploy_env_cfg(policy_config=bad)


def test_unsupported_robot_variant_rejected():
  with pytest.raises(ValueError):
    make_tip_spin_deploy_env_cfg(robot_variant="left_hand")


# --------------------------------------------------------------------------- #
# The hand speed limit (_slow policies)
# --------------------------------------------------------------------------- #
def test_rate_limit_from_sidecar_is_applied():
  """The whole point of the sidecar: the cap reaches hardware because the
  checkpoint declares it, not because an operator remembered to set it."""
  sidecar = dict(_GOOD_SIDECAR) | {"max_target_delta": 0.35}
  cfg = make_tip_spin_deploy_env_cfg(policy_config=sidecar)
  assert cfg.actions["joint_pos"].max_target_delta == pytest.approx(0.35)


def test_absent_rate_limit_leaves_the_task_default(cfg):
  """A checkpoint exported before the limiter existed must not gain one silently."""
  assert cfg.actions["joint_pos"].max_target_delta is None


def test_slow_task_id_carries_its_own_limit_without_a_sidecar():
  """The fallback that matters: an old export of a slow policy.

  Its sidecar has no ``max_target_delta``, so building from the fast config would
  leave the hand unlimited on hardware. Building from the task the checkpoint
  belongs to means the limit is there regardless.
  """
  cfg = make_tip_spin_deploy_env_cfg(task_id="gaia20_nailong_tip_y_slow")
  action = cfg.actions["joint_pos"]
  assert action.max_target_delta is not None and action.max_target_delta > 0.0
  assert action.ema_alpha == pytest.approx(1.0)  # EMA off by default


@pytest.mark.parametrize(
  "task_id",
  [
    "gaia20_nailong_tip_z",
    "gaia20_nailong_tip_y",
    "gaia20_nailong_tip_y_slow",
    "gaia20_nailong_tip_z_slow",
    "gaia20_nailong_tip_z_slow_hora",
    "gaia20_nailong_tip_z_slow_hora_s2",
    "gaia20_agility_ball_tip_z",
    "gaia20_agility_ball_tip_z_slow_hora_s2",
    # The cube joined the spin chain later; guard that its deploy cfg builds
    # from the registry too (it used to raise "Unknown tip-spin task_id").
    "gaia20_cube_tip_z",
    "gaia20_cube_tip_z_slow_hora",
    "gaia20_cube_tip_z_slow_hora_s2",
  ],
)
def test_every_tip_spin_task_builds_a_deploy_cfg(task_id):
  cfg = make_tip_spin_deploy_env_cfg(
    policy_config=dict(_GOOD_SIDECAR), task_id=task_id
  )
  assert list(cfg.observations) == ["policy"]
  assert cfg.scene.num_envs == 1


@pytest.mark.parametrize(
  "task_id",
  ["gaia20_nailong_tip_z_slow_hora", "gaia20_nailong_tip_z_slow_hora_s2"],
)
def test_hora_deploy_cfg_uses_the_tendon_hand(task_id):
  """The linkage is not recoverable from the serialized env cfg, so a wrong
  build here would silently deploy a policy against the other hand model --
  and MEASURED, the two put joint_4 up to 14 deg apart."""
  cfg = make_tip_spin_deploy_env_cfg(
    policy_config=dict(_GOOD_SIDECAR), task_id=task_id
  )
  assert cfg.scene.entities["robot"].spec_fn.args[0].name == (
    "gaiahand20_right_tendon.xml"
  )


def test_hora_deploy_cfg_drops_the_privileged_group():
  """``priv_info`` is training-only ground truth. It must not survive into a
  deploy cfg, where nothing could populate it."""
  cfg = make_tip_spin_deploy_env_cfg(
    policy_config=dict(_GOOD_SIDECAR), task_id="gaia20_nailong_tip_z_slow_hora_s2"
  )
  assert "priv_info" not in cfg.observations


def test_unknown_task_id_rejected():
  """Falling back to +Z on a typo would deploy the wrong speed limit."""
  with pytest.raises(ValueError, match="Unknown tip-spin task_id"):
    make_tip_spin_deploy_env_cfg(task_id="gaia20_nailong_tip_q")

