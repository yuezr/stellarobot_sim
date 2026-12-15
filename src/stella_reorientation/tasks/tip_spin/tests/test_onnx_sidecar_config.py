# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contracts for the tip-spin ONNX sidecar config.

The sidecar drives the real hand's control loop, so an error here is a silent
sim-to-real mismatch rather than a crash — worth a test even though the export
itself is mostly reused code.
"""

from __future__ import annotations

import pytest

from stella_reorientation.tasks.tip_spin.tooling.onnx_export_core import (
  build_tip_spin_config,
  resolve_control_dt,
)


def _mjlab_env_cfg(timestep: float = 0.0025, decimation: int = 20) -> dict:
  """env.yaml as mjlab actually serializes it (timestep under sim.mujoco)."""
  return {
    "decimation": decimation,
    "sim": {"nconmax": 512, "njmax": 4000, "mujoco": {"timestep": timestep}},
    "actions": {"joint_pos": {"action_scale": 0.25, "ema_alpha": 0.5}},
    "observations": {
      "policy": {
        "terms": {
          "noisy_joint_angles": {"history_length": 3},
          "qpos_error": {"history_length": 3},
          "action_history": {"history_length": 3},
        }
      }
    },
  }


def test_ctrl_dt_reads_mjlab_nested_timestep():
  """20 Hz, not the 5 Hz the reorient exporter's ``sim.timestep`` lookup yields.

  mjlab writes the timestep at ``sim.mujoco.timestep``; reading ``sim.timestep``
  misses and falls back to a hardcoded 0.01, giving ``20 * 0.01 = 0.2`` s. That is
  a 4x control-rate error in a task whose reward is a rotation *rate*.
  """
  assert resolve_control_dt(_mjlab_env_cfg()) == pytest.approx(0.05)
  assert build_tip_spin_config(_mjlab_env_cfg())["ctrl_dt"] == pytest.approx(0.05)


def test_ctrl_dt_falls_back_to_flat_timestep():
  """Legacy layout still works."""
  cfg = {"decimation": 5, "sim": {"timestep": 0.01}}
  assert resolve_control_dt(cfg) == pytest.approx(0.05)


@pytest.mark.parametrize(
  "cfg",
  [
    {"sim": {"mujoco": {"timestep": 0.0025}}},  # no decimation
    {"decimation": 20},  # no sim
    {"decimation": 20, "sim": {"nconmax": 512}},  # no timestep anywhere
  ],
)
def test_ctrl_dt_raises_rather_than_guessing(cfg):
  """Never silently default: a wrong control period is undetectable downstream."""
  with pytest.raises(ValueError):
    resolve_control_dt(cfg)


def test_config_records_blind_policy_contract():
  """Deploy must be able to assert that no exteroception is required."""
  cfg = build_tip_spin_config(_mjlab_env_cfg())
  assert cfg["requires_vision"] is False
  assert cfg["requires_object_pose"] is False
  assert cfg["policy_obs_terms"] == [
    "noisy_joint_angles",
    "qpos_error",
    "action_history",
  ]


def test_config_carries_action_term_params():
  cfg = build_tip_spin_config(_mjlab_env_cfg())
  assert cfg["action_scale"] == pytest.approx(0.25)
  assert cfg["ema_alpha"] == pytest.approx(0.5)
  assert cfg["control_mode"] == "absolute"
  assert cfg["history_len"] == 3


def test_rate_limit_absent_for_runs_that_predate_it():
  """Older runs have no such key; the sidecar must not invent one.

  Deploy applies only the keys present, so emitting ``null`` (or a default) would
  either crash the override or silently impose a limit the policy never trained
  under.
  """
  cfg = build_tip_spin_config(_mjlab_env_cfg())
  assert "max_target_delta" not in cfg
  assert "max_joint_speed_rad_s" not in cfg


def test_rate_limit_is_published_with_its_speed():
  """A slow policy's speed cap is checkpoint-intrinsic and must reach hardware.

  ``max_joint_speed_rad_s`` is the same limit in the units a hardware safety
  check is written in, published so the real-hand side does not rederive it (and
  get the control period wrong -- the mistake this module exists to prevent).
  """
  env_cfg = _mjlab_env_cfg()
  env_cfg["actions"]["joint_pos"]["max_target_delta"] = 0.35
  cfg = build_tip_spin_config(env_cfg)
  assert cfg["max_target_delta"] == pytest.approx(0.35)
  assert cfg["max_joint_speed_rad_s"] == pytest.approx(0.35 / 0.05)

