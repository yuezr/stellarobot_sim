# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

from types import SimpleNamespace

import numpy as np
from deploy.reorient.lib import hand_driver
from deploy.reorient.lib.real_hand_env_cfg import make_real_hand_env_cfg


class _FakeHand:
  def __init__(self) -> None:
    self.motor_states: list[bool] = []
    self.positions: list[float] | None = None
    self.closed = False

  def connect(self) -> bool:
    return True

  def enable_all_motors_broadcast(self, enabled: bool) -> bool:
    self.motor_states.append(enabled)
    return True

  def move_joints_pos(
    self,
    positions: list[float],
    *,
    speed: float,
    use_broadcast: bool,
  ) -> bool:
    del speed, use_broadcast
    self.positions = positions
    return True

  def close(self) -> None:
    self.closed = True


def test_gaia20_driver_uses_handsdk_16_dof_protocol(monkeypatch) -> None:
  calls = {}
  fake_hand = _FakeHand()
  gaia_16_type = object()
  hand_type = SimpleNamespace(GAIA_16=gaia_16_type)
  finger_type = SimpleNamespace(
    INDEX="index",
    LITTLE="little",
    MIDDLE="middle",
    RING="ring",
    THUMB="thumb",
  )
  joint_type = SimpleNamespace(
    JOINT_1="joint_1",
    JOINT_2="joint_2",
    JOINT_3="joint_3",
    JOINT_4="joint_4",
  )

  def create_hand(hand_type, hand_side, **kwargs):
    calls.update(hand_type=hand_type, hand_side=hand_side, kwargs=kwargs)
    return fake_hand

  driver = hand_driver.Gaia20HandDriver(port="/dev/test", smooth_level=-1)
  monkeypatch.setattr(
    driver,
    "_import_handsdk",
    lambda: (create_hand, hand_type, finger_type, joint_type),
  )
  monkeypatch.setattr(hand_driver.time, "sleep", lambda _seconds: None)

  with driver:
    driver.write_target(np.arange(16, dtype=np.float64))
    driver.disable_motors()
    driver.disable_motors()

  assert calls["hand_type"] is gaia_16_type
  assert calls["hand_side"] == "right"
  assert calls["kwargs"]["port"] == "/dev/test"
  assert fake_hand.positions == [float(i) for i in range(16)]
  assert fake_hand.motor_states == [True, False]
  assert fake_hand.closed


def test_gaia20_home_pose_resolves_current_robot_joint_names() -> None:
  home = hand_driver._resolve_gaia20_home_qpos()

  assert home.shape == (20,)
  assert hand_driver.GAIA20_SIM_JOINT_NAMES_20[0] == "right_thumb_joint_1"
  assert hand_driver.GAIA20_ACTION_JOINT_NAMES_16 == (
    "right_thumb_joint_1",
    "right_thumb_joint_2",
    "right_thumb_joint_3",
    "right_thumb_joint_4",
    "right_index_joint_1",
    "right_index_joint_2",
    "right_index_joint_3",
    "right_middle_joint_1",
    "right_middle_joint_2",
    "right_middle_joint_3",
    "right_ring_joint_1",
    "right_ring_joint_2",
    "right_ring_joint_3",
    "right_little_joint_1",
    "right_little_joint_2",
    "right_little_joint_3",
  )
  np.testing.assert_allclose(home[:4], [0.0, 0.35, 0.6, 0.6])


def test_real_hand_env_cfg_removes_training_contact_sensors() -> None:
  cfg = make_real_hand_env_cfg(
    policy_config={
      "ctrl_dt": 0.05,
      "history_len": 3,
      "control_mode": "absolute",
    }
  )

  assert cfg.scene.sensors == ()
