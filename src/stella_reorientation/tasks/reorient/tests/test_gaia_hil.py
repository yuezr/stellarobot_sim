# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from deploy.reorient.lib.gaia_hil import GaiaHilMirrorEnv
from deploy.reorient.lib.hand_driver import (
  GAIA20_ACTION_JOINT_NAMES_16,
  GAIA20_SIM_JOINT_NAMES_20,
  _gaia20_sim_qpos_from_action16,
)


class _FakeActionTerm:
  def __init__(self) -> None:
    self.processed_action = torch.zeros((1, 16), dtype=torch.float32)
    self.target_names = list(GAIA20_ACTION_JOINT_NAMES_16)


class _FakeActionManager:
  def __init__(self, term: _FakeActionTerm) -> None:
    self.term = term

  def get_term(self, name: str) -> _FakeActionTerm:
    if name != "joint_pos":
      raise KeyError(name)
    return self.term


class _FakeWrappedEnv:
  def __init__(self, *, num_envs: int = 1) -> None:
    self.num_envs = num_envs
    self.term = _FakeActionTerm()
    self.robot = SimpleNamespace(
      joint_names=list(GAIA20_SIM_JOINT_NAMES_20),
      data=SimpleNamespace(joint_pos=torch.zeros((num_envs, 20))),
    )
    self.unwrapped = SimpleNamespace(
      scene={"robot": self.robot},
      action_manager=_FakeActionManager(self.term),
    )
    self.done = False
    self.closed = False

  def get_observations(self):
    return {}

  def reset(self):
    return {}, {}

  def step(self, actions: torch.Tensor):
    del actions
    qpos = _gaia20_sim_qpos_from_action16(
      self.term.processed_action[0].numpy(), np.zeros(20, dtype=np.float64)
    )
    self.robot.data.joint_pos[0] = torch.from_numpy(qpos).float()
    return {}, torch.zeros(1), torch.tensor([self.done]), {}

  def close(self) -> None:
    self.closed = True


class _FakeDriver:
  def __init__(self) -> None:
    self.active = np.zeros(16, dtype=np.float64)
    self.home_calls = 0
    self.writes: list[np.ndarray] = []
    self.disable_calls = 0

  def home(self) -> None:
    self.home_calls += 1
    self.active[:] = 0.0

  def write_target(self, joint_targets: np.ndarray) -> None:
    self.active = np.asarray(joint_targets, dtype=np.float64).copy()
    self.writes.append(self.active.copy())

  def read_encoders(self) -> np.ndarray:
    return _gaia20_sim_qpos_from_action16(self.active, np.zeros(20, dtype=np.float64))

  def disable_motors(self) -> None:
    self.disable_calls += 1

  def joint_names_in_encoder_order(self) -> tuple[str, ...]:
    return GAIA20_SIM_JOINT_NAMES_20


def test_hil_mirrors_processed_target_and_logs_joint_tracking(tmp_path) -> None:
  env = _FakeWrappedEnv()
  driver = _FakeDriver()
  log_file = tmp_path / "tracking.npz"
  mirror = GaiaHilMirrorEnv(env, driver=driver, log_file=log_file)
  target = np.linspace(0.01, 0.16, 16)
  env.term.processed_action[0] = torch.from_numpy(target).float()

  mirror.step(torch.zeros((1, 16)))
  mirror.close()

  assert len(driver.writes) == 1
  np.testing.assert_allclose(driver.writes[0], target, atol=1.0e-7)
  with np.load(log_file) as log:
    np.testing.assert_allclose(log["target"][0], target, atol=1.0e-7)
    np.testing.assert_allclose(log["sim_qpos"][0], target, atol=1.0e-7)
    np.testing.assert_allclose(log["real_qpos"][0], target, atol=1.0e-7)
    np.testing.assert_allclose(log["real_max_abs_error_rad"], 0.0, atol=1.0e-7)
    assert log["joint_names"].shape == (16,)
  assert driver.disable_calls == 1
  assert env.closed


def test_hil_dry_run_never_requires_a_driver(tmp_path) -> None:
  env = _FakeWrappedEnv()
  mirror = GaiaHilMirrorEnv(env, driver=None, log_file=tmp_path / "dry.npz")
  env.term.processed_action[0] = 0.1

  mirror.step(torch.zeros((1, 16)))
  mirror.close()

  with np.load(tmp_path / "dry.npz") as log:
    assert np.isnan(log["real_qpos"]).all()
    assert np.isfinite(log["sim_qpos"]).all()


def test_hil_rejects_multiple_environments(tmp_path) -> None:
  with pytest.raises(ValueError, match="exactly one environment"):
    GaiaHilMirrorEnv(
      _FakeWrappedEnv(num_envs=2),
      driver=None,
      log_file=tmp_path / "bad.npz",
    )


def test_hil_rejects_action_joint_order_mismatch(tmp_path) -> None:
  env = _FakeWrappedEnv()
  env.term.target_names = list(reversed(env.term.target_names))

  with pytest.raises(ValueError, match="action target order mismatch"):
    GaiaHilMirrorEnv(
      env,
      driver=None,
      log_file=tmp_path / "bad-order.npz",
    )


def test_hil_allows_large_finite_target_step(tmp_path) -> None:
  env = _FakeWrappedEnv()
  driver = _FakeDriver()
  mirror = GaiaHilMirrorEnv(env, driver=driver, log_file=tmp_path / "jump.npz")
  env.term.processed_action[0] = 0.5

  mirror.step(torch.zeros((1, 16)))

  np.testing.assert_allclose(driver.writes, np.full((1, 16), 0.5))
  mirror.close()


def test_hil_disables_motors_on_non_finite_target(tmp_path) -> None:
  env = _FakeWrappedEnv()
  driver = _FakeDriver()
  mirror = GaiaHilMirrorEnv(env, driver=driver, log_file=tmp_path / "nan.npz")
  env.term.processed_action[0, 0] = torch.nan

  with pytest.raises(RuntimeError, match="non-finite processed targets"):
    mirror.step(torch.zeros((1, 16)))

  assert driver.writes == []
  assert driver.disable_calls == 1
  mirror.close()


def test_hil_homes_instead_of_commanding_a_terminal_step(tmp_path) -> None:
  env = _FakeWrappedEnv()
  driver = _FakeDriver()
  mirror = GaiaHilMirrorEnv(env, driver=driver, log_file=tmp_path / "reset.npz")
  env.done = True
  env.term.processed_action[0] = 0.1

  mirror.step(torch.zeros((1, 16)))
  mirror.close()

  assert driver.home_calls == 2
  assert driver.writes == []
  with np.load(tmp_path / "reset.npz") as log:
    assert log["done"].tolist() == [True]


def test_hil_estimates_positive_encoder_lag() -> None:
  timestamps = np.arange(20, dtype=np.float64) * 0.05
  target = np.zeros((20, 16), dtype=np.float64)
  target[5:, :] = 0.3
  actual = np.zeros_like(target)
  actual[7:, :] = 0.3

  lag = GaiaHilMirrorEnv._estimate_lag_seconds(timestamps, target, actual)

  np.testing.assert_allclose(lag, 0.1, atol=1.0e-12)
