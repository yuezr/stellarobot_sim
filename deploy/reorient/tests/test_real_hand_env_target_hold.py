# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from deploy.reorient.lib.real_hand_env import RealHandEnv


class _FakeActionManager:
    def __init__(self) -> None:
        self.term = SimpleNamespace(
            processed_action=torch.zeros((1, 16), dtype=torch.float32)
        )
        self.processed_inputs: list[torch.Tensor] = []
        self.total_action_dim = 16
        self.reset_count = 0

    def process_action(self, action: torch.Tensor) -> None:
        self.processed_inputs.append(action.clone())
        self.term.processed_action = action + 10.0

    def get_term(self, name: str):
        assert name == "joint_pos"
        return self.term

    def reset(self, env_ids: torch.Tensor) -> None:
        del env_ids
        self.reset_count += 1


class _FakeResetManager:
    def __init__(self, observation=None) -> None:
        self.reset_count = 0
        self.observation = observation

    def reset(self, env_ids: torch.Tensor) -> None:
        del env_ids
        self.reset_count += 1

    def compute(self, update_history: bool):
        assert update_history
        return self.observation


class _FakeHand:
    def __init__(self) -> None:
        self.home_count = 0

    def home(self) -> None:
        self.home_count += 1

    def read_encoders(self) -> np.ndarray:
        return np.zeros(20, dtype=np.float64)


class _FakeRobot:
    def __init__(self) -> None:
        self.writes = 0

    def write_joint_position_to_sim(self, qpos, env_ids) -> None:
        assert qpos.shape == (1, 20)
        assert env_ids.shape == (1,)
        self.writes += 1


class _FakeScene(dict):
    num_envs = 1


def test_success_hold_reuses_exact_processed_target_until_release() -> None:
    manager = _FakeActionManager()
    env = SimpleNamespace(
        _held_joint_target=None,
        action_manager=manager,
        device=torch.device("cpu"),
    )
    first_action = torch.ones((1, 16), dtype=torch.float32)

    first_target = RealHandEnv._processed_joint_target(env, first_action).clone()
    RealHandEnv.hold_current_joint_target(env)
    manager.term.processed_action.fill_(99.0)

    held_target = RealHandEnv._processed_joint_target(env, first_action * 2.0)

    assert len(manager.processed_inputs) == 1
    torch.testing.assert_close(first_target, torch.full((1, 16), 11.0))
    torch.testing.assert_close(held_target, torch.full((1, 16), 11.0))

    RealHandEnv.release_joint_target_hold(env)
    resumed_target = RealHandEnv._processed_joint_target(env, first_action * 2.0)

    assert len(manager.processed_inputs) == 2
    torch.testing.assert_close(resumed_target, torch.full((1, 16), 12.0))


def test_success_hold_rejects_non_finite_processed_target() -> None:
    manager = _FakeActionManager()
    manager.term.processed_action[0, 0] = torch.nan
    env = SimpleNamespace(_held_joint_target=None, action_manager=manager)

    with pytest.raises(RuntimeError, match="non-finite processed joint target"):
        RealHandEnv.hold_current_joint_target(env)


def test_reset_clears_target_hold_and_moves_to_home() -> None:
    env = object.__new__(RealHandEnv)
    env._held_joint_target = torch.ones((1, 16), dtype=torch.float32)
    env._hand = _FakeHand()
    env.sim = SimpleNamespace(device="cpu")
    env.scene = _FakeScene(robot=_FakeRobot())
    env.episode_length_buf = torch.ones(1, dtype=torch.long)
    env.action_manager = _FakeActionManager()
    env.observation_manager = _FakeResetManager(
        observation={"policy": torch.zeros((1, 1))}
    )
    env.command_manager = _FakeResetManager()
    env._fast_forward = lambda: None

    obs, info = RealHandEnv.reset(env)

    assert env._held_joint_target is None
    assert env._hand.home_count == 1
    assert env.scene["robot"].writes == 1
    assert env.action_manager.reset_count == 1
    assert env.observation_manager.reset_count == 1
    assert env.command_manager.reset_count == 1
    assert torch.equal(env.episode_length_buf, torch.zeros(1, dtype=torch.long))
    assert obs["policy"].shape == (1, 1)
    assert info == {}
