# SPDX-License-Identifier: Apache-2.0
"""First-episode statistics on scripted observations, without a simulator."""

import json
from types import SimpleNamespace as NS

import torch

from stella_reorientation.tasks.reorient.tooling.gaia20_eval import EpisodeMonitor


def test_monitor_ignores_resets_and_distinguishes_loss_after_success(tmp_path):
  device = torch.device("cpu")
  observations = {"policy": torch.zeros(3, 183), "critic": torch.zeros(3, 389)}
  command = NS(cfg=NS(success_threshold=0.2, success_hold_steps=5))
  rewards = NS(
    active_terms=["thumb_index_outward_speed", "thumb_index_support_loss"],
    _step_reward=torch.zeros(3, 2),
  )
  drop = torch.zeros(3, dtype=torch.bool)
  raw = NS(
    num_envs=3,
    max_episode_length=30,
    step_dt=0.05,
    physics_dt=0.001,
    command_manager=NS(get_term=lambda _: command),
    reward_manager=rewards,
    termination_manager=NS(
      active_terms=["time_out", "cage_drop"], get_term=lambda _: drop
    ),
  )
  steps = iter(range(1, 31))

  def step(action):
    tick = next(steps)
    drop[:] = torch.tensor([tick == 26, tick == 11, False])
    command.success_achieved = torch.tensor([tick == 5, tick >= 11, tick in (5, 20)])
    # World 0 has a warning too early to count, world 1 also has one post-reset.
    rewards._step_reward[:] = 0
    if tick == 1:
      rewards._step_reward[0] = -1
    if tick in (7, 15):
      rewards._step_reward[1] = -1
    if tick == 18:
      rewards._step_reward[2, 0] = -1
    return observations, None, drop | (tick == 30), {}

  env = NS(
    unwrapped=raw, num_actions=16, get_observations=lambda: observations, step=step
  )
  policy = torch.nn.Sequential(torch.nn.Identity())
  policy.register_parameter("dummy", torch.nn.Parameter(torch.zeros(1)))
  policy.forward = lambda obs: obs["policy"][:, :16]
  path = tmp_path / "result.json"
  EpisodeMonitor(env, policy, device, path, {}).run()
  result = json.loads(path.read_text())
  assert result["first_success_step"] == [5, 0, 5]
  assert result["drop_step"] == [26, 11, 0]
  assert result["goals"] == [1, 0, 2]
  row = result["windows"][-1]
  assert row["success_without_drop"] == 1
  assert row["drops_before_success"] == 1
  assert row["total_goals"] == 3
  risk = result["thumb_index_risk"]
  assert risk["drops_with_both_penalties_in_prior_second"] == 1
  assert risk["last_risk_step"] == [1, 7, 0]
  assert risk["risk_ticks"] == 2
  assert risk["live_ticks"] == 26 + 11 + 30
