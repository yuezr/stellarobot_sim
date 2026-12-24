# SPDX-License-Identifier: Apache-2.0
"""Actor-only transforms for Gaia20 closed-loop evaluation."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from stella_reorientation.tasks.reorient.tooling.gaia20_feedback_eval import (
  FeedbackStudy,
  VisionReplay,
  configure_study,
  delayed_pose,
  echo_angles,
  pair_goals,
  push_three,
  recorded_limits,
  timing_windows,
)


def test_echo_distal_and_history():
  target = torch.arange(16).float()[None, :] / 16
  limits = torch.ones(1, 20)
  y = echo_angles(target, -limits, limits) * (1 + 1e-6)
  active = [i for i in range(20) if i not in (7, 11, 15, 19)]
  torch.testing.assert_close(y[:, active], target)
  x = target[:, [6, 9, 12, 15]]
  distal = (
    0.00056309
    + 0.16688277 * x
    + 0.34859814 * x**2
    - 0.10241536 * x**3
    + 0.04765188 * x**4
  )
  torch.testing.assert_close(y[:, [7, 11, 15, 19]], distal)
  history = push_three(None, y)
  assert torch.equal(history, y.repeat(1, 3))
  assert torch.equal(push_three(history, y + 1), torch.cat([y, y, y + 1], 1))


def test_only_actor_feedback_and_history_change():
  home = torch.zeros(1, 16)
  study = FeedbackStudy.__new__(FeedbackStudy)
  study.use_echo = study.clip_history = True
  study.vision = None
  study.home = home
  study.lo = -torch.ones(1, 20)
  study.hi = -study.lo
  study.action = NS(processed_action=home + 0.5)
  original = torch.linspace(-3, 3, 183)[None, :]
  critic = torch.randn(1, 389)
  obs = {"policy": original, "critic": critic}
  study.prepare(obs, 0)
  study.prepare(obs, 1)
  x = obs["policy"]
  assert obs["critic"] is critic
  assert x[0, 0] == 0 and x[0, 20] == 0 and x[0, 40] > 0.49
  assert torch.count_nonzero(x[:, 60:108]) == 0
  assert torch.equal(x[:, 108:135], original[:, 108:135])
  assert torch.equal(x[:, 135:], original[:, 135:].clamp(-1, 1))
  assert torch.all(study.action.processed_action == 0.5)
  assert original.max() == 3


def test_delay_handles_sign_repeated_component_and_200ms_boundary():
  h = torch.zeros(2, 5, 7)
  h[:, :, 0] = torch.arange(5)
  h[:, :, 3] = torch.tensor([1, -1, 1, 1, 1])
  p, q = delayed_pose(
    h,
    torch.tensor([[1.25, 0.5], [4.0, 4.0]]),
    torch.zeros(2, 2, dtype=torch.bool),
    None,
  )
  torch.testing.assert_close(p[:, 0], torch.tensor([1.25, 4.0]))
  torch.testing.assert_close(q[:, 0], torch.ones(2))
  last = (p + 10, q.roll(1, 1))
  p2, q2 = delayed_pose(
    h, torch.zeros(2, 2), torch.tensor([[True, False], [False, True]]), last
  )
  assert torch.equal(p2[0], last[0][0]) and torch.equal(p2[1], h[1, 0, :3])
  assert torch.equal(q2[1], last[1][1]) and torch.equal(q2[0], h[0, 0, 3:])


def test_repeated_frame_does_not_delay_new_goal():
  q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  hand = torch.tensor([[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]])
  replay = VisionReplay.__new__(VisionReplay)
  replay.command = NS(
    robot=NS(data=NS(body_link_pose_w=hand)), palm_body_id=0, goal_quat_w=q
  )
  replay.obj = NS(data=NS(root_link_quat_w=q))
  replay.ages = torch.ones(2, 1, 2)
  replay.repeat = torch.ones(2, 1, 2, dtype=torch.bool)
  replay.buffer = replay.previous = replay.pos = replay.ori = None
  obs = torch.zeros(1, 183)
  obs[:, 129:135] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
  replay.apply(obs, 0)
  replay.command.goal_quat_w = q.roll(1, 1)
  obs[:, 114:117] = 0.3
  replay.apply(obs, 1)
  assert torch.equal(obs[:, 108:117], torch.zeros(1, 9))
  assert not torch.allclose(obs[:, 123:129], obs[:, 129:135])


def test_timing_excludes_other_sessions_and_cannot_bridge(tmp_path):
  p = tmp_path / "t.npz"
  np.savez(
    p,
    segment=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    run=["a"] * 3 + ["b"] * 3 + ["c"] * 3,
    split=["dev"] * 6 + ["check"] * 3,
    phase=["visible"] * 3 + ["hold"] * 3 + ["visible"] * 3,
    step=np.arange(9),
    position_age_ms=np.arange(9) + 60,
    orientation_age_ms=np.arange(9) + 62,
    position_frame=[1, 1, 2, 2, 4, 5, 6, 7, 8],
    orientation_frame=np.arange(9),
  )
  ages, repeat, info = timing_windows(p, n=8, steps=3, seed=41)
  assert info["source_runs"] == {"a": 8}
  assert ages[:, 0, 0].tolist() == [60, 61, 62]
  assert repeat[:, 0, 0].tolist() == [False, True, False]
  assert not repeat[:, :, 1].any()
  with pytest.raises(ValueError):
    timing_windows(p, n=8, steps=4, seed=41)


def test_pairing_follows_per_world_goal_number():
  def make():
    c = NS(goal_quat_w=torch.zeros(2, 4), cfg=NS(goal_switch_delay=20))
    return c, pair_goals(c, 1200, 41)

  a, ha = make()
  b, hb = make()
  assert ha == hb
  for _ in range(3):
    a._sample_goal_in_world(torch.tensor([0, 1]))
  for i in [1, 1, 0, 0, 0, 1]:
    b._sample_goal_in_world(torch.tensor([i]))
  torch.testing.assert_close(a.goal_quat_w, b.goal_quat_w)
  torch.testing.assert_close(a.goal_quat_w.norm(dim=-1), torch.ones(2))


def test_normalization_never_changes_attainable_targets(tmp_path):
  path = tmp_path / "limits.npz"
  home = torch.zeros(1, 16)
  lo = -torch.ones(1, 20)
  hi = -lo
  np.savez(
    path,
    ids=[i for i in range(20) if i not in (7, 11, 15, 19)],
    home=np.zeros(16),
    low=np.full(16, -0.75),
    high=np.ones(16),
  )
  lower, upper = recorded_limits(path, home, lo, hi, 0.5)
  assert lower[0, 5] == -0.75 and lower[0, 7] == -1
  assert torch.equal(upper, hi) and lo[0, 5] == -1
  with pytest.raises(AssertionError):
    recorded_limits(path, home, lo, hi, 0.9)


@pytest.mark.parametrize(
  "case",
  ["echo", "vision", "both", "clean", "deploy65", "deploy50", "raw65", "simnorm65"],
)
def test_conditions(case):
  act = NS(ema_alpha=0.5, warmup_time_s=0.4, action_scale=0.5)
  terms = {
    k: NS(params={"injection_prob": 0.02})
    for k in ("cube_pos_in_tag", "cube_ori_error")
  }
  cfg = NS(
    agent=NS(clip_actions=None),
    env=NS(actions={"joint_pos": act}, observations={"policy": NS(terms=terms)}),
  )
  meta = {}
  configure_study(cfg, case, meta)
  assert all(term.params["injection_prob"] == 0 for term in terms.values())
  assert meta["echo"] == (case not in ("clean", "vision"))
  assert meta["vision"] == (case not in ("clean", "echo"))
  assert meta["deployment_normalization"] == (
    case.startswith("deploy") or case == "raw65"
  )
  assert meta["clipped_history"] == (case.startswith("deploy") or case == "simnorm65")
  assert meta["ema"] == (0.65 if case.endswith("65") else 0.5)
