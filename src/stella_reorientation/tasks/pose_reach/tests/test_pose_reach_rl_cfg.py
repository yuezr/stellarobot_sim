# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

from dataclasses import asdict

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.rsl_rl.ppo import (
  gaiapro_hand_pose_reach_ppo_runner_cfg,
)


def test_pose_reach_rl_cfg_sets_explicit_min_std():
  """``min_std`` is the asymptotic floor on the pose error, not a reward weight.

  ``err / sigma`` settles near 47 deg per unit, so the first stage's 2.5 deg
  threshold needs ``sigma <= 0.053``. A floor of 0.2 would cap the mean error near
  9 deg and make stage 1 unreachable however good the policy got. It is an
  *asymptotic* bound, though -- ``sigma`` sits at 0.44 and decays ~0.6 %/iteration,
  so the old value was ~85 iterations away and lowering it is invisible in a short
  run. Pinned because raising it back silently re-blocks the first stage, and the
  symptom (a curriculum that never advances) shows up nowhere near this file.
  """
  runner_cfg = gaiapro_hand_pose_reach_ppo_runner_cfg()

  dist_cfg = asdict(runner_cfg)["actor"]["distribution_cfg"]
  assert dist_cfg["min_std"] == 0.05
  assert dist_cfg["min_std"] < dist_cfg["init_std"], (
    "min_std must leave the policy room to shrink its exploration noise"
  )
