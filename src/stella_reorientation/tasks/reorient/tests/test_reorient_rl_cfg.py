# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

from dataclasses import asdict

from stella_reorientation.tasks.reorient.config.gaia20_hand.rsl_rl.ppo import (
  gaia20_hand_reorient_ppo_runner_cfg,
)


def test_reorient_rl_cfg_sets_explicit_min_std():
  runner_cfg = gaia20_hand_reorient_ppo_runner_cfg()

  dist_cfg = asdict(runner_cfg)["actor"]["distribution_cfg"]
  assert dist_cfg["min_std"] == 0.2
