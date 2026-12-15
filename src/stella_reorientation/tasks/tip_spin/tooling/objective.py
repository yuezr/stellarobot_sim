# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The scalar objective used to rank tip-spin policies, and its metric keys.

Lives in the task package rather than in a tuning script because it is part of
the task's definition: it states what "better" means here, and the evaluation
tools all have to agree on it.

Read `docs/tasks/gaia20-nailong-tip-z-findings.md` before using this to compare
configurations. The measured seed-to-seed spread of this objective is CV 5.6 %,
so a difference between two single runs must exceed roughly 15.6 % to mean
anything.
"""

from __future__ import annotations

# TensorBoard tags for the metrics the objective consumes.
METRIC_KEYS: dict[str, str] = {
  "spin_rate_rad_s": "Episode_Metrics/spin_rate_rad_s",
  "survival_steps": "Episode_Metrics/survival_steps",
  "object_tilt_deg": "Episode_Metrics/object_tilt_deg",
  "fingertip_contact": "Episode_Metrics/fingertip_contact_count",
  "total_revolutions": "Episode_Metrics/total_revolutions",
  "target_speed": "Curriculum/spin_speed/target_speed",
  "achieved_ratio_ema": "Curriculum/spin_speed/achieved_ratio_ema",
  "mean_reward": "Train/mean_reward",
}


def objective(metrics: dict[str, float], episode_steps: float) -> float:
  """Composite score: spin rate x survival fraction, penalised by tilt.

  Both factors are required. Measured on this task, optimising either alone
  selects a degenerate mode -- spin fast and drop immediately, or freeze and stay
  alive.

  The tilt factor is a soft multiplier rather than a hard gate: a tilted object
  still spins about SOME axis, it is just not the commanded one, and the spin
  measurement already decays as cos(tilt).

  ``survival_steps`` follows the ``episode_length_buf`` convention, which is a
  sawtooth averaged over the episode and therefore reads about HALF the true
  episode length. It is a monotonic ranking proxy, not an absolute duration.
  """
  rate = metrics.get("spin_rate_rad_s", 0.0)
  survival_frac = metrics.get("survival_steps", 0.0) / max(episode_steps, 1.0)
  tilt_deg = metrics.get("object_tilt_deg", 90.0)
  upright = max(0.0, 1.0 - tilt_deg / 90.0)
  return float(rate * survival_frac * (0.5 + 0.5 * upright))
