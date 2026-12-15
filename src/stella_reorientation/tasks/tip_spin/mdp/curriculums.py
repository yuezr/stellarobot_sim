# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Curriculum terms for the tip-spin task."""

from __future__ import annotations

from stella_reorientation.tasks.reorient.mdp.event_utils import resolve_env_ids
from stella_reorientation.tasks.tip_spin.mdp.spin_state import get_tip_spin_state


def spin_speed_curriculum(
  env,
  env_ids,
  speed_start: float = 0.5,
  speed_end: float = 2.0,
  speed_step: float = 0.1,
  promote_ratio: float = 0.85,
  demote_ratio: float = 0.45,
  ema_alpha: float = 0.01,
  cooldown_calls: int = 2000,
  min_episode_steps: int = 40,
) -> dict[str, float]:
  """Raise the target spin rate once the policy reliably achieves the current one.

  The target is what :class:`SpinRateReward` divides by, so it defines "100 %"
  rather than scaling the reward — do **not** wire this through
  ``@curriculum_scaled`` (that decorator multiplies the reward by the curriculum
  value, which here would rescale the reward 4x over training).

  ``"value"`` must stay the first inserted key: ``get_curriculum_value`` reads
  ``next(iter(dict.values()))``.

  Tracking an EMA of the achieved/target *ratio* rather than a "fraction of
  successful envs": with thousands of envs and short episodes, ``_reset_idx``
  fires almost every step (~40 curriculum calls per PPO iteration), so a plain
  threshold ratchets upward on noise. alpha=0.01 plus a 2000-call cooldown gives
  ~2.5 iterations of smoothing and >=50 iterations between level changes.

  Args:
    speed_start / speed_end: target rate bounds, rad/s.
    speed_step: promotion increment (demotion uses half this).
    promote_ratio / demote_ratio: EMA thresholds on achieved/target.
    ema_alpha: EMA smoothing factor.
    cooldown_calls: calls to wait after a level change before another.
    min_episode_steps: episodes shorter than this are ignored, on the grounds
      that an env which dropped the object immediately says nothing about the
      achievable speed.

      MEASURED, and the reason this default is 40 rather than 200: over a full
      1000-iteration run the policy's mean survival plateaued at ~44 steps, so a
      200-step gate admitted only ~10 % of episodes (``eval_frac`` 0.10) and
      those were exactly the degenerate "barely move, stay alive" ones -- their
      mean rate was ~0.145 rad/s against a whole-population 0.52 rad/s. The
      curriculum consequently read 29 % achievement while the task was in fact at
      100 %, and **never promoted once in 1000 iterations** (target stuck at 0.5,
      never approaching the 2.0 endpoint). The gate must sit below the achievable
      survival horizon or the curriculum measures only its own selection bias.
  """
  if not hasattr(env, "_tip_spin_target_speed"):
    env._tip_spin_target_speed = float(speed_start)
    env._tip_spin_ratio_ema = 0.0
    env._tip_spin_cooldown = int(cooldown_calls)

  target = float(env._tip_spin_target_speed)
  ema = float(env._tip_spin_ratio_ema)

  env_ids = resolve_env_ids(env, env_ids)
  eval_frac = 0.0
  mean_achieved = 0.0
  if env_ids.numel() > 0:
    state = get_tip_spin_state(env)
    counts = state.episode_spin_count[env_ids].clamp_min(1.0)
    achieved = state.episode_spin_sum[env_ids] / counts
    long_enough = env.episode_length_buf[env_ids] >= int(min_episode_steps)
    eval_frac = float(long_enough.float().mean().item())
    if bool(long_enough.any()):
      sampled = achieved[long_enough]
      mean_achieved = float(sampled.mean().item())
      ratio = float((sampled / target).clamp(0.0, 1.5).mean().item())
      ema = (1.0 - float(ema_alpha)) * ema + float(ema_alpha) * ratio

  env._tip_spin_cooldown = int(env._tip_spin_cooldown) - 1
  changed = 0.0
  if env._tip_spin_cooldown <= 0:
    if ema >= float(promote_ratio) and target < float(speed_end):
      target = min(target + float(speed_step), float(speed_end))
      env._tip_spin_cooldown = int(cooldown_calls)
      changed = 1.0
    elif ema <= float(demote_ratio) and target > float(speed_start):
      target = max(target - 0.5 * float(speed_step), float(speed_start))
      env._tip_spin_cooldown = int(cooldown_calls)
      changed = -1.0

  env._tip_spin_target_speed = float(target)
  env._tip_spin_ratio_ema = float(ema)

  # "value" first: get_curriculum_value() takes the first dict value.
  return {
    "value": float(target),
    "target_speed": float(target),
    "achieved_ratio_ema": float(ema),
    "mean_achieved_rad_s": float(mean_achieved),
    "eval_frac": float(eval_frac),
    "level_changed": float(changed),
  }


def spin_progress_stats(env, env_ids) -> dict[str, float]:
  """Read-only curriculum term: log spin diagnostics at episode boundaries.

  Not a curriculum in the usual sense — it changes nothing. It exists because
  curriculum terms are the only hook that sees per-episode state *before* the
  metrics manager clears it, which is where end-of-episode revolution counts live.
  """
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return {"value": 0.0}
  state = get_tip_spin_state(env)
  revs = state.total_revolutions[env_ids]
  steps = env.episode_length_buf[env_ids].float()
  return {
    "value": float(revs.mean().item()),
    "mean_revolutions": float(revs.mean().item()),
    "max_revolutions": float(revs.max().item()),
    "mean_episode_steps": float(steps.mean().item()),
    "mean_cos_tilt": float(state.cos_tilt[env_ids].mean().item()),
  }
