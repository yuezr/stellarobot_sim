# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Per-env spin state shared between the reward, obs, curriculum and metrics.

Mirrors ``reorient/mdp/event_impl/state.py``: one lazily-allocated dataclass
stashed on the env, so several term functions can read the same finite-difference
result without recomputing it (and without depending on manager evaluation order
beyond "the reward runs first", which mjlab guarantees — rewards are computed in
``ManagerBasedRlEnv.step`` before observations).

Why a shared cache at all: the spin rate is measured by differencing the object
quaternion across one control step, which needs the *previous* step's quaternion.
That is state, it must be invalidated on reset, and three other terms
(``spin_progress`` obs, the speed curriculum, the metrics) want the same number.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(slots=True)
class TipSpinState:
  """Finite-difference spin bookkeeping, all tensors shaped ``(num_envs, ...)``."""

  prev_object_quat: torch.Tensor
  """(N, 4) object orientation at the previous control step."""

  valid: torch.Tensor
  """(N,) bool — False for one step after reset, while ``prev_object_quat`` is
  stale. The reward returns 0 for those envs rather than differencing across the
  reset teleport, which would otherwise inject a huge spurious spin signal
  perfectly correlated with episode starts."""

  spin_rate: torch.Tensor
  """(N,) latest measured angular rate about the target axis, rad/s."""

  omega_fd: torch.Tensor
  """(N, 3) full finite-difference angular velocity vector, rad/s. Kept so the
  wobble penalty can take the component perpendicular to the spin axis without
  falling back on ``root_link_ang_vel_w`` (whose raw ``cvel`` carries large
  contact-solver jitter on a light object)."""

  cos_tilt: torch.Tensor
  """(N,) cosine of the angle between the object's +Z and the target axis."""

  episode_spin_sum: torch.Tensor
  """(N,) running sum of ``spin_rate`` over the current episode."""

  episode_spin_count: torch.Tensor
  """(N,) number of valid samples accumulated into ``episode_spin_sum``."""

  total_revolutions: torch.Tensor
  """(N,) signed accumulated rotation about the target axis, in revolutions."""

  spin_window: torch.Tensor
  """(N, W) ring buffer of the last W per-step rotation increments (rad) about
  the target axis, for the windowed net-rotation reward.

  Why a window and not the per-step rate: the per-step reward pays the
  INSTANTANEOUS projection, and shaking has a positive mean projection while
  going nowhere. Summing over a window makes back-and-forth motion cancel, so
  only net displacement is paid for. MEASURED on this task, +X is the easiest
  axis to rotate open-loop (useful-fraction p99 0.728 vs +Z's 0.565) yet the only
  one that fails to train — consistent with shaking being a cheap local optimum
  that the per-step reward cannot distinguish from progress."""

  spin_window_pos: torch.Tensor
  """(N,) write cursor into ``spin_window``, as int64."""

  spin_window_fill: torch.Tensor
  """(N,) how many valid samples the window holds, capped at W. The reward is
  scaled by fill/W so a partially-filled window right after a reset is not
  reported as a low net rotation."""


# Window length in control steps. 10 = 0.5 s at 20 Hz, i.e. about a third of a
# revolution at the 2.0 rad/s curriculum ceiling -- long enough that a shake
# cancels within it, short enough that the reward stays dense.
SPIN_WINDOW_STEPS = 10


def get_tip_spin_state(env) -> TipSpinState:
  """Return (lazily creating) the per-env spin state attached to ``env``."""
  state = getattr(env, "_tip_spin_state", None)
  if state is None:
    n, device = env.num_envs, env.device
    quat = torch.zeros((n, 4), device=device)
    quat[:, 0] = 1.0
    state = TipSpinState(
      prev_object_quat=quat,
      valid=torch.zeros(n, dtype=torch.bool, device=device),
      spin_rate=torch.zeros(n, device=device),
      omega_fd=torch.zeros((n, 3), device=device),
      cos_tilt=torch.ones(n, device=device),
      episode_spin_sum=torch.zeros(n, device=device),
      episode_spin_count=torch.zeros(n, device=device),
      total_revolutions=torch.zeros(n, device=device),
      spin_window=torch.zeros((n, SPIN_WINDOW_STEPS), device=device),
      spin_window_pos=torch.zeros(n, dtype=torch.long, device=device),
      spin_window_fill=torch.zeros(n, device=device),
    )
    env._tip_spin_state = state
  return state


def reset_tip_spin_state(state: TipSpinState, env_ids: torch.Tensor) -> None:
  """Invalidate the FD cache and clear episode accumulators for ``env_ids``."""
  state.valid[env_ids] = False
  state.spin_rate[env_ids] = 0.0
  state.omega_fd[env_ids] = 0.0
  state.cos_tilt[env_ids] = 1.0
  state.episode_spin_sum[env_ids] = 0.0
  state.episode_spin_count[env_ids] = 0.0
  state.total_revolutions[env_ids] = 0.0
  state.spin_window[env_ids] = 0.0
  state.spin_window_pos[env_ids] = 0
  state.spin_window_fill[env_ids] = 0.0
