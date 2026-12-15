# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

import torch
from mjlab.utils.nan_guard import NanGuard

from .cage import (
  CageEscapePenalty,
  _compute_cage_aabb_escape_in_palm,
  _compute_cage_escape_dist,
  cage_drop,
  drop_indicator,
  read_cage_penalty_counter,
  update_cage_penalty_counter,
)

__all__ = [
  "_compute_cage_aabb_escape_in_palm",
  "_compute_cage_escape_dist",
  "update_cage_penalty_counter",
  "drop_indicator",
  "CageEscapePenalty",
  "read_cage_penalty_counter",
  "cage_drop",
  "nan_detection",
]


def nan_detection(env) -> torch.Tensor:
  """Terminate environments whose physics state has gone NaN/Inf.

  A last-resort net that has nothing to do with the task's own semantics. It
  exists because an unrecovered NaN is *fatal* rather than merely bad: the
  observation it produces trips ``rsl_rl``'s ``check_nan`` and the run dies on
  the spot, losing everything since the last checkpoint.

  Measured on this task (2026-10-02): the object is occasionally flung clear of
  the hand, free-falls the ~0.45 m to the floor in **3.8 control steps**, and
  lands at ~10 m/s of contact-point speed. Against a 1 mm contact width that is
  a 26 mm step, so the solver tunnels, ``omega`` goes 153 -> 454123 rad/s in 14
  physics steps, and the position leaves the model at -304 m.

  ``cage_drop`` cannot catch this: it needs ``CAGE_DROP_MAX_OUTSIDE_STEPS`` (10)
  *consecutive* outside-the-cage control steps and the whole flight is 3.8, so
  the window is structurally longer than the fall. This term is what actually
  fires -- and because mjlab computes terminations before ``_reset_idx`` and
  observations after ``sim.forward()``, the poisoned env is recycled *within the
  same step* and the observation returned to the learner is finite. The episode
  is simply discarded, and ``Episode_Termination/nan_detection`` becomes the
  metric that says how often it happened.
  """
  return NanGuard.detect_nans(env.sim.data)
