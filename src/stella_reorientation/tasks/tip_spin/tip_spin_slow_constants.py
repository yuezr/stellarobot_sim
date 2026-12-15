# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Measured settings for the ``_slow`` tip-spin variants.

The released +Y/+Z policies are too fast to run comfortably on hardware. This
module holds the numbers that slow them down, kept apart from
``tip_spin_constants`` so it is obvious which constants belong to the shipped
fast tasks and which exist only for the slow ones.

Baseline, MEASURED with ``scripts/measure_hand_speed.py`` on the released
checkpoints (256 envs x 500 steps, two independent runs agreeing within 1 %;
warmup and post-reset steps excluded):

  axis  spin_rate  |dtarget| p50/p99/max (rad/step)  |qvel| p99/max (rad/s)
  +Z    2.26       0.073 / 0.521 / 0.684             8.49 / 25.8
  +Y    2.77       0.082 / 0.540 / 0.682             7.62 / 16.7

The important reading: ``action_scale`` 0.70 with ``ema_alpha`` 0.5 puts the
single-step ceiling at 0.70 rad, and the observed max is 0.68. The policies run
essentially bang-bang, so "the hand moves too fast" is a property of the trained
gait and not an artifact of the measurement.

Three knobs, chosen for what each one does NOT affect:

  * ``ema_alpha`` 0.5 -> 0.32 slows the whole distribution while leaving the
    reachable travel untouched. This is the main lever. ``action_scale`` would
    also slow the hand, but it shrinks travel by the same factor, and travel is
    what lets a finger leave the grasp and return -- the release-reposition-
    reengage cycle a spin gait is built on (``scripts/check_grasp.py``).
    ``action_scale`` therefore stays at 0.70.
  * ``max_target_delta`` caps the tail. It does nothing at the p50 of 0.08, so it
    is a safety limit rather than a way to slow typical motion; it is what a
    hardware speed limit maps onto directly.
  * ``spin_speed_end`` plus ``overspeed_slope`` bound the OBJECT's rotation.
    Lowering the curriculum ceiling alone is not enough: the reward saturates at
    the target, so every rate above it pays the same and the ceiling stops
    binding -- which is exactly why the released policies overshoot 2.0.

Targets are 0.65 x the measured baseline, the midpoint of the requested 60-70 %.
"""

from __future__ import annotations

# The fraction of baseline speed the _slow variants aim for. 0.65 is the midpoint
# of the 60-70 % band; the acceptance gate in docs/tasks/gaia20-nailong-tip-slow.md
# checks the whole band, not this point value.
SLOW_RATE_FRACTION = 0.65

# All three friction components x0.8. The authored mu 1.6 was calibrated to make
# the v4 grasp hold, not measured off the physical object, which is believed to be
# less grippy. Scaling only the sliding component would leave the model
# inconsistent: torsional friction is precisely what an enclosing five-finger grip
# uses to resist spin about the contact normal (see nailong_cfg.py).
# Effective friction becomes (1.280, 0.080, 0.00008); the object_friction DR scale
# (0.6, 1.4) is unchanged, so the trained mu band moves 0.96-2.24 -> 0.77-1.79.
SLOW_FRICTION_SCALE = 0.8

# Reward falls back through zero at 2x the target rate. Nonzero is the point --
# see the module docstring on why lowering spin_speed_end alone does not bind.
SLOW_OVERSPEED_SLOPE = 1.0

# Slows the approach to a commanded pose without touching reachable travel.
# 0.32 rather than 0.325 (= 0.65 x 0.5) because the relationship between alpha and
# the achieved step size is not linear -- the EMA's own ceiling is
# ``alpha x action_scale x 2``, so 0.32 lowers it 0.70 -> 0.45 rad while the
# limiter below takes the rest. Shared by both axes: it is a property of the hand,
# not of the spin axis.
SLOW_EMA_ALPHA = 0.32

# Per-axis: 0.65 x the measured p99 of |dtarget|, and 0.65 x the measured spin rate.
SLOW_PROFILES: dict[str, dict[str, float]] = {
  # baseline: spin 2.26 rad/s, |dtarget| p99 0.521 rad/step
  "+Z": {"max_target_delta": 0.34, "spin_speed_end": 1.47},
  # baseline: spin 2.77 rad/s, |dtarget| p99 0.540 rad/step
  "+Y": {"max_target_delta": 0.35, "spin_speed_end": 1.80},
}


def friction_scale_for_task(task_id: str) -> float:
  """The object friction scale a task was built with, read off the task itself.

  Evaluation tools that REBUILD the object entity (to sweep size or pin mu) need
  this: ``get_nailong_object_cfg`` defaults to scale 1.0, so a rebuild silently
  restores the authored mu 1.6 and a _slow policy gets measured under the fast
  task's contact model on every row where friction is not the swept variable.

  **Why this reads the registered cfg rather than the task id.** The original
  implementation was ``SLOW_FRICTION_SCALE if task_id.endswith("_slow") else
  1.0`` -- a string heuristic standing in for a knowable fact. MEASURED, it
  disagrees with ``infer_task`` on any id that carries a further suffix: for
  ``gaia20_nailong_tip_z_slow_hora`` the suffix test is False and returns 1.0
  (mu 1.6), while the task is in fact built at 0.8 (mu 1.28). Every non-friction
  row of ``evaluate_robustness`` would then be a confident wrong number, which
  is the exact failure mode this function exists to prevent.

  ``get_nailong_object_cfg`` binds its four arguments positionally into
  ``spec_fn``, so ``friction_scale`` is the 4th. That coupling is checked by
  ``inspect.signature`` here rather than assumed: a reordering of the factory's
  parameters would otherwise silently return ``sliding_friction``.
  """
  import inspect

  from mjlab.tasks.registry import load_env_cfg
  from stella_reorientation.assets.objects.inhand_object.nailong_cfg import _get_spec

  spec_fn = load_env_cfg(task_id).scene.entities["object"].spec_fn
  keywords = getattr(spec_fn, "keywords", None) or {}
  if "friction_scale" in keywords:
    return float(keywords["friction_scale"])

  params = list(inspect.signature(_get_spec).parameters)
  index = params.index("friction_scale")
  args = getattr(spec_fn, "args", ())
  if index >= len(args):
    # The factory's default, i.e. the task did not override it.
    return float(inspect.signature(_get_spec).parameters["friction_scale"].default)
  return float(args[index])

