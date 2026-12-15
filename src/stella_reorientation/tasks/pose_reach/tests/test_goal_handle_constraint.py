# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the handle-off-wrist-``z`` goal constraint.

The constraint says every goal must put the hammer's handle at least 30 deg away
from the palm frame's ``z`` (the direction along the fingers). What the tests
here guard is the set of ways that can go quietly wrong:

  * measuring the wrong axis. ``z`` is the *fingers*, ``x`` is the palm normal,
    and on this rig ``x`` is also where the goal rotation happens -- asking the
    handle about ``x`` instead would make the constraint nearly vacuous, because
    the handle is held across the palm and yawing about the normal only sweeps
    its angle off the normal a little;
  * measuring the wrong frame. The angle has to be taken on the *goal* pose in
    the *palm* frame. Measuring the object's current pose would pass every goal
    drawn at the grasp and say nothing about the goal actually commanded;
  * forgetting that the handle is a line. A draw that puts the head along the
    fingers is the same bad pose as one that puts the butt there;
  * a redraw that keeps the rejected *amplitude* and only flips the sign. Both
    spin directions cross the forbidden cone, so a sign-only retry would burn
    the budget without moving the ratio -- the sampler must redraw the
    amplitude, and with it the bucket the curriculum reads;
  * a retry loop that never gives up on a threshold that cannot be met. The
    budget has to run out and *say so*, not hang and not silently accept;
  * an off switch that changes the sampler. A family with no handle must draw
    exactly the quaternions it drew before this existed, bit for bit.

How much the filter costs at the current stage -- most of the near-boundary band
being redrawn down -- is measured in ``docs/tasks/gaiapro-pose-reach.md``; these
tests pin the behaviour, not the numbers.
"""

from __future__ import annotations

import math

import pytest
import torch
from mjlab.utils.lab_api.math import quat_inv, quat_mul

from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  BUCKET_AT_LIMIT,
  BUCKET_EXPOSED,
  BUCKET_NEAR_BOUNDARY,
  DEFAULT_MAX_ATTEMPTS,
  ROT_LIMIT_MAX_RAD,
  WRIST_Z_AXIS,
  amplitude_buckets,
  handle_off_wrist_z_deg,
  quat_from_axis_angle,
  sample_admissible_goal_rotation,
  sample_goal_rotation,
)

#: The hammer's handle in its own body frame (``hammer_cfg.HAMMER_HANDLE_AXIS_LOCAL``).
#: Written out rather than imported so the test states the axis it reasons about;
#: ``test_grasp_cache_contract`` owns "the constant still says this".
HANDLE = (0.0, 0.0, 1.0)
#: The threshold the shipped config uses (``GOAL_MIN_HANDLE_OFF_WRIST_Z_DEG``).
MIN_OFF_Z = 30.0
#: The curriculum's opening width, which also sets the bucket bands.
STEP_RAD = math.radians(10.0)


def _rot(axis: tuple[float, float, float], deg: float, n: int = 1) -> torch.Tensor:
  """``n`` copies of "rotate by ``deg`` about ``axis``"."""
  return quat_from_axis_angle(
    torch.tensor(axis, dtype=torch.float32).expand(n, 3),
    torch.full((n,), math.radians(deg), dtype=torch.float32),
  )


def _angle_between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """Rotation magnitude of ``a`` relative to ``b``, degrees.

  ``atan2`` of the vector to the scalar part rather than ``2*acos(w)``: the
  arccosine loses most of its digits near 0 and 180 deg in float32, which is
  exactly where the small- and large-amplitude draws land.
  """
  rel = quat_mul(quat_inv(b), a)
  return torch.rad2deg(
    2.0 * torch.atan2(rel[..., 1:].norm(dim=-1), rel[..., 0].abs())
  )


def _held_object(n: int, off_z_deg: float = 88.0) -> torch.Tensor:
  """``n`` copies of the object as it sits in the palm at the tuned grasp.

  The shipped cache holds the hammer 74-90 deg off the fingers (median 88), so a
  yaw of roughly that magnitude is what parks the handle on ``z``. A test object
  with the handle already along ``z`` would violate at every amplitude and
  exercise nothing but the retry budget.
  """
  return _rot((1.0, 0.0, 0.0), off_z_deg, n)


def _draw(n: int, limit_deg: float):
  lim = torch.full((n,), math.radians(limit_deg), dtype=torch.float32)
  amp, bucket = amplitude_buckets(n, lim, torch.full((n,), STEP_RAD))
  return amp, bucket, lim


# ---------------------------------------------------------------------------
# The angle itself
# ---------------------------------------------------------------------------


def test_handle_along_the_fingers_reads_zero():
  """Identity goal, handle on body ``z``, palm ``z`` is the fingers: 0 deg."""
  angle = handle_off_wrist_z_deg(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), HANDLE)
  assert angle.shape == (1,)
  assert angle.item() == pytest.approx(0.0, abs=1e-5)


def test_handle_across_the_fingers_reads_ninety():
  """Turn the handle onto body ``x``: perpendicular to the fingers, 90 deg."""
  angle = handle_off_wrist_z_deg(_rot((0.0, 1.0, 0.0), 90.0), HANDLE)
  assert angle.item() == pytest.approx(90.0, abs=1e-4)


def test_angle_follows_the_goal_yaw_about_the_palm_normal():
  """The geometry the constraint actually meets, computed by hand.

  The handle is held across the palm at 88 deg off ``z``, and the goal is a yaw
  about palm ``x``. Yawing by +60 takes the handle to 148 deg off ``z``, which is
  the same *line* as 32 deg. If the function ever measured against ``x``
  instead, this would read ~90 and the assertion would fail -- which is the
  point: measuring the wrong axis is exactly how this constraint goes vacuous.
  """
  q0 = _held_object(1)  # 88 deg off the fingers
  assert handle_off_wrist_z_deg(q0, HANDLE).item() == pytest.approx(88.0, abs=1e-4)

  goal = quat_mul(_rot((1.0, 0.0, 0.0), 60.0), q0)
  assert handle_off_wrist_z_deg(goal, HANDLE).item() == pytest.approx(32.0, abs=1e-4)

  # And the yaw that parks it on the fingers is the one the sampler refuses.
  on_fingers = quat_mul(_rot((1.0, 0.0, 0.0), -92.0), q0)
  assert handle_off_wrist_z_deg(on_fingers, HANDLE).item() == pytest.approx(
    4.0, abs=1e-4
  )


def test_handle_is_a_line_not_an_arrow():
  """``+z`` and ``-z`` are the same pose, so the angle folds into ``[0, 90]``."""
  flipped = _rot((1.0, 0.0, 0.0), 180.0)  # body z -> body -z
  assert handle_off_wrist_z_deg(flipped, HANDLE).item() == pytest.approx(0.0, abs=1e-4)
  assert handle_off_wrist_z_deg(flipped, (0.0, 0.0, -1.0)).item() == pytest.approx(
    0.0, abs=1e-4
  )
  # 150 deg off z is the same line as 30 deg off z.
  tilted = _rot((0.0, 1.0, 0.0), 150.0)
  assert handle_off_wrist_z_deg(tilted, HANDLE).item() == pytest.approx(30.0, abs=1e-4)


def test_unnormalised_handle_axis_still_yields_an_angle():
  """The axis is normalised before the cosine, so a scale factor is harmless."""
  angle = handle_off_wrist_z_deg(_rot((0.0, 1.0, 0.0), 150.0), (0.0, 0.0, 3.0))
  assert angle.item() == pytest.approx(30.0, abs=1e-4)


def test_wrist_z_is_the_fingers_axis():
  assert WRIST_Z_AXIS == (0.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# The admissible sampler
# ---------------------------------------------------------------------------


def test_off_switch_is_bitwise_identical_to_the_old_sampler():
  """``handle_axis_local=None`` must draw exactly what it drew before.

  Nine of the ten shape families have no handle, and the cube run predates this
  constraint. Anything other than a bit-for-bit match -- an extra random draw, a
  re-ordered compose -- would re-roll every non-hammer run against a different
  goal stream.
  """
  n = 64
  amp, bucket, lim = _draw(n, math.degrees(ROT_LIMIT_MAX_RAD))
  obj = _held_object(n)

  torch.manual_seed(7)
  expected = sample_goal_rotation(n, amp, obj)
  torch.manual_seed(7)
  goal, out_amp, out_bucket, violating, attempts = sample_admissible_goal_rotation(
    n,
    amp,
    bucket,
    lim,
    STEP_RAD,
    obj,
    handle_axis_local=None,
    min_off_z_deg=MIN_OFF_Z,
  )

  assert torch.equal(goal, expected)
  assert torch.equal(out_amp, amp)
  assert torch.equal(out_bucket, bucket)
  assert not bool(violating.any())
  assert torch.equal(attempts, torch.ones(n, dtype=torch.long))


def test_a_wholly_admissible_band_is_not_redrawn():
  """At a 45 deg limit every amplitude clears 30 deg, so the filter is a no-op.

  ``88 - 45 = 43`` and ``88 + 45 = 133`` folds to 47: the whole stage sits
  outside the cone. A sampler that redrew here would be spending draws it did
  not need and biasing the early curriculum for no reason.
  """
  n = 1024
  amp, bucket, lim = _draw(n, 45.0)
  obj = _held_object(n)

  torch.manual_seed(23)
  goal, out_amp, out_bucket, violating, attempts = sample_admissible_goal_rotation(
    n, amp, bucket, lim, STEP_RAD, obj,
    handle_axis_local=HANDLE, min_off_z_deg=MIN_OFF_Z,
  )

  assert not bool(violating.any())
  assert torch.equal(attempts, torch.ones(n, dtype=torch.long))
  assert torch.equal(out_amp, amp)
  assert torch.equal(out_bucket, bucket)
  assert torch.all(handle_off_wrist_z_deg(goal, HANDLE) > MIN_OFF_Z)


@pytest.mark.parametrize("limit_deg", [65.0, 75.0, 80.0])
def test_every_returned_goal_clears_the_threshold(limit_deg: float):
  """No goal leaves the sampler below the threshold unless it is reported."""
  n = 2048
  amp, bucket, lim = _draw(n, limit_deg)
  obj = _held_object(n)

  torch.manual_seed(11)
  goal, _, _, violating, attempts = sample_admissible_goal_rotation(
    n, amp, bucket, lim, STEP_RAD, obj,
    handle_axis_local=HANDLE, min_off_z_deg=MIN_OFF_Z,
  )

  angle = handle_off_wrist_z_deg(goal, HANDLE)
  assert torch.all(angle[~violating] > MIN_OFF_Z - 1e-3)
  assert bool((attempts[violating] == DEFAULT_MAX_ATTEMPTS).all())
  # The residue is what the budget could not fix: small at these stages, but
  # reported rather than hidden, so a threshold that cannot be met is visible.
  assert float(violating.float().mean()) < 0.02


def test_redraws_move_the_amplitude_and_its_bucket_together():
  """A rejected row must come back with a different amplitude *and* bucket.

  ``88 + amp`` and ``88 - amp`` both reach the cone once ``amp`` passes ~58 deg,
  so refusing only the spin direction would spend the budget and change nothing.
  The returned bucket also has to describe the amplitude that was kept -- a goal
  relabelled with the bucket it was never drawn at would be measured against the
  wrong frontier.
  """
  n = 4096
  amp, bucket, lim = _draw(n, 75.0)
  obj = _held_object(n)

  torch.manual_seed(13)
  goal, out_amp, out_bucket, _, attempts = sample_admissible_goal_rotation(
    n, amp, bucket, lim, STEP_RAD, obj,
    handle_axis_local=HANDLE, min_off_z_deg=MIN_OFF_Z,
  )

  assert bool((attempts > 1).any())
  assert float(attempts.float().mean()) > 1.5

  # ``amp`` is still the exact rotation from the object to the returned goal.
  assert torch.allclose(_angle_between(goal, obj), torch.rad2deg(out_amp), atol=1e-3)

  limit_deg = torch.rad2deg(lim)
  step_deg = math.degrees(STEP_RAD)
  amp_deg = torch.rad2deg(out_amp)

  band = out_bucket == BUCKET_NEAR_BOUNDARY
  assert torch.all(amp_deg[band] >= limit_deg[band] - step_deg - 1e-3)
  exposed = out_bucket == BUCKET_EXPOSED
  assert torch.all(amp_deg[exposed] < limit_deg[exposed] - step_deg + 1e-3)
  at_limit = out_bucket == BUCKET_AT_LIMIT
  assert torch.allclose(amp_deg[at_limit], limit_deg[at_limit], atol=1e-3)
  assert bool((out_bucket <= BUCKET_AT_LIMIT).all())


def test_a_budget_of_one_reports_every_violation():
  """``max_attempts=1`` accepts the first draw and flags it -- no retry loop.

  This is the shape a caller sees when the threshold is unsatisfiable: the goals
  are still valid draws from the mixture, ``still_violating`` is the honest
  count, and nothing hangs.
  """
  n = 2048
  amp, bucket, lim = _draw(n, 80.0)
  obj = _held_object(n)

  torch.manual_seed(17)
  expected = sample_goal_rotation(n, amp, obj)
  torch.manual_seed(17)
  goal, out_amp, out_bucket, violating, attempts = sample_admissible_goal_rotation(
    n, amp, bucket, lim, STEP_RAD, obj,
    handle_axis_local=HANDLE, min_off_z_deg=MIN_OFF_Z, max_attempts=1,
  )

  assert torch.equal(goal, expected)
  assert torch.equal(violating, handle_off_wrist_z_deg(goal, HANDLE) <= MIN_OFF_Z)
  assert bool(violating.any())
  assert torch.equal(attempts, torch.ones(n, dtype=torch.long))
  assert torch.equal(out_amp, amp)
  assert torch.equal(out_bucket, bucket)


def test_a_budget_of_zero_is_rejected():
  """A caller that disables retries should say so with ``None``, not ``0``."""
  amp, bucket, lim = _draw(4, 75.0)
  with pytest.raises(ValueError, match="max_attempts"):
    sample_admissible_goal_rotation(
      4, amp, bucket, lim, STEP_RAD, _held_object(4),
      handle_axis_local=HANDLE, min_off_z_deg=MIN_OFF_Z, max_attempts=0,
    )
