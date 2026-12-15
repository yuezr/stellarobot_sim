# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Adaptive 6D goal sampling -- POISE Sec. IV-C.

Sampling the full 6D goal range from the first step makes early exploration
hopeless, so the paper schedules **only the amplitude**: the maximum rotation
grows ``5 deg -> 180 deg`` and the maximum translation ``10 mm -> 30 mm``, the
axis and direction stay uniformly random, and every goal inside one rollout
shares the same limit. Goals that fall outside the palm-frame workspace or
intersect the fixed hand base are anchored, projected and then resampled -- see
:func:`project_into_workspace`, which is what keeps the *anchor* of the draw
legal rather than only the draw. Within a stage the amplitude is drawn
``0.6 / 0.3 / 0.1`` at / near the boundary, in the already-exposed range,
and exactly at the current limit; when the boundary success rate reaches 0.4 the
limit grows by ``10 deg`` / ``10 mm``.

**Nothing raises an amplitude above zero, and that is the schedule.** The
paper's first stage is 5 deg / 10 mm against a criterion fixed at 10 deg / 10 mm,
so its goals are drawn *inside* the criterion on purpose: a policy that holds the
object still satisfies stage 1, the at-limit bucket reports a rate on draws the
sampler produced, and the curriculum is free to leave a stage that can already be
satisfied. The alternative -- a floor below which no amplitude may be drawn -- was
implemented, measured and retired; :func:`amplitude_buckets` keeps the record. It
is also what made this schedule unrepresentable: at ``L = 5 deg`` against a 10 deg
criterion the floor *exceeds* the limit, the sampler clamps it, and every draw
collapses to ``amp == L`` -- one goal, repeated, for a whole stage.

This module is the pure-tensor half of that: the amplitude mixture, the two
samplers, the palm-frame workspace, and a **bounded** rejection loop. It knows
nothing about episodes, envs-as-state or curriculum bookkeeping -- that lives in
:mod:`...mdp.commands` (the command term) and :mod:`...mdp.curriculums` (the
per-family limits), which is what lets every rule here be unit-tested on CPU.

Three things are worth knowing before reading the code:

  * **``sample_rotation`` replaces ``random_quat_uniform``.** That helper
    (``utils/math.py:45``) is Shoemake uniform on SO(3), whose angle density is
    proportional to ``1 - cos``: the *median* rotation is already ~120 deg. It
    has no amplitude knob at all, so a curriculum has nothing to schedule
    against. The replacement is axis-uniform + a scheduled angle, which changes
    the goal distribution at full range too -- a policy trained under the old
    sampler is not a valid starting point for one trained under this.
  * **The admission region is a hand-written palm-frame box and the base is a
    triangle soup built from the *compiled* collision geometry.** The box
    (:data:`GOAL_BOX_MIN_M`) is stated rather than derived -- it says where a goal
    may be *asked for*, which is a decision, not a measurement. The base test is
    an exact Euclidean distance to the base's collision mesh, which is the only
    form in which "the object may rest against the palm but may not pass into it"
    is expressible, and being derived it cannot go stale under a hand or object
    swap. See :func:`positions_are_admissible`.
  * **Rejection can never hang.** The loop is bounded and accepts its last draw
    on exhaustion, so an over-tight workspace degrades to plain sampling rather
    than to a stall. The returned ``admissible`` mask is what tells the caller
    the difference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity

# --- the amplitude mixture ---------------------------------------------------

BUCKET_NEAR_BOUNDARY = 0
"""The newly-opened band ``[L - step, L]`` -- what the last bump exposed. At the
first stage ``L <= step``, so the band is the whole of ``[0, L]`` instead."""
BUCKET_EXPOSED = 1
"""``[0, L - step]`` -- the range earlier stages already covered. Empty at the
first stage, where ``L <= step`` and its share folds into the band."""
BUCKET_AT_LIMIT = 2
"""Exactly ``L``. The frontier probe, and the *only* bucket the curriculum's
boundary success rate counts (see :mod:`...mdp.curriculums`). Unaffected by the
first stage's degeneracy -- its draw is still exactly ``L``."""

NUM_BUCKETS = 3
BUCKET_NAMES: tuple[str, ...] = ("near_boundary", "exposed", "at_limit")

AMPLITUDE_PROBS: tuple[float, float, float] = (0.6, 0.3, 0.1)
"""Share of each bucket, in :data:`BUCKET_*` order. The three sets are disjoint
by construction, so these are probabilities and not merely weights."""

DEFAULT_MAX_ATTEMPTS = 16
"""Redraws per goal before the sampler gives up and keeps its last draw.

The command term's cfg default, so the bound is visible at the place a run is
configured rather than buried here."""

# --- projecting an anchor back into the legal set ----------------------------

PROJECTION_ITERATIONS = 4
"""Steps :func:`project_into_workspace` may take towards the base's surface.

A **budget, not a guarantee**. Where the base is locally convex one step lands
exactly on the legal boundary and the rest are unused, which covers the case
that actually occurs (an object resting on the palm's flat face). What needs
more is a narrow groove between two surfaces whose normals are near-opposite,
where the step alternates between the two walls instead of escaping, and a
sharp convex edge, where it creeps in. Neither is bounded by a finite step
count -- a groove's escape distance goes as ``need / sin(alpha / 2)`` -- so the
rows that run out stay illegal and are reported as
:data:`PROJECTION_BLOCKED` rather than converging."""

_OVERSHOOT = 1e-4
"""Metres added to every step, so the landing is *past* the legal boundary.

Not a physical clearance. The accept test is the exact comparison
``base_clearance >= radius``, and a radial step from the nearest triangle lands
exactly **on** that boundary -- so without this, float rounding leaves a share of
correctly-repaired rows still failing it, and they read as unexplained
:data:`PROJECTION_BLOCKED` rows."""

_TINY = 1e-9
"""Floor on a norm used as a denominator, so a degenerate direction stays small
rather than exploding. ``(p - closest) / max(|p - closest|, _TINY)`` is a unit
vector whenever the two differ by more than this and a *shrinking* one below it,
which is what makes a point sitting exactly on the surface step nowhere instead
of taking a 37 mm jump on a garbage direction."""

PROJECTION_LEGAL = 0
"""The point was already admissible; it is returned bitwise unchanged."""
PROJECTION_MOVED = 1
"""The point was illegal and is now admissible, within the step cap."""
PROJECTION_CAP_BLOCKED = 2
"""Repairing the point would have moved it further than the cap allows. Expected
to be ~0: see :func:`project_into_workspace` for why the cap is chosen so that a
non-penetrating anchor never reaches it, which makes this a report that the
point was not a grasp pose at all rather than a tuning knob."""
PROJECTION_BLOCKED = 3
"""Still illegal after the repair budget -- a groove the march cannot leave, a
box wall that the base pushes against, or a point inside the material."""
PROJECTION_NAMES: tuple[str, ...] = (
  "legal",
  "moved",
  "cap_blocked",
  "blocked",
)

# --- the schedule ------------------------------------------------------------
#
# The single source of truth for these numbers: the curriculum reads them to grow
# the limits and the command term reads them to fall back to the full range when
# there is no curriculum (play, eval, deployment), so the two can never disagree
# about what "full range" means.
#
# All six are POISE Sec. IV-C: open at 5 deg / 10 mm, grow by 10 deg / 10 mm, cap
# at 180 deg / 30 mm. The two ``*_START`` values were briefly *not* -- they were
# 15 deg / 20 mm for part of 2026-09-21 -- and that deviation is kept on record
# here because its premise was removed rather than refuted.
#
# Why 15/20 was tried. The threshold was *derived* from the stage limit as
# ``min(cap, frac * L)`` at the time, so a 5 deg start put the rotation bar at
# 2.5 deg while the cube's residual error never fell below ~5.5 deg over the
# 1200-iteration run -- and 45 % of the goals were drawn *already inside* that
# threshold (mean draw 0.55 * L = 2.75 deg). Stage 1 therefore asked the policy to
# hold a pose it could not reach: ``goal_reach_count`` sat at 0 for 850
# iterations, ``rot_bumped`` stayed 0, and both ``*_close_bonus`` kernels were
# identically 0.0000 for 513 consecutive iterations. Their ramp ended at ``L``
# under ``margin_scale = 1.0``, so a 5.0 deg ramp against a 5.5 deg error put the
# operating point *past the end of the ramp* -- past the clamp, where the slope is
# zero too. The policy was not under-rewarded for being wrong; it was unrewarded
# for moving at all in either direction.
#
# Why the deviation is gone. All three of those premises have been deleted. The
# threshold is now *fixed* at 10 deg / 10 mm (``_enter_rollout``), so there is no
# 2.5 deg bar to clear and the measured 5.5 deg error sits comfortably inside the
# criterion; ``*_close_bonus`` and its ramp are gone, replaced by an exponential
# that has no end to fall off; ``pos_success_threshold`` is 0.010, not 0.005. The
# deviation was answering a reward that no longer exists. It also hid the branch
# the paper's own schedule takes: ``L = 5 deg`` against a 10 deg step is degenerate
# by construction, and the shipped schedule must take that branch rather than step
# around it.
#
# The floor that accompanied it is retired too -- see :func:`amplitude_buckets`
# for the measurement that justified it (45 % of single-axis draws inside the
# threshold, 20.4 % on both axes, a motionless policy collecting 69.0 of the 80
# available alignment-reward points per step) and for why the paper's schedule
# cannot coexist with it.
#
# Both axes now satisfy ``START <= STEP``, which is POISE's ratio and not an
# accident. The sampler's narrow band is ``[L - STEP, L]`` and its exposed band
# ``[0, L - STEP]``, so at ``L <= STEP`` the exposed band is empty: stage 1 is
# ``0.9 * U[0, L] + 0.1 * L``, every draw inside ``[0, L]``, and the at-limit
# bucket still exactly ``L`` -- so the curriculum's frontier probe reads the same
# quantity it reads at every other stage. ``test_goal_sampling_contract`` covers
# this branch against the shipped limits rather than a synthetic stage.

ROT_LIMIT_START_RAD = math.radians(5.0)
#: **80 deg, not the paper's 180 (2026-10-12, user-set).** The ladder stalls where
#: the task stops being learnable on this hand and object, and on the hammer that
#: is around 85 deg: the 5 -> 180 ladder costs ~50 / 450 / 2250 iterations per rung,
#: so the last rungs are days of wall clock spent grinding a boundary the policy
#: cannot clear. Capping the range at 80 makes the *task* the 0-80 range -- that is
#: what a run with no curriculum samples (``rot_limit_env``'s seeding in
#: ``commands.py``) and what eval and deployment sample too, so the cap is a
#: statement about the task rather than a band-aid on the ladder.
#:
#: Two numbers ride on this constant and both move with it: the top rung (8 rungs
#: now -- 5, 15, ... 75) and the observation-noise scale in ``mdp/observations.py``,
#: which normalises by it. Per stage the noise is now 180/80 = 2.25x larger, which
#: keeps "noise at the top stage is ``noise_std``" true and changes nothing else.
#: ``ROT_LIMIT_STEP_RAD`` is untouched, so the ladder is shorter, not coarser.
ROT_LIMIT_MAX_RAD = math.radians(80.0)
ROT_LIMIT_STEP_RAD = math.radians(10.0)

TRANS_LIMIT_START_M = 0.010
TRANS_LIMIT_MAX_M = 0.030
TRANS_LIMIT_STEP_M = 0.010

AXES: tuple[str, ...] = ("rot", "trans")
"""The two independently scheduled axes.

The command term keeps one ``(NUM_BUCKETS, num_envs)`` attempt/success counter
pair per axis, and the curriculum judges each axis on its own -- the paper grows
"the rotation **or** the translation limit", not both together. The attribute
names are :func:`bucket_counter_attrs`'s job so the two modules cannot drift.
"""


def bucket_counter_attrs(axis: str) -> tuple[str, str]:
  """``(attempts, successes)`` attribute names on the command term for ``axis``.

  Both are ``(NUM_BUCKETS, num_envs)`` float tensors counting *goals*, not steps,
  accumulated over an episode: the curriculum is called at the episode boundary,
  which is the only moment the whole episode's evidence is in hand.
  """
  return f"{axis}_bucket_attempts", f"{axis}_bucket_successes"

# --- workspace ---------------------------------------------------------------

GOAL_BOX_MIN_M = (0.0, -0.023, 0.100)
GOAL_BOX_MAX_M = (0.08, 0.023, 0.135)
"""The palm-frame box a goal centre has to land in, in metres.

Hand-specified and **fixed**, replacing the built-from-the-scene envelope this
module used to derive (see :class:`GoalWorkspace` for what was there before and
why it went). The frame is the palm's: ``x`` is the palm normal, +x *out of* the
palm surface; ``y`` is lateral; ``z`` runs along the fingers. The tuned grasp
sits at ``(0.074, -0.001, 0.126)``, i.e. inside on all three axes.

The asymmetry is the point, not an accident of the numbers: 80 mm out along the
normal against a 35 mm band along the fingers, and a 46 mm lateral band. It is a
*reach* box -- where a goal may be asked for -- not a statement about where the
fingers currently are. The ``x`` and ``z`` ceilings were tightened from 100 / 145
to 80 / 135 mm on 2026-10-23 (user-set); measured over 2048 resets of the shipped
hammer cache the settled grasps reach ``x`` 70.7 mm and ``z`` 146.9 mm, so the
``z`` wall bites on ~4 % of resets and the ``x`` wall on none.

``y`` is the axis to be careful with. A first draft of this spec had it at
``+-0.23``, ten times wider than the hand; ``+-0.023`` is the corrected figure
and it is the tightest of the three by a wide margin, so it is the one that will
bind on a laterally-drifting object.

Nothing here is widened by a margin: unlike the envelope these replaced, the box
is the constraint rather than an approximation of one."""

_WORKSPACE_ATTR = "_goal_workspace"
_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


# --- amplitude and geometry sampling -----------------------------------------


def random_unit_vector(
  n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
) -> torch.Tensor:
  """``(n, 3)`` directions uniform on the sphere (normalised Gaussians)."""
  if n <= 0:
    return torch.zeros((0, 3), device=device, dtype=dtype)
  v = torch.randn((n, 3), device=device, dtype=dtype)
  # ``randn`` gives an isotropic vector; the norm can only be 0 with probability
  # 0, but the clamp keeps a pathological generator from producing NaN.
  return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def quat_from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
  """``(w, x, y, z)`` quaternion for a rotation of ``angle`` about ``axis``.

  ``angle`` is half-applied inside, so the caller passes the real amplitude --
  the whole point of the curriculum is that this number is a stage limit, not a
  half-angle that someone has to remember to double.
  """
  half = 0.5 * angle.unsqueeze(-1)
  return torch.cat([torch.cos(half), axis * torch.sin(half)], dim=-1)


def sample_rotation(
  n: int, amp: torch.Tensor, device: torch.device | str = "cpu"
) -> torch.Tensor:
  """``(n, 4)`` rotations of exactly ``amp`` radians about uniform random axes.

  Exactly, not at most: the amplitude *is* the goal's rotation magnitude, so a
  goal drawn at the boundary is genuinely on the boundary and the frontier
  success rate measures what it claims to.
  """
  return quat_from_axis_angle(random_unit_vector(n, device), amp)


#: **Which axis the goal rotation turns about** (2026-10-12, user-set).
#:
#: ``None`` is POISE's sampler: a uniform random axis on the sphere, so a goal may
#: be any reorientation at all. A tuple instead is *one fixed axis, in the palm
#: frame*, and every goal in the run is a rotation about it. The palm frame is the
#: frame the goal itself lives in, and on this rig its ``x`` is the palm normal --
#: measured on the tuned hammer grasp, palm-frame ``x`` points at world
#: ``[-0.13, 0.00, +0.99]``, i.e. **straight up**. So ``PALM_FRAME_X`` is "spin the
#: object in the horizontal plane, in place" (yaw): the hammer's long axis sweeps
#: through the horizontal plane and is never asked to lift or tilt.
#:
#: The restriction is a difficulty cut, not a redefinition of the error: the error
#: metric, the criterion and the curriculum are all unchanged, and the amplitude is
#: still exactly the angle between the goal and the object.
PALM_FRAME_X: tuple[float, float, float] = (1.0, 0.0, 0.0)
GOAL_ROT_AXIS: tuple[float, float, float] | None = PALM_FRAME_X
#: Whether the fixed axis takes both signs. The axis is a **line**, not a ray, so
#: ``True`` draws ``+axis`` or ``-axis`` per goal and the run sees both spin
#: directions; ``False`` pins one direction and the task becomes "always turn this
#: way", which is a genuinely different (and much smaller) goal set.
GOAL_ROT_AXIS_BOTH_SIGNS = True


def sample_goal_rotation(
  n: int,
  amp: torch.Tensor,
  object_quat_palm: torch.Tensor,
  device: torch.device | str = "cpu",
) -> torch.Tensor:
  """``(n, 4)`` goal orientation in the palm frame, honouring :data:`GOAL_ROT_AXIS`.

  Free axis (the default before 2026-10-12, and the paper's sampler): the draw is
  right-composed onto the object's own orientation, which is what makes ``amp`` the
  angle *from the object* rather than from any frame of the hand.

  Fixed axis: the same rotation is **left**-composed, ``Rot(axis, amp) @
  object_quat_palm``. The side matters and only here -- right-composing a fixed
  vector would read as an axis welded to the *object* (so the direction it turns
  about would drift as the object rotates), which is the opposite of what a fixed
  axis relative to the hand means. With a uniform axis the two agree exactly in
  distribution, because a uniform axis is invariant under any fixed rotation, and
  the call site's comment records that argument.
  """
  if GOAL_ROT_AXIS is None:
    return quat_mul(object_quat_palm, sample_rotation(n, amp, device))
  u = torch.tensor(GOAL_ROT_AXIS, device=device, dtype=object_quat_palm.dtype)
  u = u.expand(n, 3).clone()
  if GOAL_ROT_AXIS_BOTH_SIGNS:
    flip = torch.where(
      torch.rand(n, 1, device=device) < 0.5,
      -torch.ones((), device=device, dtype=u.dtype),
      torch.ones((), device=device, dtype=u.dtype),
    )
    u = u * flip
  return quat_mul(quat_from_axis_angle(u, amp), object_quat_palm)


WRIST_Z_AXIS: tuple[float, float, float] = (0.0, 0.0, 1.0)
"""The palm frame's ``z``, which runs along the fingers -- see the goal box above
for the whole convention (``x`` the palm normal, ``y`` lateral). The "wrist z" a
handle constraint is stated against is this axis, in this frame."""


def handle_off_wrist_z_deg(
  quat_palm: torch.Tensor, handle_axis_local: tuple[float, float, float]
) -> torch.Tensor:
  """Angle between the object's handle and the palm frame's ``z``, degrees.

  ``quat_palm`` is ``(n, 4)`` ``(w, x, y, z)`` -- an orientation *in the palm
  frame*, the same tensor :func:`sample_goal_rotation` composes onto.
  ``handle_axis_local`` is the handle's direction in the object's **body**
  frame (for the hammer, ``hammer_cfg.HAMMER_HANDLE_AXIS_LOCAL``).

  Folded to ``[0, 90]`` with ``abs`` because the handle is a *line*, not an
  arrow: a goal with the butt pointing along the fingers and one with the head
  pointing along them describe the same bad pose. That is the convention the
  grasp screen's ``handle_perpendicularity_deg`` already uses -- it measures the
  same handle against the palm *normal* (base ``x``) instead, which is a
  different question asked of a different pose (a *grasp*, not a *goal*).

  Degrees rather than radians for the same reason that screen uses them: this is
  a user-facing threshold ("at least 30 degrees off the fingers"), and the
  curriculum's own limits are logged in degrees too.
  """
  axis = torch.tensor(
    handle_axis_local, device=quat_palm.device, dtype=quat_palm.dtype
  )
  handle = quat_apply(quat_palm, axis.expand(quat_palm.shape[0], 3))
  # ``quat_apply`` preserves the length of a unit input up to rounding; the norm
  # is still taken so a caller passing an unnormalised axis gets an angle rather
  # than a silently scaled cosine.
  length = handle.norm(dim=-1).clamp_min(1e-12)
  along_z = (handle[..., 2] / length).abs().clamp(0.0, 1.0)
  return torch.rad2deg(torch.acos(along_z))


def sample_offset(
  n: int, amp: torch.Tensor, device: torch.device | str = "cpu"
) -> torch.Tensor:
  """``(n, 3)`` displacements uniform in direction, magnitude exactly ``amp``."""
  return random_unit_vector(n, device) * amp.unsqueeze(-1)


def amplitude_buckets(
  n: int,
  limits: torch.Tensor,
  steps: torch.Tensor,
  *,
  probs: tuple[float, float, float] = AMPLITUDE_PROBS,
  device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
  """Draw ``n`` amplitudes and the bucket each came from.

  ``limits`` and ``steps`` are already gathered per env -- ``(n,)`` each, in
  radians or metres: the limit for this stage, and its increment.

  Returns ``(amp (n,), bucket (n,) long)`` with ``bucket`` one of the
  :data:`BUCKET_*` values and ``0 <= amp <= limits``. The band ``[L - step, L]``
  takes 0.6 of the draws uniformly, the exposed range ``[0, L - step]`` takes
  0.3, and exactly ``L`` takes 0.1.

  **There is no floor, deliberately.** This function used to take the stage's
  success threshold and guarantee ``amp >= min(threshold, limit)``, so that no
  draw could be born *already reached*. The measurement behind it was real: at
  the old derived threshold 45 % of single-axis draws landed inside it, 20.4 % of
  goals were inside on **both** axes, and a motionless policy took 69.0 of the 80
  available alignment-reward points per step. The floor removed that region
  rather than reweighting it, and it worked. It is retired, not discredited.

  It is gone for two reasons. The paper has no such thing, and it cannot coexist
  with the paper's first stage: POISE opens at 5 deg against a criterion fixed at
  10 deg, so the floor *exceeds* the limit, and a floor that exceeds its limit was
  clamped to it (``floor < limit`` was the caller's problem, not this function's)
  -- which put every draw at exactly ``L``, one goal repeated for a whole stage. A
  goal inside the criterion is the paper's bootstrapping: the stage is
  satisfiable, its frontier rate climbs on draws the sampler made, and the
  curriculum advances to a stage that is not trivial. The first stage now pays
  those points instead of refusing to draw them.

  **The degenerate first stage.** ``L <= step`` empties the exposed range, so its
  0.3 share is folded into the band (``band_cut``) rather than collapsing to a
  spike at zero: the stage becomes ``0.9 * U[0, L] + 0.1 * L``, and the at-limit
  bucket is still exactly ``L``, so the frontier the curriculum reads is
  unchanged. The shipped start takes this branch on both axes -- ``START <= STEP``
  is POISE's ratio -- but the sampler must keep handling ``L > step`` for every
  later stage, and ``has_exposed`` is decided per env so a batch mixing the two
  cannot fold one stage's share into another's.
  """
  p_band, p_exposed, _p_limit = probs
  if not all(0.0 <= p <= 1.0 for p in probs) or abs(sum(probs) - 1.0) > 1e-6:
    raise ValueError(f"amplitude probs must sum to 1 and lie in [0, 1]: {probs}")

  limits = limits.to(device=device, dtype=torch.float32)
  steps = steps.to(device=device, dtype=torch.float32)
  hi = limits.clamp_min(0.0)
  lo = (hi - steps).clamp_min(0.0).clamp_max(hi)
  # ``lo == 0`` empties the exposed range: its share folds into the band below
  # rather than into a zero-width interval. The shipped first stage is exactly
  # this case on both axes, which is POISE's ratio and not an edge case -- but
  # ``L > step`` is every later stage, so both branches matter.
  has_exposed = lo > 0.0

  bucket_u = torch.rand(n, device=device)
  draw_u = torch.rand(n, device=device)
  band = lo + draw_u * (hi - lo)
  exposed = draw_u * lo

  band_cut = torch.where(has_exposed, p_band, p_band + p_exposed)
  is_band = bucket_u < band_cut
  is_exposed = (~is_band) & has_exposed & (bucket_u < p_band + p_exposed)
  amp = torch.where(is_band, band, torch.where(is_exposed, exposed, hi))
  bucket = torch.where(
    is_band,
    BUCKET_NEAR_BOUNDARY,
    torch.where(is_exposed, BUCKET_EXPOSED, BUCKET_AT_LIMIT),
  )
  return amp, bucket.to(torch.long)


# --- goal rotation rejection -------------------------------------------------


def sample_admissible_goal_rotation(
  n: int,
  amp: torch.Tensor,
  bucket: torch.Tensor,
  limits: torch.Tensor,
  step: float,
  object_quat_palm: torch.Tensor,
  *,
  handle_axis_local: tuple[float, float, float] | None,
  min_off_z_deg: float,
  max_attempts: int = DEFAULT_MAX_ATTEMPTS,
  device: torch.device | str = "cpu",
) -> tuple[
  torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
  """Goal orientations that keep the handle off the palm frame's ``z``.

  ``(goal_quat_palm (n, 4), amp (n,), bucket (n,), still_violating (n,) bool,
  attempts (n,) long)``. ``still_violating`` reports whether the *returned* goal
  passed; when it is True the goal is still a valid draw from the amplitude
  mixture, just one the handle constraint refused. Keeping the last draw rather
  than retrying forever is the same contract as
  :func:`sample_admissible_goal_offsets` -- a threshold too tight must cost
  sampling quality, never wall-clock -- and it is why the count belongs in the
  log.

  **The amplitude is redrawn, not just the sign.** The handle constraint is
  stated against the goal's orientation, and with a fixed rotation axis the
  handle's angle off ``z`` is essentially a function of the amplitude: the
  hammer is held across the palm (74-90 deg off ``z`` over the shipped cache),
  so a yaw of about that same angle is exactly what parks the handle on the
  fingers. Refusing only the sign cannot fix that -- both spin directions cross
  the forbidden cone -- so a rejected row draws a fresh amplitude *and* bucket.
  The bucket label must move with the amplitude: the curriculum reads success
  rates per bucket, and a goal relabelled with the bucket of an amplitude it was
  never drawn at would be measured against the wrong frontier.

  **What this costs, and why it is not hidden.** At a stage limit of 75 deg the
  near-boundary band ``[65, 75]`` is almost entirely inside the forbidden cone,
  so most boundary draws are redrawn to smaller amplitudes. The ladder keeps
  climbing (its limits are untouched) but the frontier it is reading is no
  longer the frontier it names -- ``goal_handle_redraws`` is the number that
  makes that visible, and a run whose stages stop being comparable to an older
  run should be read against it.

  ``handle_axis_local is None`` -- a family with no handle -- short-circuits to
  plain :func:`sample_goal_rotation` and is bitwise identical to the sampler
  before this existed.
  """
  if max_attempts < 1:
    raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

  goal = sample_goal_rotation(n, amp, object_quat_palm, device)
  if handle_axis_local is None:
    return (
      goal,
      amp,
      bucket,
      torch.zeros(n, dtype=torch.bool, device=device),
      torch.ones(n, dtype=torch.long, device=device),
    )

  ok = handle_off_wrist_z_deg(goal, handle_axis_local) > min_off_z_deg
  attempts = torch.ones(n, dtype=torch.long, device=device)
  step_tensor = torch.full((n,), step, device=device, dtype=limits.dtype)
  for _ in range(max_attempts - 1):
    pending = ~ok
    if not bool(pending.any()):
      break
    # The redraw covers every env -- a normal draw and a quaternion compose are
    # both cheap, and keeping it whole keeps the generator's stream independent
    # of how many envs are still pending. Same argument as the position sampler.
    redraw_amp, redraw_bucket = amplitude_buckets(
      n, limits, step_tensor, device=device
    )
    redraw_goal = sample_goal_rotation(n, redraw_amp, object_quat_palm, device)
    rows = pending.nonzero(as_tuple=True)[0]
    take = torch.zeros_like(ok)
    take[rows] = (
      handle_off_wrist_z_deg(redraw_goal[rows], handle_axis_local) > min_off_z_deg
    )
    amp = torch.where(take, redraw_amp, amp)
    bucket = torch.where(take, redraw_bucket, bucket)
    goal = torch.where(take.unsqueeze(-1), redraw_goal, goal)
    ok = ok | take
    attempts = attempts + pending.to(torch.long)

  return goal, amp, bucket, ~ok, attempts


# --- workspace and base ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GoalWorkspace:
  """The palm-frame geometry a goal position has to satisfy.

  ``box_min`` / ``box_max`` are :data:`GOAL_BOX_MIN_M` / :data:`GOAL_BOX_MAX_M`:
  the hand-specified region a goal centre has to land in. Both tests are
  absolute.

  **What was here before.** The region used to be *derived* -- the
  ``geom_rbound`` envelope of the hand's own collision geometry plus
  ``CAGE_MARGIN_M``, so that a goal outside it was one the fingers could not
  reach. It was replaced on 2026-09-24 because it answered a question nobody had
  asked: "can the fingers reach this?" rather than "is this a goal we want?".
  Deriving the reach from the geometry also made the answer move with the asset
  -- fingers in the envelope meant the region tracked the grasp -- and it could
  not be argued with when a goal came out somewhere unwanted. The box can.
  The cost is real and worth naming: reachability is no longer enforced, so a
  goal outside the fingers' envelope is now **drawn rather than refused**, and
  the only thing standing between such a goal and the sampler is the box's own
  numbers. The tuned grasp's clearances to the old envelope are the evidence that
  the shipped box is inside it (see ``test_goal_sampling_contract``), but that is
  a check on one pose, not a guarantee over the box.

  ``base_triangles`` is the fixed hand base -- the palm and the proximal
  phalanges -- as ``(T, 3, 3)`` triangles in the palm frame, and a goal is legal
  only if the object's bounding sphere stays *outside* it. That is POISE's
  "intersecting the fixed hand base" rule, and it is a **penetration** test, not
  a proximity one: resting against the palm is fine, being inside it is not. Read
  it with :func:`base_clearance`; ``base_min`` / ``base_max`` are its exact AABB,
  kept for the cheap prefilter in :func:`positions_are_admissible` and for the one
  startup print.

  Neither test depends on the goal's *orientation* -- both are boxes and the
  base is judged against a bounding sphere -- so rejection only ever redraws the
  position. That is a deliberate approximation, and a cheap one: over 25 600
  sampled goals the sphere refused 10 (0.04 %) that the object's real mesh would
  clear. It is not free where the object *rests* on the palm, though -- a flat
  face is 21.5 mm from the centre of a 43 mm cube against a 37.2 mm radius -- and
  :func:`positions_are_admissible` records what that costs at the grasp.

  The palm frame is fixed for a whole rollout (the wrist has no actuator and is
  welded to the world by ``auto_wrap_fixed_base_mocap``), so one build is valid
  for every goal of the episode.

  It is *not* byte-identical across envs, though, and the difference is worth
  knowing: the workspace is built once from env 0's configuration, while the
  proximal phalanges are posed by that env's own sampled grasp. Measured over the
  128 shipped grasps, the base's vertices move relative to env 0 by a median of
  0.00 mm, 1.04 mm at the 90th percentile, and 2.66 mm at worst. So a goal within
  ~3 mm of the base surface may be admitted in one env and refused in another.
  That is a bounded, one-sided approximation -- it can only ever be a goal the
  fingers cannot quite reach -- and the alternative (one workspace per env) would
  cost a build per env per reset for a rule whose whole point is to reject the
  ~3 % of goals that are deep inside the hand.
  """

  box_min: torch.Tensor
  box_max: torch.Tensor
  base_triangles: torch.Tensor
  base_min: torch.Tensor
  base_max: torch.Tensor
  base_margin: float
  palm_body: str

  def as_dict(self) -> dict[str, list[float]]:
    """Plain floats, for the one startup print that makes bad geometry visible.

    ``base_min`` / ``base_max`` are the base mesh's real extent -- with the old
    ``geom_rbound`` box they were a 178 mm cube around a 54 x 100 x 125 mm hand,
    which is exactly the kind of number this print exists to expose.
    """
    return {
      "box_min": self.box_min.tolist(),
      "box_max": self.box_max.tolist(),
      "base_min": self.base_min.tolist(),
      "base_max": self.base_max.tolist(),
    }


def _as_column_radius(
  radius: torch.Tensor | float, like: torch.Tensor
) -> torch.Tensor:
  """``radius`` as an ``(n, 1)`` tensor on ``like``'s device and dtype.

  Per env rather than scalar because the nine families differ in size, and
  column-shaped so it broadcasts against a position without a second reshape at
  every use site.
  """
  r = torch.as_tensor(radius, dtype=like.dtype, device=like.device)
  return r.unsqueeze(-1) if r.dim() > 0 else r.expand(like.shape[0]).unsqueeze(-1)


_PAIR_BUDGET = 2_000_000
"""Point-triangle pairs per chunk in :func:`_point_triangle_soup_distance`.

A memory bound, not an accuracy one: the intermediates of that query are
``(chunk, T)``, and ``T`` is whatever the hand's collision mesh happens to be
(~2.4 k triangles for the shipped base), so a chunk size that fits one hand
comfortably would be several times larger on a denser one."""


def _distance_to_box(
  points: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor
) -> torch.Tensor:
  """``(n,)`` Euclidean distance from each point to the box ``[lo, hi]``.

  Zero inside. Read as a *lower* bound on the distance to anything the box
  contains, which is all the prefilter in :func:`positions_are_admissible` needs:
  a goal far from the base's box is far from the base, and the triangle pass can
  be skipped for it.
  """
  return torch.maximum(lo - points, points - hi).clamp_min(0.0).norm(dim=-1)


def _point_triangle_soup_distance(
  points: torch.Tensor, triangles: torch.Tensor
) -> torch.Tensor:
  """``(n,)`` Euclidean distance from each point to the nearest triangle.

  Exact, in the cheap way: the nearest point of a triangle is either the
  projection onto its plane -- when that projection lands inside the triangle --
  or the nearest point of one of its three edges. So the answer is ``min(three
  edge distances, plane distance if the projection is inside)``: no iteration and
  no tolerance. A vertex cloud or a bounding box would have been easier, and both
  would over-state the clearance exactly where it decides the question -- along a
  face.

  Degenerate triangles need no special case. A zero-area triangle *is* its longest
  edge, and the edge half already measures it; the plane branch is held off it by
  the positivity test on the triangle's own area. This is not hypothetical: a
  collinear triangle makes all three barycentric numerators zero, which reads as
  "the projection is inside" and answers 0 for every point in space -- measured
  before the guard, a point 3 m from a 2 m collinear sliver came back as 0.
  """
  if triangles.dim() != 3 or tuple(triangles.shape[1:]) != (3, 3):
    raise ValueError(f"triangles must be (T, 3, 3), got {tuple(triangles.shape)}")
  if points.numel() == 0:
    return points.new_zeros(points.shape[:-1])

  a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
  ab, ac = b - a, c - a
  normal = torch.cross(ab, ac, dim=-1)
  normal_sq = (normal * normal).sum(-1).clamp_min(1e-20)

  step = max(1, _PAIR_BUDGET // max(1, triangles.shape[0]))
  chunks: list[torch.Tensor] = []
  for start in range(0, points.shape[0], step):
    p = points[start : start + step].unsqueeze(1)
    ap = p - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    bp = p - b
    cp = p - c
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)

    # Barycentric test on the plane projection: the three numerators are the edge
    # cross-products and the denominator is their sum, so a point whose
    # projection is inside the triangle has all three non-negative.
    proj = p - normal * ((ap * normal).sum(-1) / normal_sq).unsqueeze(-1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    # ``denom`` is the triangle's own (four times squared) area, so requiring it
    # to be positive is what keeps a degenerate triangle off the plane branch: a
    # collinear one has all three numerators zero, which reads as "the projection
    # is inside" and would answer 0 for every point. It falls to the edges
    # instead, which is what a zero-area triangle is.
    inside = (denom > 0.0) & (va >= 0.0) & (vb >= 0.0) & (vc >= 0.0)
    best = torch.where(
      inside,
      ((p - proj) ** 2).sum(-1).sqrt(),
      torch.full_like(denom, float("inf")),
    )
    for e0, e1 in ((a, b), (b, c), (c, a)):
      edge = e1 - e0
      t = (((p - e0) * edge).sum(-1) / (edge * edge).sum(-1).clamp_min(1e-20))
      closest = e0 + t.clamp(0.0, 1.0).unsqueeze(-1) * edge
      best = torch.minimum(best, ((p - closest) ** 2).sum(-1).sqrt())
    chunks.append(best.amin(dim=1))
  return torch.cat(chunks)


def _nearest_base_point(
  points: torch.Tensor, triangles: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """``(n,)`` distance and ``(n, 3)`` nearest point, per point.

  The same four candidates as :func:`_point_triangle_soup_distance` -- the plane
  projection when it lands inside the triangle, else the three clamped edges --
  but it carries the winning candidate's *coordinates* out with its distance, so
  the caller has a direction to step in. Used by
  :func:`project_into_workspace`; nothing on the training path calls it.

  **Why this is a copy and not a refactor.** The two functions differ only in
  what they return, and it is tempting to have one return both and let the hot
  one drop the points. That would make every ``positions_are_admissible`` pay
  for a ``(chunk, T, 3)`` tensor it never reads -- four times the memory of the
  distance-only version, on the busiest query in the task. The duplication is
  the price of keeping the distance-only path allocation-light, and
  ``test_nearest_base_point_matches_the_soup_distance`` is what keeps the two
  from drifting apart.

  The winning candidate is selected by ``min`` over distances and the point is
  the one that produced it, tracked together -- reducing distances and
  coordinates in two separate passes would let them come from different
  triangles. On a tie the distance is unambiguous but *which* of the equidistant
  points comes back is not, so callers should compare distances (and
  ``|p - closest|``) rather than coordinates.
  """
  if triangles.dim() != 3 or tuple(triangles.shape[1:]) != (3, 3):
    raise ValueError(f"triangles must be (T, 3, 3), got {tuple(triangles.shape)}")
  if points.numel() == 0:
    return points.new_zeros(points.shape[:-1]), points.new_zeros(points.shape)

  a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
  ab, ac = b - a, c - a
  normal = torch.cross(ab, ac, dim=-1)
  normal_sq = (normal * normal).sum(-1).clamp_min(1e-20)

  step = max(1, _PAIR_BUDGET // max(1, triangles.shape[0]))
  dists: list[torch.Tensor] = []
  spots: list[torch.Tensor] = []
  for start in range(0, points.shape[0], step):
    p = points[start : start + step].unsqueeze(1)
    ap = p - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    bp = p - b
    cp = p - c
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)

    proj = p - normal * ((ap * normal).sum(-1) / normal_sq).unsqueeze(-1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    # Same guard as the distance-only twin: a degenerate triangle is its longest
    # edge, and the plane branch would otherwise answer 0 for every point.
    inside = (denom > 0.0) & (va >= 0.0) & (vb >= 0.0) & (vc >= 0.0)
    best = torch.where(
      inside,
      ((p - proj) ** 2).sum(-1).sqrt(),
      torch.full_like(denom, float("inf")),
    )
    # Where ``inside`` is false this holds the plane projection, which the
    # distance half has already marked ``inf`` -- so the edge candidates below
    # overwrite it and the value never survives to the reduction.
    best_at = proj
    for e0, e1 in ((a, b), (b, c), (c, a)):
      edge = e1 - e0
      t = (((p - e0) * edge).sum(-1) / (edge * edge).sum(-1).clamp_min(1e-20))
      closest = e0 + t.clamp(0.0, 1.0).unsqueeze(-1) * edge
      d = ((p - closest) ** 2).sum(-1).sqrt()
      # Strictly-less so a tie keeps the candidate found first, matching the
      # ``min`` that the distance-only twin applies.
      take = d < best
      best_at = torch.where(take.unsqueeze(-1), closest, best_at)
      best = torch.where(take, d, best)
    near = best.argmin(dim=1)
    dists.append(best.gather(1, near.unsqueeze(1)).squeeze(1))
    spots.append(best_at.gather(1, near[:, None, None].expand(-1, 1, 3)).squeeze(1))
  return torch.cat(dists), torch.cat(spots)


def base_clearance(
  pos_palm: torch.Tensor, workspace: GoalWorkspace
) -> torch.Tensor:
  """``(n,)`` Euclidean distance from each palm-frame point to the base surface.

  Zero on the surface and positive on either side of it. Unsigned on purpose: the
  test that consumes it asks only "is the object clear of the geometry", and an
  unsigned distance is what a triangle-soup query can answer exactly. See
  :func:`positions_are_admissible` for why the sign is not needed here.
  """
  return _point_triangle_soup_distance(pos_palm, workspace.base_triangles)


def positions_are_admissible(
  pos_palm: torch.Tensor,
  radius: torch.Tensor | float,
  workspace: GoalWorkspace,
) -> torch.Tensor:
  """``(n,)`` bool: is each palm-frame goal centre legal?

  Both tests are absolute, which is what makes them the paper's:

  * the centre is inside :data:`GOAL_BOX_MIN_M` .. :data:`GOAL_BOX_MAX_M`, the
    hand-specified palm-frame region a goal may be asked for;
  * the object's bounding sphere is **disjoint from the fixed hand base**:
    ``base_clearance(centre) >= radius + base_margin``. A goal that rests the
    object against the palm passes; one that would drive it into the palm does
    not. Contact is legal, penetration is not.

  ``radius`` is the ``geom_rbound`` of the object's **primary collision geom**,
  per env because the ten families in ``SHAPE_FAMILIES`` differ in size -- not the
  object's own
  bounding sphere. On a single-hull object those are the same thing; on a
  multi-hull one (the hammer is three pieces today) the primary geom is only one
  of them, so the ball **under-covers** the object and this test is more
  permissive than "the whole object clears the base". That is the intended
  direction -- see the sign argument below, which needs a radius over 26.8 mm and
  has no use for how much wider the object really is -- but it is why a family
  that splits its collision mesh gets more admissible goals out of the same box,
  and why changing which geom is primary moves the goal distribution.

  **The base is a triangle soup because a box cannot express that rule.** It used
  to be an AABB built from ``geom_rbound``, and a *mesh* geom's ``rbound`` is
  generous: the shipped base measures 54 x 100 x 125 mm end to end while one of
  its geoms reports an 89 mm bound, so the box came out a 178 mm cube that
  *contained the whole grasp*. An absolute test against that refuses the object's
  own grasp pose, and with it every goal that can be drawn from it, so the test
  was made **relative** to the reference grasp -- "a goal may not sit deeper in the
  box than the grasp already does". That is a directional half-space through the
  grasp rather than a penetration test: measured over 25 600 goals at the top
  amplitude it refused 29 %, of which at least 88 % were false (every refused goal
  metres clear of the real base while only 3.4 % of goals genuinely intersect it).
  Tightening the box to the mesh's own AABB does not rescue it either -- an AABB
  fills the palm's *concavity*, which is where the object is meant to sit, and it
  refused 28 % of the same sample.

  **Why the distance needs no sign.** A point *inside* the base has a positive
  distance to its surface too, so ``clearance >= radius`` would in general admit a
  sphere buried in the material. It cannot here. If the centre is inside the base
  then the ball of radius ``clearance`` around it is inside the base as well, and a
  ball inside an axis-aligned box needs a side at least its own diameter -- while
  the shipped base's box measures 53.63 x 100.20 x 124.51 mm
  (``GoalWorkspace.base_min`` .. ``base_max``), so no ball wider than **26.82 mm**
  fits inside it. Measured over the registered families, every one of them clears
  that bar bar one (primary-geom ``geom_rbound``, mm): ``cyl_42`` 29.70 is the
  tightest, then ``cube_38`` 32.91, ``hammer`` **38.11**, ``ball_4cm`` 69.28. So
  ``clearance >= radius`` already implies the centre is outside, with 2.88 mm to
  spare at the tightest family and 11.29 mm at the trained one.
  **``nailong`` is the exception at 26.04 mm**, 0.78 mm *under* the bar: for that
  family the contradiction above does not close, so this argument alone does not
  rule out a nailong goal centred inside the base. Nothing here depends on it
  (``nailong`` is not ``TRAINED_FAMILY``, and the same bound feeds the test either
  way), but it is why this is written as a measurement of the shipped set rather
  than as a proof over "every object".

  The zero-amplitude goal is almost always admissible by construction: the object
  starts out *grasped*, and over ten independent resets its centre cleared the
  base surface by 40 to 86 mm, median 72 mm. Judged against the bounding sphere it
  is tighter -- the margin is +29 mm at the median and dips just below zero for
  about one env in 128 on a fifth of the resets (the worst two were -1.6 mm and
  -3.6 mm). **That is the sphere being conservative against a flat face, not the
  object intersecting the palm**: a 50 mm cube's face is 25 mm from its centre
  while its bounding radius is 43.3 mm, so a sphere that grazes the palm still
  leaves the cube itself ~18 mm clear. The orientation-free rule is worth that
  cost -- it is never a goal the object could have reached.

  Those margins are the **anchor's**, i.e. the object's own position, and the
  projection does not change where the object is: it moves the goal. So that dip
  below zero is still what happens, and it now shows up as a non-zero
  ``anchor_projected_frac`` rather than as a non-zero ``goal_inadmissible_frac``
  -- which is the point of projecting the anchor before the draw instead of only
  vetting the result.

  What that earlier paragraph wanted from the grasp is only this: a legal goal
  exists. It does, so the rejection loop terminates on a legal draw. An object
  whose bounding sphere could not clear the base at its own grasp pose would have
  no legal goal at all; the loop would then exhaust its budget and report it
  through ``admissible`` (logged as ``goal_redraws_exhausted_frac``) rather than
  hang or silently bias the draw. See :func:`sample_admissible_goal_offsets`.

  *The acceptance rates this paragraph used to quote -- 96 % at the 30 mm limit
  and 99.7 % at the 10 mm start -- are not reproducible and are left here only so
  the discrepancy is visible.* Measured instead, on the training env at zero
  action over 64 envs x 300 steps: 4.42 draws per goal at the first stage, with
  21 % of goals spending the whole 16-draw budget. Whether the original figures
  came from a different reference pose or from a definition of "acceptance" that
  is not the first draw's is unknown; they were never re-derived, and nothing here
  depends on them.
  """
  need = (_as_column_radius(radius, pos_palm) + workspace.base_margin).squeeze(-1)
  inside = (
    (pos_palm >= workspace.box_min) & (pos_palm <= workspace.box_max)
  ).all(dim=-1)

  # A goal that clears the base's *box* by its own radius is settled without
  # touching a triangle, and the exact pass then runs only on the goals that are
  # actually near the hand.
  clear_box = (
    _distance_to_box(pos_palm, workspace.base_min, workspace.base_max) >= need
  )
  ok = inside & clear_box
  unknown = inside & ~clear_box
  if bool(unknown.any()):
    rows = unknown.nonzero(as_tuple=True)[0]
    ok[rows] = base_clearance(pos_palm[rows], workspace) >= need[rows]
  return ok


def project_into_workspace(
  pos_palm: torch.Tensor,
  radius: torch.Tensor | float,
  workspace: GoalWorkspace,
  *,
  max_step_m: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """``(n, 3)`` repaired points and their ``(n,)`` :data:`PROJECTION_*` states.

  A goal is drawn as an *offset from where the object already is*, so an anchor
  that is itself illegal cannot be rescued by any draw from it -- redrawing moves
  the offset, not the origin. Measured over 64 envs at zero action there were no
  steps at all where the goal was illegal and the anchor was legal: every
  residual violation is the anchor's. This is the repair, applied to the anchor
  before the offsets are drawn (and again to the goal, when the redraw budget
  runs out with it still illegal).

  **Legal means both halves of :func:`positions_are_admissible`**, and the two
  halves are repaired very differently:

  * the **box** is a box, so ``clamp`` is exact, closed-form and free;
  * the **base** is a triangle soup with no signed distance and no reliable
    surface normal -- ``_BOX_TRIANGLES`` winds outward on three faces and inward
    on the other three, and the mesh's own winding is whatever the asset carries
    -- so there is no projection formula. What there is, is an exact distance and
    the point that achieves it, so the repair is a *march*: step away from the
    nearest triangle until the ball clears.

  **One step is exact where the base is locally convex**, which is the case that
  actually occurs. With ``u = (p - c) / |p - c|`` the unit direction to the
  nearest point and ``delta = need - d`` the step, convexity gives the
  variational inequality ``<u, p - s> >= d`` for every ``s`` in the base, so

      ``|q - s|^2 = |p - s|^2 + 2 delta <u, p - s> + delta^2 >= (d + delta)^2``

  for ``q = p + delta u``, with equality at ``s = c``. Hence ``dist(q, base)`` is
  **exactly** ``need``. Flat face, convex edge and corner all satisfy this, and a
  cube resting on the palm is a flat face. What needs the iteration budget is a
  narrow groove between near-opposite normals, where the step alternates between
  the two walls instead of escaping -- see :data:`PROJECTION_ITERATIONS`.

  **Why the cap defaults to ``need``.** ``need = radius + base_margin`` is
  per-env because the nine families differ in size, and a fixed metre figure
  would mean one thing for a 43 mm cube (1.3 x radius) and another for a small
  family (2-3 x radius) -- the repair would be allowed to move a small object
  several body-lengths. The radius-relative bound is also provably never
  binding for a non-penetrating anchor: the object contains a ball of its own
  inradius, so ``d >= inradius`` and the defect is at most
  ``radius - inradius`` (15.7 mm for the shipped cube), which a convex step
  clears in one. So :data:`PROJECTION_CAP_BLOCKED` is expected to be ~0, and a
  non-zero rate is a report that this point was never a grasp pose rather than a
  request to raise the cap. The honest limit: inside a groove there is no finite
  bound at all (the escape distance grows as ``need / sin(alpha / 2)``), so the
  cap bounds a *legal repair*, not a successful one -- measure
  ``PROJECTION_BLOCKED`` before assuming otherwise.

  **Why this does not use autograd.** ``grad(base_clearance)`` is exactly
  ``(p - c) / d`` for a point outside the base, so one backward pass would hand
  over the direction for free. It is not used because the gradient is
  non-finite at ``d = 0``, because the *step length* needs ``d`` anyway (so the
  forward pass is paid regardless), and because sampling runs under
  ``no_grad``, where ``backward`` raises.

  The repair is deliberately **all-or-nothing**: a row that cannot be repaired
  within the budget returns its input **bitwise**, so this is a strict superset
  of the previous behaviour -- every row it does not fix is byte-identical to
  what the old path produced, which is what makes a run before and after this
  change comparable, and what keeps the sampler's own contract tests meaningful.
  A partially-moved point would be illegal anyway, and illegal "less deeply" is
  a distinction nothing downstream can use.

  **The collector calls this too.** ``_start_is_repairable`` in
  ``grasp_gen_env_cfgs`` hands a candidate's settled pose to this function and
  keeps the candidate when the verdict is :data:`PROJECTION_LEGAL` or
  :data:`PROJECTION_MOVED` -- at the same cap, because leaving ``max_step_m`` at
  its default here is exactly what ``max_goal_projection_m = None`` resolves to
  there. It used to ask ``positions_are_admissible`` of the raw pose instead and
  reject anything illegal, which made the collector **stricter than the task it
  collects for**: a pose the training path repairs without complaint was thrown
  away, and on the 2026-10-08 hammer that was 98 % of the candidates. The two
  agree now -- a cache row and a goal draw are judged by one rule, not two.
  """
  if pos_palm.dim() != 2 or pos_palm.shape[-1] != 3:
    raise ValueError(f"pos_palm must be (n, 3), got {tuple(pos_palm.shape)}")
  if max_step_m is not None and not max_step_m > 0.0:
    raise ValueError(f"max_step_m must be positive, got {max_step_m}")

  n = pos_palm.shape[0]
  state = pos_palm.new_zeros((n,), dtype=torch.long)
  if n == 0:
    return pos_palm, state

  need = (_as_column_radius(radius, pos_palm) + workspace.base_margin).squeeze(-1)
  cap = need if max_step_m is None else torch.full_like(need, float(max_step_m))

  legal = positions_are_admissible(pos_palm, radius, workspace)
  state[legal] = PROJECTION_LEGAL
  todo = (~legal).nonzero(as_tuple=True)[0]
  if todo.numel() == 0:
    return pos_palm, state

  pos, need_t, cap_t = pos_palm[todo], need[todo], cap[todo]

  # The box half first, and exactly: clamping into a box has nothing to search.
  p = torch.clamp(pos, workspace.box_min, workspace.box_max)

  # ``d`` holds the last exact distance measured for a row. It stays ``inf`` for
  # a row the base's own box already clears -- the same lower-bound argument
  # ``positions_are_admissible`` uses to skip its triangle pass -- and rows are
  # re-queried only while they are short, so the loop costs what the *repaired*
  # rows cost and not what the batch does.
  d = torch.full_like(need_t, float("inf"))
  pending = torch.arange(pos.shape[0], device=pos.device)
  for it in range(PROJECTION_ITERATIONS + 1):
    if pending.numel() == 0:
      break
    box_clear = (
      _distance_to_box(p[pending], workspace.base_min, workspace.base_max)
      >= need_t[pending]
    )
    rows = pending[~box_clear]
    if rows.numel() == 0:
      break
    d_rows, closest = _nearest_base_point(p[rows], workspace.base_triangles)
    d[rows] = d_rows
    short = d_rows < need_t[rows]
    if not bool(short.any()):
      break
    if it == PROJECTION_ITERATIONS:
      # The last pass measures and does not step: its query *is* the
      # verification of the steps taken before it, and stepping again would
      # leave that verification one iteration stale.
      break
    rows, d_rows, closest = rows[short], d_rows[short], closest[short]

    diff = p[rows] - closest
    length = diff.norm(dim=-1, keepdim=True)
    u = diff / length.clamp_min(_TINY)

    # Clip the step to the box's tangent cone: a component that pushes through
    # a wall the point is already resting on would be clamped straight back, so
    # on the rows where the box is the binding constraint the whole budget
    # would otherwise be spent going nowhere.
    at_lo = p[rows] <= workspace.box_min
    at_hi = p[rows] >= workspace.box_max
    u = torch.where(
      (at_lo & (u < 0.0)) | (at_hi & (u > 0.0)), torch.zeros_like(u), u
    )

    p[rows] = torch.clamp(
      p[rows] + u * (need_t[rows] - d_rows + _OVERSHOOT).unsqueeze(-1),
      workspace.box_min,
      workspace.box_max,
    )
    # Only the rows just moved can still be short, and their ``d`` is now stale
    # -- so they are what the next pass re-measures.
    pending = rows

  inside = ((p >= workspace.box_min) & (p <= workspace.box_max)).all(dim=-1)
  box_clear = (
    _distance_to_box(p, workspace.base_min, workspace.base_max) >= need_t
  )
  # ``box_clear`` matters even where ``d`` is stale: clearing the base's box
  # *proves* clearance, and a row can be moved into that state by its last step
  # without being re-queried.
  moved = (p - pos).norm(dim=-1)
  ok = inside & (box_clear | (d >= need_t)) & (moved <= cap_t)

  state[todo[ok]] = PROJECTION_MOVED
  state[todo[~ok & (moved > cap_t)]] = PROJECTION_CAP_BLOCKED
  state[todo[~ok & (moved <= cap_t)]] = PROJECTION_BLOCKED

  projected = pos_palm.clone()
  projected[todo] = torch.where(ok.unsqueeze(-1), p, pos)
  return projected, state


def sample_admissible_goal_offsets(
  ref_pos_palm: torch.Tensor,
  amp: torch.Tensor,
  radius: torch.Tensor | float,
  workspace: GoalWorkspace,
  *,
  max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Displacements from ``ref_pos_palm`` that land somewhere legal.

  ``(offset (n, 3), admissible (n,) bool, attempts (n,) long)``. ``admissible``
  reports whether the *returned* offset passed; when it is False the offset is
  still a valid draw from the amplitude mixture, just one that the workspace
  refused. Accepting the last draw rather than retrying forever is deliberate --
  a bad margin must cost sampling quality, never wall-clock -- and it is what
  makes the acceptance rate worth logging (see :mod:`...mdp.commands`).

  ``ref_pos_palm`` is the origin the offsets are measured from -- the object's
  current position, so a zero-amplitude draw is "stay put". It is no longer also
  the base test's reference: that test is absolute now, and the shipped grasp
  passes it on its own. See :func:`positions_are_admissible`.

  **This function takes the origin as given and never repairs it.** Its contract
  is unchanged by :func:`project_into_workspace`, which is deliberately *not*
  called here: the caller projects the anchor first and passes the result, so this
  stays a pure function of its arguments and its own tests keep meaning what they
  said. A caller that hands it an illegal origin gets back the same "last draw,
  still illegal" it always did -- which is the correct thing to do with an origin
  that was never a legal goal in the first place, and is what the ``admissible``
  flag reports.
  """
  if max_attempts < 1:
    raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

  n = ref_pos_palm.shape[0]
  # The draws follow the reference tensor's device, so a caller cannot end up
  # comparing a CUDA position against a CPU AABB.
  offset = sample_offset(n, amp, device=ref_pos_palm.device)
  ok = positions_are_admissible(ref_pos_palm + offset, radius, workspace)

  attempts = torch.ones(n, dtype=torch.long, device=ref_pos_palm.device)
  for _ in range(max_attempts - 1):
    pending = ~ok
    if not bool(pending.any()):
      break
    # The redraw covers every env -- it is a cheap normal draw and keeping it
    # whole keeps the generator's stream independent of how many envs are still
    # pending -- but only the pending ones are *measured*. The base query is the
    # expensive half, and it is ~97 % redundant on a second pass when the first
    # one accepted 97 % of the batch.
    redraw = sample_offset(n, amp, device=ref_pos_palm.device)
    rows = pending.nonzero(as_tuple=True)[0]
    take = torch.zeros_like(ok)
    take[rows] = positions_are_admissible(
      ref_pos_palm[rows] + redraw[rows],
      radius[rows] if torch.is_tensor(radius) and radius.dim() > 0 else radius,
      workspace,
    )
    offset = torch.where(take.unsqueeze(-1), redraw, offset)
    ok = ok | take
    attempts = attempts + pending.to(torch.long)

  return offset, ok, attempts


# --- building the workspace from the compiled scene --------------------------


def _union_body_ids(robot: Entity, patterns: tuple[str, ...]) -> list[int]:
  """Entity-local body ids matching any of ``patterns``, deduplicated.

  ``find_bodies`` raises with the list of available names when a pattern matches
  nothing, and that message is the one worth having: an empty match would build
  a workspace from an empty geom set, and an empty AABB makes *every* goal
  admissible without anything being true.
  """
  ids, _names = robot.find_bodies(patterns)
  return sorted({int(i) for i in ids})


#: ``mjtGeom`` values, by index. Spelled out rather than imported so this module
#: stays the pure-tensor half -- it reads the compiled model through numpy arrays
#: and never needs ``mujoco`` itself.
_GEOM_TYPE_NAMES = (
  "plane",
  "hfield",
  "sphere",
  "capsule",
  "ellipsoid",
  "cylinder",
  "box",
  "mesh",
)
_GEOM_BOX = _GEOM_TYPE_NAMES.index("box")
_GEOM_MESH = _GEOM_TYPE_NAMES.index("mesh")

#: The six box faces, each split along a diagonal, as corner indices. Corner
#: ``i``'s sign along x / y / z is bit 0 / 1 / 2 of ``i``; see :func:`_box_triangles`.
_BOX_TRIANGLES: tuple[tuple[int, int, int], ...] = (
  (0, 2, 6), (0, 6, 4),  # -x
  (1, 3, 7), (1, 7, 5),  # +x
  (0, 1, 5), (0, 5, 4),  # -y
  (2, 3, 7), (2, 7, 6),  # +y
  (0, 1, 3), (0, 3, 2),  # -z
  (4, 5, 7), (4, 7, 6),  # +z
)


def _box_triangles(size: torch.Tensor) -> torch.Tensor:
  """``(12, 3, 3)`` triangles that tile a box geom's surface exactly.

  ``size`` holds the half-extents, as the compiled ``geom_size`` does. The union
  of the twelve is the box -- no gap, no overlap -- so the distance to them is the
  distance to the box, which is what makes a box-geom hand (every test fixture
  here, and the palm pad on some real hands) measurable by the same query as a
  mesh.
  """
  corners = torch.stack(
    [
      torch.stack(
        [
          size[0] if i & 1 else -size[0],
          size[1] if i & 2 else -size[1],
          size[2] if i & 4 else -size[2],
        ]
      )
      for i in range(8)
    ]
  )
  faces = torch.as_tensor(_BOX_TRIANGLES, dtype=torch.long, device=size.device)
  return corners[faces]


def _geom_triangles_in_palm(
  env,
  robot: Entity,
  local_body_ids: list[int],
  palm_pos: torch.Tensor,
  palm_quat: torch.Tensor,
) -> torch.Tensor:
  """``(T, 3, 3)`` palm-frame triangles of those bodies' collision geoms.

  These bodies' collision geometry, un-approximated and in the palm frame, so the
  base test can be a distance instead of a box. Geoms with ``contype == 0 and
  conaffinity == 0`` are skipped -- nothing can collide with them, so they are not
  part of the space a goal has to stay out of.

  Meshes are used as authored; a box geom is split into its twelve exact face
  triangles. **Any other primitive raises**, and that is deliberate: the fallback
  would be a bounding sphere, which is the very approximation that made the old
  base test unusable (see :func:`positions_are_admissible`), and a hand with a
  capsule palm would then get a rule that refuses goals for reasons nobody can
  see from the outside. Failing at the first build instead names the geometry.
  The shipped hand's base -- palm plus five proximal phalanges -- is 2418 mesh
  triangles.
  """
  model = env.sim.mj_model
  global_body_ids = robot.indexing.body_ids
  pose = robot.data.body_link_pose_w[0]

  ids = torch.as_tensor(local_body_ids, dtype=torch.long, device=pose.device)
  rel_pos = quat_apply_inverse(
    palm_quat.unsqueeze(0).expand(ids.shape[0], 4), pose[ids, :3] - palm_pos
  )
  rel_quat = quat_mul(
    quat_inv(palm_quat).unsqueeze(0).expand(ids.shape[0], 4), pose[ids, 3:7]
  )

  geom_adr = np.asarray(model.body_geomadr).ravel()
  geom_num = np.asarray(model.body_geomnum).ravel()
  contype = np.asarray(model.geom_contype).ravel()
  conaffinity = np.asarray(model.geom_conaffinity).ravel()
  geom_type = np.asarray(model.geom_type).ravel()

  pieces: list[torch.Tensor] = []
  for slot, local in enumerate(local_body_ids):
    body = int(global_body_ids[local])
    start, count = int(geom_adr[body]), int(geom_num[body])
    for g in range(start, start + count):
      if contype[g] == 0 and conaffinity[g] == 0:
        continue
      kind = int(geom_type[g])
      if kind == _GEOM_MESH:
        mesh = int(model.geom_dataid[g])
        v0, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        f0, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
        verts = torch.as_tensor(
          np.asarray(model.mesh_vert[v0 : v0 + vn]),
          dtype=pose.dtype,
          device=pose.device,
        )
        faces = torch.as_tensor(
          np.asarray(model.mesh_face[f0 : f0 + fn]),
          dtype=torch.long,
          device=pose.device,
        )
        geom_tris = verts[faces]
      elif kind == _GEOM_BOX:
        geom_tris = _box_triangles(
          torch.as_tensor(
            np.asarray(model.geom_size[g]), dtype=pose.dtype, device=pose.device
          )
        )
      else:
        raise ValueError(
          f"collision geom {g} of body {model.body(int(global_body_ids[local])).name!r} "
          f"has type {_GEOM_TYPE_NAMES[kind]!r}, which the base test cannot measure. "
          f"The base must be meshes or boxes; see _geom_triangles_in_palm."
        )

      # Composed body pose -> geom pose -> vertex, so the soup lands in the same
      # palm frame the box is written in.
      verts_flat = geom_tris.reshape(-1, 3)
      geom_pos = torch.as_tensor(
        np.asarray(model.geom_pos[g]), dtype=pose.dtype, device=pose.device
      )
      geom_quat = torch.as_tensor(
        np.asarray(model.geom_quat[g]), dtype=pose.dtype, device=pose.device
      )
      in_geom = geom_pos + quat_apply(
        geom_quat.unsqueeze(0).expand(verts_flat.shape[0], 4), verts_flat
      )
      in_palm = rel_pos[slot] + quat_apply(
        rel_quat[slot].unsqueeze(0).expand(verts_flat.shape[0], 4), in_geom
      )
      pieces.append(in_palm.reshape(-1, 3, 3))

  if not pieces:
    raise ValueError(
      f"none of the bodies {local_body_ids} carries a colliding geom; the base "
      f"test would admit every goal. Check the body patterns against the "
      f"compiled hand."
    )
  return torch.cat(pieces, dim=0)


def build_goal_workspace(
  env,
  *,
  base_body_patterns: tuple[str, ...],
  palm_body_pattern: str,
  robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  box_min: tuple[float, float, float] = GOAL_BOX_MIN_M,
  box_max: tuple[float, float, float] = GOAL_BOX_MAX_M,
  base_margin: float = 0.0,
) -> GoalWorkspace:
  """Compute the workspace from the scene as it stands *right now*.

  Only the **base** is read from the scene, and ``base_body_patterns`` is
  required rather than defaulted for that reason: which bodies count as "the
  fixed hand base" is a decision about the hand, and a wrong default would
  quietly change the goal distribution rather than raise. The box needs no such
  threading -- it is a literal (see :data:`GOAL_BOX_MIN_M`), and the palm frame
  it is written in is fixed for the whole rollout, so the box half of the
  workspace would be the same object in every env and every call.

  Called after a reset, so the hand is at its grasp pose -- not because the rule
  depends on the grasp (it is absolute; see :func:`positions_are_admissible`) but
  because the *base* does: the proximal phalanges are posed by whatever grasp the
  env sampled, so the soup is env 0's.

  ``box_min`` / ``box_max`` are exposed so a test can build against a box of its
  own choosing; production never passes them.

  ``base_margin`` is a clearance, not a box: the goal must clear the base surface
  by ``radius + base_margin``. ``base_min`` / ``base_max`` are the base geometry's
  own extent and do not include it -- they are the prefilter's bound and the
  startup print's sanity check, and both read better un-padded.
  """
  robot: Entity = env.scene[robot_cfg.name]

  palm_ids, palm_names = robot.find_bodies(palm_body_pattern)
  if len(palm_ids) != 1:
    raise ValueError(
      f"palm_body_pattern {palm_body_pattern!r} matched {len(palm_ids)} bodies "
      f"({list(palm_names)}); the palm frame must be unambiguous"
    )
  palm_local = int(palm_ids[0])
  palm_pose = robot.data.body_link_pose_w[0, palm_local]
  palm_pos, palm_quat = palm_pose[:3], palm_pose[3:7]

  base_triangles = _geom_triangles_in_palm(
    env, robot, _union_body_ids(robot, base_body_patterns), palm_pos, palm_quat
  )
  base_verts = base_triangles.reshape(-1, 3)

  return GoalWorkspace(
    box_min=torch.tensor(box_min, dtype=base_verts.dtype, device=base_verts.device),
    box_max=torch.tensor(box_max, dtype=base_verts.dtype, device=base_verts.device),
    base_triangles=base_triangles,
    base_min=base_verts.amin(dim=0),
    base_max=base_verts.amax(dim=0),
    base_margin=float(base_margin),
    palm_body=str(palm_names[0]),
  )


def get_goal_workspace(env, **kwargs) -> GoalWorkspace:
  """Cached :func:`build_goal_workspace`, keyed on the box and the base margin.

  The cache mirrors ``get_active_object_layout``'s (an attribute on the env): one
  build per run, because the geometry it reads is static. The box and the margin
  are part of the key so a second build at different ones cannot silently return
  the first's geometry -- and the box half in particular is *not* in the returned
  dataclass's own terms, so comparing it here is the only thing that catches a
  caller asking for a different region.
  """
  cached = getattr(env, _WORKSPACE_ATTR, None)
  box_min = tuple(kwargs.get("box_min", GOAL_BOX_MIN_M))
  box_max = tuple(kwargs.get("box_max", GOAL_BOX_MAX_M))
  base_margin = kwargs.get("base_margin", 0.0)
  if (
    cached is not None
    and tuple(cached.box_min.tolist()) == box_min
    and tuple(cached.box_max.tolist()) == box_max
    and cached.base_margin == float(base_margin)
  ):
    return cached
  workspace = build_goal_workspace(env, **kwargs)
  setattr(env, _WORKSPACE_ATTR, workspace)
  return workspace


def invalidate_goal_workspace(env) -> None:
  """Drop the cached workspace -- for a test, or after the hand is rebuilt."""
  if hasattr(env, _WORKSPACE_ATTR):
    delattr(env, _WORKSPACE_ATTR)
