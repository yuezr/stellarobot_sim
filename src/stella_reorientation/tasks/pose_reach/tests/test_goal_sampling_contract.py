# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the adaptive goal sampler (:mod:`...mdp.goal_sampling`).

The failures these guard against are all of the "runs fine, samples the wrong
thing" kind:

  * the amplitude mixture silently degenerating at the first stage, where the
    step is wider than the limit (``L <= step``) and the band and the exposed
    range collapse onto each other;
  * a floor being reintroduced. The sampler has none on purpose: at the shipped
    first stage a goal *should* be born inside the criterion, which is POISE's
    bootstrap rather than a leak. A floor that excluded those draws could not
    coexist with the paper's 5 deg start -- it exceeds the limit there, and the
    clamp turns the whole stage into one repeated goal;
  * a rotation sampler that looks like a curriculum but is really Shoemake --
    ``random_quat_uniform`` has no amplitude knob, and every goal would sit at a
    median of ~120 deg no matter what stage the curriculum thought it was on;
  * a workspace built from body *origins* instead of geom centres, which yields
    a plausible AABB centred in the wrong place;
  * a base test that measures proximity instead of penetration. A bounding box, or
    a threshold relative to the grasp, refuses goals that are metres clear of the
    hand while the objects it is meant to protect never come near it -- and the
    direction it refuses in is the direction the curriculum most wants to sample;
  * a rejection loop that spins forever on an unsatisfiable workspace.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.lab_api.string import resolve_matching_names

from stella_reorientation.tasks.pose_reach import mdp
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand import (
  grasp_gen_env_cfgs as collector,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  BUCKET_AT_LIMIT,
  BUCKET_EXPOSED,
  BUCKET_NEAR_BOUNDARY,
  GOAL_BOX_MAX_M,
  GOAL_BOX_MIN_M,
  PROJECTION_BLOCKED,
  PROJECTION_CAP_BLOCKED,
  PROJECTION_LEGAL,
  PROJECTION_MOVED,
  ROT_LIMIT_MAX_RAD,
  ROT_LIMIT_START_RAD,
  ROT_LIMIT_STEP_RAD,
  TRANS_LIMIT_MAX_M,
  TRANS_LIMIT_START_M,
  TRANS_LIMIT_STEP_M,
  GoalWorkspace,
  _box_triangles,
  _distance_to_box,
  _nearest_base_point,
  _point_triangle_soup_distance,
  amplitude_buckets,
  base_clearance,
  build_goal_workspace,
  get_goal_workspace,
  invalidate_goal_workspace,
  positions_are_admissible,
  project_into_workspace,
  quat_from_axis_angle,
  random_unit_vector,
  sample_admissible_goal_offsets,
  sample_offset,
  sample_rotation,
)

_DEG = math.pi / 180.0


def _f32(value: float) -> float:
  """``value`` as the sampler sees it.

  The limits reach ``amplitude_buckets`` as float32, so an upper bound compared
  against the float64 python float fails by an ulp -- ``float32(15 deg)`` sits a
  hair above ``radians(5) + radians(10)``, which is exactly the stage-2 limit
  below. Comparing like with like is the difference between asserting the bound
  and asserting a rounding mode.
  """
  return float(torch.tensor(value, dtype=torch.float32))


def _stage_ramp(start: float, step: float, top: float) -> list[float]:
  """Every limit the curriculum can be on, in order.

  Mirrors ``AdaptiveGoalCurriculum``'s own growth -- ``(limit + step).clamp_max
  (top)`` -- rather than dividing the span by the step, which is both a
  different schedule (the last stage is the clamped remainder, not a whole step)
  and, at these magnitudes, wrong: ``(0.030 - 0.020) // 0.010`` is ``0.0`` in
  binary floating point, so the division loses the translation's second stage
  entirely and the test would have covered one stage out of two silently.
  """
  stages = []
  limit = start
  while True:
    stages.append(limit)
    if limit >= top:
      return stages
    limit = min(limit + step, top)


def _draw(
  n: int,
  limit: float,
  step: float,
  **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
  """One ``amplitude_buckets`` call with broadcaster-style scalars."""
  return amplitude_buckets(
    n,
    torch.full((n,), limit),
    torch.full((n,), step),
    **kwargs,
  )


# ---------------------------------------------------------------------------
# The amplitude mixture
# ---------------------------------------------------------------------------


class TestAmplitudeBuckets:
  def test_shares_match_the_declared_probabilities(self) -> None:
    """0.6 / 0.3 / 0.1, measured. The three sets are disjoint, so a wrong
    mixture is not a subtle bias -- it is a different curriculum."""
    n = 60_000
    limit, step = 1.0, 0.1
    amp, bucket = _draw(n, limit, step)
    share = torch.bincount(bucket, minlength=3).float() / n
    assert torch.allclose(share, torch.tensor([0.6, 0.3, 0.1]), atol=0.01), share

  def test_each_bucket_stays_inside_its_own_interval(self) -> None:
    n = 20_000
    limit, step = 1.0, 0.1
    amp, bucket = _draw(n, limit, step)
    band = amp[bucket == BUCKET_NEAR_BOUNDARY]
    exposed = amp[bucket == BUCKET_EXPOSED]
    assert float(amp.min()) >= 0.0 and float(amp.max()) <= limit
    assert float(band.min()) >= limit - step and float(band.max()) <= limit
    assert float(exposed.min()) >= 0.0 and float(exposed.max()) <= limit - step

  def test_at_limit_bucket_is_exactly_the_limit(self) -> None:
    """The frontier probe has to be *on* the frontier: a curriculum that reads
    the success rate of a bucket that is only approximately L measures the wrong
    thing, and the error compounds across stages."""
    n = 20_000
    amp, bucket = _draw(n, 0.7, 0.05)
    at_limit = amp[bucket == BUCKET_AT_LIMIT]
    assert at_limit.numel() > 0
    assert torch.equal(at_limit, torch.full_like(at_limit, 0.7))

  def test_the_degenerate_first_stage_folds_its_exposed_share_into_the_band(
    self,
  ) -> None:
    """``L = 5 deg`` with a ``10 deg`` step -- the shipped first stage. The exposed
    range ``[0, L - step]`` is empty, so its share folds into the band and the
    stage becomes ``0.9 U[0, L] + 0.1 at L``: nothing spikes at zero.

    ``amp.min() < limit`` is the sentinel for a reintroduced floor. A floor at the
    limit makes every band draw exactly ``L`` -- one goal, repeated, for the whole
    stage -- which is the failure this stage cannot survive, and the ``std`` check
    below is the same fact measured.
    """
    n = 20_000
    limit, step = 5.0 * _DEG, 10.0 * _DEG
    amp, bucket = _draw(n, limit, step)
    assert float(amp.min()) >= 0.0 and float(amp.max()) <= limit
    assert float(amp.min()) < limit, "the first stage collapsed to a single goal"
    assert int((bucket == BUCKET_EXPOSED).sum()) == 0, (
      "there is no exposed range at this stage to have come from"
    )
    share = torch.bincount(bucket, minlength=3).float() / n
    assert share[BUCKET_NEAR_BOUNDARY].item() == pytest.approx(0.9, abs=0.01)
    assert share[BUCKET_AT_LIMIT].item() == pytest.approx(0.1, abs=0.01)

    band = amp[bucket == BUCKET_NEAR_BOUNDARY]
    assert float(band.std()) > 0.2 * limit, "the band collapsed to a spike"
    at_limit = amp[bucket == BUCKET_AT_LIMIT]
    assert torch.equal(at_limit, torch.full_like(at_limit, limit))

  def test_only_the_first_stage_is_degenerate(self) -> None:
    """``START <= STEP`` puts the empty-exposed branch at stage 1 and nowhere else.

    Not a detail of the constants -- it is what makes stage 1 the cheap one. Every
    later stage has a non-empty exposed range, so its band and its exposed draw are
    two different difficulties and the mixture is the declared 0.6 / 0.3 / 0.1. The
    degenerate stage is also the only one whose draws are *all* below ``L``.
    """
    n = 20_000
    for axis, (start, step, top) in {
      "rot": (ROT_LIMIT_START_RAD, ROT_LIMIT_STEP_RAD, ROT_LIMIT_MAX_RAD),
      "trans": (TRANS_LIMIT_START_M, TRANS_LIMIT_STEP_M, TRANS_LIMIT_MAX_M),
    }.items():
      stages = _stage_ramp(start, step, top)
      assert len(stages) > 1, f"{axis} has no curriculum to speak of: {stages}"
      for index, limit in enumerate(stages):
        amp, bucket = _draw(n, limit, step)
        exposed = amp[bucket == BUCKET_EXPOSED]
        assert float(amp.min()) >= 0.0 and float(amp.max()) <= _f32(limit)
        if index == 0:
          assert exposed.numel() == 0, (axis, limit)
          continue
        assert exposed.numel() > 0, (axis, limit)
        assert float(exposed.max()) <= _f32(limit - step), (axis, limit)

  def test_the_first_stage_is_inside_the_criterion_on_purpose(self) -> None:
    """The shipped start sits *below* the shipped success criterion, deliberately.

    Read against the cfg rather than the module constants so the two cannot drift
    apart in silence: POISE opens at 5 deg / 10 mm against a criterion fixed at
    10 deg / 10 mm for every stage, so a stage-1 goal is drawn already satisfied and
    the frontier rate the curriculum watches climbs on draws the sampler produced.
    Raising the start above the criterion, or deriving the criterion from the stage
    again, fails here -- and either one puts the curriculum back to advancing only
    on goals the policy had to solve, which is not what the schedule is for.
    """
    shipped = gaiapro_hand_pose_reach_env_cfg().commands["pose_reach_command"]

    assert ROT_LIMIT_START_RAD <= shipped.success_threshold
    assert TRANS_LIMIT_START_M <= shipped.pos_success_threshold

    amp, _ = _draw(4_000, ROT_LIMIT_START_RAD, ROT_LIMIT_STEP_RAD)
    assert float(amp.max()) <= shipped.success_threshold, (
      "a stage-1 goal outside the criterion is not POISE's first stage"
    )

  def test_probs_must_be_a_distribution(self) -> None:
    with pytest.raises(ValueError, match="sum to 1"):
      _draw(4, 1.0, 0.1, probs=(0.6, 0.6, 0.1))

  # -- the per-env branch ------------------------------------------------------

  def test_the_degenerate_branch_is_decided_per_env(self) -> None:
    """One draw mixes stages -- ``rot_limit_env`` is gathered per env -- so whether
    the exposed range exists is a per-env fact and not a batch-wide one.

    A batch-level ``has_exposed`` (``lo.min() > 0``, say) collapses both halves onto
    one branch. In one direction that hands a degenerate stage an exposed bucket it
    has no range for -- and the curriculum counts bucket hits, so it would read
    success from a bucket the stage never drew. The mixture shares are asserted
    per half because that is the visible consequence: 0.9 in the band where the
    range is empty, 0.6 where it is not.
    """
    # 20k, not 4k: the shares below are asserted to 0.02, and a Bernoulli share
    # over ``half`` draws has a std of ``sqrt(0.9 * 0.1 / half)`` -- 0.0067 at 2k,
    # which makes the bound barely 3 sigma and the test fail every few hundred
    # runs. At 10k the std is 0.003 and the bound is 6.7 sigma.
    n = 20_000
    half = n // 2
    stage_one = ROT_LIMIT_START_RAD
    stage_two = ROT_LIMIT_START_RAD + ROT_LIMIT_STEP_RAD
    limits = torch.cat(
      [torch.full((half,), stage_one), torch.full((half,), stage_two)]
    )
    amp, bucket = amplitude_buckets(n, limits, torch.full((n,), ROT_LIMIT_STEP_RAD))

    assert float(amp[:half].max()) <= _f32(stage_one)
    assert float(amp[half:].max()) <= _f32(stage_two)
    assert int((bucket[:half] == BUCKET_EXPOSED).sum()) == 0, (
      "the empty range is per-env too: folding it in must not be a batch-wide "
      "decision that hands a degenerate stage an exposed bucket it does not have"
    )
    assert int((bucket[half:] == BUCKET_EXPOSED).sum()) > 0

    share_one = torch.bincount(bucket[:half], minlength=3).float() / half
    share_two = torch.bincount(bucket[half:], minlength=3).float() / half
    assert share_one[BUCKET_NEAR_BOUNDARY].item() == pytest.approx(0.9, abs=0.02)
    assert share_two[BUCKET_NEAR_BOUNDARY].item() == pytest.approx(0.6, abs=0.02)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class TestRotationSampling:
  def test_magnitude_is_exactly_the_amplitude(self) -> None:
    """``amp`` is the rotation angle, not a half-angle and not a bound."""
    for limit in (5.0 * _DEG, 90.0 * _DEG, math.pi):
      amp = torch.full((512,), limit)
      quat = sample_rotation(512, amp)
      half = torch.acos(quat[:, 0].clamp(-1.0, 1.0))
      assert torch.allclose(2.0 * half, amp, atol=1e-4), limit

  def test_is_not_shoemake_uniform(self) -> None:
    """The whole reason this sampler exists.

    ``random_quat_uniform`` (``utils/math.py:45``) has no amplitude knob -- its
    half-angle is ``acos(w)`` with ``w`` a *distribution*, so its spread is the
    signal that the schedule is doing anything. If the two ever converged, the
    curriculum would be scheduling a number the sampler ignored.
    """
    amp = torch.full((4096,), 10.0 * _DEG)
    w = sample_rotation(4096, amp)[:, 0]
    assert float(w.std()) < 1e-6, "amplitude is being ignored"
    assert torch.allclose(w, torch.full_like(w, math.cos(5.0 * _DEG)), atol=1e-6)

  def test_axes_are_isotropic(self) -> None:
    quat = sample_rotation(20_000, torch.full((20_000,), math.pi))
    axis = quat[:, 1:]
    axis = axis / axis.norm(dim=-1, keepdim=True)
    assert torch.allclose(axis.mean(dim=0), torch.zeros(3), atol=0.02)
    # No axis direction may be favoured: the mean |component| of an isotropic
    # unit vector is 0.5.
    assert torch.allclose(axis.abs().mean(dim=0), torch.full((3,), 0.5), atol=0.01)

  def test_zero_amplitude_is_the_identity(self) -> None:
    quat = sample_rotation(8, torch.zeros(8))
    assert torch.allclose(quat[:, 0], torch.ones(8))
    assert torch.allclose(quat[:, 1:], torch.zeros(8, 3), atol=1e-7)


class TestOffsetSampling:
  def test_magnitude_is_exactly_the_amplitude(self) -> None:
    amp = torch.full((4096,), 0.03)
    offset = sample_offset(4096, amp)
    assert torch.allclose(offset.norm(dim=-1), amp, atol=1e-6)

  def test_unit_vector_is_normalised_and_isotropic(self) -> None:
    v = random_unit_vector(20_000)
    assert torch.allclose(v.norm(dim=-1), torch.ones(20_000), atol=1e-5)
    assert torch.allclose(v.mean(dim=0), torch.zeros(3), atol=0.02)

  def test_quat_from_axis_angle_matches_a_known_rotation(self) -> None:
    quat = quat_from_axis_angle(
      torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([math.pi / 2.0])
    )
    assert torch.allclose(quat, torch.tensor([[math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]]), atol=1e-6)


# ---------------------------------------------------------------------------
# Workspace / base admissibility
# ---------------------------------------------------------------------------


def _box(lower, upper) -> tuple[torch.Tensor, torch.Tensor]:
  return torch.tensor(lower, dtype=torch.float32), torch.tensor(upper, dtype=torch.float32)


def _box_base(lower, upper) -> torch.Tensor:
  """A box as its twelve exact face triangles -- the base in most fixtures here.

  Tiled rather than approximated so that the distance a person computes by hand
  from the corner coordinates is the distance the sampler computes: ``x = 0.25``
  against a face at ``0.2`` is 50 mm, and every expectation below is written that
  way.
  """
  lo, hi = _box(lower, upper)
  return _box_triangles((hi - lo) / 2.0) + (lo + hi) / 2.0


def _workspace(box, base: torch.Tensor) -> GoalWorkspace:
  """``box`` is the admission region; ``base`` a triangle soup whose AABB is
  *derived* here, never passed.

  A fixture that could hand in a bound disagreeing with its own triangles would
  be testing the prefilter against the wrong box -- which is the one way the
  prefilter's early-out could disagree with the exact pass.
  """
  verts = base.reshape(-1, 3)
  return GoalWorkspace(
    box_min=box[0],
    box_max=box[1],
    base_triangles=base,
    base_min=verts.amin(dim=0),
    base_max=verts.amax(dim=0),
    base_margin=0.0,
    palm_body="right_palm_link",
  )


class TestAdmissibility:
  def test_accepts_a_clear_position(self) -> None:
    ws = _workspace(
      _box((-1, -1, -1), (1, 1, 1)), _box_base((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
    )
    ok = positions_are_admissible(torch.tensor([[0.5, 0.0, 0.0]]), 0.05, ws)
    assert bool(ok.item())

  def test_rejects_outside_the_box(self) -> None:
    ws = _workspace(
      _box((-1, -1, -1), (1, 1, 1)), _box_base((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
    )
    ok = positions_are_admissible(torch.tensor([[1.5, 0.0, 0.0]]), 0.05, ws)
    assert not bool(ok.item())

  def test_rejects_the_object_overlapping_the_base(self) -> None:
    """The bound is on the *object*, not its centre: a centre 30 mm outside the
    base still intersects it once the object's own radius is counted."""
    ws = _workspace(
      _box((-1, -1, -1), (1, 1, 1)), _box_base((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
    )
    pos = torch.tensor([[0.23, 0.0, 0.0]])
    assert not bool(positions_are_admissible(pos, 0.05, ws).item())
    assert bool(positions_are_admissible(pos, 0.02, ws).item())

  def test_contact_is_legal_and_penetration_is_not(self) -> None:
    """POISE resamples targets that *intersect* the base; resting against it is
    legal. The two cases below differ by 2.5 mm of a 62.5 mm radius, and the
    clearance is exactly the radius in the first one -- which is also a reminder
    that this is float32: writing the touching case as ``0.25`` against a face at
    ``0.2`` leaves 0.049999997 of clearance, because ``0.2`` is not representable,
    and the test then asserts a rounding mode instead of the rule.
    """
    ws = _workspace(
      _box((-1, -1, -1), (1, 1, 1)), _box_base((-0.25, -0.25, -0.25), (0.25, 0.25, 0.25))
    )
    touching = torch.tensor([[0.3125, 0.0, 0.0]])  # exactly the radius away
    inside = torch.tensor([[0.3100, 0.0, 0.0]])
    assert base_clearance(touching, ws).tolist() == [0.0625]
    assert bool(positions_are_admissible(touching, 0.0625, ws).item())
    assert not bool(positions_are_admissible(inside, 0.0625, ws).item())

  def test_the_rule_is_symmetric_about_the_base(self) -> None:
    """An absolute penetration test has no preferred direction.

    This is the property the old relative threshold violated: keyed on the
    grasp's own depth in the base box, it admitted goals moving away from the palm
    and refused the mirror image of the same goal moving toward it -- 29 % of
    everything drawn, at least 88 % of it falsely. Two goals placed symmetrically
    about the base must agree, both when they clear it and when they do not.
    """
    ws = _workspace(
      _box((-1, -1, -1), (1, 1, 1)), _box_base((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
    )
    clear = torch.tensor([[0.30, 0.0, 0.0], [-0.30, 0.0, 0.0]])
    overlapping = torch.tensor([[0.23, 0.0, 0.0], [-0.23, 0.0, 0.0]])
    assert positions_are_admissible(clear, 0.05, ws).tolist() == [True, True]
    assert positions_are_admissible(overlapping, 0.05, ws).tolist() == [False, False]

  def test_the_base_margin_is_a_clearance_not_a_box(self) -> None:
    """``base_margin`` widens the gap the goal must keep, not the geometry -- the
    two are the same rule, and only one of them survives the switch to a mesh."""
    base = _box_base((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
    box = _box((-1, -1, -1), (1, 1, 1))
    goal = torch.tensor([[0.255, 0.0, 0.0]])  # 55 mm from the face
    plain = _workspace(box, base)
    padded = GoalWorkspace(
      box_min=plain.box_min,
      box_max=plain.box_max,
      base_triangles=base,
      base_min=plain.base_min,
      base_max=plain.base_max,
      base_margin=0.01,
      palm_body=plain.palm_body,
    )
    assert bool(positions_are_admissible(goal, 0.05, plain).item())
    assert not bool(positions_are_admissible(goal, 0.05, padded).item())
    assert torch.equal(plain.base_min, padded.base_min)

  def test_radius_may_be_per_env(self) -> None:
    ws = _workspace(
      _box((-1, -1, -1), (1, 1, 1)), _box_base((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
    )
    pos = torch.tensor([[0.23, 0.0, 0.0], [0.23, 0.0, 0.0]])
    ok = positions_are_admissible(pos, torch.tensor([0.05, 0.02]), ws)
    assert ok.tolist() == [False, True]

  def test_clearance_is_the_distance_to_the_surface(self) -> None:
    """``base_clearance`` is what the rule is written in, so it is worth pinning
    directly: 30 mm from a face, 30 mm from the same face approached from inside
    the region the box bounds, and pointedly *not* zero either way."""
    ws = _workspace(
      _box((-1, -1, -1), (1, 1, 1)), _box_base((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
    )
    d = base_clearance(torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]), ws)
    assert d.tolist() == pytest.approx([0.3, 0.2], abs=1e-6)

  def test_a_concave_base_admits_the_goal_that_sits_in_its_notch(self) -> None:
    """The palm's concavity in miniature, and the reason the rule is a distance.

    The base is an L -- a floor slab and a back wall -- so the notch is a
    quarter-space the held object legitimately occupies. A goal there is *inside
    the base's AABB*, which any box test reads as a penetration and refuses; the
    object's own grasp pose on the real hand is exactly such a point.
    """
    base = torch.cat(
      [
        _box_base((-0.4, -0.4, -0.4), (0.4, 0.4, 0.0)),  # floor
        _box_base((-0.4, -0.4, 0.0), (0.0, 0.4, 0.4)),  # back wall
      ]
    )
    ws = _workspace(_box((-1, -1, -1), (1, 1, 1)), base)
    notch = torch.tensor([[0.15, 0.0, 0.15]])
    # Inside the AABB -- so the prefilter cannot decide this one -- and 150 mm
    # clear of both faces of the L, 100 mm of which the object needs.
    assert float(_distance_to_box(notch, ws.base_min, ws.base_max)) == 0.0
    assert base_clearance(notch, ws).tolist() == pytest.approx([0.15], abs=1e-6)
    assert bool(positions_are_admissible(notch, 0.1, ws).item())
    # 100 mm further in is a real penetration, in the same direction.
    deeper = torch.tensor([[0.05, 0.0, 0.05]])
    assert base_clearance(deeper, ws).tolist() == pytest.approx([0.05], abs=1e-6)
    assert not bool(positions_are_admissible(deeper, 0.1, ws).item())


class TestTheSoupDistance:
  """The distance query itself, against answers known by hand.

  It is the one piece of new geometry in the rule, and its failure mode is silent:
  a wrong distance is still a positive number, so every test that only asserts
  "accepted" or "refused" keeps passing while the sampler rejects the wrong goals.
  """

  def test_matches_the_analytic_distance_to_a_box(self) -> None:
    """Tiled by its twelve face triangles, the soup *is* a box, so for exterior
    points the exact answer is the analytic distance to that box."""
    ws = _workspace(
      _box((-1, -1, -1), (1, 1, 1)), _box_base((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
    )
    pts = torch.tensor(
      [[0.5, 0.0, 0.0], [0.0, 0.4, 0.0], [0.3, 0.4, 0.0], [0.5, 0.5, 0.5]]
    )
    want = _distance_to_box(pts, ws.base_min, ws.base_max)
    assert base_clearance(pts, ws).tolist() == pytest.approx(want.tolist(), abs=1e-6)

  def test_a_degenerate_triangle_is_measured_as_its_edge(self) -> None:
    """A collinear sliver has zero area, so a bare barycentric inside-test calls
    *every* point "inside" and answers the plane distance -- 0 for anything on the
    line it spans. Measured before the area guard: a point 3 m from a 2 m sliver
    came back as 0, which would have admitted every goal in the workspace."""
    collinear = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    pts = torch.tensor([[1.0, 0.0, 3.0], [-1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    d = _point_triangle_soup_distance(pts, collinear)
    assert d.tolist() == pytest.approx([3.0, 1.0, 1.0], abs=1e-6)
    # Fully collapsed: all three vertices the same point, so all three edges are
    # zero-length -- the degenerate case of the degenerate case.
    point = torch.zeros((1, 3, 3))
    assert _point_triangle_soup_distance(
      torch.tensor([[0.0, 0.0, 2.0]]), point
    ).tolist() == pytest.approx([2.0], abs=1e-6)

  def test_the_shape_is_checked(self) -> None:
    with pytest.raises(ValueError, match=r"\(T, 3, 3\)"):
      _point_triangle_soup_distance(torch.zeros((1, 3)), torch.zeros((2, 3)))


class TestTheNearestBasePoint:
  """``_nearest_base_point`` is ``_point_triangle_soup_distance`` plus
  coordinates, and it is a **copy** of that function's math rather than a shared
  helper -- the distance-only twin is the hottest query in the task and must not
  pay for coordinates it never reads. These are what keep the copy honest.
  """

  @staticmethod
  def _soups() -> list[torch.Tensor]:
    torch.manual_seed(20250923)
    return [
      torch.randn(40, 3, 3) * 0.05,
      # Degenerate on purpose: one collinear sliver and one fully collapsed
      # triangle, the two cases the area guard in both twins exists for.
      torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]),
      torch.zeros((1, 3, 3)),
      torch.cat([torch.randn(5, 3, 3), torch.zeros(1, 3, 3)]),
      _box_base((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2)),
    ]

  def test_matches_the_soup_distance(self) -> None:
    """Element-wise equal distances, including on the degenerate soups.

    Nothing else pins the two implementations together, and their failure mode is
    silent: a copy that drifts still returns a plausible positive distance, so
    every "accepted"/"refused" test downstream keeps passing while the projection
    steps in the wrong direction.
    """
    pts = torch.randn(500, 3) * 0.1
    for i, tris in enumerate(self._soups()):
      want = _point_triangle_soup_distance(pts, tris)
      got, _ = _nearest_base_point(pts, tris)
      assert torch.equal(want, got), f"soup {i} disagrees"

  def test_returns_a_point_at_that_distance(self) -> None:
    """``|p - c| == d``, checked against the offline NumPy oracle's distances.

    The *distance* is asserted and not the coordinates: the nearest point is not
    unique on a tie (a point equidistant from two triangles, or a point in a
    degenerate triangle's own plane), so the oracle is free to return a different
    but equally-near point.
    """
    from stella_reorientation.assets.objects.inhand_object.bps import (
      _closest_points_on_triangles,
    )

    pts = torch.randn(64, 3) * 0.1
    for i, tris in enumerate(self._soups()):
      d, near = _nearest_base_point(pts, tris)
      assert torch.allclose(
        (pts - near).norm(dim=-1), d, atol=1e-6
      ), f"soup {i}: returned point is not at the returned distance"
      oracle = np.linalg.norm(
        pts.numpy()[:, None, :]
        - _closest_points_on_triangles(pts.numpy(), tris.numpy()),
        axis=-1,
      ).min(axis=1)
      assert np.allclose(d.numpy(), oracle, atol=1e-5), f"soup {i} vs bps oracle"

  def test_is_chunk_invariant(self) -> None:
    """The chunked argmin must gather the distance and the point from the *same*
    candidate. Reducing them separately would let a row's distance come from one
    triangle and its coordinates from another -- and only past the chunk
    boundary, so a small fixture would never see it.

    ``_PAIR_BUDGET // T`` is the chunk size, so this forces two of them.
    """
    tris = torch.randn(3000, 3, 3) * 0.5
    step = max(1, 2_000_000 // 3000)
    pts = torch.randn(step + 37, 3)
    d, near = _nearest_base_point(pts, tris)
    assert d.shape == (pts.shape[0],) and near.shape == pts.shape
    assert torch.equal(d, _point_triangle_soup_distance(pts, tris))
    assert torch.allclose((pts - near).norm(dim=-1), d, atol=1e-6)

  def test_the_shape_is_checked(self) -> None:
    with pytest.raises(ValueError, match=r"\(T, 3, 3\)"):
      _nearest_base_point(torch.zeros((1, 3)), torch.zeros((2, 3)))


# ---------------------------------------------------------------------------
# Projection into the workspace
# ---------------------------------------------------------------------------


_FLAT_BASE = torch.tensor([[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]])
"""One triangle in ``z = 0``: a flat palm face, the case a grasp actually is."""

_CUBE_RADIUS = 0.03724
"""The shipped cube's ``geom_rbound``, the radius every expectation here uses."""


def _projection_workspace(
  box_min, box_max, base: torch.Tensor = _FLAT_BASE
) -> GoalWorkspace:
  return _workspace(_box(box_min, box_max), base)


class TestProjection:
  """``project_into_workspace``, against geometry whose answer is known by hand.

  The failure mode is a *silent* one: a projection that returns a point still
  illegal is a legal-looking number, and the only thing downstream that notices is
  a training metric moving in the wrong direction months later.
  """

  def test_fixes_a_flat_face_in_one_step(self) -> None:
    """25 mm above an infinite-ish flat base with a 37.2 mm ball on it, so the
    repair is 12.2 mm straight up -- and the convexity argument in the docstring
    says a *single* step lands exactly on the boundary. This is the shape a cube
    resting on the palm makes, i.e. the one that actually occurs."""
    ws = _projection_workspace((-1, -1, -1), (1, 1, 1))
    pos = torch.tensor([[0.0, 0.0, 0.025]])
    out, state = project_into_workspace(pos, _CUBE_RADIUS, ws)
    assert state.tolist() == [PROJECTION_MOVED]
    # On the boundary, not short of it -- and past it by exactly the overshoot,
    # which is the ``d >= need`` test's doing and not a physical clearance.
    assert _CUBE_RADIUS <= float(out[0, 2]) <= _CUBE_RADIUS + 1e-3
    assert out[0, :2].tolist() == pytest.approx([0.0, 0.0], abs=1e-6)
    assert positions_are_admissible(out, _CUBE_RADIUS, ws).all()

  def test_leaves_admissible_points_bitwise(self) -> None:
    """The fast path is what keeps this free for the ~99 % of draws that need
    nothing: not merely close, ``torch.equal``."""
    ws = _projection_workspace((-1, -1, -1), (1, 1, 1))
    pos = torch.tensor([[0.0, 0.0, 0.05], [0.3, -0.2, 0.1]])
    out, state = project_into_workspace(pos, _CUBE_RADIUS, ws)
    assert torch.equal(out, pos)
    assert state.tolist() == [PROJECTION_LEGAL] * 2

  def test_is_idempotent(self) -> None:
    ws = _projection_workspace((-1, -1, -1), (1, 1, 1))
    pos = torch.tensor([[0.0, 0.0, 0.025]])
    once, _ = project_into_workspace(pos, _CUBE_RADIUS, ws)
    twice, state = project_into_workspace(once, _CUBE_RADIUS, ws)
    assert torch.equal(once, twice)
    assert state.tolist() == [PROJECTION_LEGAL]

  def test_abandons_past_the_cap(self) -> None:
    """Out of the box by metres: the only legal point is far away, so the repair
    is refused -- and the input comes back **bitwise**, which is what makes this
    a superset of the old behaviour instead of a redefinition of it."""
    ws = _projection_workspace((4.5, 4.5, 4.5), (5.5, 5.5, 5.5))
    pos = torch.zeros(1, 3)
    out, state = project_into_workspace(pos, _CUBE_RADIUS, ws)
    assert state.tolist() == [PROJECTION_CAP_BLOCKED]
    assert torch.equal(out, pos)

  def test_an_explicit_cap_overrides_the_radius_rule(self) -> None:
    ws = _projection_workspace((-1, -1, -1), (1, 1, 1))
    pos = torch.tensor([[0.0, 0.0, 0.025]])
    # The repair is 12.2 mm; a 5 mm cap refuses it, a 20 mm one allows it.
    tight, tight_state = project_into_workspace(
      pos, _CUBE_RADIUS, ws, max_step_m=0.005
    )
    assert tight_state.tolist() == [PROJECTION_CAP_BLOCKED]
    assert torch.equal(tight, pos)
    loose, loose_state = project_into_workspace(
      pos, _CUBE_RADIUS, ws, max_step_m=0.02
    )
    assert loose_state.tolist() == [PROJECTION_MOVED]
    assert positions_are_admissible(loose, _CUBE_RADIUS, ws).all()

  def test_the_cap_must_be_positive(self) -> None:
    ws = _projection_workspace((-1, -1, -1), (1, 1, 1))
    with pytest.raises(ValueError, match="must be positive"):
      project_into_workspace(torch.zeros((1, 3)), _CUBE_RADIUS, ws, max_step_m=0.0)

  def test_a_moved_row_is_inside_the_box(self) -> None:
    """The box half is exact, so a row this function reports as repaired must be
    inside it -- starting *outside* it is the interesting case, and the clamp is
    what brings it back.

    The invariant is on ``MOVED`` rows only. A refused row returns its own input
    bitwise, so if that input was outside the box the output is too: that is the
    caller's own point coming back untouched, not a projection escaping.
    """
    far = torch.tensor(
      [[[10.0, 10.0, 10.0], [11.0, 10.0, 10.0], [10.0, 11.0, 10.0]]]
    )
    ws = _projection_workspace((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05), far)
    pos = torch.tensor(
      [[0.06, 0.0, 0.0], [-0.07, 0.02, 0.0], [0.0, 0.0, -0.08], [0.03, 0.0, 0.07]]
    )
    out, state = project_into_workspace(pos, _CUBE_RADIUS, ws)
    moved = state == PROJECTION_MOVED
    assert moved.all()
    assert ((out >= ws.box_min) & (out <= ws.box_max)).all()
    assert positions_are_admissible(out, _CUBE_RADIUS, ws).all()
    assert out[0].tolist() == pytest.approx([0.05, 0.0, 0.0], abs=1e-6)
    assert out[1].tolist() == pytest.approx([-0.05, 0.02, 0.0], abs=1e-6)
    assert out[3].tolist() == pytest.approx([0.03, 0.0, 0.05], abs=1e-6)

  def test_a_refused_row_is_bitwise_its_own_input(self) -> None:
    """Including when that input is outside the box: the refusal is a no-op, not
    a partial repair, which is what keeps a run before and after this change
    comparable row by row."""
    ws = _projection_workspace((-1, -1, -1), (1, 1, 1))
    pos = torch.tensor([[3.0, 0.0, 0.0], [0.0, 0.0, 0.025]])
    out, state = project_into_workspace(pos, _CUBE_RADIUS, ws)
    assert state[0].item() == PROJECTION_CAP_BLOCKED
    assert torch.equal(out[0], pos[0])
    assert not torch.equal(out[1], pos[1])

  def test_reports_the_two_abandon_reasons_separately(self) -> None:
    """A cap that is too small and a box that leaves no room are different bugs
    with different fixes, so they must not share a counter."""
    ws = _projection_workspace((-0.005, -0.005, -0.005), (0.005, 0.005, 0.005))
    pos = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    out, state = project_into_workspace(pos, _CUBE_RADIUS, ws)
    # Row 0: inside the box, but the ball cannot fit between base and walls.
    assert state[0].item() == PROJECTION_BLOCKED
    # Row 1: metres outside the box, so the clamp alone blows the cap.
    assert state[1].item() == PROJECTION_CAP_BLOCKED
    assert torch.equal(out, pos)

  def test_a_point_on_the_surface_does_not_produce_nan(self) -> None:
    """``d == 0`` makes ``u`` a zero-over-zero. The denominator is floored rather
    than guarded, so the row is left where it is and refused -- never NaN, which
    would poison every row reduced alongside it."""
    ws = _projection_workspace((-1, -1, -1), (1, 1, 1))
    pos = torch.zeros(1, 3)
    out, state = project_into_workspace(pos, _CUBE_RADIUS, ws)
    assert torch.isfinite(out).all()
    assert state.tolist() == [PROJECTION_BLOCKED]
    assert torch.equal(out, pos)

  def test_the_input_shape_is_checked(self) -> None:
    ws = _projection_workspace((-1, -1, -1), (1, 1, 1))
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
      project_into_workspace(torch.zeros(3), _CUBE_RADIUS, ws)

  def test_an_empty_batch_is_a_no_op(self) -> None:
    ws = _projection_workspace((-1, -1, -1), (1, 1, 1))
    out, state = project_into_workspace(torch.zeros((0, 3)), _CUBE_RADIUS, ws)
    assert out.shape == (0, 3) and state.shape == (0,)

  def test_the_cap_defaults_to_the_radius(self) -> None:
    """The rule the shipped config relies on: ``need = radius + base_margin``, so
    the default cap has to *scale with the radius* even though a caller passing a
    float would never notice. One anchor, one workspace, two radii, two answers.

    The anchor is 20 mm outside the box, which is what puts the repair out of a
    5 mm object's reach: on the base half alone the cap is provably never binding
    for an anchor that is not already penetrating (see the docstring), so a
    radius-scaling cap only shows up when the box has to move the point too.
    """
    ws = _projection_workspace((0.0, -1.0, -1.0), (0.5, 1.0, 1.0))
    pos = torch.tensor([[-0.02, 0.0, 0.025]])
    small, small_state = project_into_workspace(pos, 0.005, ws)
    assert small_state.tolist() == [PROJECTION_CAP_BLOCKED]
    assert torch.equal(small, pos)
    big, big_state = project_into_workspace(pos, _CUBE_RADIUS, ws)
    assert big_state.tolist() == [PROJECTION_MOVED]
    assert positions_are_admissible(big, _CUBE_RADIUS, ws).all()

  def test_radius_may_be_per_env(self) -> None:
    """Nine families, nine radii, one batch -- and the cap is per row with them."""
    ws = _projection_workspace((0.0, -1.0, -1.0), (0.5, 1.0, 1.0))
    pos = torch.tensor([[-0.02, 0.0, 0.025], [-0.02, 0.0, 0.025]])
    radius = torch.tensor([0.005, _CUBE_RADIUS])
    out, state = project_into_workspace(pos, radius, ws)
    assert state.tolist() == [PROJECTION_CAP_BLOCKED, PROJECTION_MOVED]
    assert torch.equal(out[0], pos[0])
    assert positions_are_admissible(out[1:], _CUBE_RADIUS, ws).all()


# ---------------------------------------------------------------------------
# Rejection
# ---------------------------------------------------------------------------


class TestRejection:
  def test_redraws_until_admissible(self) -> None:
    """A half-space box: every goal *reported admissible* is in the open half.

    Deliberately not ``ok.all()``. Acceptance here is ~1/2 per draw and the
    budget is 16, so roughly one env in 65k exhausts it -- over 2000 envs that is
    a ~3% chance of a spurious failure per run. An exhausted env is not a bug:
    it is the documented give-up path, reported through ``ok`` and logged by the
    caller. What must hold without exception is that the flag never lies.
    """
    ws = _workspace(
      _box((0.001, -1, -1), (1, 1, 1)), _box_base((5, 5, 5), (6, 6, 6))
    )
    ref = torch.zeros((2_000, 3))
    amp = torch.full((2_000,), 0.5)
    offset, ok, attempts = sample_admissible_goal_offsets(ref, amp, 0.01, ws)
    accepted = (ref + offset)[ok]
    assert accepted.numel() > 0
    assert float(accepted[:, 0].min()) > 0.0
    # Nearly all of them, though -- an implementation that gave up on most draws
    # would pass the line above vacuously.
    assert float(ok.float().mean()) > 0.99
    assert int(attempts.max()) <= 16
    # Plain rejection on a half-space keeps ~half the draws, so most envs need
    # more than one attempt -- otherwise this test is not exercising the loop.
    assert float((attempts > 1).float().mean()) > 0.3

  def test_a_redraw_that_lands_somewhere_legal_replaces_the_rejected_draw(
    self,
  ) -> None:
    """The retry half of the loop, isolated from the geometry: the box accepts
    exactly one octant, so the first draw is refused about 7 times in 8 and the
    returned offset is a *later* draw rather than the first one. A loop that
    evaluated only its first draw would leave ``ok`` all-False here.

    Not ``ok.all()``: 16 attempts at 1/8 each still exhausts the budget for about
    one env in nine, which is the documented give-up path (see
    ``test_redraws_until_admissible``). The floor is well clear of the measured
    0.88, so this cannot flake into a false failure.
    """
    ws = _workspace(
      _box((0.0, 0.0, 0.0), (1, 1, 1)), _box_base((5, 5, 5), (6, 6, 6))
    )
    ref = torch.zeros((512, 3))
    offset, ok, attempts = sample_admissible_goal_offsets(
      ref, torch.full((512,), 0.5), 0.01, ws
    )
    assert float(ok.float().mean()) > 0.7
    assert bool((attempts[ok] > 1).any())
    assert bool(((ref + offset)[ok] >= 0.0).all())

  def test_never_hangs_on_an_unsatisfiable_workspace(self) -> None:
    """Nothing is admissible, so the loop runs out and hands back its last draw.

    This is the property that keeps a bad margin from becoming a stall: the
    returned ``admissible`` mask is the signal, and the caller logs the rate.
    """
    ws = _workspace(
      _box((100, 100, 100), (101, 101, 101)), _box_base((5, 5, 5), (6, 6, 6))
    )
    ref = torch.zeros((64, 3))
    amp = torch.full((64,), 0.03)
    offset, ok, attempts = sample_admissible_goal_offsets(
      ref, amp, 0.043, ws, max_attempts=5
    )
    assert offset.shape == (64, 3)
    assert not bool(ok.any())
    assert torch.equal(attempts, torch.full((64,), 5, dtype=torch.long))
    # The accepted draws are still real draws from the amplitude mixture.
    assert torch.allclose(offset.norm(dim=-1), amp, atol=1e-6)

  def test_an_all_accepting_workspace_costs_one_draw(self) -> None:
    ws = _workspace(
      _box((-10, -10, -10), (10, 10, 10)), _box_base((50, 50, 50), (51, 51, 51))
    )
    offset, ok, attempts = sample_admissible_goal_offsets(
      torch.zeros((256, 3)), torch.full((256,), 0.02), 0.01, ws
    )
    assert bool(ok.all())
    assert torch.equal(attempts, torch.ones(256, dtype=torch.long))
    assert torch.allclose(offset.norm(dim=-1), torch.full((256,), 0.02), atol=1e-6)

  def test_max_attempts_must_be_positive(self) -> None:
    ws = _workspace(
      _box((-1, -1, -1), (1, 1, 1)), _box_base((5, 5, 5), (6, 6, 6))
    )
    with pytest.raises(ValueError, match="max_attempts"):
      sample_admissible_goal_offsets(
        torch.zeros((4, 3)), torch.zeros(4), 0.01, ws, max_attempts=0
      )


# ---------------------------------------------------------------------------
# Building the workspace from a compiled model
# ---------------------------------------------------------------------------

# A hand-shaped stand-in, small enough that the expected AABB can be written out
# by hand below. Two things are deliberate:
#   * the child body is **rotated 90 deg about x**, so its geom's local +y axis
#     ends up along palm +z. An implementation that skipped the body rotation
#     would land the soup in the wrong frame -- and since the box is compared
#     against it, a wrong frame is a rule that refuses the right goals;
#   * ``palm_visual`` has contype/conaffinity 0 (as every visual mesh and the
#     non-colliding phalanges do), so it must not enter the soup.
_WORKSPACE_XML = """
<mujoco>
  <worldbody>
    <body name="right_palm_link" pos="0 0 0.5">
      <geom name="palm_col" type="box" size="0.02 0.02 0.02"/>
      <geom name="palm_visual" type="box" size="0.5 0.5 0.5"
            contype="0" conaffinity="0"/>
      <body name="right_index_link_1" pos="0.10 0 0" quat="0.70710678 0.70710678 0 0">
        <geom name="index_l1_col" type="box" size="0.01 0.01 0.01" pos="0 0.02 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

_BASE_PATTERNS = ("right_palm_link",)
"""The palm alone.

``right_index_link_1`` is in the scene but pointedly *not* here: it is a child of
the palm, so a subtree match would sweep it in, and the base is a named list
rather than a subtree precisely so that it cannot.
"""

_TEST_BOX_MIN = (-0.5, -0.5, -0.5)
_TEST_BOX_MAX = (0.5, 0.5, 0.5)
"""A box wide enough that the synthetic scenes below are testing the *base* half.

The real box is a 10 x 4.6 x 4.5 cm region out in front of the palm; a hand-shaped
stand-in sitting at the world origin has nothing inside it, so every synthetic
build would fail on the box and the base assertions would never run.
"""

#: A palm whose only colliding geom is a capsule. The base test has no exact form
#: for one, and the failure mode of guessing (a bounding sphere) is the bug being
#: fixed -- so it has to raise.
_CAPSULE_PALM_XML = """
<mujoco>
  <worldbody>
    <body name="right_palm_link">
      <geom name="palm_pad" type="capsule" size="0.02 0.01"/>
    </body>
  </worldbody>
</mujoco>
"""

#: A base body with a *visual* geom only, alongside a palm that can carry the cage.
_VISUAL_BASE_XML = """
<mujoco>
  <worldbody>
    <body name="right_palm_link">
      <geom name="palm_col" type="box" size="0.02 0.02 0.02"/>
    </body>
    <body name="right_wrist_link">
      <geom name="wrist_visual" type="box" size="0.3 0.3 0.3"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


class _FakeRobot:
  """The slice of ``mjlab.Entity`` :func:`build_goal_workspace` reads."""

  def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    # ``spec.bodies[1:]`` in mjlab: the world body is index 0 and is not part of
    # any entity, so entity-local index i is global body i + 1. ``body_link_pose_w``
    # is ``xpos[:, indexing.body_ids]`` -- the world body is *excluded*, and a fake
    # that included it would hand the palm frame the world origin instead.
    self._names = tuple(model.body(i).name for i in range(1, model.nbody))
    self.indexing = SimpleNamespace(
      body_ids=torch.arange(1, model.nbody, dtype=torch.int)
    )
    pose = np.concatenate(
      [np.array(data.xpos)[1:], np.array(data.xquat)[1:]], axis=-1
    )
    self.data = SimpleNamespace(
      body_link_pose_w=torch.as_tensor(pose, dtype=torch.float32).unsqueeze(0)
    )

  def find_bodies(self, patterns) -> tuple[list[int], list[str]]:
    return resolve_matching_names(patterns, self._names)


def _workspace_env(xml: str = _WORKSPACE_XML) -> SimpleNamespace:
  model = mujoco.MjModel.from_xml_string(xml)
  data = mujoco.MjData(model)
  mujoco.mj_kinematics(model, data)
  return SimpleNamespace(
    sim=SimpleNamespace(mj_model=model),
    scene={"robot": _FakeRobot(model, data)},
    device=torch.device("cpu"),
  )


# Bounding radii are the compiled ``geom_rbound``, i.e. sqrt(3) * half-extent.
_R_PALM = math.sqrt(3.0) * 0.02
_R_L1 = math.sqrt(3.0) * 0.01


def _build(env, *, box_min=_TEST_BOX_MIN, box_max=_TEST_BOX_MAX, base_margin=0.0):
  """The synthetic box by default, so the assertions below are about the base."""
  return build_goal_workspace(
    env,
    base_body_patterns=_BASE_PATTERNS,
    palm_body_pattern="right_palm_link",
    box_min=box_min,
    box_max=box_max,
    base_margin=base_margin,
  )


class TestWorkspaceBuild:
  def test_the_box_is_returned_verbatim_and_needs_no_scene(self) -> None:
    """Unlike the envelope it replaced, the box is not measured -- so the only
    thing that can go wrong is the plumbing between the constant and the field,
    and a silent unit slip there is a rule that admits nothing."""
    ws = _build(_workspace_env())
    assert ws.box_min.tolist() == list(_TEST_BOX_MIN)
    assert ws.box_max.tolist() == list(_TEST_BOX_MAX)
    assert ws.palm_body == "right_palm_link"

  def test_the_base_is_in_the_palm_frame_and_keeps_the_body_rotation(self) -> None:
    """The one geometric fact the box's frame depends on.

    The palm's collision geom is at the palm origin, so it says nothing. The
    phalanx does: its body sits at palm ``+x 0.10`` rotated 90 deg about x, and
    its geom is authored at body-local ``(0, 0.02, 0)`` -- so in the palm frame it
    is at ``(0.10, 0, 0.02)``, not ``(0.10, 0.02, 0)``. Skip the body rotation and
    the soup lands in a frame the box was not written in.
    """
    ws = build_goal_workspace(
      _workspace_env(),
      base_body_patterns=("right_index_link_1",),
      palm_body_pattern="right_palm_link",
      box_min=_TEST_BOX_MIN,
      box_max=_TEST_BOX_MAX,
    )
    # Body at palm +x 0.10, geom at body-local (0, 0.02, 0), body rotated 90 deg
    # about x -> the geom's *centre* is at palm (0.10, 0, 0.02). It is a 10 mm cube,
    # so the rotation does not change its extent -- but it moves the centre, and
    # that is what these two compare: skip the rotation and the centre lands at
    # (0.10, 0.02, 0), which swaps the y and z maxima.
    assert float(ws.base_max[0]) == pytest.approx(0.11, abs=1e-6)
    assert float(ws.base_max[1]) == pytest.approx(0.01, abs=1e-6)
    assert float(ws.base_max[2]) == pytest.approx(0.03, abs=1e-6)
    assert float(ws.base_max[2]) > float(ws.base_max[1])

  def test_base_is_the_palm_alone_and_is_a_soup(self) -> None:
    """The base is the palm body alone, at its *true* extent.

    The palm's collision geom here is a 20 mm box, so the soup is its twelve face
    triangles tiling that box exactly and the AABB is the box -- 20 mm, not the
    sqrt(3) * 20 = 34.6 mm ``geom_rbound`` inflation a bounding sphere would give.
    That gap, scaled up to the real palm mesh (89 mm of bound around a 54 x 100 x
    125 mm hand), is what made a box rule unusable there.

    ``palm_visual`` is a 1 m box with ``contype``/``conaffinity`` 0; if it were
    counted the AABB would be a metre across and every goal would clear the "base"
    without anything being true.
    """
    ws = _build(_workspace_env())
    assert ws.base_triangles.shape == (12, 3, 3)
    assert torch.allclose(ws.base_min, torch.full((3,), -0.02), atol=1e-6)
    assert torch.allclose(ws.base_max, torch.full((3,), 0.02), atol=1e-6)
    # Every soup vertex is a corner of the box and all eight are present.
    corners = ws.base_triangles.reshape(-1, 3).abs()
    assert corners.shape == (36, 3)
    assert torch.allclose(corners, torch.full_like(corners, 0.02), atol=1e-6)
    # The phalanx is in the scene but *not* in the soup, even though the body is a
    # child of the palm and would be swept up by a subtree match.
    assert float(ws.base_max.max()) < 0.03

  def test_a_primitive_base_geom_raises_rather_than_being_approximated(
    self,
  ) -> None:
    """A bounding-sphere fallback is the approximation that broke the old rule, so
    an unsupported geom is a build error naming the body, not a silent widening."""
    with pytest.raises(ValueError, match="right_palm_link.*capsule"):
      build_goal_workspace(
        _workspace_env(_CAPSULE_PALM_XML),
        base_body_patterns=("right_palm_link",),
        palm_body_pattern="right_palm_link",
      )

  def test_a_base_with_no_colliding_geom_raises(self) -> None:
    """Otherwise the soup is empty, every goal clears it, and the base rule is a
    no-op that looks like it is working."""
    with pytest.raises(ValueError, match="colliding geom"):
      build_goal_workspace(
        _workspace_env(_VISUAL_BASE_XML),
        base_body_patterns=("right_wrist_link",),
        palm_body_pattern="right_palm_link",
      )

  def test_the_grasp_position_is_admissible(self) -> None:
    """The reference goal is the object's own grasp pose, so if *it* fails the
    workspace tests then every goal is being rejected and the margins are the
    bug. This is what the caller's acceptance-rate log is reading."""
    ws = _build(_workspace_env())
    # A 50 mm cube held out in front of the palm, clear of both boxes.
    held = torch.tensor([[0.09, 0.0, 0.0]])
    assert bool(positions_are_admissible(held, 0.043, ws).item())

  def test_the_default_box_is_the_module_constants(self) -> None:
    """Pinned because it is what production runs with and nothing else asserts it --
    every other build here passes a box of its own.

    Compared as float32, which is the dtype the fields are built in: the constants
    are Python floats, so ``-0.023`` arrives as ``-0.023000000044703484`` and an
    exact comparison asserts a rounding mode rather than the wiring.
    """
    default = build_goal_workspace(
      _workspace_env(),
      base_body_patterns=_BASE_PATTERNS,
      palm_body_pattern="right_palm_link",
    )
    assert default.box_min.tolist() == pytest.approx(list(GOAL_BOX_MIN_M))
    assert default.box_max.tolist() == pytest.approx(list(GOAL_BOX_MAX_M))

  def test_unknown_body_pattern_raises(self) -> None:
    """mjlab's resolver is the one that raises, and its message lists the names
    that *do* exist -- which is the message the person who mistyped a pattern
    needs."""
    with pytest.raises(ValueError, match="no_such_body"):
      build_goal_workspace(
        _workspace_env(),
        base_body_patterns=("no_such_body",),
        palm_body_pattern="right_palm_link",
      )

  def test_ambiguous_palm_pattern_raises(self) -> None:
    with pytest.raises(ValueError, match="unambiguous"):
      build_goal_workspace(
        _workspace_env(),
        base_body_patterns=_BASE_PATTERNS,
        palm_body_pattern="right_.*",
      )


#: The real GaiaPro base, recorded from ``build_goal_workspace`` on
#: ``GaiaproHand_PoseReach_Light``: the palm plus the five proximal phalanges,
#: 2418 mesh triangles, whose AABB is 54.8 x 100.2 x 124.5 mm.
#:
#: This replaced a 178 mm cube. The cube was the ``geom_rbound`` envelope of the
#: palm's *mesh* geom -- a bound has to cover the mesh whatever pose it is in, so
#: it reports 89 mm for a body that measures 24 x 54 x 66 mm -- and a box that
#: size swallows the palm's own concavity, which is where the object is held.
#:
#: Recorded from one reset, so the tolerances below are the spread across resets
#: rather than measurement error: the phalanges are posed by the sampled grasp, so
#: the smallest side moves over 54.6-54.9 mm (see ``GoalWorkspace``).
_REAL_BASE_MIN = torch.tensor([-0.0240, -0.0512, -0.0000])
_REAL_BASE_MAX = torch.tensor([0.0309, 0.0490, 0.1245])
#: The object's centre at its grasp pose, and a 50 mm cube's bounding radius.
_REAL_HELD = torch.tensor([[0.0460, 0.0038, 0.0926]])
_REAL_RADIUS = 0.0433


class TestTheBaseRuleIsAbsolute:
  """The base test is a distance to the real mesh, with no reference grasp.

  Written against the measured GaiaPro geometry rather than a hand-authored one
  because the failure being guarded is exactly a *fixture* that disagreed with
  production: the synthetic tests above assert the right invariants, but their
  palm is a 20 mm box and their held position is a made-up ``x = 0.09``, so they
  stayed green through a rule that refused every real goal.
  """

  def test_a_solid_base_box_would_refuse_the_grasp_itself(self) -> None:
    """Why a box cannot express the rule, in one number.

    The grasp sits 15.1 mm outside the base's AABB, in the palm's concavity, and
    the object needs 43.3 mm. A solid-box rule is therefore unsatisfiable at the
    object's own grasp pose: measured on the real scene it accepted 68.4 % of
    goals and false-killed 28.2 % of them, against 96.5 % and 0.04 % for the
    distance. The distance to the real mesh there is 40-86 mm.
    """
    gap = float(_distance_to_box(_REAL_HELD, _REAL_BASE_MIN, _REAL_BASE_MAX))
    assert gap == pytest.approx(0.0151, abs=1e-3)
    assert gap < _REAL_RADIUS

  def test_the_base_box_is_too_small_to_contain_the_object(self) -> None:
    """Why the distance needs no sign, i.e. why "inside" never has to be asked.

    If the centre were inside the base, the ball of radius ``r`` would be too, and
    a ball inside a box needs a side of at least ``2r``. The base's smallest side
    is 54.8 mm and every object's bounding radius exceeds 27.4 mm, so
    ``clearance >= radius`` already implies the centre is outside.
    """
    smallest_side = float((_REAL_BASE_MAX - _REAL_BASE_MIN).min())
    assert smallest_side == pytest.approx(0.0548, abs=5e-4)
    assert smallest_side / 2.0 < _REAL_RADIUS

  def test_the_box_is_a_region_and_the_grasp_is_what_has_to_be_in_it(self) -> None:
    """The half of the rule that replaced the cage, checked against the box itself.

    The envelope that used to be here could be asserted from these same constants
    because it was *built from the hand*; the box is not, so the only thing a
    recorded number can check is whether the recorded pose is inside it -- and
    ``_REAL_HELD`` is the object's pose as *authored*, read on a task built for a
    50 mm cube, not the settled grasp. Whether the real reference lands in the box
    is therefore ``TestTheReferenceIsRepairable``'s question, measured
    on the built scene; this only pins that the constants are not silently reused
    as if they answered it.
    """
    assert not bool(
      (
        (_REAL_HELD >= torch.tensor(GOAL_BOX_MIN_M))
        & (_REAL_HELD <= torch.tensor(GOAL_BOX_MAX_M))
      )
      .all()
      .item()
    ), "the authored pose is now inside the box -- re-derive _REAL_HELD, do not assume" 


def _pin_reference(robot, env, q: torch.Tensor, qd: torch.Tensor, obj) -> None:
  """Put the hand at its default joints and the cube at its authored pose."""
  robot.write_joint_state_to_sim(q, qd)
  mdp.write_active_root_pose(
    env, torch.cat([obj[:, :3] + env.scene.env_origins, obj[:, 3:7]], dim=-1)
  )
  mdp.clear_active_root_velocity(env)


def _pinned_reference_env(num_envs: int = 4):
  """The training env held at the tuned grasp, with the cube at its authored pose.

  Three pin-and-step rounds first: the object's ``xpos`` lags ``qpos`` by a physics
  substep (``ManagerBasedRlEnv.step`` documents it), so what the workspace rule
  reads is only the reference pose after the sim has been stepped from it.
  """
  env = ManagerBasedRlEnv(
    gaiapro_hand_pose_reach_env_cfg(
      play=False, num_envs=num_envs, use_grasp_cache=False
    ),
    device="cpu",
  )
  robot = env.scene["robot"]
  q = robot.data.default_joint_pos.clone()
  qd = torch.zeros_like(q)
  obj = mdp.active_default_root_state(env).clone()
  zero = torch.zeros(num_envs, env.action_manager.total_action_dim, device="cpu")
  env.reset()
  for _ in range(3):
    _pin_reference(robot, env, q, qd, obj)
    env.step(zero)
  _pin_reference(robot, env, q, qd, obj)
  env.step(zero)
  return env


class TestTheReferenceIsRepairable:
  """④ for the cache: the tuned grasp must be a pose the *task* can repair.

  ``gen_grasp_pose_reach`` perturbs candidates *around* the tuned grasp and keeps
  the ones that hold, so a reference the task cannot use does not cost one row --
  every row it seeds would start the policy somewhere no goal can be drawn from.

  The recorded constants above cannot catch that drift: they were measured once, by
  hand, and already describe a 50 mm cube. These run against the assembled scene for
  the same reason ``TestTheBaseRuleIsAbsolute`` exists -- the failure being guarded
  is production geometry quietly stopping agreeing with the code, which no synthetic
  palm can show.

  **The criterion here is repairability, not box membership.** The collector used to
  demand ``positions_are_admissible`` of the raw settled pose -- in the box *and*
  clear of the base -- which is a stricter test than training ever applies. The goal
  sampler does not discard an illegal anchor, it repairs one through
  ``project_into_workspace``; a reset state therefore only has to be *repairable*.
  Measuring membership on the 2026-10-08 hammer refused the authored pose and took
  the collector's acceptance rate to 0.6 %. It now asks the same function the command
  term does and keeps the candidate on ``PROJECTION_LEGAL`` or ``PROJECTION_MOVED``
  (``_start_is_repairable``), with ``max_step_m`` left at its default exactly as
  training leaves it -- ``test_grasp_cache_contract`` pins that agreement rather
  than trusting a comment.

  **The two halves of the rule still disagree about this reference, and now that
  disagreement is the point.** Measured here: the bounding sphere clears the base by
  32-51 mm, comfortably -- but the centre is *outside* the box on **4 of 4** envs, by
  10.0 to 28.0 mm at its tightest axis. Both the ``+x`` wall (``x`` in
  ``[0.102, 0.128]`` against ``0.100``) and the ``-y`` wall (``y`` in
  ``[-0.034, -0.033]`` against ``-0.023``) are breached; which one binds depends on
  the env. The tuned pose is simply further out along the palm normal, and further
  to one side, than the box allows -- so ``PROJECTION_MOVED`` is what admits it, not
  the trivial ``PROJECTION_LEGAL`` path. The repair is load-bearing here, not
  incidental.

  That is why the box assertion below is *inverted*: it requires the pose to be
  outside. Widening the box -- the obvious remedy, and a one-line change to
  ``GOAL_BOX_MAX_M`` -- or re-tuning the grasp back inside would leave this class
  passing through the trivial path while pinning nothing about the relaxation it
  exists to describe, so it fails loudly instead.

  **The figure above is a per-draw one, not a constant of the row.**
  ``_pinned_reference_env`` pins the joints from *before* the reset and lets each
  env's own randomized defaults drag them over the pin-and-step rounds, so the hand
  that holds the object differs slightly from env to env (measured: up to 8.8 deg
  per joint) and a few degrees move the object's palm-frame position by more than
  the violation. Writing the row's own joints and object pose and reading with no
  stepping at all -- no reset noise, no PD tracking -- puts the centre at
  ``x = 102.4`` mm on every env, i.e. **2.4 mm** past the ``+x`` wall, and the
  collector's other gate (``min_palm_frame_x``, 0.04 m since 2026-10-12) is nowhere
  near binding: every env here reads well past 40 mm out along the palm normal.
  Both readings agree on the verdict; only the magnitude is fixture-dependent.

  ``use_grasp_cache=True``, which is what training resets into, never needs the
  repair: on the same task all 16 sampled grasps land inside the box with at least
  7.9 mm to spare at the tightest axis. The gap is specific to the single authored
  pose the collector perturbs, and the two regimes reset to different places -- the
  cache holds settled grasps, the collector starts from the authored pose above and
  lets physics pull it in over the settle window.
  """

  def _pinned_state(self, env) -> tuple[torch.Tensor, torch.Tensor]:
    """``(box_slack, base_slack)`` per env, in metres, from the live scene."""
    params = collector.pose_reach_grasp_gen_env_cfg(
      num_envs=env.num_envs
    ).terminations["grasp_gate"].params["workspace_params"]
    workspace = get_goal_workspace(env, **params)
    robot = env.scene["robot"]
    palm_id = int(robot.find_bodies(params["palm_body_pattern"])[0][0])
    palm = robot.data.body_link_pose_w[:, palm_id]
    pos_palm = quat_apply_inverse(
      palm[:, 3:7], mdp.read_active_root_pos_w(env) - palm[:, :3]
    )
    box_slack = torch.minimum(
      pos_palm - workspace.box_min, workspace.box_max - pos_palm
    ).amin(dim=-1)
    base_slack = base_clearance(pos_palm, workspace) - mdp.active_collision_radius(env)
    return box_slack, base_slack

  def test_the_tuned_reference_clears_the_hand(self) -> None:
    env = _pinned_reference_env()
    try:
      _, base_slack = self._pinned_state(env)
      # Not by a hair: the margin is what a re-tuned object or grasp eats into
      # first, and a reference that only just fits makes the collector's acceptance
      # rate hostage to the perturbation amplitude.
      assert float(base_slack.min()) > 0.005, (
        f"the reference's bounding sphere clears the hand base by only "
        f"{float(base_slack.min()) * 1e3:+.1f} mm"
      )
    finally:
      env.close()

  def test_the_tuned_reference_is_repairable_into_the_goal_box(self) -> None:
    """The pose is outside the box *and* the task repairs it -- both halves.

    The outside half is not decoration. Were the reference back inside the box,
    ``_start_is_repairable`` would return ``True`` down the trivial
    ``PROJECTION_LEGAL`` path and this test would go on passing while pinning
    nothing about the repair the class documents.
    """
    env = _pinned_reference_env()
    try:
      box_slack, _ = self._pinned_state(env)
      assert float(box_slack.max()) < 0.0, (
        f"the reference centre is still {float(box_slack.max()) * 1e3:+.1f} mm "
        "inside the goal box at its loosest axis, so the repair no longer admits "
        "it -- re-derive the class docstring above"
      )
      params = collector.pose_reach_grasp_gen_env_cfg(
        num_envs=env.num_envs
      ).terminations["grasp_gate"].params["workspace_params"]
      verdict = collector._start_is_repairable(
        env, torch.arange(env.num_envs, device=env.device), params
      )
      assert bool(verdict.all()), (
        f"{int((~verdict).sum())} of {env.num_envs} envs are not repairable into a "
        "legal goal; the collector would reject the pose it perturbs around"
      )
    finally:
      env.close()


class TestWorkspaceBuildMargins:
  def test_the_base_margin_is_a_clearance_and_does_not_move_the_box(self) -> None:
    """``base_margin`` is the knob a person reaches for when acceptance looks
    wrong, and it acts on the *gap*, not on either box: it is a clearance the goal
    must keep from the base *surface*, so the base's own extent -- which the
    startup print shows and the prefilter uses -- stays un-padded, and the goal box
    is a literal that no margin touches."""
    env = _workspace_env()
    plain = _build(env)
    padded = _build(env, base_margin=0.01)
    assert torch.equal(padded.box_min, plain.box_min)
    assert torch.equal(padded.box_max, plain.box_max)
    assert torch.equal(padded.base_min, plain.base_min)
    assert torch.equal(padded.base_max, plain.base_max)
    assert padded.base_margin == 0.01
    # And it is the clearance that narrows acceptance: 15 mm above the palm face
    # is legal with no margin and refused with 10 mm of it.
    above_the_palm = torch.tensor([[0.0, 0.0, 0.035]])
    assert bool(positions_are_admissible(above_the_palm, 0.01, plain).item())
    assert not bool(positions_are_admissible(above_the_palm, 0.01, padded).item())


class TestWorkspaceCache:
  def test_cached_between_calls(self) -> None:
    env = _workspace_env()
    kwargs = {
      "base_body_patterns": _BASE_PATTERNS,
      "palm_body_pattern": "right_palm_link",
      "box_min": _TEST_BOX_MIN,
      "box_max": _TEST_BOX_MAX,
    }
    first = get_goal_workspace(env, **kwargs)
    assert get_goal_workspace(env, **kwargs) is first

  def test_a_different_box_or_margin_rebuilds(self) -> None:
    """One cfg per run means this never fires in production -- but silently
    returning the first build's geometry for a second request is exactly the kind
    of stale-geometry bug the cache is otherwise there to prevent.

    The box is the case that matters: everything else in the dataclass is
    reconstructed from the scene, so comparing it would catch a mismatch anyway.
    The box is stored, not reconstructed, which makes this comparison the only
    thing standing between a caller and the previous caller's region.
    """
    env = _workspace_env()
    kwargs = {
      "base_body_patterns": _BASE_PATTERNS,
      "palm_body_pattern": "right_palm_link",
      "box_min": _TEST_BOX_MIN,
      "box_max": _TEST_BOX_MAX,
    }
    first = get_goal_workspace(env, **kwargs)
    assert get_goal_workspace(env, box_max=(0.25, 0.25, 0.25), **{k: v for k, v in kwargs.items() if k != "box_max"}) is not first
    second = get_goal_workspace(env, base_margin=0.01, **kwargs)
    assert second is not first
    assert torch.equal(first.box_max, second.box_max)

  def test_invalidate_drops_the_cache(self) -> None:
    env = _workspace_env()
    kwargs = {
      "base_body_patterns": _BASE_PATTERNS,
      "palm_body_pattern": "right_palm_link",
      "box_min": _TEST_BOX_MIN,
      "box_max": _TEST_BOX_MAX,
    }
    first = get_goal_workspace(env, **kwargs)
    invalidate_goal_workspace(env)
    assert get_goal_workspace(env, **kwargs) is not first

  def test_as_dict_is_plain_floats(self) -> None:
    """Feeds the one startup print that makes a bad margin visible before a long
    run rather than after it."""
    payload = _build(_workspace_env()).as_dict()
    assert set(payload) == {"box_min", "box_max", "base_min", "base_max"}
    for key, value in payload.items():
      assert len(value) == 3, key
      assert all(isinstance(v, float) for v in value), key
