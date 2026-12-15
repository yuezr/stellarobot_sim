# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for POISE Eq. (8)-(9), the grasp-wrench quality term.

This is the one piece of the reward whose constants the paper does not give, so
the tests do two jobs. They pin the parts the paper *does* fix -- the cone
discretization, the bidirectional min, the generalized mean -- and they pin the
properties that a plausible implementation gets wrong silently. "Silently" is
the operative word: every mistake this file guards against produces a smooth,
finite, correctly-shaped score that trains a policy to do the wrong thing.

Three of the guards are non-obvious enough to state up front:

  * ``m_k`` is *not* automatically in ``[0, 1]``. The upper bound needs two
    preconditions, and the lower bound is violated by any axis covered from one
    side only -- which is the common case, not an edge case.
  * Negating every ray must leave the margins alone. That is what "the smaller
    of the two directional maxima" means, and it is the only thing that makes
    the score independent of which way the sensor happens to report a normal.
  * The four rays must sit *on* the cone boundary (``|f_t| = mu f_n``), not on
    its diagonals. Diagonals are outside the cone and inflate every margin by
    up to 41 %, with no other symptom.
"""

from __future__ import annotations

import math

import pytest
import torch

from stella_reorientation.tasks.pose_reach.mdp.grasp_quality import (
  MARGIN_EPSILON,
  POWER,
  REFERENCE_CLIP,
  REFERENCE_STEPS,
  bidirectional_margins,
  clip_reference,
  force_saturation,
  friction_cone_rays,
  generalized_mean,
  grasp_maintenance_reward,
  grip_quality,
  safe_normalize,
)

# ---------------------------------------------------------------------------
# A single contact, solved by hand
# ---------------------------------------------------------------------------
#
# One contact at the top of a sphere of radius 0.05, pushing straight down into
# it, with the tangent along +x and mu = 0.5. In the object frame (identity
# quaternion) the four unit rays are
#
#   (±0.37268, 0, -0.74536)  and  (0, ±0.37268, -0.74536)   [force]
#   (0, ±0.37268, 0)         and  (∓0.37268, 0, 0)          [torque / s]
#
# The z force axis is covered in one direction only -- every ray pushes down --
# so it is exactly the case the clamp exists for.

RADIUS = 0.05
MU = 0.5
COVERED = 0.40825
"""The per-axis margin on the four axes this contact does cover.

``(mu / sqrt(1 + mu^2)) / sqrt(1 + (1 - r_z^2))`` with ``r_z^2 = 1/(1+mu^2)``:
the first factor normalizes the cone ray to a unit *force*, the second the
6D wrench to unit norm. With ``mu = 0.5`` that is
``0.44721 / 1.09545 = 0.40825``.
"""


def _single_contact(f_sat: float = 1.0, normal=(0.0, 0.0, -1.0)):
  """One env, one slot: a contact on top of the object pushing down."""
  force = torch.tensor([[200.0, 0.0, 0.0]])  # fully saturated against f_sat=1.0
  pos = torch.tensor([[0.0, 0.0, RADIUS]])
  normal_t = torch.tensor([list(normal)])
  tangent = torch.tensor([[1.0, 0.0, 0.0]])
  mu = torch.tensor([[MU]])
  object_pos = torch.zeros(1, 3)
  object_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  radius = torch.tensor([RADIUS])
  found = torch.ones(1, 1)
  return grip_quality(
    force,
    pos,
    normal_t,
    tangent,
    mu,
    object_pos,
    object_quat,
    radius,
    found=found,
    f_sat=f_sat,
  )


def test_a_single_contact_scores_the_margins_its_cone_actually_covers() -> None:
  """Four axes covered, and the two it cannot resist scored zero.

  The zeroes are the point. A contact can push but not pull, so the axis it
  pushes *along* has no opposing ray and no margin -- and because Eq. (8) is a
  near-min, those two zeroes are what ``Q`` collapses onto.
  """
  _, margins, _ = _single_contact()
  expected = torch.tensor([[COVERED, COVERED, 0.0, COVERED, COVERED, 0.0]])

  assert torch.allclose(margins, expected, atol=1e-4), margins


def test_the_rays_lie_on_the_cone_boundary_not_on_its_diagonals() -> None:
  """``|f_t| = mu * f_n`` on every ray, exactly.

  Pinned because the diagonal variant -- ``n +- mu t +- mu t2`` -- is the other
  natural reading of "four cone rays" and is *wrong*: it has
  ``|f_t| = mu sqrt(2) f_n``, outside the true elliptical cone. Nothing about
  the resulting score looks broken; every margin is just up to 41 % too large.
  """
  normal = torch.tensor([[0.0, 0.0, -1.0]])
  tangent = torch.tensor([[1.0, 0.0, 0.0]])
  rays = friction_cone_rays(normal, tangent, torch.tensor([[MU]]))  # [1,1,4,3]

  n_hat = torch.tensor([0.0, 0.0, -1.0])
  tangential = (rays - (rays * n_hat).sum(-1, keepdim=True) * n_hat).norm(dim=-1)
  normal_component = (rays * n_hat).sum(-1)

  assert torch.allclose(tangential / normal_component, torch.full_like(tangential, MU))


# ---------------------------------------------------------------------------
# Eq. (8), the generalized mean -- three identities
# ---------------------------------------------------------------------------


def test_equal_margins_pass_through_the_mean_unchanged() -> None:
  """With six equal margins ``Q = m`` exactly: ``eps`` cancels.

  The cancellation is why ``eps`` cannot be used to move the score into the
  paper's range -- on a balanced grasp it does nothing at all.
  """
  for value in (0.05, 0.2, 0.5, 0.9):
    margins = torch.full((1, 6), value)
    assert float(generalized_mean(margins)[0]) == pytest.approx(value, abs=1e-6)


def test_one_weak_axis_drags_the_score_to_just_above_it() -> None:
  """``Q -> 6^(1/8) (m_min + eps) - eps`` as one axis goes to zero.

  The factor is above 1, so ``Q`` never falls *below* the weakest margin; it
  sits about a quarter above it. Worth pinning because it is the reason a
  Table III value of ``Q = 0.032`` is consistent with a larger weakest-axis
  margin, and reading the two as the same number is the natural mistake.
  """
  factor = 6.0 ** (1.0 / POWER)
  weak = torch.tensor([[1e-6, 0.6, 0.6, 0.6, 0.6, 0.6]])
  expected = factor * (1e-6 + MARGIN_EPSILON) - MARGIN_EPSILON

  assert float(generalized_mean(weak)[0]) == pytest.approx(expected, rel=1e-4)


def test_all_zero_margins_give_zero_without_a_nan() -> None:
  """``m = 0`` is reachable -- so ``eps = 0`` would be ``0 ** -8`` = inf = NaN.

  With all six margins at ``eps`` the ``-1/8`` power returns exactly ``eps``,
  so ``Q = 0``: no margin, no credit. The gradient survives even so, which is
  the only reason this state is recoverable from -- ``dQ/dm_k = 1/6`` there,
  because the single dominant term is the whole sum.
  """
  zero = torch.zeros(1, 6, requires_grad=True)
  got = generalized_mean(zero)

  assert torch.isfinite(got).all()
  assert float(got[0]) == pytest.approx(0.0, abs=1e-12)

  got.sum().backward()
  assert torch.allclose(zero.grad, torch.full_like(zero.grad, 1.0 / 6.0), atol=1e-6)


def test_one_weak_axis_scores_above_zero_even_when_that_axis_is_dead() -> None:
  """The companion to the previous test, and the reason both are needed.

  One dead axis among five good ones does *not* give zero -- the five good
  terms carry the sum, and the ``-1/8`` power returns the dead axis scaled by
  ``6^(1/8)``. The factor of six differs between the two cases purely because
  the count of dominant terms differs, so an implementation that got the
  ``1/6`` in the wrong place would pass one test and fail the other.
  """
  one_dead = torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.5, 0.5]])
  got = generalized_mean(one_dead)
  expected = 6.0 ** (1.0 / POWER) * MARGIN_EPSILON - MARGIN_EPSILON

  assert float(got[0]) == pytest.approx(expected, rel=1e-3)
  assert float(got[0]) > 0.0


# ---------------------------------------------------------------------------
# The bidirectional min and the unit bound
# ---------------------------------------------------------------------------


def test_negating_every_ray_leaves_the_margins_unchanged() -> None:
  """The definition of "the smaller of the two directional maxima".

  ``m_k = min(max_j p_jk, max_j -p_jk)`` is invariant under ``p -> -p``. This
  is the property that makes the score independent of which way the sensor
  reports a contact normal, so losing it is not a small numerical change.
  """
  wrenches = torch.randn(4, 7, 4, 6, generator=torch.Generator().manual_seed(0))
  wrenches = safe_normalize(wrenches, dim=-1)
  quat = safe_normalize(
    torch.randn(4, 4, generator=torch.Generator().manual_seed(1)), dim=-1
  )

  assert torch.equal(
    bidirectional_margins(wrenches, quat), bidirectional_margins(-wrenches, quat)
  )


def test_margins_stay_inside_the_unit_interval_under_random_wrenches() -> None:
  """The upper bound is Cauchy-Schwarz *given* unit wrenches and ``sigma <= 1``.

  Both preconditions are load-bearing and both are easy to drop later -- remove
  the 6D normalization, or compute ``sigma`` from an unclipped ratio -- so this
  asserts the bound rather than trusting the derivation.
  """
  generator = torch.Generator().manual_seed(2)
  wrenches = safe_normalize(torch.randn(64, 9, 4, 6, generator=generator), dim=-1)
  quat = safe_normalize(torch.randn(64, 4, generator=generator), dim=-1)
  margins = bidirectional_margins(wrenches, quat)

  assert margins.min() >= 0.0
  assert margins.max() <= 1.0 + 1e-6


def test_flipping_one_contacts_reported_normal_does_not_change_the_score() -> None:
  """A per-slot sign guard, not a global one.

  A *global* flip is invisible either way -- it negates every ray together --
  so a global-only test would pass while the score was still sensitive to the
  arbitrary sign convention of an individual slot. This flips one contact of
  two and requires no change.
  """
  def two_contacts(flip_second: bool):
    force = torch.tensor([[100.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    pos = torch.tensor([[0.0, 0.0, RADIUS], [0.0, RADIUS, 0.0]])
    normal = torch.tensor([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    if flip_second:
      normal[1] *= -1.0
    return grip_quality(
      force,
      pos,
      normal,
      torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
      torch.full((1, 2), MU),
      torch.zeros(1, 3),
      torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
      torch.tensor([RADIUS]),
      found=torch.ones(1, 2),
      f_sat=1.0,
    )

  _, straight, _ = two_contacts(flip_second=False)
  _, flipped, _ = two_contacts(flip_second=True)

  assert torch.allclose(straight, flipped, atol=1e-6), (straight, flipped)


def test_two_opposed_contacts_cover_an_axis_one_alone_cannot() -> None:
  """The behavioural statement of "balanced wrench coverage".

  One contact pushing down leaves the z force axis at zero; adding a second
  pushing up from the other side covers it. This is what the whole term is
  for, and it is the assertion that would fail if the bidirectional min were
  replaced by a plain max over the projections.
  """
  _, one, _ = _single_contact()

  force = torch.tensor([[100.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
  pos = torch.tensor([[0.0, 0.0, RADIUS], [0.0, 0.0, -RADIUS]])
  _, two, _ = grip_quality(
    force,
    pos,
    torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]),
    torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    torch.full((1, 2), MU),
    torch.zeros(1, 3),
    torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    torch.tensor([RADIUS]),
    found=torch.ones(1, 2),
    f_sat=1.0,
  )

  assert float(one[0, 2]) == pytest.approx(0.0)
  assert float(two[0, 2]) > 0.0


# ---------------------------------------------------------------------------
# Force saturation
# ---------------------------------------------------------------------------


def test_squeezing_harder_stops_helping_once_saturated() -> None:
  """``sigma`` caps at 1, so the score is bounded by the *geometry* of the grasp.

  This is the paper's "preventing the policy from increasing the score merely
  by squeezing harder", expressed as a number.
  """
  at_sat = force_saturation(torch.tensor([[[10.0, 0.0, 0.0]]]), f_sat=10.0)
  way_past = force_saturation(torch.tensor([[[1e5, 0.0, 0.0]]]), f_sat=10.0)

  assert at_sat.shape == (1, 1)
  assert float(at_sat[0, 0]) == pytest.approx(1.0)
  assert float(way_past[0, 0]) == pytest.approx(1.0)


def test_an_empty_slot_contributes_nothing_rather_than_nan() -> None:
  """Slots with no contact carry zeros in the direction fields.

  Normalizing a zero vector is NaN, and ``NaN * 0`` is still NaN, so masking
  after the fact does not rescue the batch. ``safe_normalize`` has to produce
  the zero itself.
  """
  zero = torch.zeros(2, 3)
  assert torch.equal(safe_normalize(zero), zero)

  # Two slots, the second empty and carrying zeros everywhere including pos.
  force = torch.tensor([[100.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
  pos = torch.tensor([[0.0, 0.0, RADIUS], [0.0, 0.0, 0.0]])
  normal = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0]])
  quality, margins, _ = grip_quality(
    force,
    pos,
    normal,
    torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    torch.full((1, 2), MU),
    torch.zeros(1, 3),
    torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    torch.tensor([RADIUS]),
    found=torch.tensor([[1.0, 0.0]]),
    f_sat=1.0,
  )

  assert torch.isfinite(quality).all()
  assert torch.isfinite(margins).all()
  assert torch.allclose(margins, _single_contact()[1], atol=1e-6)


def test_saturation_is_gated_on_found_not_on_the_force_reading() -> None:
  """Whatever an inactive slot's ``force`` buffer happens to hold, ``found`` decides."""
  sigma = force_saturation(
    torch.tensor([[[100.0, 0.0, 0.0]]]), found=torch.zeros(1, 1), f_sat=1.0
  )

  assert float(sigma[0, 0]) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Eq. (9), maintenance relative to the episode's reference
# ---------------------------------------------------------------------------


def test_the_maintenance_reward_is_maximal_until_the_grasp_degrades() -> None:
  """``(Q* - Q)_+``: matching or beating the reference both score 1.0.

  So the term rewards *holding* coverage, not improving it -- and a policy that
  strengthens its grasp gains nothing, which is deliberate.
  """
  reference = torch.tensor([0.2])
  quality = torch.tensor([0.35, 0.2, 0.15, 0.1, 0.0])

  got = grasp_maintenance_reward(quality, reference)

  assert float(got[0]) == pytest.approx(1.0)  # better than reference
  assert float(got[1]) == pytest.approx(1.0)  # exactly the reference
  assert float(got[2]) == pytest.approx(1.0 - (0.05 / 0.2) ** 2)
  assert float(got[3]) == pytest.approx(1.0 - (0.1 / 0.2) ** 2)
  assert float(got[4]) == pytest.approx(0.0)  # total loss


def test_the_maintenance_reward_never_leaves_the_unit_interval() -> None:
  reference = torch.tensor([0.08, 0.35])
  quality = torch.linspace(-1.0, 2.0, 64).unsqueeze(-1).expand(64, 2)
  got = grasp_maintenance_reward(quality, reference)

  assert got.min() >= 0.0
  assert got.max() <= 1.0


def test_the_reference_is_clipped_into_the_papers_window() -> None:
  """``Q*`` is clipped to ``[0.08, 0.35]``, and both ends do work.

  The floor stops a poorly-initialized grasp from turning the term into an
  absolute threshold -- the thing the paper's "relative to the episode's
  stable reset" wording exists to avoid. The ceiling stops a lucky one from
  making it unreachable.
  """
  low, high = REFERENCE_CLIP
  got = clip_reference(torch.tensor([1e-4, 0.05, 0.2, 0.9]))

  assert float(got[0]) == pytest.approx(low)
  assert float(got[1]) == pytest.approx(low)
  assert float(got[2]) == pytest.approx(0.2)
  assert float(got[3]) == pytest.approx(high)


def test_the_reference_window_is_the_mean_over_the_first_four_control_steps() -> None:
  assert REFERENCE_STEPS == 4


# ---------------------------------------------------------------------------
# Scale
# ---------------------------------------------------------------------------


def test_the_constants_sit_where_the_paper_puts_them() -> None:
  assert MARGIN_EPSILON == pytest.approx(0.005)
  assert POWER == pytest.approx(8.0)
  assert REFERENCE_CLIP == (0.08, 0.35)


def test_a_caged_grasp_does_not_reach_the_papers_measured_quality_by_geometry_alone() -> (
  None
):
  """The check that says the force-saturation factor has to be there at all.

  A cube caged by a palm plus four fingertip contacts has every axis covered
  from both sides, so *geometrically* its margins are all large and ``Q`` lands
  near 0.5. Table III measures ``Q ~ 0.032-0.045``. The ratio is what forces
  ``sigma`` to be a real factor rather than a formality -- and what makes
  ``f_sat`` a quantity to calibrate instead of assume.
  """
  # Palm below pushing up, four fingertips above pushing down and sideways.
  positions = [
    (0.0, 0.0, -RADIUS),
    (RADIUS, 0.0, 0.4 * RADIUS),
    (-RADIUS, 0.0, 0.4 * RADIUS),
    (0.0, RADIUS, 0.4 * RADIUS),
    (0.0, -RADIUS, 0.4 * RADIUS),
  ]
  normals = [
    (0.0, 0.0, 1.0),
    (-1.0, 0.0, -0.4),
    (1.0, 0.0, -0.4),
    (0.0, -1.0, -0.4),
    (0.0, 1.0, -0.4),
  ]
  tangents = [(1.0, 0.0, 0.0)] * 5
  n = len(positions)

  quality, margins, _ = grip_quality(
    torch.tensor([[1e4, 0.0, 0.0]] * n),
    torch.tensor(positions),
    safe_normalize(torch.tensor(normals)),
    torch.tensor(tangents),
    torch.full((1, n), MU),
    torch.zeros(1, 3),
    torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    torch.tensor([RADIUS]),
    found=torch.ones(1, n),
    f_sat=1.0,  # fully saturated: the purely geometric reading
  )

  assert margins.min() > 0.3, "a caged grasp should cover every axis"
  assert float(quality[0]) > 0.3, (
    "geometric-only quality lands far above Table III's 0.032-0.045, which is "
    "why sigma is a factor and f_sat needs calibrating"
  )
  assert float(quality[0]) < 0.8, "and it should not be a perfect score either"


def test_quality_is_bounded_by_the_strongest_margin() -> None:
  """``Q <= 6^(1/8) * max_k m_k``: the mean cannot exceed a scaled maximum."""
  generator = torch.Generator().manual_seed(7)
  margins = torch.rand(32, 6, generator=generator)
  quality = generalized_mean(margins)

  assert (quality <= 6.0 ** (1.0 / POWER) * margins.amax(dim=-1) + 1e-6).all()
  assert (quality >= margins.amin(dim=-1) - 1e-6).all()


def test_the_power_mean_is_below_the_arithmetic_mean() -> None:
  """Sanity on the aggregation direction: a -8 mean is a near-min, not a mean."""
  margins = torch.tensor([[0.1, 0.9, 0.9, 0.9, 0.9, 0.9]])
  quality = generalized_mean(margins)

  assert float(quality[0]) < float(margins.mean())
  assert float(quality[0]) == pytest.approx(
    6.0 ** (1.0 / POWER) * (0.1 + MARGIN_EPSILON) - MARGIN_EPSILON, rel=1e-3
  )


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_object_radius_does_not_divide_by_zero(bad: float) -> None:
  """``s`` comes from ``geom_rbound`` and is 0 for an absent family, not an error."""
  quality, _, _ = grip_quality(
    torch.tensor([[100.0, 0.0, 0.0]]),
    torch.tensor([[0.0, 0.0, RADIUS]]),
    torch.tensor([[0.0, 0.0, -1.0]]),
    torch.tensor([[1.0, 0.0, 0.0]]),
    torch.full((1, 1), MU),
    torch.zeros(1, 3),
    torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    torch.tensor([bad]),
    found=torch.ones(1, 1),
    f_sat=1.0,
  )

  assert torch.isfinite(quality).all()


def test_the_margins_are_expressed_in_the_object_frame() -> None:
  """Rotating the whole scene -- object and contacts together -- changes nothing.

  A 90-degree object rotation with the contacts rotated with it is the same
  grasp, so the score must be identical; a world-frame projection would move
  every number.
  """
  angle = math.pi / 2.0
  quat = torch.tensor([[math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]])

  def rotated(rotate: bool):
    pos = torch.tensor([[0.0, 0.0, RADIUS], [0.0, RADIUS, 0.0]])
    normal = torch.tensor([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    tangent = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    object_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    if rotate:
      rotation = _rotation_matrix(angle)
      pos = pos @ rotation.T
      normal = normal @ rotation.T
      tangent = tangent @ rotation.T
      object_quat = quat
    return grip_quality(
      torch.tensor([[100.0, 0.0, 0.0], [100.0, 0.0, 0.0]]),
      pos,
      normal,
      tangent,
      torch.full((1, 2), MU),
      torch.zeros(1, 3),
      object_quat,
      torch.tensor([RADIUS]),
      found=torch.ones(1, 2),
      f_sat=1.0,
    )

  _, straight, _ = rotated(False)
  _, turned, _ = rotated(True)

  assert torch.allclose(straight, turned, atol=1e-5), (straight, turned)


def _rotation_matrix(angle: float) -> torch.Tensor:
  c, s = math.cos(angle), math.sin(angle)
  return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
