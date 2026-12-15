# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The overspeed branch of ``SpinRateReward``.

Without it the reward saturates at +1 and every rate above the curriculum target
is worth exactly the same, so the target is a floor rather than a setpoint --
measured, the released policies run at 2.26/2.77 rad/s against a 2.0 endpoint.
The ``_slow`` variants need the configured speed to actually bind.

Two things are pinned here, and the second was a live bug:

1. ``overspeed_slope=0`` must reproduce the old ``clamp(-1, 1)`` bit-for-bit,
   because the shipped +Y/+Z checkpoints are evaluated through this same term.
2. The penalty is measured against a FIXED reference, not the moving curriculum
   target. Against the target it ratchets: 19 iterations into a +Y_slow pilot the
   policy turned 0.88 rad/s while the target was still at its 0.3 floor, the
   ratio saturated, and ``spin_rate`` sat at -3.2 -- the largest term in the set,
   and negative. The task reward was punishing rotation.

Exercises ``rate_reward`` directly against a stubbed instance -- no env, no GPU.
"""

from __future__ import annotations

import pytest
import torch

from stella_reorientation.tasks.tip_spin.mdp.rewards import SpinRateReward


def _curve(slope: float, reference: float = float("inf")):
  """A bare instance carrying only the fields ``rate_reward`` reads.

  ``__init__`` resolves scene entities and the palm body, none of which exists
  here, and the curve under test depends on nothing else.
  """
  term = SpinRateReward.__new__(SpinRateReward)
  term._overspeed_slope = slope
  term._overspeed_reference = reference
  return term


_RATES = torch.tensor([-3.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])


def test_zero_slope_is_bit_identical_to_clamp():
  """The default must not perturb the released policies' reward by one ULP."""
  torch.testing.assert_close(
    _curve(0.0).rate_reward(_RATES, 1.0), _RATES.clamp(-1.0, 1.0), rtol=0, atol=0
  )


def test_zero_slope_identical_on_random_input():
  rates = torch.randn(1024) * 3.0
  for target in (0.3, 1.0, 2.0):
    torch.testing.assert_close(
      _curve(0.0).rate_reward(rates, target),
      (rates / target).clamp(-1.0, 1.0),
      rtol=0,
      atol=0,
    )


@pytest.mark.parametrize(
  "rate,expected",
  [
    (0.0, 0.0),
    (0.9, 0.5),
    (1.8, 1.0),  # at the cap: full reward, so the slope costs nothing to reach it
    (2.7, 0.5),  # 1.5x cap -> 0.5 charged
    (3.6, 0.0),  # 2x cap earns nothing
    (5.4, -1.0),  # and is clamped at the floor beyond that
  ],
)
def test_slope_one_curve_at_the_reference(rate, expected):
  """Target == reference, the steady state once the curriculum has topped out."""
  got = _curve(1.0, reference=1.8).rate_reward(torch.tensor([rate]), 1.8)
  assert float(got) == pytest.approx(expected, abs=1e-6)


def test_penalty_does_not_track_the_curriculum_target():
  """The regression this parameter exists for.

  Reproduces the observed pilot state: 0.88 rad/s achieved, curriculum target
  still at its 0.3 floor, cap at the 1.8 endpoint. The rate is below the cap, so
  the policy must collect FULL reward -- not the -1 it was getting when the
  penalty was normalized by the target.
  """
  got = _curve(1.0, reference=1.8).rate_reward(torch.tensor([0.88]), 0.3)
  assert float(got) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("target", [0.3, 0.6, 1.0, 1.5, 1.8])
def test_reward_is_never_negative_below_the_cap(target):
  """Rotating in the commanded direction, under the cap, must never be punished.

  This is the invariant the ratcheting bug broke, stated independently of any
  particular curriculum rung.
  """
  rates = torch.linspace(0.0, 1.8, 64)
  assert bool((_curve(1.0, reference=1.8).rate_reward(rates, target) >= 0.0).all())


def test_penalty_is_symmetric_in_direction():
  """Turning fast the wrong way is no less of a hardware problem.

  It already scores -1 from the progress term; the point is that the cap does not
  become a loophole for reverse spin.
  """
  curve = _curve(1.0, reference=1.8)
  fast_wrong_way = float(curve.rate_reward(torch.tensor([-3.6]), 1.8))
  assert fast_wrong_way == pytest.approx(-1.0)


def test_slope_leaves_the_below_cap_region_untouched():
  """Overspeed must be the ONLY thing that changes.

  If the slope also altered rewards below the cap it would be a reshaping of the
  whole task rather than a speed limit.
  """
  below = torch.tensor([-1.8, -0.9, 0.0, 0.9, 1.8])
  torch.testing.assert_close(
    _curve(1.0, reference=1.8).rate_reward(below, 1.8),
    (below / 1.8).clamp(-1.0, 1.0),
    rtol=0,
    atol=1e-7,
  )


def test_reward_is_monotonically_decreasing_past_the_cap():
  over = torch.linspace(1.8, 4.5, 32)
  vals = _curve(1.0, reference=1.8).rate_reward(over, 1.8)
  assert bool((vals[1:] <= vals[:-1] + 1e-7).all())


def test_reward_never_below_minus_one():
  """The floor keeps a single wild step from swamping the whole reward sum."""
  curve = _curve(4.0, reference=1.8)
  assert float(curve.rate_reward(torch.tensor([50.0]), 1.8)) == pytest.approx(-1.0)


def _stub_env():
  class _Env:
    def __getattr__(self, name):
      raise AssertionError(f"validation must precede scene access (got {name})")

  return _Env()


def test_negative_slope_rejected():
  """A negative slope would PAY for overspeed -- a typo that trains the opposite."""

  class _Cfg:
    weight = 60.0
    params = {"overspeed_slope": -1.0}

  with pytest.raises(ValueError, match="overspeed_slope"):
    SpinRateReward(_Cfg(), _stub_env())


def test_slope_without_a_reference_rejected():
  """Silently falling back to an infinite cap would disable the limit entirely,
  and the run would look configured while behaving like the fast task."""

  class _Cfg:
    weight = 60.0
    params = {"overspeed_slope": 1.0}

  with pytest.raises(ValueError, match="overspeed_reference"):
    SpinRateReward(_Cfg(), _stub_env())
