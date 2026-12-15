# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the open-loop diagnostics.

Two of these are the difference between a diagnostic and a comfort: the error
groups are checked against perturbations whose size is known *in the group's own
units* (a millimetre must read as a millimetre, a rotation of 0.01 rad as 0.01),
and AUROC is checked on cases with a textbook answer including ties. A
diagnostic that reports a plausible number in the wrong unit is worse than one
that crashes.

The stratum test pins the one deliberate departure from the upstream version:
the contact channels are compared as booleans only. Comparing the continuous
palm force for equality marks essentially every transition as a switch, which
makes the stratum useless while still looking like a working filter.
"""

from __future__ import annotations

import math

import pytest
import torch

from stella_reorientation.rl.world_model.diagnostics import (
  auroc,
  evaluate_world_model,
  group_errors,
  partial_spearman,
  spearman,
  transition_strata,
)
from stella_reorientation.rl.world_model.networks import WorldModel
from stella_reorientation.rl.world_model.observations import DynamicsLayout
from stella_reorientation.rl.world_model.state import (
  PhysicalState,
  StateLayout,
  integrate,
  pack,
)
from stella_reorientation.rl.world_model.tests.synthetic import (
  random_delta,
  random_state,
)

_JOINTS = 3
_LAYOUT = StateLayout(num_joints=_JOINTS)
_DYNAMICS = DynamicsLayout(state=_LAYOUT, context_dim=5)
_CONTROL = 4
_CONTACT = 8


def _delta(layout, batch, **blocks) -> torch.Tensor:
  """A zero delta with only the named state blocks filled in."""
  delta = torch.zeros(batch, layout.delta_dim)
  for key, value in blocks.items():
    delta[:, getattr(layout, key)] = value
  return delta


def test_an_exact_prediction_has_zero_error_in_every_group():
  state = random_state(_LAYOUT, 5)
  errors = group_errors(_LAYOUT, state, state)
  assert set(errors) == {"q_rad", "qd_rad_s", "p_m", "R_rad", "v_m_s", "omega_rad_s"}
  assert all(float(value.abs().max()) < 1e-6 for value in errors.values())


def test_a_position_error_reads_in_metres():
  state = random_state(_LAYOUT, 4)
  moved = integrate(_LAYOUT, state, _delta(_LAYOUT, 4, obj_pos=torch.full((4, 3), 1e-3)))
  errors = group_errors(_LAYOUT, moved, state)
  assert torch.allclose(errors["p_m"], torch.full((4,), 1e-3), rtol=1e-4)
  assert float(errors["R_rad"].max()) < 1e-6
  assert float(errors["v_m_s"].max()) < 1e-6


def test_an_orientation_error_reads_in_radians():
  state = random_state(_LAYOUT, 4)
  angle = 0.01
  rot = torch.zeros(4, 3)
  rot[:, 0] = angle
  moved = integrate(_LAYOUT, state, _delta(_LAYOUT, 4, delta_obj_rot=rot))
  errors = group_errors(_LAYOUT, moved, state)
  # The rotation group is the *angle*, i.e. the norm of the log -- not an RMS
  # over nine matrix entries, which would be a meaningless fraction of a radian.
  assert torch.allclose(errors["R_rad"], torch.full((4,), angle), rtol=1e-3)
  assert float(errors["p_m"].max()) < 1e-6


def test_a_velocity_error_does_not_leak_into_the_position_group():
  state = random_state(_LAYOUT, 4)
  moved = integrate(
    _LAYOUT, state, _delta(_LAYOUT, 4, delta_obj_lin_vel=torch.full((4, 3), 0.02))
  )
  errors = group_errors(_LAYOUT, moved, state)
  assert torch.allclose(errors["v_m_s"], torch.full((4,), 0.02), rtol=1e-4)
  assert float(errors["p_m"].max()) < 1e-6


def test_auroc_is_exact_on_separable_cases():
  scores = torch.tensor([0.1, 0.2, 0.3, 0.4])
  assert auroc(scores, torch.tensor([0, 0, 1, 1])) == 1.0
  assert auroc(scores, torch.tensor([1, 1, 0, 0])) == 0.0


def test_auroc_scores_a_tie_as_half():
  assert auroc(torch.tensor([0.5, 0.5]), torch.tensor([0, 1])) == 0.5
  assert auroc(torch.zeros(4), torch.tensor([0, 1, 0, 1])) == 0.5


def test_auroc_is_nan_when_a_class_is_absent():
  """A fabricated 0.5 here would silently pass or fail a gate."""
  assert math.isnan(auroc(torch.tensor([0.1, 0.2]), torch.tensor([1, 1])))
  assert math.isnan(auroc(torch.tensor([0.1, 0.2]), torch.tensor([0, 0])))


def test_auroc_honours_the_mask_and_drops_non_finite_scores():
  scores = torch.tensor([0.1, 0.2, 0.9, 0.8])
  labels = torch.tensor([0, 0, 1, 1])
  # Keeping only the negatives leaves no curve to integrate.
  assert math.isnan(auroc(scores, labels, mask=torch.tensor([1, 1, 0, 0])))
  assert auroc(scores, labels) == 1.0
  scores[0] = float("nan")
  assert auroc(scores, labels) == 1.0


def test_spearman_ranks_rather_than_fits():
  """A monotone but badly scaled prediction comes out perfect.

  This is the whole reason the return-ranking gate uses ranks: an imagined
  return that is uniformly compressed or expanded still points the actor the
  same way, and a Pearson coefficient would report that as a modelling failure
  while passing a model whose scale is right and whose ordering is not.
  """
  real = torch.arange(8.0)
  stretched = torch.exp(real)
  assert spearman(real, stretched) == 1.0
  pearson = torch.corrcoef(torch.stack((real, stretched)))[0, 1]
  assert float(pearson) < 0.95, "the transform is too gentle to tell them apart"


def test_spearman_averages_ties():
  """Tied windows share their mean rank instead of being ordered arbitrarily.

  A return that saturates -- a grasp that never moves pays the same reward every
  step -- produces long runs of identical values, and breaking the tie by index
  would manufacture an ordering out of nothing. Worked by hand:
  ranks ``[1.5, 1.5, 3]`` against ``[3, 1.5, 1.5]`` give ``-0.5``.
  """
  value = spearman(torch.tensor([1.0, 1.0, 2.0]), torch.tensor([2.0, 1.0, 1.0]))
  assert value == pytest.approx(-0.5)


def test_spearman_is_nan_when_there_is_nothing_to_rank():
  """A constant side has no ordering, and 0.0 would read as "chance"."""
  assert math.isnan(spearman(torch.zeros(5), torch.arange(5.0)))
  assert math.isnan(spearman(torch.zeros(1), torch.zeros(1)))


def test_spearman_honours_the_mask_and_drops_non_finite_rows():
  a = torch.tensor([3.0, 2.0, 1.0, 0.0])
  b = torch.tensor([3.0, 2.0, 1.0, float("nan")])
  assert spearman(a, b) == 1.0
  # Keeping only the first row leaves one pair, which is not a correlation.
  assert math.isnan(spearman(a, b, mask=torch.tensor([1, 0, 0, 0])))


def test_partial_spearman_drops_the_part_the_control_already_orders():
  """Two returns that agree only on where they started still score high plainly.

  ``control`` stands in for the "nothing changes" arm: it is monotone in the
  starting state, and over eight steps that is most of the return. The plain
  coefficient is near one; what is left after removing it is two independent
  noises, which is the honest measure of what the dynamics explained.
  """
  generator = torch.Generator().manual_seed(0)
  control = torch.arange(400.0)
  a = control + torch.randn(400, generator=generator)
  b = control + torch.randn(400, generator=generator)
  assert spearman(a, b) > 0.95
  assert abs(partial_spearman(a, b, control)) < 0.15


def test_partial_spearman_still_reads_two_series_that_agree_after_the_control():
  generator = torch.Generator().manual_seed(1)
  control = torch.arange(400.0)
  a = control + torch.randn(400, generator=generator)
  assert partial_spearman(a, a.clone(), control) == 1.0


def test_partial_spearman_is_nan_when_the_control_is_all_there_is():
  """A side that is a function of the control has no ordering of its own left.

  That is an answer, not a measurement failure: "this return was entirely
  explained by the starting state" is exactly what the caller wanted to know.
  """
  generator = torch.Generator().manual_seed(2)
  control = torch.arange(50.0)
  noisy = control + torch.randn(50, generator=generator)
  assert math.isnan(partial_spearman(control, noisy, control))
  # Fewer than three rows, or no control variance, leaves nothing to regress on.
  assert math.isnan(partial_spearman(torch.arange(2.0), torch.arange(2.0), torch.arange(2.0)))
  assert math.isnan(partial_spearman(noisy, noisy, torch.zeros(50)))


def _still_state(joint_vel: torch.Tensor | None = None) -> torch.Tensor:
  """One state with zero object motion; only the joint velocity can move."""
  return pack(
    _LAYOUT,
    PhysicalState(
      joint_pos=torch.zeros(1, _JOINTS),
      joint_vel=torch.zeros(1, _JOINTS)
      if joint_vel is None
      else joint_vel,
      obj_pos=torch.zeros(1, 3),
      obj_rot=torch.eye(3).expand(1, 3, 3),
      obj_lin_vel=torch.zeros(1, 3),
      obj_ang_vel=torch.zeros(1, 3),
    ),
  )


def test_strata_split_still_from_moving():
  contact = torch.zeros(1, _CONTACT)
  strata = transition_strata(_LAYOUT, _still_state(), contact, contact)
  assert bool(strata[0, 0]) and not bool(strata[0, 1])

  moving = _still_state(torch.full((1, _JOINTS), 0.1))
  strata = transition_strata(_LAYOUT, moving, contact, contact)
  assert bool(strata[0, 1]) and not bool(strata[0, 0])


def test_a_contact_switch_ignores_the_continuous_force_channel():
  still = _still_state()
  before = torch.zeros(1, _CONTACT)
  after = before.clone()
  after[:, 0] = 1.0
  assert bool(transition_strata(_LAYOUT, still, after, before)[0, 2])
  # Only the force channel changed: no switch.
  force_only = before.clone()
  force_only[:, -1] = 0.7
  assert not bool(transition_strata(_LAYOUT, still, force_only, before)[0, 2])


def test_near_failure_comes_from_either_the_drop_or_the_counter():
  state = random_state(_LAYOUT, 1)
  contact = torch.zeros(1, _CONTACT)
  drop = torch.tensor([True])
  assert bool(transition_strata(_LAYOUT, state, contact, contact, drop=drop)[0, 3])
  cage = torch.tensor([[5.0]])
  assert bool(
    transition_strata(
      _LAYOUT, state, contact, contact, cage=cage, max_outside_steps=10
    )[0, 3]
  )
  assert not bool(
    transition_strata(
      _LAYOUT,
      state,
      contact,
      contact,
      cage=torch.tensor([[4.0]]),
      max_outside_steps=10,
    )[0, 3]
  )


def _perfect_batch(batch=4, window=4, seed=0):
  """A batch the zero-initialised model reproduces exactly."""
  generator = torch.Generator().manual_seed(seed)
  context = torch.zeros(batch, 5)
  state = random_state(_LAYOUT, batch, generator)
  states, targets, pushes = [state], [], []
  for _ in range(window):
    targets.append(states[-1])
    push = random_delta(_LAYOUT, batch, generator)
    pushes.append(push)
    states.append(integrate(_LAYOUT, states[-1], push))
  data = {
    "x": torch.stack(states[:window], 1),
    "x1": torch.stack(targets, 1),
    "push": torch.stack(pushes, 1),
    "u": torch.randn(batch, window, _CONTROL, generator=generator),
    "aux": torch.zeros(batch, window, 9),
    "contact": torch.zeros(batch, window, _CONTACT),
    "mask": torch.ones(batch, window),
    "env": torch.zeros(batch, dtype=torch.long),
  }
  return data, context


def test_a_perfect_model_reports_zero_error_at_every_horizon():
  data, context = _perfect_batch()
  model = WorldModel(_DYNAMICS, _CONTROL, _CONTACT, hidden=(8,), amp=False)
  report = evaluate_world_model(model, data, context, horizons=(1, 2, 4))
  for h in (1, 2, 4):
    assert report[f"diag/h{h}/all/p_m/median"] < 1e-6
    assert report[f"diag/h{h}/all/R_rad/median"] < 1e-6
    assert report[f"diag/h{h}/all/count"] == 4.0


def test_a_masked_out_horizon_is_not_reported_as_zero():
  data, context = _perfect_batch()
  data["mask"][:, -1] = 0.0
  model = WorldModel(_DYNAMICS, _CONTROL, _CONTACT, hidden=(8,), amp=False)
  report = evaluate_world_model(model, data, context, horizons=(1, 4))
  assert report["diag/h4/all/count"] == 0.0
  assert "diag/h4/all/p_m/median" not in report
  assert "diag/h1/all/p_m/median" in report


def test_a_horizon_beyond_the_batch_is_skipped_rather_than_raising():
  data, context = _perfect_batch(window=2)
  model = WorldModel(_DYNAMICS, _CONTROL, _CONTACT, hidden=(8,), amp=False)
  report = evaluate_world_model(model, data, context, horizons=(1, 4))
  assert "diag/h4/all/count" not in report
  assert "diag/h1/all/count" in report


def test_strata_are_reported_as_separate_categories():
  data, context = _perfect_batch()
  strata = torch.zeros(4, 4, 4, dtype=torch.bool)
  strata[:, 0, 1] = True  # every window starts by moving
  model = WorldModel(_DYNAMICS, _CONTROL, _CONTACT, hidden=(8,), amp=False)
  report = evaluate_world_model(model, data, context, horizons=(1,), strata=strata)
  assert report["diag/h1/moving/count"] == 4.0
  assert report["diag/h1/stationary/count"] == 0.0
  assert "diag/h1/stationary/p_m/median" not in report


def test_the_stratum_can_label_the_step_being_predicted_instead_of_the_rollout():
  """``any`` over eight steps marks nearly every window; ``last`` does not."""
  data, context = _perfect_batch(window=4)
  strata = torch.zeros(4, 4, 4, dtype=torch.bool)
  strata[:, 0, 1] = True  # only the first transition is "moving"
  model = WorldModel(_DYNAMICS, _CONTROL, _CONTACT, hidden=(8,), amp=False)
  rollout = evaluate_world_model(
    model, data, context, horizons=(1, 4), strata=strata, strata_reduce="any"
  )
  step = evaluate_world_model(
    model, data, context, horizons=(1, 4), strata=strata, strata_reduce="last"
  )
  assert rollout["diag/h4/moving/count"] == 4.0
  assert step["diag/h4/moving/count"] == 0.0
  # At h=1 the two agree: the last step of a one-step rollout is the first one.
  assert step["diag/h1/moving/count"] == 4.0

  with pytest.raises(ValueError, match="expected 'any' or 'last'"):
    evaluate_world_model(model, data, context, strata=strata, strata_reduce="first")
