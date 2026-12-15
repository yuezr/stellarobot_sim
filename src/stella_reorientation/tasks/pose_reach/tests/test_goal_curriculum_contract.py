# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for :class:`AdaptiveGoalCurriculum` (POISE Sec. IV-C).

What is actually at stake here, and why each assertion exists:

  * **The frontier probe.** The bump decision reads the success rate of the
    ``BUCKET_AT_LIMIT`` bucket and nothing else. Reading the whole range instead
    would let goals drawn well inside the frontier pay for a bump, and the
    curriculum would saturate immediately while reporting a healthy rate.
  * **Per-object progress.** "每个物体维护独立的课程进度" -- one family
    advancing must not drag another along. A single shared scalar would pass
    every aggregate test in this file and still be the wrong curriculum.
  * **Scalars out.** ``CurriculumManager.reset`` calls ``.item()`` on every value
    the term returns; a ``(NUM_SHAPES,)`` limit returned "for convenience" raises
    at the first episode boundary of a multi-hour run.
  * **The play-mode fallback.** ``cfg.curriculum.clear()`` is what play and eval
    do, so the limit reader has to degrade to the full range rather than fail.
  * **The pace.** A decision costs ``stage_window_steps`` control steps. This is
    the one that failed in production: see :class:`TestWindowPace`.
  * **The window a process starts with.** It is not evidence about the policy
    being trained, and gating a rung on it made every restart buy one. See
    :class:`TestTheWarmupWindow`.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  NUM_SHAPES,
  SHAPE_NAMES,
  TRAINED_CUBE_FAMILY,
  index_of,
  shape_ids_for,
)
from stella_reorientation.tasks.pose_reach.mdp.curriculums import (
  CURRICULUM_STATE_VERSION,
  DEFAULT_ROT_LIMIT_START_DEG,
  DEFAULT_TRANS_LIMIT_START_MM,
  DEFAULT_WARMUP_WINDOWS,
  GOAL_CURRICULUM_TERM,
  AdaptiveGoalCurriculum,
  find_goal_curriculum,
  get_goal_limits,
)
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  AXES,
  BUCKET_AT_LIMIT,
  BUCKET_EXPOSED,
  NUM_BUCKETS,
  ROT_LIMIT_MAX_RAD,
  ROT_LIMIT_START_RAD,
  ROT_LIMIT_STEP_RAD,
  TRANS_LIMIT_MAX_M,
  TRANS_LIMIT_START_M,
  TRANS_LIMIT_STEP_M,
)

_OTHER_FAMILY = "cyl_42"


class _FakeCommand:
  """Stands in for the pose_reach command term's bucket counters."""

  def __init__(self, num_envs: int, device: str = "cpu") -> None:
    self.num_envs = num_envs
    for axis in AXES:
      for kind in ("attempts", "successes"):
        setattr(
          self,
          f"{axis}_bucket_{kind}",
          torch.zeros((NUM_BUCKETS, num_envs), device=device),
        )

  def set_boundary(self, axis: str, attempts: float, successes: float) -> None:
    """Write the at-limit bucket for every env."""
    getattr(self, f"{axis}_bucket_attempts")[BUCKET_AT_LIMIT] = attempts
    getattr(self, f"{axis}_bucket_successes")[BUCKET_AT_LIMIT] = successes

  def set_boundary_per_env(
    self, axis: str, attempts: torch.Tensor, successes: torch.Tensor
  ) -> None:
    getattr(self, f"{axis}_bucket_attempts")[BUCKET_AT_LIMIT] = attempts
    getattr(self, f"{axis}_bucket_successes")[BUCKET_AT_LIMIT] = successes


def _make_env(
  num_envs: int = 9,
  families: tuple[str, ...] = (TRAINED_CUBE_FAMILY,),
  device: str = "cpu",
) -> tuple[SimpleNamespace, _FakeCommand]:
  command = _FakeCommand(num_envs, device)
  env = SimpleNamespace(
    num_envs=num_envs,
    device=device,
    active_shape_ids=shape_ids_for(num_envs, families),
    command_manager=SimpleNamespace(get_term=lambda _name: command),
    curriculum_manager=SimpleNamespace(),
    # The decision window is a *duration* (``stage_window_steps`` control steps),
    # so the fake has to carry a clock. ``_run`` advances it once per compute,
    # which is the real cadence: a compute happens on every control step.
    common_step_counter=0,
  )
  return env, command


#: The fake command hands every env the same counters, so one compute carries
#: ``num_envs * attempts`` at-limit samples -- 900 by default, against the
#: ~10 a real compute carries. These tests are about the *rule*, not the pace, so
#: they close a window every compute; the pace has its own test
#: (``TestWindowPace``) which drives the real unit.
#:
#: ``warmup_windows: 0`` for the same reason, one level up: a real process throws
#: away the window that opens with it (``TestTheWarmupWindow``, and the shipped 1
#: is pinned by ``test_the_builder_publishes_both_params``). Leaving it on here
#: would make every rule test below spend its one and only window on the warm-up
#: and assert nothing.
ONE_STEP_WINDOW = {"stage_window_steps": 1, "warmup_windows": 0}


def _make_term(env, **params) -> AdaptiveGoalCurriculum:
  return AdaptiveGoalCurriculum(
    SimpleNamespace(params={**ONE_STEP_WINDOW, **params}), env
  )


def _run(term, env, steps: int = 1) -> dict[str, float]:
  """Drive ``steps`` computes, advancing the fake's clock with each one."""
  log: dict[str, float] = {}
  for _ in range(steps):
    env.common_step_counter += 1
    log = term(env)
  return log


_CUBE = index_of(TRAINED_CUBE_FAMILY)


def _cube_limit(term: AdaptiveGoalCurriculum, axis: str) -> float:
  """The trained family's limit on ``axis``, in radians or metres.

  Per-*family*, not per-tensor: with the K=1 scene the other eight families are
  absent and stay at their starting limits for the whole run, so a whole-tensor
  comparison asserts something the curriculum never promised.
  """
  tensor = term.rot_limit if axis == "rot" else term.trans_limit
  return float(tensor[_CUBE])


def _at_start(term: AdaptiveGoalCurriculum, axis: str) -> bool:
  start = ROT_LIMIT_START_RAD if axis == "rot" else TRANS_LIMIT_START_M
  return math.isclose(_cube_limit(term, axis), start, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# Starting state and the schedule
# ---------------------------------------------------------------------------


class TestStartingState:
  def test_starts_at_the_papers_starting_limits(self) -> None:
    """POISE Sec. IV-C, line 121: 5 deg and 10 mm.

    Pinned as literals rather than compared to the constants, so that a reader can
    see the paper's numbers in the test and a silent edit to the constants fails
    here. They were 15 deg / 20 mm -- the paper's values after one 10 deg / 10 mm
    bump -- from 2026-09-21 until the deviation was retired; ``goal_sampling``
    carries its three premises and why S1 deleted all of them.
    """
    env, _ = _make_env()
    term = _make_term(env)
    assert torch.allclose(term.rot_limit, torch.full((NUM_SHAPES,), ROT_LIMIT_START_RAD))
    assert torch.allclose(
      term.trans_limit, torch.full((NUM_SHAPES,), TRANS_LIMIT_START_M)
    )
    assert math.isclose(math.degrees(ROT_LIMIT_START_RAD), 5.0, abs_tol=1e-9)
    assert math.isclose(TRANS_LIMIT_START_M * 1e3, 10.0, abs_tol=1e-9)

  def test_the_shipped_start_takes_the_degenerate_branch(self) -> None:
    """``START <= STEP`` on *both* axes, and that is the paper's ratio.

    The narrow band is ``[L - STEP, L]`` and the exposed band is ``[0, L - STEP]``;
    at ``L <= STEP`` the exposed range is empty, its 0.3 share folds into the band,
    and the stage is ``0.9 * U[0, L] + 0.1 * L``. The at-limit probe -- the sample
    the entire curriculum advances on -- is still exactly ``L``, which is what
    keeps the branch legible: stage 1 reports the same quantity as every other
    stage, it just reports it on goals that are trivially satisfiable.

    ``amplitude_buckets`` has to keep handling the branch for every later stage
    regardless; this pins that the shipped *first* stage is the one that takes it.
    """
    assert ROT_LIMIT_START_RAD <= ROT_LIMIT_STEP_RAD
    assert TRANS_LIMIT_START_M <= TRANS_LIMIT_STEP_M

  def test_the_maxima_and_steps_match_the_paper(self) -> None:
    """The starts, the steps and the translation range are POISE Sec. IV-C.

    The **rotation maximum is not, and is not meant to be**: it is 80 deg since
    2026-10-12 (user-set), where the paper's is 180. The ladder stalls near 85 deg
    on the hammer -- the last rungs cost days of wall clock each -- so the cap
    states the task's range (0-80) rather than the paper's. Everything else in
    this test is the paper's number, and the two deviations recorded above are
    still retired.
    """
    assert math.isclose(math.degrees(ROT_LIMIT_MAX_RAD), 80.0, abs_tol=1e-9)
    assert math.isclose(math.degrees(ROT_LIMIT_STEP_RAD), 10.0, abs_tol=1e-9)
    assert math.isclose(TRANS_LIMIT_MAX_M * 1e3, 30.0, abs_tol=1e-9)
    assert math.isclose(TRANS_LIMIT_STEP_M * 1e3, 10.0, abs_tol=1e-9)

  def test_a_fresh_stage_is_not_assumed_mastered(self) -> None:
    """Seeding the rate at the 0.4 trigger instead of 0 would bump every family
    on the very first compute, before a single goal had been attempted."""
    env, command = _make_env()
    term = _make_term(env)
    command.set_boundary("rot", attempts=0.0, successes=0.0)
    _run(term, env, steps=5)
    assert torch.allclose(term.rot_limit, torch.full((NUM_SHAPES,), ROT_LIMIT_START_RAD))


# ---------------------------------------------------------------------------
# The bump rule
# ---------------------------------------------------------------------------


class TestBumpRule:
  def test_below_threshold_never_bumps(self) -> None:
    env, command = _make_env()
    term = _make_term(env)
    command.set_boundary("rot", attempts=100.0, successes=30.0)  # rate 0.30
    command.set_boundary("trans", attempts=100.0, successes=39.0)  # rate 0.39
    _run(term, env, steps=50)
    assert _at_start(term, "rot")
    assert _at_start(term, "trans")

  def test_at_threshold_bumps_by_exactly_one_step(self) -> None:
    """One closed window buys exactly one ``ROT_LIMIT_STEP_RAD`` -- never two.

    The step is the ladder's granularity: a policy that is ready for 15 deg is
    not thereby ready for 25, and a rule that jumped would hide which stage the
    frontier actually stopped at.
    """
    env, command = _make_env()
    term = _make_term(env, stage_window_steps=3)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    command.set_boundary("trans", attempts=100.0, successes=0.0)
    log = _run(term, env, steps=3)  # the window closes on the third compute
    assert log["rot_bumped"] == 1.0
    assert math.isclose(
      _cube_limit(term, "rot"), ROT_LIMIT_START_RAD + ROT_LIMIT_STEP_RAD, rel_tol=1e-6
    )
    # The axes are judged separately -- the paper grows "the rotation OR the
    # translation limit", so a mastered rotation must not move translation.
    assert _at_start(term, "trans")

  def test_only_the_at_limit_bucket_counts(self) -> None:
    """Successes in the already-exposed bucket are inside the frontier and must
    not buy a bump -- this is the difference between a frontier and a moving
    average."""
    env, command = _make_env()
    term = _make_term(env)
    for axis in AXES:
      getattr(command, f"{axis}_bucket_attempts")[BUCKET_EXPOSED] = 100.0
      getattr(command, f"{axis}_bucket_successes")[BUCKET_EXPOSED] = 100.0
    _run(term, env, steps=50)
    assert _at_start(term, "rot")
    assert _at_start(term, "trans")

  def test_too_few_samples_leaves_the_rate_alone(self) -> None:
    """A handful of lucky boundary goals is not a mastered frontier.

    The count is summed over the family's envs, which is the right unit: nine
    envs holding the same object are nine samples of the same frontier.
    """
    env, command = _make_env(num_envs=9)  # 9 envs x 1 = 9 samples < 10
    term = _make_term(env, min_boundary_samples=10)
    command.set_boundary("rot", attempts=1.0, successes=1.0)
    _run(term, env, steps=50)
    assert torch.allclose(term.rot_limit, torch.full((NUM_SHAPES,), ROT_LIMIT_START_RAD))

    # ... and one more sample per env is enough to be heard, so the guard is a
    # threshold and not an off switch.
    command.set_boundary("rot", attempts=2.0, successes=2.0)
    _run(term, env, steps=3)
    assert _cube_limit(term, "rot") > ROT_LIMIT_START_RAD

  def test_a_sustained_perfect_rate_climbs_to_the_cap_and_stops(self) -> None:
    env, command = _make_env()
    term = _make_term(env)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    command.set_boundary("trans", attempts=100.0, successes=100.0)
    log = _run(term, env, steps=300)
    assert math.isclose(_cube_limit(term, "rot"), ROT_LIMIT_MAX_RAD, rel_tol=1e-6)
    assert math.isclose(_cube_limit(term, "trans"), TRANS_LIMIT_MAX_M, rel_tol=1e-6)
    # The cap holds: another hundred episodes of perfection move nothing.
    _run(term, env, steps=100)
    assert math.isclose(_cube_limit(term, "rot"), ROT_LIMIT_MAX_RAD, rel_tol=1e-6)
    assert log["rot_maxed"] == 1.0
    assert log["trans_maxed"] == 1.0

  def test_a_bump_has_to_be_re_earned(self) -> None:
    """After a bump the stage is harder, so the evidence that bought it must not
    buy the next one as well.

    The re-earning is the window itself: judging closes it, so the *next*
    decision needs a full window accumulated after the judgement. Here the window
    is 3 computes, so a bump on the third is followed by two computes that cannot
    bump however perfect the counters look, and the third can.
    """
    env, command = _make_env()
    term = _make_term(env, stage_window_steps=3)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    index = index_of(TRAINED_CUBE_FAMILY)

    log = _run(term, env, steps=3)
    assert log["rot_bumped"] == 1.0, "the first window did not bump"
    after_first = float(term.rot_limit[index])

    log = _run(term, env, steps=2)
    assert float(term.rot_limit[index]) == after_first, "a second bump came for free"
    assert log["rot_window_progress"] == pytest.approx(2 / 3)

    _run(term, env, steps=1)
    assert float(term.rot_limit[index]) > after_first, "the next window never opened"


class TestWindowPace:
  """The window is the pace: a rung costs at least ``stage_window_steps``.

  This is the invariant the collapsed run violated. ``PoseReach_GoalExpiry2``
  climbed 5 -> 180 deg in 20 iterations because the rate was an EMA that moved on
  every control step, judged over the ~10 envs that happened to finish that step:
  a rung cost ~44 control steps, against a policy whose own timescale is ~1e5.
  The policy followed the first nine rungs and then fell behind, and because
  ``bumped`` only ever grows the task stayed pinned at 180 deg -- where
  ``r^R = exp(-e_R / 30 deg)`` has 0.8 % of its range left and no gradient to
  learn the rotation with.

  The assertions below are the two halves of the fix: a bump cannot come faster
  than the window, and the window does not fill faster when each step carries
  more evidence.
  """

  def test_a_rung_costs_a_full_window_of_control_steps(self) -> None:
    env, command = _make_env()
    term = _make_term(env, stage_window_steps=40)
    command.set_boundary("rot", attempts=100.0, successes=100.0)  # a perfect rate

    log = _run(term, env, steps=39)
    assert _at_start(term, "rot"), "a rung came before the window had closed"
    assert log["rot_window_progress"] == pytest.approx(39 / 40)

    log = _run(term, env, steps=1)
    assert log["rot_bumped"] == 1.0
    assert _cube_limit(term, "rot") == pytest.approx(
      ROT_LIMIT_START_RAD + ROT_LIMIT_STEP_RAD
    )
    assert log["rot_window_progress"] == pytest.approx(0.0), (
      "the window did not restart"
    )

  def test_the_window_is_measured_in_steps_and_not_in_samples(self) -> None:
    """Ten times the evidence per step must not buy ten rungs.

    Counting samples would make the ladder move faster purely because the scene
    got bigger or the goals churned faster -- the same coupling that let it
    outrun the policy. Counting control steps makes the pace a property of the
    task rather than of the hardware budget.
    """
    env, command = _make_env()
    term = _make_term(env, stage_window_steps=10)
    command.set_boundary("rot", attempts=1000.0, successes=1000.0)  # 9000 samples/step

    _run(term, env, steps=10)
    assert _cube_limit(term, "rot") == pytest.approx(
      ROT_LIMIT_START_RAD + ROT_LIMIT_STEP_RAD
    ), "one window bought more than one rung"

  def test_the_first_decision_waits_for_the_window(self) -> None:
    """There is no fast path for a mastered stage.

    The rate is 1.0 from the very first compute and the ladder still waits. Those
    early rungs are exactly what a per-control-step EMA gave away for free.
    """
    env, command = _make_env()
    term = _make_term(env, stage_window_steps=40)
    command.set_boundary("rot", attempts=100.0, successes=100.0)

    log = _run(term, env, steps=39)
    assert _at_start(term, "rot")
    assert log["rot_bumped"] == 0.0
    assert log["rot_judged"] == 0.0, "no decision was made yet"
    assert log["rot_rate_mean"] == pytest.approx(1.0), (
      "the rate being accumulated has to be readable while the window fills, or "
      "'the ladder is not moving' has no answer in the log"
    )

  def test_a_window_that_closes_with_no_evidence_is_consumed_not_rejudged(self) -> None:
    """A starved window is not a rate of zero -- but it is not mastery either."""
    env, command = _make_env(num_envs=9)
    term = _make_term(env, stage_window_steps=1, min_boundary_samples=10)
    command.set_boundary("rot", attempts=1.0, successes=1.0)  # 9 samples < 10

    log = _run(term, env, steps=1)
    assert log["rot_judged"] == 1.0, "the window closed"
    assert log["rot_has_evidence"] == 0.0, "9 samples is not evidence"
    assert log["rot_judged_rate"] == 0.0
    assert _at_start(term, "rot")

  def test_a_judged_window_restarts_empty(self) -> None:
    env, command = _make_env()
    term = _make_term(env, stage_window_steps=4)
    command.set_boundary("rot", attempts=100.0, successes=100.0)

    _run(term, env, steps=4)
    log = _run(term, env, steps=1)
    assert log["rot_window_attempts"] == pytest.approx(900.0), (
      "the closed window's samples were still in the next one"
    )


# ---------------------------------------------------------------------------
# The window a process starts with
# ---------------------------------------------------------------------------


class TestTheWarmupWindow:
  """The window that opens *with* the process is measured and then thrown away.

  This is the second production failure, and it is the mirror image of the one
  :class:`TestWindowPace` guards. There, the ladder moved too fast because the
  window was too short; here it moved on evidence that was not about the policy.

  Measured on the run that was resumed twice (2026-10-04 21:47 -> 10-06 21:20,
  ``logs/rsl_rl/gaiapro_pose_reach``), window by window: in each segment the only
  window that ever cleared the 0.40 gate was the first one after the process
  started. Segment one: 0.4835 over 10554 at-limit samples, buying 85 -> 95 deg,
  against a maximum of 0.2085 over the other 26 windows. Segment two: 0.4164 over
  9870 samples, buying 95 -> 105 deg, against 0.1679 over the other 74. At ~1e4
  samples a window the standard error of a rate is ~0.004, so this is not a
  fluctuation -- it made every restart hand the policy a rung it had not earned,
  and the run then trained at 105 deg with a measured steady-state rate of 0.15.

  The mechanism is unidentified (the likeliest candidate: a process starts from a
  synchronized all-envs reset, so every env's first goal is attempted from a
  freshly placed object, while a steady-state window is filled by envs at every
  point of the episode). The tests below pin the *rule* that does not depend on
  the answer: the window is measured, published, and not judged -- and the one
  after it is.
  """

  WINDOW = 40

  def _term_with_warmup(self, env, warmup: int = 1):
    return _make_term(
      env, stage_window_steps=self.WINDOW, warmup_windows=warmup
    )

  def test_the_first_window_is_discarded_and_the_second_one_counts(self) -> None:
    env, command = _make_env()
    term = self._term_with_warmup(env)
    command.set_boundary("rot", attempts=100.0, successes=100.0)  # a perfect rate

    # The window that opens with the process: a full window of perfect evidence,
    # and the ladder does not move.
    log = _run(term, env, steps=self.WINDOW)
    assert log["rot_warmup"] == 1.0, "the first window was judged"
    assert log["rot_judged"] == 0.0
    assert log["rot_bumped"] == 0.0
    assert _at_start(term, "rot")

    # The evidence is published on the way out, not swallowed: this reading is
    # the anomaly the rule exists for, and it is the number to watch on a restart.
    assert log["rot_rate_mean"] == pytest.approx(1.0)
    assert log["rot_has_evidence"] == 1.0, (
      "the window did hold evidence; the point is that it was not judged"
    )
    assert log["rot_window_attempts"] == pytest.approx(0.0), (
      "the discarded window did not close: the one after it starts empty"
    )

    # The next window is a full window of its own, and it counts.
    log = _run(term, env, steps=self.WINDOW)
    assert log["rot_warmup"] == 0.0
    assert log["rot_judged"] == 1.0
    assert log["rot_bumped"] == 1.0
    assert _cube_limit(term, "rot") == pytest.approx(
      ROT_LIMIT_START_RAD + ROT_LIMIT_STEP_RAD
    )

  def test_both_axes_discard_a_warmup_of_their_own(self) -> None:
    """The count is per axis, and this is the test that says so.

    ``_advance`` runs once per axis, so a single shared counter would be spent by
    ``rot`` and read as already-zero by ``trans`` -- which would then judge its own
    warm-up window, silently, for one axis only.
    """
    env, command = _make_env()
    term = self._term_with_warmup(env)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    command.set_boundary("trans", attempts=100.0, successes=100.0)

    log = _run(term, env, steps=self.WINDOW)
    assert log["rot_warmup"] == 1.0
    assert log["trans_warmup"] == 1.0
    assert _at_start(term, "rot")
    assert _at_start(term, "trans")

  def test_a_restore_re_arms_it(self) -> None:
    """A resume is a process start, and the population it starts from is the same
    synchronized reset -- which is exactly the population whose window must not be
    judged. So the warm-up is re-armed on load and not carried in the state."""
    env, command = _make_env()
    source = self._term_with_warmup(env, warmup=0)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    _run(source, env, steps=self.WINDOW)  # one judged window: 5 -> 15 deg
    state = json.loads(json.dumps(source.curriculum_state_dict()))

    resumed_env, resumed_command = _make_env()
    resumed = self._term_with_warmup(resumed_env)
    resumed_env.common_step_counter = 5000
    resumed.load_curriculum_state(state)
    resumed_command.set_boundary("rot", attempts=100.0, successes=100.0)

    log = _run(resumed, resumed_env, steps=self.WINDOW)
    assert log["rot_warmup"] == 1.0, "the restored process judged its warm-up"
    assert _cube_limit(resumed, "rot") == pytest.approx(math.radians(15.0))

  def test_zero_is_the_behaviour_this_replaced(self) -> None:
    """``warmup_windows=0`` gates on the very first window, which is what every
    run before 2026-10-07 did and what the CLI escape hatch restores."""
    env, command = _make_env()
    term = self._term_with_warmup(env, warmup=0)
    command.set_boundary("rot", attempts=100.0, successes=100.0)

    log = _run(term, env, steps=self.WINDOW)
    assert log["rot_warmup"] == 0.0
    assert log["rot_bumped"] == 1.0

  def test_a_negative_count_is_refused(self) -> None:
    """Refused rather than clamped, like the starting rung: a negative count is
    not "no warm-up" (that is 0), it is a number nobody can read off the log."""
    env, _ = _make_env()
    with pytest.raises(ValueError, match="warmup_windows"):
      self._term_with_warmup(env, warmup=-1)

  def test_the_startup_and_the_discard_are_announced(self, capsys) -> None:
    """Both lines matter and neither is derivable from the metric keys: the
    startup one so "the ladder is stuck" has an answer before the first window
    closes, the discard one so the anomaly stays visible."""
    env, command = _make_env()
    term = self._term_with_warmup(env)
    startup = capsys.readouterr().out
    assert "warm-up" in startup
    assert "after this start" in startup

    command.set_boundary("rot", attempts=100.0, successes=100.0)
    _run(term, env, steps=self.WINDOW)
    discarded = capsys.readouterr().out
    assert "warm-up window discarded" in discarded
    assert "boundary rate 1.0000" in discarded


# ---------------------------------------------------------------------------
# Per-object progress
# ---------------------------------------------------------------------------


class TestPerFamilyProgress:
  def test_progress_is_independent_per_family(self) -> None:
    """One family mastering the frontier must not advance another's limit."""
    env, command = _make_env(num_envs=6, families=(TRAINED_CUBE_FAMILY, _OTHER_FAMILY))
    term = _make_term(env)

    ids = torch.tensor(env.active_shape_ids, dtype=torch.long)
    good = ids == index_of(TRAINED_CUBE_FAMILY)
    attempts = torch.full((6,), 100.0)
    successes = good.to(torch.float32) * 100.0
    for axis in AXES:
      command.set_boundary_per_env(axis, attempts, successes)

    _run(term, env, steps=30)

    advanced = index_of(TRAINED_CUBE_FAMILY)
    held = index_of(_OTHER_FAMILY)
    assert float(term.rot_limit[advanced]) > ROT_LIMIT_START_RAD
    assert math.isclose(float(term.rot_limit[held]), ROT_LIMIT_START_RAD, rel_tol=1e-6)
    assert float(term.trans_limit[advanced]) > TRANS_LIMIT_START_M
    assert math.isclose(float(term.trans_limit[held]), TRANS_LIMIT_START_M, rel_tol=1e-6)

  def test_absent_families_do_not_pin_the_summary(self) -> None:
    """K=1: eight families are not in the scene and sit at their starting limit
    forever. If the summary covered them, ``rot_limit_min`` would read 5 deg for
    a whole run and the log would look like nothing was happening."""
    env, command = _make_env(families=(TRAINED_CUBE_FAMILY,))
    term = _make_term(env)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    log = _run(term, env, steps=4)
    # Read off the constant, not a ``5.0`` literal: the shipped start *is* 5 deg,
    # so a literal here would assert nothing and would keep asserting it after the
    # start moved.
    assert log["rot_limit_min"] > math.degrees(ROT_LIMIT_START_RAD)
    assert log["rot_limit_min"] == log["rot_limit_mean"] == log["rot_limit_max"]


# ---------------------------------------------------------------------------
# The interface the manager and the command term depend on
# ---------------------------------------------------------------------------


class TestManagerInterface:
  def test_every_returned_value_is_a_scalar(self) -> None:
    """``CurriculumManager.reset`` calls ``.item()`` on each value
    (``curriculum_manager.py:99-107``). A tensor here raises at the first episode
    boundary, which in a real run is minutes in, not at startup."""
    env, command = _make_env()
    term = _make_term(env)
    for axis in AXES:
      command.set_boundary(axis, attempts=100.0, successes=100.0)
    log = _run(term, env, steps=3)
    assert log, "the term returned nothing to log"
    for key, value in log.items():
      assert isinstance(value, float), f"{key} is {type(value).__name__}, not float"

  def test_reset_does_not_touch_progress(self) -> None:
    """Progress is per-run, not per-episode: an episode-boundary reset would
    restart the curriculum every few hundred steps and it would never leave the
    first stage."""
    env, command = _make_env()
    term = _make_term(env)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    _run(term, env, steps=3)
    index = index_of(TRAINED_CUBE_FAMILY)
    before = float(term.rot_limit[index])
    term.reset(torch.arange(env.num_envs))
    assert float(term.rot_limit[index]) == before

  def test_goal_limits_are_clones(self) -> None:
    """The command term gathers from these every resample; handing out the live
    tensor would let a caller write back into curriculum state."""
    env, _ = _make_env()
    term = _make_term(env)
    rot, trans = term.goal_limits()
    rot[:] = 0.0
    trans[:] = 0.0
    assert float(term.rot_limit.min()) > 0.0
    assert float(term.trans_limit.min()) > 0.0

  def test_missing_counters_fail_at_construction(self) -> None:
    """Silent is the bad outcome: a curriculum that is registered, logs flat
    values and schedules nothing is indistinguishable from a task that is not
    learning."""
    env, _ = _make_env()
    env.command_manager = SimpleNamespace(get_term=lambda _name: SimpleNamespace())
    with pytest.raises(AttributeError, match="rot_bucket_attempts"):
      _make_term(env)

  def test_missing_active_shape_ids_raises(self) -> None:
    env, _ = _make_env()
    term = _make_term(env)
    del env.active_shape_ids
    with pytest.raises(AttributeError, match="active_shape_ids"):
      term(env)

  def test_a_bump_is_announced(self, capsys) -> None:
    env, command = _make_env()
    term = _make_term(env)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    _run(term, env, steps=3)
    out = capsys.readouterr().out
    assert "goal curriculum" in out
    assert TRAINED_CUBE_FAMILY in out
    assert "rot limit" in out


# ---------------------------------------------------------------------------
# Reading the limits back -- and the play / eval fallback
# ---------------------------------------------------------------------------


class TestGetGoalLimits:
  def test_reads_the_live_term(self) -> None:
    env, command = _make_env()
    term = _make_term(env)
    env.curriculum_manager = SimpleNamespace(
      get_term_cfg=lambda _name: SimpleNamespace(func=term)
    )
    assert find_goal_curriculum(env) is term
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    _run(term, env, steps=3)
    rot, trans = get_goal_limits(env)
    assert float(rot.max()) > ROT_LIMIT_START_RAD

  def test_falls_back_to_the_full_range_without_a_curriculum(self) -> None:
    """Play, eval and deployment clear the curriculum; they must sample the full
    range rather than crash or silently keep the 5 deg starting limit."""
    env, _ = _make_env()
    assert find_goal_curriculum(env) is None
    rot, trans = get_goal_limits(env)
    assert torch.allclose(rot, torch.full((NUM_SHAPES,), ROT_LIMIT_MAX_RAD))
    assert torch.allclose(trans, torch.full((NUM_SHAPES,), TRANS_LIMIT_MAX_M))

  def test_falls_back_when_the_term_was_cleared(self) -> None:
    env, _ = _make_env()

    def _raise(_name):
      raise ValueError(f"Term '{GOAL_CURRICULUM_TERM}' not found in active terms.")

    env.curriculum_manager = SimpleNamespace(get_term_cfg=_raise)
    assert find_goal_curriculum(env) is None
    assert torch.allclose(get_goal_limits(env)[0], torch.full((NUM_SHAPES,), ROT_LIMIT_MAX_RAD))

  def test_falls_back_under_the_null_manager(self) -> None:
    """``NullCurriculumManager`` has no ``get_term_cfg`` at all."""
    from mjlab.managers.curriculum_manager import NullCurriculumManager

    env, _ = _make_env()
    env.curriculum_manager = NullCurriculumManager()
    assert find_goal_curriculum(env) is None
    assert torch.allclose(get_goal_limits(env)[1], torch.full((NUM_SHAPES,), TRANS_LIMIT_MAX_M))

  def test_falls_back_when_a_different_term_owns_the_name(self) -> None:
    """A name that exists but is not this class must not be duck-typed into
    service -- it has no ``goal_limits`` and the run would die at the first
    resample instead of here."""
    env, _ = _make_env()
    env.curriculum_manager = SimpleNamespace(
      get_term_cfg=lambda _name: SimpleNamespace(func=lambda *a, **k: {})
    )
    assert find_goal_curriculum(env) is None
    assert torch.allclose(get_goal_limits(env)[0], torch.full((NUM_SHAPES,), ROT_LIMIT_MAX_RAD))


def test_registry_order_is_what_the_limits_are_indexed_by() -> None:
  """``(NUM_SHAPES,)`` state indexed by ``shape_id`` only means anything if
  ``shape_id`` is the registry index -- the same channel the BPS table and the
  accessor use."""
  assert SHAPE_NAMES[index_of("cube_43")] == "cube_43"
  assert len(SHAPE_NAMES) == NUM_SHAPES


# ---------------------------------------------------------------------------
# Where the ladder starts (resuming a run)
# ---------------------------------------------------------------------------


class TestWhereTheLadderStarts:
  """``rot_limit_start_deg`` / ``trans_limit_start_mm``.

  These exist because a checkpoint written before ``rl/curriculum_state.py``
  landed carries weights and the training clock but no curriculum state, so a
  resume restarts the ladder at 5 deg. Measured on the 2026-10-02 run:
  re-climbing to the 65 deg it had already reached cost 2850 iterations, ~18 h.
  Storing the state in the checkpoint is the automatic answer; these params are
  the manual one, for a checkpoint that predates it or arrived from W&B.
  """

  def test_the_default_start_is_the_papers_first_rung(self) -> None:
    """Untouched params must schedule exactly what they scheduled before.

    The override has to be invisible to a fresh run, so the defaults are asserted
    against the ladder constants and not against themselves.
    """
    env, _ = _make_env()
    term = _make_term(env)
    assert math.isclose(DEFAULT_ROT_LIMIT_START_DEG, math.degrees(ROT_LIMIT_START_RAD))
    assert math.isclose(DEFAULT_TRANS_LIMIT_START_MM, TRANS_LIMIT_START_M * 1e3)
    assert _cube_limit(term, "rot") == pytest.approx(ROT_LIMIT_START_RAD)
    assert _cube_limit(term, "trans") == pytest.approx(TRANS_LIMIT_START_M)

  def test_a_resume_opens_on_the_rung_it_left_off_and_climbs_from_there(self) -> None:
    """65 deg in, one earned window, 75 deg out -- not 15.

    The second half is the part a "set the limit" implementation gets wrong: the
    override has to move the *frontier*, not just the first logged value, or the
    next bump drops the policy back to the second rung of the ladder.
    """
    env, command = _make_env()
    term = _make_term(env, rot_limit_start_deg=65.0, trans_limit_start_mm=30.0)
    assert _cube_limit(term, "rot") == pytest.approx(math.radians(65.0))
    assert _cube_limit(term, "trans") == pytest.approx(0.030)

    command.set_boundary("rot", attempts=100.0, successes=100.0)
    log = _run(term, env, steps=1)  # ONE_STEP_WINDOW closes immediately
    assert log["rot_bumped"] == 1.0
    assert _cube_limit(term, "rot") == pytest.approx(math.radians(75.0))

  def test_starting_at_the_maximum_schedules_nothing_more(self) -> None:
    """``bumped`` is ``limit < max``, so the top of the range is a bump that
    cannot happen.

    Asserted rather than refused, because it is the correct end state of a
    finished ladder: a run resumed from a maxed-out family should sit there
    reporting ``maxed: 1`` rather than raise at startup.

    The maximum is *read*, not spelled out. It was the paper's 180 deg until
    2026-10-12 and is 80 now, and a literal here would have been the one place
    still asking for a start the term refuses.
    """
    env, command = _make_env()
    term = _make_term(env, rot_limit_start_deg=math.degrees(ROT_LIMIT_MAX_RAD))
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    log = _run(term, env, steps=1)
    assert log["rot_bumped"] == 0.0
    assert log["rot_maxed"] == 1.0

  @pytest.mark.parametrize("value", [0.0, -5.0, 180.1, 1000.0])
  def test_a_start_off_the_ladder_is_refused_by_construction(self, value: float) -> None:
    """Refused and not clamped -- a silent clamp hides a unit mistake.

    ``rot_limit_start_deg=0.5`` is a plausible way to ask for half a degree and
    an easy way to ask for half a radian; the failure mode of a start above the
    maximum is worse, because such a limit can never be earned or bumped and the
    run just sits at ``maxed: 0`` for its whole length.
    """
    env, _ = _make_env()
    with pytest.raises(ValueError, match="rot_limit_start_deg"):
      _make_term(env, rot_limit_start_deg=value)

  def test_the_builder_publishes_both_params(self) -> None:
    """The knobs have to exist in the params dict to be settable from the CLI.

    ``override_utils._set_child`` raises ``KeyError`` for a key that is not
    already there -- it rewrites values, it does not create them -- so a param
    the builder leaves implicit is a param nobody can pass on the command line,
    and the failure lands at launch rather than here.
    """
    from stella_reorientation.tasks.pose_reach.pose_reach_terms import (
      build_pose_reach_curriculum,
    )

    params = build_pose_reach_curriculum()[GOAL_CURRICULUM_TERM].params
    assert params["rot_limit_start_deg"] == DEFAULT_ROT_LIMIT_START_DEG
    assert params["trans_limit_start_mm"] == DEFAULT_TRANS_LIMIT_START_MM
    assert params["warmup_windows"] == DEFAULT_WARMUP_WINDOWS

  def test_the_shipped_warmup_matches_the_terms_default(self) -> None:
    """The count is written twice -- the term's fallback and the task's config
    surface -- the way ``stage_window_steps`` is. Written twice is allowed;
    disagreeing is not, and the shipped value is the one that runs.
    """
    from stella_reorientation.tasks.pose_reach.config.pose_reach_config import (
      CURRICULUM_WARMUP_WINDOWS,
    )

    assert CURRICULUM_WARMUP_WINDOWS == DEFAULT_WARMUP_WINDOWS == 1


# ---------------------------------------------------------------------------
# Surviving a checkpoint
# ---------------------------------------------------------------------------


class TestCurriculumStatePersistence:
  """``curriculum_state_dict`` / ``load_curriculum_state``.

  The runner folds the state into each checkpoint's ``infos`` and restores it on
  load; what is pinned here is that the state is *complete enough* to be worth
  restoring (the frontier, per family) and that it carries nothing exotic -- the
  round trip goes through JSON text, which a list of plain floats survives and a
  stray tensor would not.
  """

  def _round_trip(self, term: AdaptiveGoalCurriculum) -> dict:
    """Through JSON text, not through the dict object."""
    return json.loads(json.dumps(term.curriculum_state_dict()))

  def test_the_restored_ladder_keeps_climbing_from_where_it_was(self) -> None:
    env, command = _make_env()
    trained = _make_term(env, rot_limit_start_deg=55.0)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    _run(trained, env, steps=1)  # 55 -> 65 at the trained family
    state = self._round_trip(trained)

    resumed_env, resumed_command = _make_env()
    resumed = _make_term(resumed_env, rot_limit_start_deg=5.0)  # as if no param
    resumed.load_curriculum_state(state)
    assert _cube_limit(resumed, "rot") == pytest.approx(math.radians(65.0))

    resumed_command.set_boundary("rot", attempts=100.0, successes=100.0)
    _run(resumed, resumed_env, steps=1)
    assert _cube_limit(resumed, "rot") == pytest.approx(math.radians(75.0))

  def test_the_restored_state_beats_the_start_param(self) -> None:
    """Load order is the contract: params are the fallback, the checkpoint wins.

    The runner builds the env (params applied) and only then loads the
    checkpoint, so a run resumed with both a stale start param and a checkpoint
    carrying a ladder must land on the checkpoint's rung -- otherwise the param
    silently overrides the accurate record.

    The stored rung is deliberately *not* one the ladder could reach from the
    resumed param in a single bump: 65 against a 5 deg start, so a term that kept
    the param would be visibly at 5 rather than off by one rung. It has to stay
    inside ``(0, ROT_LIMIT_MAX_RAD]``, because a state dict is restored through
    the same validation the param is -- an out-of-range rung is refused at
    startup and not clamped.
    """
    env, _ = _make_env()
    source = _make_term(env, rot_limit_start_deg=65.0)
    state = self._round_trip(source)

    resumed_env, _ = _make_env()
    resumed = _make_term(resumed_env, rot_limit_start_deg=5.0)
    resumed.load_curriculum_state(state)
    assert _cube_limit(resumed, "rot") == pytest.approx(math.radians(65.0))

  def test_a_restored_rung_above_the_maximum_is_clamped_and_announced(
    self, capsys
  ) -> None:
    """The range is the task's; the rung is the sidecar's; the task wins.

    A sidecar written by an older task records rungs from a wider range -- 85 deg
    was reachable while ``ROT_LIMIT_MAX_RAD`` was the paper's 180 and is past the
    80 deg top now. Refusing it would leave a resume unable to start, which is a
    worse failure than starting a rung lower, so it is clamped and said out loud.

    What must not happen is the silent version: a run resumed from an 85 deg
    ladder would draw 85 deg goals from a task whose constants, docs and tests all
    say 0-80, and report ``maxed: 1`` for a family whose limit is above the top.
    Both halves are asserted -- the clamp, and that the family then reads as
    maxed rather than as one bump away from a rung that does not exist.
    """
    env, _ = _make_env()
    source = _make_term(env, rot_limit_start_deg=80.0)
    state = self._round_trip(source)
    state["rot_limit"] = [math.radians(85.0)] * NUM_SHAPES

    resumed_env, resumed_command = _make_env()
    resumed = _make_term(resumed_env, rot_limit_start_deg=5.0)
    resumed.load_curriculum_state(state)
    assert _cube_limit(resumed, "rot") == pytest.approx(ROT_LIMIT_MAX_RAD)
    assert "clamped" in capsys.readouterr().out, "a silent clamp is the bug"

    resumed_command.set_boundary("rot", attempts=100.0, successes=100.0)
    log = _run(resumed, resumed_env, steps=1)
    assert log["rot_maxed"] == 1.0, "at the new top, with nothing left to buy"

  def test_the_decision_window_is_reopened_and_not_restored(self) -> None:
    """A window is evidence about the policy being replaced, and its clock is
    ``common_step_counter``, which comes from the checkpoint -- not from the
    stored state. Restoring a partial window from a *different* checkpoint would
    open it in the future, and ``elapsed`` negative is a window that never
    closes."""
    env, command = _make_env()
    source = _make_term(env, stage_window_steps=100)
    command.set_boundary("rot", attempts=100.0, successes=100.0)
    _run(source, env, steps=40)  # 40 of 100 steps into its window
    assert set(source.curriculum_state_dict()) == {
      "version",
      "rot_limit",
      "rot_judged",
      "trans_limit",
      "trans_judged",
    }

    resumed_env, resumed_command = _make_env()
    resumed = _make_term(resumed_env, stage_window_steps=100)
    resumed_env.common_step_counter = 5000
    resumed.load_curriculum_state(self._round_trip(source))
    resumed_command.set_boundary("rot", attempts=100.0, successes=100.0)
    log = _run(resumed, resumed_env, steps=1)
    assert log["rot_window_progress"] == pytest.approx(1 / 100)
    assert log["rot_window_attempts"] == pytest.approx(900.0), (
      "the source run's partial window came along"
    )

  def test_an_unreadable_version_is_refused(self) -> None:
    """Stored state is written by one checkout and read by another."""
    env, _ = _make_env()
    state = self._round_trip(_make_term(env))
    state["version"] = CURRICULUM_STATE_VERSION + 1
    with pytest.raises(ValueError, match="version"):
      _make_term(env).load_curriculum_state(state)

  def test_a_state_from_another_shape_list_is_refused(self) -> None:
    """Silently truncating or padding would mis-index families, which is worse
    than failing: the ladder would be right for the wrong object."""
    env, _ = _make_env()
    state = self._round_trip(_make_term(env))
    state["rot_limit"] = state["rot_limit"][:-1]
    with pytest.raises(ValueError, match="shape families"):
      _make_term(env).load_curriculum_state(state)

  def test_a_non_finite_limit_is_refused(self) -> None:
    """A NaN limit is a frontier no goal can be inside, and it would propagate
    into the sampler as a range rather than as an error."""
    env, _ = _make_env()
    state = self._round_trip(_make_term(env))
    state["rot_limit"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
      _make_term(env).load_curriculum_state(state)
