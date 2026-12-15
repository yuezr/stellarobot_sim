# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

import math

import torch
from mjlab.managers.manager_base import ManagerTermBase

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  NUM_SHAPES,
  SHAPE_NAMES,
)
from stella_reorientation.tasks.pose_reach.mdp.event_utils import (
  get_linear_progress,
  resolve_env_ids,
)
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  AXES,
  BUCKET_AT_LIMIT,
  ROT_LIMIT_MAX_RAD,
  ROT_LIMIT_START_RAD,
  ROT_LIMIT_STEP_RAD,
  TRANS_LIMIT_MAX_M,
  TRANS_LIMIT_START_M,
  TRANS_LIMIT_STEP_M,
  bucket_counter_attrs,
)
from stella_reorientation.utils.curriculum import (
  get_curriculum_value,  # noqa: F401 -- re-export
)

# Backwards-compatible re-exports for external callers that historically
# imported these from ``curriculums``. New code should import them from
# ``mdp.event_utils`` directly.
__all__ = [
  "AdaptiveGoalCurriculum",
  "CURRICULUM_STATE_VERSION",
  "DEFAULT_ROT_LIMIT_START_DEG",
  "DEFAULT_TRANS_LIMIT_START_MM",
  "DEFAULT_WARMUP_WINDOWS",
  "GOAL_CURRICULUM_TERM",
  "friction_curriculum",
  "geom_size_curriculum",
  "get_curriculum_value",
  "get_goal_limits",
  "get_linear_progress",
  "resolve_env_ids",
]

GOAL_CURRICULUM_TERM = "goal_curriculum"
"""Manager key of :class:`AdaptiveGoalCurriculum`.

Named here because two other places have to find the same term: the command term
(which reads the limits) and the play-mode fallback (which has to notice it is
absent).
"""

#: Where the ladder starts, in the same units the params and the logs use.
#: Derived from :mod:`...mdp.goal_sampling` rather than restated, so "the ladder
#: starts at 5 deg" cannot come to mean one thing here and another there.
DEFAULT_ROT_LIMIT_START_DEG: float = math.degrees(ROT_LIMIT_START_RAD)
DEFAULT_TRANS_LIMIT_START_MM: float = TRANS_LIMIT_START_M * 1e3

#: Decision windows after a process start that are measured and then thrown away.
#: The window that opens *with* the process is not a sample of the distribution
#: the policy is being trained on; gating a rung on it is what let every restart
#: buy one. The class docstring has the measurements; one window is enough,
#: because from the second window on the rate is the steady-state one.
DEFAULT_WARMUP_WINDOWS: int = 1

#: ``(param name, default, unit suffix)`` per axis, for the two overrides below.
#: The unit is in the *key* because that is the only place it can be: the params
#: cross the CLI boundary as plain numbers (``...params.rot_limit_start_deg=65``)
#: with nothing to carry a unit, and a reader who has to guess whether
#: ``rot_limit_start`` is degrees or radians will guess wrong.
_START_PARAMS: dict[str, tuple[str, float, str]] = {
  "rot": ("rot_limit_start_deg", DEFAULT_ROT_LIMIT_START_DEG, "deg"),
  "trans": ("trans_limit_start_mm", DEFAULT_TRANS_LIMIT_START_MM, "mm"),
}


def _from_log_unit(axis: str, value: float) -> float:
  """Degrees -> radians, millimetres -> metres. Inverse of ``_in_log_unit``.

  A function rather than an inline expression at each of the three call sites
  because a param that is converted to radians in one place and left in degrees
  in another is not a crash: it is a ladder that starts 57x too high.
  """
  return math.radians(value) if axis == "rot" else value * 1e-3

CURRICULUM_STATE_VERSION = 1
"""Version tag on a persisted ladder state, raised at load if the shape changes.

A sidecar is written by a different process than the one that reads it, and
possibly by an older checkout. Without a tag, a state dict whose keys were
renamed reads as a ``KeyError`` at best; one whose *meaning* changed reads as a
silently wrong ladder.
"""


class AdaptiveGoalCurriculum(ManagerTermBase):
  """POISE Sec. IV-C: grow the rotation and translation goal limits.

  Two **independent** schedule axes, one shared amplitude range, one progress
  track per object:

    * a family's rotation limit climbs ``5 deg -> 180 deg`` in ``10 deg`` steps
      and its translation limit ``10 mm -> 30 mm`` in ``10 mm`` steps, each
      judged on its own -- the paper advances "the rotation *or* the translation
      limit";
    * the trigger is the success rate of the **``BUCKET_AT_LIMIT`` bucket only**
      (goals drawn at exactly the current limit). Goals drawn in the band below
      it are still inside the frontier and would inflate the rate;
    * it fires at ``>= 0.4`` over that family's envs, judged once per
      ``stage_window_steps`` **control steps** of accumulated evidence -- see
      :meth:`_advance` for why the unit is time and not samples;
    * the first ``warmup_windows`` windows after a process start (a fresh run, or
      a resume) are measured and then **discarded** -- see below.

  **Where the ladder starts.** The two starting rungs are params, not constants:
  ``rot_limit_start_deg`` and ``trans_limit_start_mm``
  (:data:`_START_PARAMS`), settable from the CLI as
  ``env.curriculum.goal_curriculum.params.rot_limit_start_deg=65``. A *fresh* run
  wants the defaults -- start easy, earn every rung. A *resumed* one does not:
  the checkpoint carries weights and ``common_step_counter`` but no curriculum
  state (``mjlab/rl/runner.py`` writes ``infos={'env_state': ...}`` and nothing
  else), so without this the ladder silently restarts at 5 deg and the run pays
  the whole climb again -- 2850 iterations, ~18 h, measured on the 2026-10-02 run.
  :mod:`stella_reorientation.rl.curriculum_state` closes that hole properly by
  writing the state next to each checkpoint; this param is the manual override for
  when there is no sidecar to read (a W&B download, a hand-picked checkpoint, the
  first run after the mechanism landed).

  **What the window is for.** ``CurriculumManager.compute`` is called from
  ``_reset_idx`` (``manager_based_rl_env.py:544``), so a term that judged on
  every call would judge on the envs that happened to finish that one control
  step -- about ``num_envs / episode_steps`` of them, ~10 of 4096. With 40
  control steps per iteration, an EMA that moved on every one of those calls
  crossed the 0.4 trigger after three calls and re-zeroed itself on the bump, so
  a rung cost ~44 control steps: the whole 5 -> 180 deg ladder was climbed in 20
  iterations (``PoseReach_GoalExpiry2``, 2026-09-22) while the policy could only
  follow the first nine of them. The policy's timescale is 1e5 steps; a ladder
  that runs at 1e2 is not a curriculum, it is a schedule, and since ``bumped``
  only ever grows it pinned the task at 180 deg of rotation error -- where
  ``r^R = exp(-e_R / 30 deg)`` contributes 0.8 % of its range and there is no
  gradient left to learn the rotation with.

  **The window that is thrown away.** Measured on the run that was resumed twice
  (2026-10-04 21:47 -> 10-06 21:20, ``gaiapro_pose_reach``): in each segment the
  *only* window that ever cleared 0.40 was the first one after the process
  started. 13950 -> 15311: the first window measured 0.4835 over 10554 at-limit
  samples and bought 85 -> 95 deg, and the other 26 windows of that segment
  peaked at 0.2085 (mean 0.1898, none of them close). 15300 -> 19078: 0.4164 over
  9870 samples, 95 -> 105 deg, against a maximum of 0.1679 over the other 74
  windows. At ~1e4 samples a window the standard error of a rate is ~0.004, so
  0.17 vs 0.42 is not a fluctuation -- and the consequence was that the ladder
  moved *only* when the process restarted, i.e. every restart handed the policy a
  rung it had not earned, and the run was training at 105 deg with a measured
  steady-state boundary rate of 0.15.

  The mechanism is not identified. The likeliest candidate is that the population
  right after a start is a synchronized all-envs reset -- every env's first goal
  is attempted from a freshly placed object -- while a window in steady state is
  filled by envs at every point of the episode. Whatever it is, it is over
  immediately: from the second window on, both segments sat at steady state, so
  ``warmup_windows = 1`` is enough and the cost is one window's worth of control
  steps (50 iterations) per process start.

  The discarded window's evidence is *published* before it is dropped
  (``{axis}_rate_mean`` / ``{axis}_has_evidence`` read as usual, ``{axis}_warmup``
  says 1). Silently skipping it would hide the anomaly, and the anomaly is worth
  watching on every restart: if a later change makes the steady state measure what
  the first window measures, this line is where it shows up.

  **Why a class.** Only class-based terms get a ``reset`` hook
  (``manager_base.py:138`` instantiates them, ``curriculum_manager.py:128``
  collects the ones that have one), and the per-family state has to survive
  across episodes -- so this cannot be a plain function like its neighbours.

  **Scalars out.** ``CurriculumManager.reset`` calls ``.item()`` on every value
  of the returned dict (``curriculum_manager.py:99-107``), so the ``(NUM_SHAPES,)``
  limits live on the term and only summaries cross the boundary. Returning the
  per-family tensor "for convenience" raises at the first episode boundary.

  Nothing here is per-episode: :meth:`reset` is deliberately the base no-op. A
  curriculum that restarted every episode would never finish its first stage.
  """

  def __init__(self, cfg, env):
    super().__init__(env)
    params = cfg.params
    self._command_name: str = params.get("command_name", "pose_reach_command")
    self._threshold: float = float(params.get("success_rate_threshold", 0.4))
    self._min_samples: int = int(params.get("min_boundary_samples", 10))
    self._window_steps: int = int(params.get("stage_window_steps", 2000))
    if self._window_steps < 1:
      raise ValueError(
        f"stage_window_steps must be >= 1 control step, got {self._window_steps}; "
        f"a window of zero would judge on every compute call, which is the "
        f"per-control-step EMA this replaced"
      )

    self._warmup_windows: int = int(
      params.get("warmup_windows", DEFAULT_WARMUP_WINDOWS)
    )
    if self._warmup_windows < 0:
      raise ValueError(
        f"warmup_windows must be >= 0, got {self._warmup_windows}; pass 0 to gate "
        f"on the very first window, which is what the behaviour before "
        f"2026-10-07 was, and which measures ~0.45 where every later window "
        f"measures ~0.17. Set it with "
        f"env.curriculum.{GOAL_CURRICULUM_TERM}.params.warmup_windows=<count>."
      )

    maxes = {
      "rot": ROT_LIMIT_MAX_RAD,
      "trans": TRANS_LIMIT_MAX_M,
    }
    steps = {
      "rot": ROT_LIMIT_STEP_RAD,
      "trans": TRANS_LIMIT_STEP_M,
    }
    limits = {axis: self._start_of(axis, params) for axis in AXES}
    self._validate_start(limits, maxes)
    self._limits = {
      axis: torch.full((NUM_SHAPES,), limits[axis], device=env.device)
      for axis in AXES
    }
    self._maxes = maxes
    self._steps = steps
    # The window being filled: at-limit samples per family, and how many control
    # steps have gone into it. Zeroed when a window is judged.
    self._window_attempts = {
      axis: torch.zeros(NUM_SHAPES, device=env.device) for axis in AXES
    }
    self._window_successes = {
      axis: torch.zeros(NUM_SHAPES, device=env.device) for axis in AXES
    }
    # Opened at step 0 and not at "one compute ago": the window has to be a
    # duration, so it is read off ``env.common_step_counter`` (which advances once
    # per control step, ``manager_based_rl_env.py:424``) rather than counted in
    # compute calls -- those only happen on steps where some env finished, so a
    # lockstep or long-episode regime would stretch the window without bound.
    self._window_opened_at = {axis: 0 for axis in AXES}
    # Windows still to be thrown away. Counted per axis because it is consumed in
    # ``_advance``, which runs once per axis: a single shared counter would be
    # spent by ``rot`` and read as zero by ``trans``.
    self._warmup_left = {axis: self._warmup_windows for axis in AXES}
    # The last rate a *decision* was made on, per family -- log-only. Seeded at
    # zero, not at the trigger: a stage has to be *earned*, and an unearned 0.4
    # would report every family as ready before a single goal was attempted.
    self._judged = {axis: torch.zeros(NUM_SHAPES, device=env.device) for axis in AXES}
    self._validate_command(env)
    self._announce_schedule(limits, maxes, steps)
    self._announce_warmup("start")

  # -- public state ----------------------------------------------------------

  @property
  def rot_limit(self) -> torch.Tensor:
    """``(NUM_SHAPES,)`` rotation limits in radians, indexed by ``shape_id``."""
    return self._limits["rot"]

  @property
  def trans_limit(self) -> torch.Tensor:
    """``(NUM_SHAPES,)`` translation limits in metres, indexed by ``shape_id``."""
    return self._limits["trans"]

  def goal_limits(self) -> tuple[torch.Tensor, torch.Tensor]:
    """``(rot_rad, trans_m)``, both ``(NUM_SHAPES,)``. Clones, not views."""
    return self._limits["rot"].clone(), self._limits["trans"].clone()

  # -- persistence -----------------------------------------------------------

  def curriculum_state_dict(self) -> dict:
    """The ladder, JSON-able, for :func:`...rl.curriculum_state.write`.

    Named ``curriculum_state_dict`` and not ``state_dict`` because this is not a
    ``torch.nn.Module`` and should not be mistaken for one: what is saved is the
    *decision* state -- which rung each family is on, and what rate bought it --
    and not the tensors that happen to hold it.

    **The window is deliberately not in here.** It is evidence about the policy
    being restored, which is about to change under it, and its clock is
    ``env.common_step_counter``: a sidecar paired with a *different* checkpoint
    (a hand-picked ``load_checkpoint``, a W&B download) would restore an open
    timestamp from the future and ``elapsed`` would go negative, which is not a
    crash but a window that never closes. Re-opening on load costs at most one
    window of evidence, plus the warm-up window that a process start discards
    either way, and cannot be got wrong.
    """
    state: dict = {"version": CURRICULUM_STATE_VERSION}
    for axis in AXES:
      state[f"{axis}_limit"] = self._limits[axis].detach().cpu().tolist()
      state[f"{axis}_judged"] = self._judged[axis].detach().cpu().tolist()
    return state

  def load_curriculum_state(self, state: dict) -> None:
    """Put the ladder back where :meth:`curriculum_state_dict` left it."""
    version = int(state.get("version", 0))
    if version != CURRICULUM_STATE_VERSION:
      raise ValueError(
        f"curriculum state version {version} cannot be read by this checkout "
        f"(it writes {CURRICULUM_STATE_VERSION}); the ladder it describes is not "
        f"the one this term implements. Delete the sidecar and pass "
        f"env.curriculum.{GOAL_CURRICULUM_TERM}.params.rot_limit_start_deg=<deg> "
        f"instead."
      )
    for axis in AXES:
      for field, target in (
        ("limit", self._limits[axis]),
        ("judged", self._judged[axis]),
      ):
        values = torch.as_tensor(
          state[f"{axis}_{field}"], dtype=target.dtype, device=target.device
        )
        if values.numel() != NUM_SHAPES:
          raise ValueError(
            f"curriculum state has {values.numel()} {axis} {field} entries, but "
            f"this scene has {NUM_SHAPES} shape families; the sidecar belongs to "
            f"a different task or an older shape family list"
          )
        if not bool(torch.isfinite(values).all()):
          raise ValueError(f"curriculum state has a non-finite {axis} {field}")
        target.copy_(values)
    # A restored rung above this checkout's maximum is clamped, and the clamp is
    # printed. The range belongs to the *task* -- ``ROT_LIMIT_MAX_RAD`` is 80 deg
    # since 2026-10-12 and the paper's 180 before that -- while a sidecar only
    # records where a family got to under whatever range was in force when it was
    # written. Without this, a run resumed from the 85 deg ladder that stalled
    # samples 85 deg goals from a task whose constants, docs and tests all say
    # 0-80, and ``maxed`` reads 1 for a family whose limit is past the top.
    # Clamped rather than refused: a ladder that starts a rung lower than it was
    # saved is a smaller failure than a run that cannot start at all, and the
    # line below is the disclosure that it happened.
    for axis in AXES:
      limit, top = self._limits[axis], self._maxes[axis]
      over = limit > top
      if not bool(over.any()):
        continue
      print(
        f"[pose_reach] goal curriculum: restored {axis} limit above this "
        f"checkout's maximum, clamped "
        f"{self._in_log_unit(axis, float(limit.max())):.1f} -> "
        f"{self._in_log_unit(axis, float(top)):.1f} "
        f"{'deg' if axis == 'rot' else 'mm'} for {int(over.sum())} of "
        f"{NUM_SHAPES} families (step {self._step()}); the sidecar was written "
        f"by a run whose task sampled a wider range than this one"
      )
      self._limits[axis] = limit.clamp_max(top)
    # Re-open the window rather than restore it -- see curriculum_state_dict. The
    # warm-up is re-armed for the same reason a fresh run has one: the population
    # a restored process starts from is a synchronized all-envs reset, which is
    # the population whose window must not be judged. Not stored, because it is a
    # property of *this* process's start and not of the ladder.
    for axis in AXES:
      self._window_attempts[axis].zero_()
      self._window_successes[axis].zero_()
      self._window_opened_at[axis] = self._step()
      self._warmup_left[axis] = self._warmup_windows
    self._announce_restore()
    self._announce_warmup("restore")

  # -- ManagerTermBase -------------------------------------------------------

  def reset(self, env_ids=None) -> None:
    """Deliberately empty: curriculum progress is not per-episode state."""
    del env_ids

  def __call__(self, env, env_ids=None, **params) -> dict[str, float]:
    del params
    ids = resolve_env_ids(env, env_ids)
    shape_ids = self._shape_ids(env)[ids]
    present = torch.zeros(NUM_SHAPES, dtype=torch.bool, device=env.device)
    present[shape_ids.unique()] = True

    command = env.command_manager.get_term(self._command_name)
    step = int(getattr(env, "common_step_counter", 0))
    log: dict[str, float] = {}
    for axis in AXES:
      log.update(self._advance(axis, command, ids, shape_ids, present, step))
    return log

  # -- internals -------------------------------------------------------------

  def _validate_command(self, env) -> None:
    """Fail at construction if the command term is not publishing counters.

    Checked here rather than at the first compute because the alternative
    failure is silent and expensive: a curriculum term that is registered,
    logged as flat, and scheduling nothing at all looks exactly like a task that
    is simply not learning. The command manager is built before the curriculum
    manager (``manager_based_rl_env.py:309`` vs ``:329``), so the term exists.
    """
    command = env.command_manager.get_term(self._command_name)
    missing = [
      attr
      for axis in AXES
      for attr in bucket_counter_attrs(axis)
      if not hasattr(command, attr)
    ]
    if missing:
      raise AttributeError(
        f"command term {self._command_name!r} does not publish {missing}; the "
        f"goal curriculum reads the per-bucket {BUCKET_AT_LIMIT} (at-limit) "
        f"attempt/success counters to decide when to grow a limit"
      )

  @staticmethod
  def _start_of(axis: str, params) -> float:
    """The rung this axis opens on, in radians or metres, from the params."""
    key, default, _unit = _START_PARAMS[axis]
    return _from_log_unit(axis, float(params.get(key, default)))

  def _validate_start(self, limits: dict, maxes: dict) -> None:
    """A start outside ``(0, max]`` is a typo, not a curriculum.

    Clamping instead would hide exactly the mistake this parameter invites: the
    param is in degrees and millimetres while the tensors are in radians and
    metres, so ``rot_limit_start_deg=0.5`` is a plausible-looking way to ask for
    half a degree and an easy way to ask for half a *radian* (28.6 deg). And a
    start above the maximum is worse than a typo -- ``bumped`` is
    ``limit < max``, so a limit already past the top can never be earned, never
    bumped, and the run sits there for its whole length reporting ``maxed: 0``.
    """
    for axis in AXES:
      key, _default, unit = _START_PARAMS[axis]
      value = self._in_log_unit(axis, limits[axis])
      top = self._in_log_unit(axis, maxes[axis])
      if not 0.0 < value <= top:
        raise ValueError(
          f"{key} must be in (0, {top:.0f}] {unit}, got {value:g}; the ladder "
          f"climbs from this value, so zero or below schedules a task with no "
          f"goal at all, and above the maximum can never be earned or bumped. "
          f"Set it with env.curriculum.{GOAL_CURRICULUM_TERM}.params.{key}=<value>."
        )

  def _step(self) -> int:
    """``env.common_step_counter`` -- the clock the window is measured against."""
    return int(getattr(self._env, "common_step_counter", 0))

  def _announce_restore(self) -> None:
    """Say out loud that the ladder came back from a sidecar, and where.

    Without this the first lines of a resumed run are the *build-time* ones, and
    a reader comparing them against the previous run's log sees a ladder that
    "restarted" when it did not.
    """
    print(
      f"[pose_reach] adaptive goal curriculum: restored from checkpoint at "
      f"rot {self._in_log_unit('rot', float(self.rot_limit.mean())):.1f} deg, "
      f"trans {self._in_log_unit('trans', float(self.trans_limit.mean())):.1f} "
      f"mm (mean over families, step {self._step()})"
    )

  def _announce_warmup(self, where: str) -> None:
    """One line saying the first window(s) will not be judged, and when the
    ladder can next move.

    Printed at construction and again on a restore, because the two are separate
    process-lifetime events: a resumed run's first line of output is the restore,
    and a reader who only saw "restored at rot 105 deg" would have no way to know
    that the window about to be filled cannot buy a rung.
    """
    if self._warmup_windows <= 0:
      return
    windows = "window" if self._warmup_windows == 1 else "windows"
    first_judgement = self._step() + (self._warmup_windows + 1) * self._window_steps
    print(
      f"[pose_reach] goal curriculum: warm-up -- the first {self._warmup_windows} "
      f"{windows} ({self._warmup_windows * self._window_steps} control steps) "
      f"after this {where} is measured and discarded; the first rung it can buy "
      f"is judged at step {first_judgement}"
    )

  @staticmethod
  def _shape_ids(env) -> torch.Tensor:
    raw = getattr(env, "active_shape_ids", None)
    if raw is None:
      raise AttributeError(
        "env.active_shape_ids is unset; the goal curriculum tracks one progress "
        "per shape family and needs it (the startup 'shape_sampler' event "
        "publishes it)"
      )
    return torch.as_tensor(raw, device=env.device, dtype=torch.long)

  def _advance(
    self,
    axis: str,
    command,
    ids: torch.Tensor,
    shape_ids: torch.Tensor,
    present: torch.Tensor,
    step: int,
  ) -> dict[str, float]:
    """Accumulate this call's at-limit evidence, and judge once per window.

    The window is counted in **control steps**, not in at-limit samples. Two
    reasons, and the second is the one that decides it:

    * the defect being fixed is a *rate* mismatch, so the knob has to be a
      duration: a rung has to cost at least this much experience before it can be
      earned;
    * samples-per-step scales with ``num_envs`` while the policy's learning
      timescale does not. Counting samples would make the ladder move twice as
      fast the moment a scene went from 4096 envs to 8192, which is exactly the
      coupling that let it outrun the policy in the first place.

    ``min_boundary_samples`` is summed over the whole window, so it is no longer
    a knife-edge against a single ~10-env slice; it now only guards the
    degenerate case of a window that closed with almost nothing in it.

    The first ``warmup_windows`` windows of a process are the exception to all of
    the above: they close on the same schedule, but what they measured is dropped
    instead of judged. The class docstring has the measurements and the argument.
    """
    attempts_attr, successes_attr = bucket_counter_attrs(axis)
    attempts = getattr(command, attempts_attr)[BUCKET_AT_LIMIT][ids].to(torch.float32)
    successes = getattr(command, successes_attr)[BUCKET_AT_LIMIT][ids].to(torch.float32)

    window_attempts = self._window_attempts[axis]
    window_successes = self._window_successes[axis]
    self._window_attempts[axis] = window_attempts.index_add_(0, shape_ids, attempts)
    self._window_successes[axis] = window_successes.index_add_(0, shape_ids, successes)

    # The window being filled. Published every step, so "the ladder is not
    # moving" is answerable from the log: either the rate is short of 0.4 or the
    # window has not finished filling.
    window_attempts = self._window_attempts[axis]
    measured = self._window_successes[axis] / window_attempts.clamp_min(1.0)
    enough = window_attempts >= float(self._min_samples)

    elapsed = step - self._window_opened_at[axis]
    if elapsed < self._window_steps:
      return self._summarize(
        axis,
        present,
        torch.zeros_like(measured),
        measured,
        enough,
        elapsed=elapsed,
        judged_here=False,
      )

    # A window that starts with the process is measured and then thrown away --
    # see the class docstring for the two segments this was measured on. It is
    # *published* on the way out (``rate_mean``/``has_evidence`` above are this
    # window's, and ``warmup`` says what happened to it) and then dropped: no
    # judgement, no bump, ``judged_rate`` untouched. The window still closes on
    # schedule, so the pace of the ladder is unchanged.
    if self._warmup_left[axis] > 0:
      self._warmup_left[axis] -= 1
      self._announce_warmup_window(axis, measured, present)
      self._window_attempts[axis] = torch.zeros_like(window_attempts)
      self._window_successes[axis] = torch.zeros_like(window_successes)
      self._window_opened_at[axis] = step
      return self._summarize(
        axis,
        present,
        torch.zeros_like(measured),
        measured,
        enough,
        elapsed=0,
        judged_here=False,
        warmup=True,
      )

    # ``enough`` gates the judgement: a window that closed with almost nothing in
    # it is not evidence of mastery, so it judges zero. The published
    # ``has_evidence`` is what says which of the two zeroes you are reading -- a
    # window that measured 0 %, or one that measured nothing.
    judged = torch.where(enough, measured, torch.zeros_like(measured))
    bumped = (judged >= self._threshold) & (self._limits[axis] < self._maxes[axis])
    grown = (self._limits[axis] + self._steps[axis]).clamp_max(self._maxes[axis])
    self._limits[axis] = torch.where(bumped, grown, self._limits[axis])
    self._judged[axis] = judged

    # A window is one decision. Whether or not it bought a bump, the next one
    # starts from zero. Re-earning the stage is then structural rather than a
    # rule someone has to remember: a stage judged unmastered cannot be promoted
    # by the first lucky slice after the judgement, and the stage a bump just
    # made harder cannot be promoted by the evidence that bought the bump.
    self._window_attempts[axis] = torch.zeros_like(window_attempts)
    self._window_successes[axis] = torch.zeros_like(window_successes)
    self._window_opened_at[axis] = step

    self._announce(axis, bumped, judged)
    return self._summarize(
      axis,
      present,
      bumped,
      measured,
      enough,
      elapsed=0,
      judged_here=True,
    )

  def _summarize(
    self,
    axis: str,
    present: torch.Tensor,
    bumped: torch.Tensor,
    measured: torch.Tensor,
    enough: torch.Tensor,
    *,
    elapsed: int,
    judged_here: bool,
    warmup: bool = False,
  ) -> dict[str, float]:
    """Summaries over the families actually in the scene.

    Over ``present`` and not over all nine: an absent family sits at its starting
    limit forever, so including it would pin ``min`` to 5 deg / 10 mm for the
    whole run and report progress that never happened.

    Both rates are published, because the run this replaced was undiagnosable
    without them: ``rate_mean`` is the window being filled right now (what a
    reader watches to see whether the frontier is being mastered) and
    ``judged_rate`` is the last one a *decision* was made on. They differ by
    construction, and a run where only the first is visible looks identical
    whether the window is 2000 steps or 1.

    ``warmup`` marks the one case where ``rate_mean`` is published but nothing was
    decided on it: the window that opened with the process, measured and thrown
    away. ``judged`` stays 0 and ``judged_rate`` keeps its previous value, so a
    run whose ladder stops moving has three distinguishable readings -- a rate
    short of 0.4, a window still filling, or a warm-up window just discarded.
    """
    limit = self._limits[axis]
    maxed = limit >= self._maxes[axis]
    if present.any():
      shown = limit[present]
      measured_shown = measured[present]
      judged_shown = self._judged[axis][present]
      maxed_shown = maxed[present]
      attempts_shown = self._window_attempts[axis][present]
    else:
      shown = limit
      measured_shown = measured
      judged_shown = self._judged[axis]
      maxed_shown = maxed
      attempts_shown = self._window_attempts[axis]
    return {
      f"{axis}_limit_min": self._in_log_unit(axis, float(shown.min())),
      f"{axis}_limit_mean": self._in_log_unit(axis, float(shown.mean())),
      f"{axis}_limit_max": self._in_log_unit(axis, float(shown.max())),
      f"{axis}_rate_mean": float(measured_shown.mean()),
      f"{axis}_judged_rate": float(judged_shown.mean()),
      f"{axis}_window_attempts": float(attempts_shown.sum()),
      f"{axis}_window_progress": min(1.0, elapsed / self._window_steps),
      f"{axis}_has_evidence": float(enough.sum()),
      f"{axis}_warmup": float(warmup),
      f"{axis}_judged": float(judged_here),
      f"{axis}_bumped": float(bumped.sum()),
      f"{axis}_maxed": float(maxed_shown.sum()),
    }

  @staticmethod
  def _in_log_unit(axis: str, value: float) -> float:
    """Degrees and millimetres.

    The tensors stay in radians and metres because that is what the sampler and
    the success thresholds take; the logs are read by a person comparing against
    the paper, so the unit suffix in the key says which one you are looking at.
    """
    return math.degrees(value) if axis == "rot" else value * 1e3

  def _announce_warmup_window(
    self, axis: str, rate: torch.Tensor, present: torch.Tensor
  ) -> None:
    """The discarded window's rate, printed rather than swallowed.

    This is the number that made the rule necessary -- ~0.45 on the first window
    of a process against ~0.17 on every later one -- so it is the number to watch
    on a restart. If a future change makes the steady state measure what this does,
    the line to notice is this one, and a silent discard would have hidden it.

    Averaged over ``present`` like ``_summarize``: an absent family sits at zero
    attempts for the whole run, so including it would divide the reading by the
    size of the (mostly unused) family list and print 0.10 for a perfect window.
    """
    mean = float(rate[present].mean()) if bool(present.any()) else float(rate.mean())
    print(
      f"[pose_reach] goal curriculum: {axis} warm-up window discarded at step "
      f"{self._step()} -- boundary rate {mean:.4f} over "
      f"{float(self._window_attempts[axis].sum()):.0f} at-limit samples, not "
      f"judged ({self._warmup_left[axis]} more to discard)"
    )

  def _announce(self, axis: str, bumped: torch.Tensor, rate: torch.Tensor) -> None:
    if not bool(bumped.any()):
      return
    unit = "deg" if axis == "rot" else "mm"
    limit = self._limits[axis]
    for index in bumped.nonzero().flatten().tolist():
      print(
        f"[pose_reach] goal curriculum: {SHAPE_NAMES[index]} {axis} limit -> "
        f"{self._in_log_unit(axis, float(limit[index])):.1f} {unit} "
        f"(boundary rate {float(rate[index]):.3f})"
      )

  @staticmethod
  def _announce_schedule(limits, maxes, steps) -> None:
    """One startup line, so a run's whole schedule is visible in its first
    ten lines of output rather than inferred from a curve hours later."""
    print(
      f"[pose_reach] adaptive goal curriculum: rot "
      f"{math.degrees(limits['rot']):.1f}->{math.degrees(maxes['rot']):.0f} deg "
      f"(+{math.degrees(steps['rot']):.0f} deg), trans "
      f"{limits['trans'] * 1e3:.0f}->{maxes['trans'] * 1e3:.0f} mm "
      f"(+{steps['trans'] * 1e3:.0f} mm)"
    )


def find_goal_curriculum(env, term_name: str = GOAL_CURRICULUM_TERM):
  """The live :class:`AdaptiveGoalCurriculum`, or None if there is none.

  None is the normal case in play and eval (``cfg.curriculum.clear()``,
  ``pose_reach_env_cfg.py:200``), which is why the callers fall back to the full
  range rather than failing.
  """
  manager = getattr(env, "curriculum_manager", None)
  get_term_cfg = getattr(manager, "get_term_cfg", None)
  if get_term_cfg is None:
    return None
  try:
    cfg = get_term_cfg(term_name)
  except ValueError:
    return None
  func = getattr(cfg, "func", None)
  return func if isinstance(func, AdaptiveGoalCurriculum) else None


def get_goal_limits(env) -> tuple[torch.Tensor, torch.Tensor]:
  """``(rot_rad, trans_m)`` per ``shape_id``, ``(NUM_SHAPES,)`` each.

  Without a curriculum term this is the **full** range -- 180 deg / 30 mm -- i.e.
  exactly what a play, eval or deployment run should sample. The constants come
  from :mod:`...mdp.goal_sampling` so "full range" cannot mean one thing to the
  scheduler and another to the fallback.
  """
  term = find_goal_curriculum(env)
  if term is not None:
    return term.goal_limits()
  return (
    torch.full((NUM_SHAPES,), ROT_LIMIT_MAX_RAD, device=env.device),
    torch.full((NUM_SHAPES,), TRANS_LIMIT_MAX_M, device=env.device),
  )


def friction_curriculum(
  env,
  env_ids,
  friction_start: float = 1.0,
  friction_end: float = 0.5,
  warmup_frac: float = 0.05,
  rampup_frac: float = 0.60,
  total_steps: int | None = None,
) -> dict[str, float]:
  """Friction scale curriculum: high friction (easy) -> low friction (hard)."""
  del env_ids
  progress = get_linear_progress(env, warmup_frac, rampup_frac, total_steps=total_steps)
  scale = float(friction_start) + progress * (
    float(friction_end) - float(friction_start)
  )
  env._friction_curriculum = scale
  return {
    "value": float(scale),
    "progress": float(progress),
  }


def geom_size_curriculum(
  env,
  env_ids,
  geom_size_start: float = 1.0,
  geom_size_end: float = 1.15,
  warmup_frac: float = 0.05,
  rampup_frac: float = 0.60,
  total_steps: int | None = None,
) -> dict[str, float]:
  """Collision geom size curriculum: nominal -> enlarged (simulate glove/soft body)."""
  del env_ids
  progress = get_linear_progress(env, warmup_frac, rampup_frac, total_steps=total_steps)
  scale = float(geom_size_start) + progress * (
    float(geom_size_end) - float(geom_size_start)
  )
  env._geom_size_curriculum = scale
  return {
    "value": float(scale),
    "progress": float(progress),
  }
