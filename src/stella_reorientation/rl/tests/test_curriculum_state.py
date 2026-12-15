# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for :mod:`stella_reorientation.rl.curriculum_state`.

What is at stake, and why each assertion exists:

  * **The collision.** The first version of this module wrote the ladder to a
    sibling ``model_1500.pt.curriculum.json`` and thereby broke resume:
    ``get_checkpoint_path`` matches ``agent.load_checkpoint`` with ``re.match``
    and no end anchor, and takes the last name in sort order -- so the sibling
    wins the pattern ``model_1500.pt`` *and* the default ``.*``, and the resume
    hands ``torch.load`` a JSON file. ``TestTheStateIsNotACheckpoint`` is the
    test that would have caught it; it calls mjlab's real resolver.
  * **Silence is the normal case.** tip_spin and reorient have no term that opted
    in. They must store no key and print nothing, on save *and* on load.
  * **Duck typing.** The runner that calls this is shared by every task in the
    repo, so discovery may not import a task's ``mdp``.
  * **The migration shim.** Checkpoints under ``logs/`` hold their ladder only in
    a sibling file, so the reader must find it -- and the in-``.pt`` copy must win
    when both exist, or a stale file is resurrected by a fresh checkpoint.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from stella_reorientation.rl.curriculum_state import (
  CURRICULUM_STATE_KEY,
  curriculum_state,
  curriculum_terms,
  restore_from_checkpoint,
)

LEGACY_SUFFIX = ".curriculum.json"


class _FakeTerm:
  """A curriculum term that opted in, standing in for ``AdaptiveGoalCurriculum``."""

  def __init__(self, limit: float = 5.0) -> None:
    self.limit = limit
    self.loaded: list[dict] = []

  def curriculum_state_dict(self) -> dict:
    return {"version": 1, "limit": self.limit}

  def load_curriculum_state(self, state: dict) -> None:
    self.loaded.append(state)
    self.limit = float(state["limit"])


class _StatelessTerm:
  """A term that did not opt in -- it must be ignored, not duck-typed."""

  def __call__(self, env, env_ids=None, **params) -> dict:
    del env, env_ids, params
    return {}


def _env(**terms: object) -> SimpleNamespace:
  """An env whose curriculum manager resolves ``name -> SimpleNamespace(func=term)``.

  The shape is mjlab's: ``active_terms`` names and ``get_term_cfg``, whose
  ``func`` holds the *instance* for a class-based term
  (``manager_base.py:138``). Same door as ``mdp.curriculums.find_goal_curriculum``.
  """
  registry = dict(terms)
  manager = SimpleNamespace(
    active_terms=list(registry),
    get_term_cfg=lambda name: SimpleNamespace(func=registry[name]),
  )
  return SimpleNamespace(curriculum_manager=manager)


def _write_legacy_sidecar(
  checkpoint: Path, swept: bool = False, limit: float = 65.0
) -> Path:
  """Write a sibling sidecar in the shape the first version produced."""
  payload = {
    "checkpoint": checkpoint.name,
    "terms": {"goal_curriculum": {"version": 1, "limit": limit}},
  }
  directory = checkpoint.parent / "curriculum" if swept else checkpoint.parent
  directory.mkdir(parents=True, exist_ok=True)
  path = directory / (checkpoint.name + LEGACY_SUFFIX)
  path.write_text(json.dumps(payload))
  return path


class TestWhatIsStored:
  def test_nothing_opted_in_stores_nothing(self) -> None:
    """tip_spin and reorient share this runner. A task with no curriculum must
    add no key, so its checkpoints stay identical to pre-existing ones."""
    env = _env(something_else=_StatelessTerm())
    assert curriculum_state(env) is None

  def test_every_opted_in_term_is_carried(self) -> None:
    env = _env(goal_curriculum=_FakeTerm(limit=65.0))
    assert curriculum_state(env) == {
      "terms": {"goal_curriculum": {"version": 1, "limit": 65.0}}
    }

  def test_the_state_survives_a_checkpoint_round_trip(self, tmp_path) -> None:
    """It is stored with ``torch.save`` now, not JSON, so what has to hold is
    that the payload pickles and comes back equal -- the JSON round-trip this
    replaced proved a weaker thing."""
    path = tmp_path / "model_1500.pt"
    state = curriculum_state(_env(goal_curriculum=_FakeTerm(75.0)))
    infos = {"env_state": {"common_step_counter": 400_000}, CURRICULUM_STATE_KEY: state}
    torch.save({"infos": infos}, path)

    loaded = torch.load(path, map_location="cpu", weights_only=False)["infos"]
    assert loaded["env_state"]["common_step_counter"] == 400_000
    assert restore_from_checkpoint(
      loaded, path, _env(goal_curriculum=_FakeTerm())
    ) == ["goal_curriculum"]


class TestRestore:
  def test_round_trips_into_a_fresh_scene(self, tmp_path) -> None:
    state = curriculum_state(_env(goal_curriculum=_FakeTerm(limit=75.0)))
    resumed = _FakeTerm(limit=5.0)

    restored = restore_from_checkpoint(
      {CURRICULUM_STATE_KEY: state},
      tmp_path / "model_1500.pt",
      _env(goal_curriculum=resumed),
    )

    assert restored == ["goal_curriculum"]
    assert resumed.limit == 75.0

  def test_state_for_a_term_this_scene_lacks_is_skipped(self, tmp_path) -> None:
    """Two tasks can share a log directory's ancestry; a name that does not
    resolve must not stop the names that do."""
    state = {
      "terms": {
        "retired_curriculum": {"version": 1, "limit": 1.0},
        "goal_curriculum": {"version": 1, "limit": 95.0},
      }
    }
    resumed = _FakeTerm()
    names = restore_from_checkpoint(
      {CURRICULUM_STATE_KEY: state},
      tmp_path / "model_1500.pt",
      _env(goal_curriculum=resumed),
    )
    assert names == ["goal_curriculum"]
    assert resumed.limit == 95.0

  def test_a_scene_with_no_opted_in_term_restores_nothing_quietly(
    self, tmp_path, capsys
  ) -> None:
    """No terms means no output: a resume of tip_spin must not narrate a
    curriculum it does not have."""
    env = _env(something_else=_StatelessTerm())
    assert restore_from_checkpoint(None, tmp_path / "model_1500.pt", env) == []
    assert capsys.readouterr().out == ""

  def test_the_null_manager_is_not_an_error(self, tmp_path) -> None:
    """Play and eval clear the curriculum, which leaves a ``NullCurriculumManager``
    with no ``get_term_cfg`` at all."""
    from mjlab.managers.curriculum_manager import NullCurriculumManager

    env = SimpleNamespace(curriculum_manager=NullCurriculumManager())
    assert curriculum_terms(env) == {}
    assert curriculum_state(env) is None
    assert restore_from_checkpoint(None, tmp_path / "model_0.pt", env) == []


class TestTheStateIsNotACheckpoint:
  """Why the state lives inside the ``.pt``, pinned against mjlab's resolver."""

  def _resolve(self, run_dir: Path, pattern: str) -> str:
    from mjlab.utils.os import get_checkpoint_path

    return get_checkpoint_path(run_dir.parent, run_dir.name, pattern).name

  def test_a_bare_sibling_would_win_the_resume(self, tmp_path) -> None:
    """A fact about mjlab, recorded because the module was once designed against
    it: ``get_checkpoint_path`` matches with ``re.match`` and no end anchor and
    takes the last name in sort order, so a sibling named after the checkpoint
    beats it -- for the explicit pattern *and* for the default ``.*``, which is
    what an unset ``agent.load_checkpoint`` resolves to.

    If this assertion ever fails, upstream anchored its regex; the in-``.pt``
    design still stands, but the docstring's history needs a correction.
    """
    run = tmp_path / "2026-10-04_00-00-00_PoseReach"
    run.mkdir()
    checkpoint = run / "model_1500.pt"
    torch.save({"infos": {}}, checkpoint)
    _write_legacy_sidecar(checkpoint)

    assert self._resolve(run, ".*") == "model_1500.pt" + LEGACY_SUFFIX
    assert self._resolve(run, r"model_1500\.pt") == "model_1500.pt" + LEGACY_SUFFIX

  def test_writing_the_state_adds_no_file_to_the_run_directory(self, tmp_path) -> None:
    """The property that makes the hazard unreachable: saving produces only the
    checkpoint, so there is nothing for the resolver to trip over."""
    run = tmp_path / "2026-10-04_00-00-00_PoseReach"
    run.mkdir()
    checkpoint = run / "model_1500.pt"
    torch.save({"infos": {}}, checkpoint)

    state = curriculum_state(_env(goal_curriculum=_FakeTerm()))
    assert state is not None
    restore_from_checkpoint(
      {CURRICULUM_STATE_KEY: state}, checkpoint, _env(goal_curriculum=_FakeTerm())
    )

    assert [p.name for p in run.iterdir()] == ["model_1500.pt"]

  def test_sweeping_existing_sidecars_into_the_subdirectory_clears_the_hazard(
    self, tmp_path
  ) -> None:
    """The migration for log directories that already contain bare sidecars:
    ``mkdir -p curriculum && mv *.curriculum.json curriculum/`` stops the
    collision -- the resolver reads a non-recursive ``iterdir`` -- and the shim
    still finds the ladder where it landed."""
    run = tmp_path / "2026-10-04_00-00-00_PoseReach"
    run.mkdir()
    checkpoint = run / "model_1500.pt"
    torch.save({"infos": {}}, checkpoint)
    _write_legacy_sidecar(checkpoint, swept=True)

    assert self._resolve(run, ".*") == "model_1500.pt"
    resumed = _FakeTerm()
    assert restore_from_checkpoint(None, checkpoint, _env(goal_curriculum=resumed)) == [
      "goal_curriculum"
    ]
    assert resumed.limit == 65.0


class TestTheLegacySidecar:
  def test_a_missing_sidecar_is_a_no_op(self, tmp_path, capsys) -> None:
    """The expected state of a checkpoint downloaded from W&B. The curriculum
    then opens on its configured starting rung, which is what
    ``rot_limit_start_deg`` is for -- but it says so, because a silent restart is
    the failure this module exists to make visible."""
    resumed = _FakeTerm(limit=5.0)
    env = _env(goal_curriculum=resumed)
    assert restore_from_checkpoint(None, tmp_path / "model_1500.pt", env) == []
    assert resumed.limit == 5.0
    assert "starting rung" in capsys.readouterr().out

  def test_the_checkpoint_copy_wins_over_a_stale_sidecar(self, tmp_path) -> None:
    """A sibling file is not rewritten when a checkpoint is copied or moved, so
    when both exist the one inside the ``.pt`` is the one that matches the
    weights."""
    checkpoint = tmp_path / "model_1500.pt"
    checkpoint.write_bytes(b"")
    _write_legacy_sidecar(checkpoint, limit=65.0)

    resumed = _FakeTerm()
    current = curriculum_state(_env(goal_curriculum=_FakeTerm(limit=95.0)))
    restore_from_checkpoint(
      {CURRICULUM_STATE_KEY: current}, checkpoint, _env(goal_curriculum=resumed)
    )
    assert resumed.limit == 95.0, "the stale sibling overrode the checkpoint"


def test_the_real_term_implements_the_protocol(tmp_path) -> None:
  """The link between the two halves: the discovery door this module reads
  through finds a live ``AdaptiveGoalCurriculum``, and what it hands back
  survives the storage boundary.

  A shape mismatch here would not fail at save time -- ``json.dumps`` would raise
  if it could not encode, and a list of floats encodes fine -- so the check that
  matters is that the state is storable and reloads into the same ladder.
  """
  from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
    TRAINED_CUBE_FAMILY,
    index_of,
    shape_ids_for,
  )
  from stella_reorientation.tasks.pose_reach.mdp.curriculums import (
    AdaptiveGoalCurriculum,
  )
  from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
    AXES,
    BUCKET_AT_LIMIT,
    NUM_BUCKETS,
  )

  class _Command:
    def __init__(self, num_envs: int) -> None:
      for axis in AXES:
        for kind in ("attempts", "successes"):
          setattr(
            self, f"{axis}_bucket_{kind}", torch.zeros((NUM_BUCKETS, num_envs))
          )

    def set_boundary(self, axis: str, attempts: float, successes: float) -> None:
      getattr(self, f"{axis}_bucket_attempts")[BUCKET_AT_LIMIT] = attempts
      getattr(self, f"{axis}_bucket_successes")[BUCKET_AT_LIMIT] = successes

  def _scene():
    command = _Command(9)
    return SimpleNamespace(
      num_envs=9,
      device="cpu",
      active_shape_ids=shape_ids_for(9, (TRAINED_CUBE_FAMILY,)),
      command_manager=SimpleNamespace(get_term=lambda _name: command),
      curriculum_manager=SimpleNamespace(),
      common_step_counter=0,
    ), command

  def _term(env, **params):
    return AdaptiveGoalCurriculum(
      SimpleNamespace(params={"stage_window_steps": 1, **params}), env
    )

  index = index_of(TRAINED_CUBE_FAMILY)
  source_env, source_command = _scene()
  source = _term(source_env, rot_limit_start_deg=65.0)
  source_command.set_boundary("rot", attempts=100.0, successes=100.0)
  source_env.common_step_counter += 1
  source(source_env)  # one closed window: 65 -> 75 deg
  assert math.isclose(math.degrees(float(source.rot_limit[index])), 75.0, rel_tol=1e-6)

  # Resume the way the runner does: a fresh scene opened at the default rung,
  # then the state out of the checkpoint. The start param must lose.
  resumed_env, _ = _scene()
  resumed = _term(resumed_env, rot_limit_start_deg=5.0)
  resumed_env.curriculum_manager = SimpleNamespace(
    active_terms=["goal_curriculum"],
    get_term_cfg=lambda _name: SimpleNamespace(func=resumed),
  )
  assert curriculum_terms(resumed_env) == {"goal_curriculum": resumed}

  state = curriculum_state(_env(goal_curriculum=source))
  assert restore_from_checkpoint(
    {CURRICULUM_STATE_KEY: state}, tmp_path / "model_1500.pt", resumed_env
  ) == ["goal_curriculum"]
  assert math.isclose(math.degrees(float(resumed.rot_limit[index])), 75.0, rel_tol=1e-6)
