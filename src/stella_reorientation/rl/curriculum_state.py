# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Persist manager-term curriculum state inside the checkpoint.

**The hole this fills.** mjlab's ``save`` writes ``infos={'env_state':
{'common_step_counter': N}}`` and nothing else (``mjlab/rl/runner.py:67-82``), so
``agent.resume=True`` restores weights, the optimizer and the training clock --
every time-driven schedule picks up where it left off -- while every *curriculum*
restarts from its first rung. The two are not the same kind of progress: the
clock is a number upstream remembered to save, the curriculum is per-term state
that nobody did. Measured on ``GaiaproHand_PoseReach`` (2026-10-02): a resume of a
run that had climbed to 65 deg took 2850 iterations -- ~18 h -- to re-climb to
where it was, because ``AdaptiveGoalCurriculum`` opened at 5 deg again. The run's
log said ``rot_limit_mean: 5.0`` and there was nothing wrong with it.

**Where it goes: the checkpoint's own ``infos``, under
:data:`CURRICULUM_STATE_KEY`.** Not a file beside it. A sibling
``model_1500.pt.curriculum.json`` reads as harmless and is not:
``mjlab.utils.os.get_checkpoint_path`` resolves ``agent.load_checkpoint`` with
``re.match`` and no end anchor, then takes the *last* name in sort order
(``mjlab/utils/os.py:52-59``). The sidecar is one character longer with the same
prefix, so it wins the pattern ``model_1500.pt`` -- and the default ``.*``. The
resume then hands ``torch.load`` a JSON file: ``UnpicklingError: invalid load
key, '{'``. Riding inside the ``.pt`` also means the ladder cannot be out of step
with the weights (one ``torch.save``, not two, so no crash window between them)
and that it survives an upload to W&B, which a sibling file would not.

**What is not.** Not the weights (the ``.pt`` has them), not
``common_step_counter`` (mjlab restores it), and not the window a term is
part-way through filling -- a term is asked for its state after the checkpoint
has been restored, and re-opening a window is both cheaper to reason about and
impossible to get wrong (see ``AdaptiveGoalCurriculum.curriculum_state_dict``).

**Discovery is duck-typed on purpose.** This module is imported by
:class:`~stella_reorientation.rl.runner.StellaOnPolicyRunner`, which every task in
this repo shares, so it may not import a task's ``mdp`` -- and a task that grows a
curriculum of its own should not have to touch this file. A term opts in by
having the two methods; a task whose terms have neither contributes nothing to
``infos`` and gets no output on load.

**The legacy sibling reader** (:func:`_restore_legacy_sidecar`) is a migration
shim. The first version of this module wrote ``model_1500.pt.curriculum.json``
next to the checkpoint; those files exist in log directories from 2026-10-03/04
and are still the only copy of the ladder for those runs. Delete the shim once no
``*.curriculum.json`` remains under ``logs/``.
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = [
  "CURRICULUM_STATE_KEY",
  "curriculum_state",
  "curriculum_terms",
  "restore_from_checkpoint",
]

CURRICULUM_STATE_KEY = "curriculum_state"
"""The ``infos`` key the state travels under.

mjlab owns ``infos["env_state"]``; this is the neighbouring key. ``load`` reads
``env_state`` only when present and touches nothing else, so an extra key is
inert to upstream.
"""

_LEGACY_SIDECAR_SUFFIX = ".curriculum.json"
"""What the first version of this module appended to the checkpoint's name."""


def curriculum_terms(env) -> dict[str, object]:
  """``{term name: live term}`` for the curriculum terms that opted in.

  Reads through the same door as ``mdp.curriculums.find_goal_curriculum``: the
  manager's ``active_terms`` names and ``get_term_cfg``, whose ``func`` is the
  *instance* for a class-based term (``manager_base.py:138``). Both are guarded,
  because ``NullCurriculumManager`` -- what play and eval get when
  ``cfg.curriculum.clear()`` -- has ``active_terms`` and no ``get_term_cfg``, and
  a run that cannot find a curriculum is not an error.
  """
  manager = getattr(env, "curriculum_manager", None)
  get_term_cfg = getattr(manager, "get_term_cfg", None)
  if get_term_cfg is None:
    return {}
  found: dict[str, object] = {}
  for name in getattr(manager, "active_terms", None) or []:
    try:
      cfg = get_term_cfg(name)
    except ValueError:  # pragma: no cover -- the name came from active_terms
      continue
    term = getattr(cfg, "func", None)
    if callable(getattr(term, "curriculum_state_dict", None)) and callable(
      getattr(term, "load_curriculum_state", None)
    ):
      found[name] = term
  return found


def curriculum_state(env) -> dict | None:
  """The state to store in a checkpoint's ``infos``; None if nothing opted in.

  None rather than an empty dict, because a task whose terms have neither method
  must produce a checkpoint indistinguishable from one written before this module
  existed -- tip_spin and reorient store no such key.
  """
  terms = curriculum_terms(env)
  if not terms:
    return None
  return {"terms": {name: term.curriculum_state_dict() for name, term in terms.items()}}


def restore_from_checkpoint(infos, checkpoint_path: str | Path, env) -> list[str]:
  """Restore this checkpoint's curriculum state; return the terms restored.

  The state carried in the checkpoint wins over a sibling file whenever both
  exist. A sibling outlives the checkpoint it was written for -- it is not
  rewritten when the checkpoint is copied, moved or downloaded -- so a directory
  holding both a current checkpoint and a stale sidecar must not resurrect the
  stale ladder.
  """
  state = (infos or {}).get(CURRICULUM_STATE_KEY)
  if state is not None:
    return _apply(dict(state).get("terms", {}), env, source="checkpoint")
  return _restore_legacy_sidecar(checkpoint_path, env)


def _restore_legacy_sidecar(checkpoint_path: str | Path, env) -> list[str]:
  """Read the pre-``infos`` sidecar for ``checkpoint_path``; return the terms.

  Looks in the two places such a file can be: beside the checkpoint, and in a
  ``curriculum/`` subdirectory of the run -- which is where a directory can be
  swept to without ``get_checkpoint_path`` matching the files again, since it
  resolves checkpoints with a non-recursive ``iterdir``.

  Prints one line either way when the scene has terms that opted in, because a
  resume that silently restarts the ladder is the exact failure this module
  exists to make visible. A scene with no such terms says nothing.
  """
  if not curriculum_terms(env):
    return []
  checkpoint = Path(checkpoint_path)
  for path in _legacy_sidecar_candidates(checkpoint):
    if path.exists():
      payload = json.loads(path.read_text())
      return _apply(payload.get("terms", {}), env, source=path.name)
  print(
    f"[INFO] No curriculum state in {checkpoint.name} and no legacy sidecar "
    f"beside it; curriculum terms open on their configured starting rung."
  )
  return []


def _legacy_sidecar_candidates(checkpoint: Path) -> tuple[Path, ...]:
  name = checkpoint.name + _LEGACY_SIDECAR_SUFFIX
  return (
    checkpoint.with_name(name),
    checkpoint.parent / "curriculum" / name,
  )


def _apply(states: dict, env, source: str) -> list[str]:
  """Hand each named term its state; report the ones that landed."""
  terms = curriculum_terms(env)
  restored: list[str] = []
  for name, state in states.items():
    term = terms.get(name)
    if term is None:
      print(
        f"[INFO] Curriculum state in {source} carries {name!r}, which this "
        f"scene does not have; ignoring it."
      )
      continue
    term.load_curriculum_state(state)
    restored.append(name)
  if restored:
    print(f"[INFO] Restored curriculum state from {source}: {sorted(restored)}")
  return restored
