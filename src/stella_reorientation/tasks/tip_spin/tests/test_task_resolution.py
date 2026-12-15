# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Recovering a checkpoint's task id from its path.

The failure this guards is documented in ``tooling/task_resolution`` itself: the
reference environment decides what the policy is measured against, so a wrong
inference produces a confident and entirely wrong verdict rather than an error.
The ``_slow`` variants add a second dimension to get wrong -- they differ in
friction, hand speed limit and curriculum ceiling -- and the naive regex matches
their prefix, so a slow checkpoint silently resolved to the fast task.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from stella_reorientation.tasks.tip_spin.tooling.task_resolution import (
  axis_label,
  axis_slug,
  infer_task,
)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_fast_task_from_log_path(axis):
  path = f"logs/rsl_rl/gaia20_nailong_tip_{axis}/2026-08-14_12-47-28_Run/model_1499.pt"
  assert infer_task(path) == f"gaia20_nailong_tip_{axis}"


@pytest.mark.parametrize("axis", ["y", "z"])
def test_slow_task_is_not_read_as_its_fast_counterpart(axis):
  """The regression this file exists for.

  ``gaia20_nailong_tip_y_slow`` contains ``gaia20_nailong_tip_y`` as a prefix, so
  a pattern without the suffix group matches and returns the fast task. The slow
  policy would then be scored under mu 1.6, no rate limit and a 2.0 rad/s target
  it was never trained for.
  """
  path = f"logs/rsl_rl/gaia20_nailong_tip_{axis}_slow/2026-08-17_09-00-00_Run/model_1499.pt"
  assert infer_task(path) == f"gaia20_nailong_tip_{axis}_slow"


def test_release_directory_layout_resolves():
  assert (
    infer_task("releases/gaia20_nailong_tip_y_slow/policy_seed1.onnx")
    == "gaia20_nailong_tip_y_slow"
  )
  assert (
    infer_task("releases/gaia20_nailong_tip_z/policy_seed1_wideDR.pt")
    == "gaia20_nailong_tip_z"
  )


def test_accepts_path_objects():
  assert (
    infer_task(Path("releases/gaia20_nailong_tip_z_slow/policy.pt"))
    == "gaia20_nailong_tip_z_slow"
  )


def test_raises_without_a_task_id():
  with pytest.raises(ValueError, match="cannot infer task"):
    infer_task("/tmp/some_run/model_1499.pt")


def test_default_is_opt_in():
  assert (
    infer_task("/tmp/some_run/model_1499.pt", default="gaia20_nailong_tip_z")
    == "gaia20_nailong_tip_z"
  )


def test_axis_label_marks_slow_variants():
  """A bare ``+Y`` on a slow row invites a comparison the objective cannot support."""
  assert axis_label("gaia20_nailong_tip_y") == "+Y"
  assert axis_label("gaia20_nailong_tip_y_slow") == "+Y slow"
  assert axis_label("something_else") == "?"


@pytest.mark.parametrize(
  "suffix", ["_slow_hora", "_slow_hora_s2"]
)
def test_a_further_suffix_is_not_read_as_its_prefix(suffix):
  """The same regression one level down, and the reason resolution now reads
  the registry instead of a regex.

  MEASURED before the fix: ``re.search(r"gaia20_nailong_tip_([xyz])(_slow)?")``
  resolved ``gaia20_nailong_tip_z_slow_hora`` to ``gaia20_nailong_tip_z_slow``
  and did NOT raise -- strictly worse than failing, because every evaluation
  tool then proceeded to score the policy in a neighbouring environment. Any
  id that is a prefix of another has to lose to the longer one.
  """
  task = f"gaia20_nailong_tip_z{suffix}"
  assert infer_task(f"logs/rsl_rl/{task}/2026-08-19_00-00-00_Run/model_0.pt") == task


def test_agility_ball_task_resolves():
  """The ball shares the tip-spin task family but has its own prefix; a ball
  checkpoint must resolve to the ball task, never to a nailong one."""
  path = "logs/rsl_rl/gaia20_agility_ball_tip_z/2026-08-20_09-00-00_Run/model_1499.pt"
  assert infer_task(path) == "gaia20_agility_ball_tip_z"
  assert axis_label("gaia20_agility_ball_tip_z") == "+Z"


def test_axis_slug_is_usable_as_a_filename():
  """``record_angle_grid`` was indexing into ``axis_label`` to build a path,
  which raises IndexError on the ``"?"`` it returns for an unknown id."""
  assert axis_slug("gaia20_nailong_tip_z") == "z"
  assert axis_slug("gaia20_nailong_tip_z_slow") == "z_slow"
  assert axis_slug("gaia20_nailong_tip_z_slow_hora") == "z_slow_hora"
  with pytest.raises(ValueError, match="filename slug"):
    axis_slug("something_else")


@pytest.mark.parametrize(
  "task",
  [
    "gaia20_nailong_tip_y",
    "gaia20_nailong_tip_z",
    "gaia20_nailong_tip_y_slow",
    "gaia20_nailong_tip_z_slow",
    "gaia20_nailong_tip_z_slow_hora",
    "gaia20_nailong_tip_z_slow_hora_s2",
  ],
)
def test_inferred_ids_are_registered_tasks(task):
  """An id that resolves but does not exist fails much later, at env build."""
  import stella_reorientation.tasks.tip_spin.config.gaia20_hand  # noqa: F401
  from mjlab.tasks.registry import load_env_cfg

  assert load_env_cfg(task) is not None
