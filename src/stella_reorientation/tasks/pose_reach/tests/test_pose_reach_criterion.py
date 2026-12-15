# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""One criterion, four places, and no import to keep them in step.

POISE Sec. V-A's success criterion -- **10 deg / 10 mm, held for N = 20
consecutive steps** -- is written down four times:

  ==========================  ============================================
  ``InHandPoseReachCommandCfg``  the training side, and the source of truth
  ``scene_builder.check_hold``   the eval side's state machine, in numpy
  ``eval_core.EvalConfig``       the eval side's dataclass
  ``eval_core._parse_cli_args``  the eval side's CLI defaults
  ==========================  ============================================

They are duplicated *literals* on purpose. The eval tooling builds a scene from
an ONNX export and a JSON sidecar and deliberately does not import the training
config -- an evaluation that had to compile the training package would be a
worse tool -- so there is no import that can hold them together.

Which means the only thing standing between a tuning change on one side and a
silently mismeasured success rate on the other is this file. That failure is
invisible when it happens: eval keeps running, keeps printing a number, and the
number is measured against a bar the policy was never trained on. It was real
once already -- the training side carried ``min(cap, 0.5 * L)`` and the eval side
carried the caps, so the two agreed only at full range.
"""

from __future__ import annotations

import inspect
import math

import pytest

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.mdp.commands import InHandPoseReachCommandCfg
from stella_reorientation.tasks.pose_reach.tooling.eval_core import (
  EvalConfig,
  _parse_cli_args,
  check_hold,
)

#: ``EvalConfig`` field -> ``check_hold`` parameter -> training cfg attribute.
#: Spelled out rather than derived, so a renamed field fails here loudly instead
#: of being skipped by a ``getattr`` with a default.
_CRITERION = (
  ("success_threshold", "ori_threshold", "success_threshold"),
  ("pos_success_threshold", "pos_threshold", "pos_success_threshold"),
  ("success_hold_steps", "success_hold_steps", "success_hold_steps"),
  ("goal_switch_delay", "goal_switch_delay", "goal_switch_delay"),
)


def _shipped_command_cfg():
  """The command term as ``make_pose_reach_env_cfg`` actually builds it.

  Not ``InHandPoseReachCommandCfg()`` defaults: the binding layer passes every
  one of these explicitly (``build_pose_reach_commands``), so a default that
  agrees while the registration does not is exactly the mismatch this misses.
  """
  return gaiapro_hand_pose_reach_env_cfg().commands["pose_reach_command"]


def test_the_command_cfg_defaults_are_the_paper_s_criterion():
  """The source of truth, pinned so a "tuning" edit here is a deliberate one."""
  assert math.degrees(InHandPoseReachCommandCfg.success_threshold) == pytest.approx(
    10.0
  )
  assert InHandPoseReachCommandCfg.pos_success_threshold == pytest.approx(0.010)
  assert InHandPoseReachCommandCfg.success_hold_steps == 20


@pytest.mark.parametrize(
  ("field", "param", "attr"), _CRITERION, ids=[row[0] for row in _CRITERION]
)
def test_eval_config_matches_training(field: str, param: str, attr: str) -> None:
  del param  # only the dataclass field and the training attribute are compared
  assert getattr(EvalConfig, field) == getattr(_shipped_command_cfg(), attr)


@pytest.mark.parametrize(
  ("field", "param", "attr"), _CRITERION, ids=[row[0] for row in _CRITERION]
)
def test_check_hold_matches_training(field: str, param: str, attr: str) -> None:
  """The numpy state machine, which is the one that actually grades a trial.

  ``EvalConfig`` agreeing is not enough: ``run_eval`` passes its own config
  through to ``check_hold`` as keyword arguments, so a stale *default* here is
  harmless in the tool's real path and misleading to the next reader -- and a
  caller that omits an argument gets the wrong criterion with nothing to say so.
  """
  del field
  default = inspect.signature(check_hold).parameters[param].default
  assert default == getattr(_shipped_command_cfg(), attr)


@pytest.mark.parametrize(
  ("field", "param", "attr"), _CRITERION, ids=[row[0] for row in _CRITERION]
)
def test_the_cli_defaults_match_training(field: str, param: str, attr: str) -> None:
  """A bare ``python -m ...eval_core model.onnx`` must grade against the paper.

  The CLI is how the tooling is actually invoked, so it is the surface most
  likely to be read as authoritative -- and the one where a stale default
  outlives the dataclass it was copied from.
  """
  del param
  args = _parse_cli_args(["model.onnx"])
  assert getattr(args, field) == getattr(_shipped_command_cfg(), attr)


def test_the_eval_side_does_not_import_the_training_config():
  """Why the duplication above is unavoidable rather than lazy.

  If this ever starts failing because someone added the import, the four checks
  in this file can collapse into one -- and until then, they cannot.
  """
  from stella_reorientation.tasks.pose_reach.tooling import scene_builder

  source = inspect.getsource(scene_builder)
  for forbidden in ("env_cfgs import", "pose_reach_terms import", "import env_cfgs"):
    assert forbidden not in source, (
      "scene_builder began importing the training config; the criterion "
      "literals in this file can now be replaced by an import"
    )
