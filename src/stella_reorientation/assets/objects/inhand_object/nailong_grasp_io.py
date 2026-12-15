# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Load a hand-tuned grasp from a ``pose_editor`` TASK SETUP block.

``pose_editor``'s ``P`` key prints a paste-ready block of assignments. Baking a
candidate into ``nailong_grasp_constants.py`` is the right end state — that is how
v2/v3/v4 got there — but requiring a code edit before a grasp can be *tested*
makes the tuning loop slow, and the most informative acceptance test (the
zero-action start-phase sweep) needs a full env, not just the raw joint angles.

This lets a saved block be fed straight into ``make_tip_spin_env_cfg`` so a
candidate can be measured, and only promoted to a constant once it earns it.

The parsed block is the same format ``check_grasp.py`` already accepts, so one
file works with every tool.
"""

from __future__ import annotations

import math
from pathlib import Path

from mjlab.entity import EntityCfg

from stella_reorientation.assets.objects.inhand_object.nailong_grasp_constants import (
  NAILONG_ROBOT_ROOT_POS,
)

_REQUIRED = ("GRASP_JOINT_POS", "OBJECT_INIT_POS", "OBJECT_INIT_ROT")


def _rot_y_quat(deg: float) -> tuple[float, float, float, float]:
  """Quaternion (wxyz) for a rotation of ``deg`` about +Y.

  Inlined rather than imported from ``scripts/tools/calibrate_grasp.py``: that
  module lives outside the package, and importing it here would make the asset
  layer depend on a script. Matches ``NAILONG_ROBOT_ROOT_ROT``'s construction.
  """
  h = math.radians(deg) / 2.0
  return (math.cos(h), 0.0, math.sin(h), 0.0)


def load_grasp_file(path: Path | str) -> dict:
  """Parse a TASK SETUP block into the pieces a task config needs.

  Returns a dict with ``robot_init_state``, ``object_init_state``, ``size_scale``
  and ``hand_y_deg``.

  Raises:
    ValueError: a required assignment is missing. Deliberately strict — a grasp
      silently missing its object pose would fall back to some other pose and the
      resulting measurement would describe a grasp nobody authored.
  """
  path = Path(path)
  ns: dict = {}
  exec(compile(path.read_text(), str(path), "exec"), {"__builtins__": {}}, ns)  # noqa: S102

  missing = [k for k in _REQUIRED if k not in ns]
  if missing:
    raise ValueError(
      f"{path} is missing {', '.join(missing)}. Expected a TASK SETUP block as "
      "printed by `pixi run pose-editor` (press P)."
    )

  hand_y_deg = float(ns.get("HAND_Y_DEG", -60.0))
  size_scale = float(ns.get("OBJECT_SIZE_SCALE", 1.0))

  # pose_editor prints keys as ".*_<finger>_joint_N", already the regex form the
  # entity config expects, so they pass through untouched.
  joint_pos = dict(ns["GRASP_JOINT_POS"])

  robot_init_state = EntityCfg.InitialStateCfg(
    pos=NAILONG_ROBOT_ROOT_POS,
    rot=_rot_y_quat(hand_y_deg),
    joint_pos=joint_pos,
    joint_vel={".*": 0.0},
  )
  object_init_state = EntityCfg.InitialStateCfg(
    pos=tuple(ns["OBJECT_INIT_POS"]),
    rot=tuple(ns["OBJECT_INIT_ROT"]),
  )
  return {
    "robot_init_state": robot_init_state,
    "object_init_state": object_init_state,
    "size_scale": size_scale,
    "hand_y_deg": hand_y_deg,
  }
