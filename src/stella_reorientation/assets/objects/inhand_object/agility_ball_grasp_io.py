# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Load a hand-tuned agility-ball grasp from a ``pose_editor`` ``.npy`` file.

``pose_editor``'s ``c`` key saves the current hand+object state as a single
dense ``.npy`` whose fixed layout is documented in
``scripts/tools/pose_editor.py``::

  [0:20]   joint angles q20 (GAIA20_SIM_JOINT_NAMES_20 order, mimic-filled)
  [20:23]  object pos xyz
  [23:27]  object quat wxyz (wxyz)
  [27]     hand y-angle (deg)
  [28]     object size scale
  [29]     object mass (kg)
  [30]     axis_idx (float, for the axis label)

This lets a candidate be fed straight into ``make_tip_spin_env_cfg`` so it can
be MEASURED in a full env (hold tests / render / training) before it earns a
place in ``agility_ball_grasp_constants.py`` -- mirroring what
``nailong_grasp_io`` does for the nailong's TASK SETUP text block.

It is in -package (not a script import) so ``env_cfgs`` has no scripts-layer
dependency; only ``numpy`` and ``mjlab.entity.EntityCfg`` are needed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from mjlab.entity import EntityCfg

from stella_reorientation.assets.objects.inhand_object.agility_ball_grasp_constants import (
  AGILITY_BALL_ROBOT_ROOT_POS,
)

# Same joint order ``scripts/tools/calibrate_grasp.py`` uses: thumb has j1..j4,
# non-thumb fingers j1..j3 driven + joint_4 mimic. Inlined here so the asset
# layer needs no dependency on a script module (same reasoning as
# ``nailong_grasp_io``'s inlined ``_rot_y_quat``).
_SIM_JOINT_NAMES_20 = tuple(
  f"right_{finger}_joint_{n}"
  for finger in ("thumb", "index", "middle", "ring", "little")
  for n in (1, 2, 3, 4)
)


def _rot_y_quat(deg: float) -> tuple[float, float, float, float]:
  """Quaternion (wxyz) for a rotation of ``deg`` about +Y."""
  h = math.radians(deg) / 2.0
  return (math.cos(h), 0.0, math.sin(h), 0.0)


def load_ball_grasp_file(path: Path | str) -> dict:
  """Parse a ``pose_editor`` ``.npy`` into the pieces a task config needs.

  Returns a dict with ``robot_init_state``, ``object_init_state``, ``hand_y_deg``,
  ``size_scale``, ``mass_kg`` and ``axis_idx``.

  Raises:
    ValueError: the array does not match the documented layout. Deliberately
      strict -- a grasp silently missing its object pose would fall back to some
      other pose and the resulting measurement would describe nobody's grasp.
  """
  path = Path(path)
  arr = np.load(path)
  if arr.ndim != 1 or arr.size < 31:
    raise ValueError(
      f"{path}: expected the pose_editor initial-state layout (>= 31 floats to "
      f"cover q20 + pos3 + quat4 + 4 scalars), got ndim={arr.ndim} n={arr.size}"
    )

  # The npy stores the full 20 joint angles (mimic j4s filled in). Converting to
  # the ``.*_<joint>`` regex keys the entity config expects.
  joint_pos = {
    f".*_{name.removeprefix('right_')}": float(v)
    for name, v in zip(_SIM_JOINT_NAMES_20, arr[:20], strict=True)
  }

  hand_y_deg = float(arr[27])

  robot_init_state = EntityCfg.InitialStateCfg(
    pos=AGILITY_BALL_ROBOT_ROOT_POS,
    rot=_rot_y_quat(hand_y_deg),
    joint_pos=joint_pos,
    joint_vel={".*": 0.0},
  )
  object_init_state = EntityCfg.InitialStateCfg(
    pos=tuple(float(v) for v in arr[20:23]),
    rot=tuple(float(v) for v in arr[23:27]),
  )
  return {
    "robot_init_state": robot_init_state,
    "object_init_state": object_init_state,
    "hand_y_deg": hand_y_deg,
    "size_scale": float(arr[28]),
    "mass_kg": float(arr[29]),
    "axis_idx": int(round(float(arr[30]))),
  }