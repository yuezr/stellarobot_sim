# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Load a hand-tuned in-hand-object grasp from a ``pose_editor`` ``.npy`` file.

This is the object-agnostic loader behind the per-object ``*_grasp_io`` shims. The
npy layout is fixed and documented in ``scripts/tools/pose_editor.py``::

  [0:N]    joint angles, in the hand's sim_joint_names order (mimic-filled)
  [N:N+3]  object pos xyz
  [N+3:N+7] object quat wxyz
  [N+7]    hand y-angle (deg)
  [N+8]    object size scale
  [N+9]    object mass (kg)
  [N+10]   axis_idx (float, for the axis label)

``N`` is the hand's joint count and is **implicit** in the layout -- nothing in the
file records which hand wrote it. Pass the matching ``sim_joint_names`` (default:
Gaia20's 20, the only hand these files had before GaiaPro existed); a wrong hand is
rejected on the length rather than silently re-slicing, which is the failure this
would otherwise have: joints sit at the front, so a 20-joint read of a 21-joint
file returns 20 plausible angles and then builds the object pose out of the
leftover one.

The only per-object input is ``robot_root_pos`` (the hand root the grasp was tuned
at — ``(0, 0, 0.5)`` for every current object); everything else is object-agnostic.

It lives in-package (not a script import) so ``env_cfgs`` has no scripts-layer
dependency; only ``numpy`` and ``mjlab.entity.EntityCfg`` are needed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from mjlab.entity import EntityCfg

# Same joint order ``scripts/tools/calibrate_grasp.py`` uses (thumb j1..j4,
# non-thumb j1..j3 driven + joint_4 mimic). Inlined so the asset layer needs no
# dependency on a script module. GaiaPro's 21-joint tuple is NOT inlined here --
# it has a real home in ``assets/robots/Gaiapro_Right/joint_names.py`` and callers
# pass it in, so there is exactly one definition of that ordering.
_SIM_JOINT_NAMES_20 = tuple(
  f"right_{finger}_joint_{n}"
  for finger in ("thumb", "index", "middle", "ring", "little")
  for n in (1, 2, 3, 4)
)


def _rot_y_quat(deg: float) -> tuple[float, float, float, float]:
  """Quaternion (wxyz) for a rotation of ``deg`` about +Y."""
  h = math.radians(deg) / 2.0
  return (math.cos(h), 0.0, math.sin(h), 0.0)


# Trailing scalars after the joint block: pos3 + quat4 + hand_y + size + mass + axis.
N_TRAILING_GRASP_FIELDS = 11


def grasp_row_width(n_joints: int) -> int:
  """Total floats in one row of the layout above for a ``n_joints`` hand."""
  return int(n_joints) + N_TRAILING_GRASP_FIELDS


def grasp_row_slices(n_joints: int) -> dict[str, slice]:
  """Column slices of one row of the layout above, for a ``n_joints`` hand.

  The same layout is written by ``pose_editor``'s C key, read by
  ``load_npy_grasp_file``, and written in bulk by the ``gen_grasp`` collectors. A
  collector and its consumer that disagree on a single column still produce a
  well-shaped array and a plausible-looking object pose, so both sides index
  through here rather than repeating the arithmetic.

  Unlike ``load_npy_grasp_file`` this does not know or check the hand: pass the
  joint count that wrote the file (21 for GaiaPro, 20 for Gaia20).
  """
  n = int(n_joints)
  return {
    "joint_pos": slice(0, n),
    "object_pos": slice(n, n + 3),
    "object_quat": slice(n + 3, n + 7),
    "hand_y_deg": slice(n + 7, n + 8),
    "size_scale": slice(n + 8, n + 9),
    "mass_kg": slice(n + 9, n + 10),
    "axis_idx": slice(n + 10, n + 11),
  }


def load_npy_grasp_file(
  path: Path | str,
  robot_root_pos: tuple[float, float, float],
  sim_joint_names: Sequence[str] = _SIM_JOINT_NAMES_20,
) -> dict:
  """Parse a ``pose_editor`` ``.npy`` into the pieces a task config needs.

  Returns a dict with ``robot_init_state``, ``object_init_state``, ``hand_y_deg``,
  ``size_scale``, ``mass_kg`` and ``axis_idx``.

  Args:
    sim_joint_names: the joint ordering the file was written with, i.e. the hand
      the grasp was tuned on. Defaults to Gaia20's 20.

  Raises:
    ValueError: the array does not match the documented layout for this hand.
      Deliberately strict — a grasp silently missing its object pose would fall
      back to some other pose and the resulting measurement would describe
      nobody's grasp, and a wrong-hand read is indistinguishable from a right-hand
      one once sliced.
  """
  path = Path(path)
  names = tuple(sim_joint_names)
  n = len(names)
  arr = np.load(path)
  if arr.ndim != 1 or arr.size != n + 11:
    raise ValueError(
      f"{path}: expected the pose_editor initial-state layout for a {n}-joint "
      f"hand ({n}+11={n + 11} floats: q + pos3 + quat4 + 4 scalars), got "
      f"ndim={arr.ndim} n={arr.size}. A different length means a different "
      f"hand wrote it -- pass that hand's sim_joint_names."
    )

  # The npy stores the full joint angles (mimic j4s filled in). Converting to
  # the ``.*_<joint>`` regex keys the entity config expects.
  joint_pos = {
    f".*_{name.removeprefix('right_')}": float(v)
    for name, v in zip(names, arr[:n], strict=True)
  }

  hand_y_deg = float(arr[n + 7])

  robot_init_state = EntityCfg.InitialStateCfg(
    pos=tuple(robot_root_pos),
    rot=_rot_y_quat(hand_y_deg),
    joint_pos=joint_pos,
    joint_vel={".*": 0.0},
  )
  object_init_state = EntityCfg.InitialStateCfg(
    pos=tuple(float(v) for v in arr[n : n + 3]),
    rot=tuple(float(v) for v in arr[n + 3 : n + 7]),
  )
  return {
    "robot_init_state": robot_init_state,
    "object_init_state": object_init_state,
    "hand_y_deg": hand_y_deg,
    "size_scale": float(arr[n + 8]),
    "mass_kg": float(arr[n + 9]),
    "axis_idx": int(round(float(arr[n + 10]))),
  }