# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Interactive grasp pose editor for a dexterous hand + object pair.

Pick the pair with --hand (gaia20 | gaiapro) and --object. Open the native MuJoCo
viewer with the hand's actuator sliders in the left "Control" panel — 16 for
gaia20, 21 for gaiapro (the Pro thumb has a fifth joint). Two modes:

  EDIT (start): the object has NO collision and a FIXED rotation, and is pinned to
    its saved position every step — so dragging the hand sliders shapes the grasp
    without ever pushing / rotating the object. Use I/K/J/L/U/O to place the
    object (position only).
  SIM (SPACE): collision + gravity turn ON and the object is released — watch
    whether the fingers actually hold it. Press R to restore the frozen EDIT
    state (object back to its no-collision saved position) and keep tuning.

Press P anytime to print every joint angle + object pose + per-finger pad/back
contact summary (paste-ready). Hand that back to calibrate_grasp.py as a seed.
Press C to save the current initial state as a .npy file (default
<repo>/cache/<object>_initial_state.npy, override with --save-to); re-open one
with --from-npy PATH. Beyond that flat .npy this tool edits NO repo files.

THE SPIN AXIS (read this before choosing one)
---------------------------------------------
A red arrow through the object shows the axis the RL task will spin it about.
Two things are easy to conflate, so the tool states both every time you print:

  * WHICH axis it is  -- chosen in the object's OWN body frame (default +Z).
    Rotating the object with the RPY keys turns the object AND carries this axis
    with it, because the axis is defined body-locally. Pick "+Z" and the arrow
    always points along the nailong's own up direction, whatever pose you give it.

  * WHAT it is fixed to -- at TRAINING time the axis is resolved once into the
    PALM frame and then held fixed there. It is NOT re-read from the object as
    the object turns. So the task is "keep spinning about this palm-fixed
    direction", not "spin about whatever axis the object currently has". The
    difference matters: an axis re-read from the object would be maximised by
    letting the object flop over and roll, which is a degenerate solution.

    A palm-fixed axis is also what a blind policy can act on -- a world-fixed
    axis would be unobservable under the wrist randomization.

So: you choose the axis in the object frame, in the pose you consider "upright";
the trainer converts that to a palm-frame constant. The printout gives both.

Keys (focus the viewer window):
  P            print current config: joints + object pose + contacts + spin axis
  C            save current initial state as a .npy file (see --save-to)
  SPACE        start physics simulation (collision + gravity ON; test the grip)
  R            restore frozen EDIT state (object no-collision, saved pose)
  I / K        move object +Y / -Y   (EDIT position only)
  J / L        move object -X / +X
  U / O        move object +Z / -Z
  - / =        halve / double the position step size
  W / S        rotate object about WORLD X  (+/-)
  A / D        rotate object about WORLD Y  (+/-)
  Q / E        rotate object about WORLD Z  (+/-)
  UP / DOWN    roll the object about the spin axis X currently selects (OBJECT
               body frame, right-multiplied): UP rolls + (right-hand about the
               axis), DOWN rolls -. X picks which body axis (+Z/+Y/+X/...) to roll
               about, so e.g. X to +Z then UP/DOWN spins the object about ITS own
               z-axis regardless of its world pose.
  [ / ]        halve / double the rotation step size
  X            cycle the spin axis in the OBJECT body frame: +Z -> +Y -> +X -> -Z ...
  T            toggle the object's own X/Y/Z trihedron overlay (default ON).
               A SECOND, smaller trihedron with a white anchor sphere is drawn
               at the palm frame (hand ROOT body right_palm_link) — always on,
               since that is the frame axis_frame="palm" actually commands.
  1 / 2        object size scale down / up by 10 % (rebuilds the model)
  0            reset object rotation to identity

The HAND's wrist pitch (rotation about world Y) is NOT a key — it is baked into
the model at compile time, so it is set at launch with --y-angle-deg (absolute,
like --pitch-deg), and changing it is always a rebuild.

Usage:
  ./.pixi/envs/deploy/bin/python scripts/tools/pose_editor.py --from-v3
  ./.pixi/envs/deploy/bin/python scripts/tools/pose_editor.py --from-seed
  ./.pixi/envs/deploy/bin/python scripts/tools/pose_editor.py --from-seed --size-scale 2.0 --mass-kg 0.03
  ./.pixi/envs/deploy/bin/python scripts/tools/pose_editor.py --from-v4 --y-angle-deg 0    # v4 carried upright
  # Agility ball, real mass/size; press C to save, re-open with --from-npy:
  ./.pixi/envs/deploy/bin/python scripts/tools/pose_editor.py --object agility_ball --mass-kg 0.05 --size-scale 1.0
  ./.pixi/envs/deploy/bin/python scripts/tools/pose_editor.py --object agility_ball --from-npy cache/agility_ball_initial_state.npy
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

# Reuse the calibration tool's scene assembler + joint-name constants.
import calibrate_grasp as cg  # noqa: E402  (same scripts/tools dir on sys.path)
import mujoco
import mujoco.viewer
import numpy as np


def _object_pos(scene) -> np.ndarray:
  a = scene.obj_qpos_adr
  return scene.data.qpos[a : a + 3].copy()


def _fingertip_centroid(scene) -> np.ndarray:
  mujoco.mj_kinematics(scene.model, scene.data)
  pts = [
    scene.data.geom_xpos[scene.link4_geom_ids[f]]
    for f in ("thumb", "index", "middle")
    if f in scene.link4_geom_ids
  ]
  return np.mean(pts, axis=0)


def _print_pose(scene, axis_idx: int = 0, size_scale: float = 1.0) -> None:
  q = scene.data.qpos[scene.joint_qpos_adr]
  a = scene.obj_qpos_adr
  opos = scene.data.qpos[a : a + 3]
  oquat = scene.data.qpos[a + 3 : a + 7]
  names = scene.hand_spec.sim_joint_names
  print("\n" + "=" * 60)
  print("CURRENT POSE  (paste this back to me as the grasp seed)")
  print("=" * 60)
  print(f"hand_Y_deg = {math.degrees(scene.y_angle_rad):.1f}")
  print("joint_pos = {")
  for n, v in zip(names, q, strict=True):
    tag = "  # equality-driven" if n in scene.hand_spec.passive_joints else ""
    print(f'  "{n}": {v:.4f},{tag}')
  print("}")
  print(f"object_pos  = ({opos[0]:.4f}, {opos[1]:.4f}, {opos[2]:.4f})")
  print(
    f"object_quat = ({oquat[0]:.4f}, {oquat[1]:.4f}, "
    f"{oquat[2]:.4f}, {oquat[3]:.4f})"
  )
  # Distance from object centre to the palm frame (right_palm_link origin), the
  # frame axis_frame="palm" commands. Two readings: ``xpos`` is world-frame, so
  # subtracting gives a WORLD vector; rotating it by R_palm^T expresses the same
  # offset IN the palm frame, whose +z is the height above the palm plane — the
  # number the ball task's palm_distance (clear_z 0.09) / fingertip_drop
  # (floor_z 0.085) rewards are measured against.
  d = scene.data.xpos[scene.obj_body_id] - scene.data.xpos[scene.palm_body_id]
  d_palm = _quat_to_mat(scene.data.xquat[scene.palm_body_id]).T @ d
  print(
    f"object->palm dist = {np.linalg.norm(d) * 1000:7.2f} mm   "
    f"(world delta  x {d[0]:+.3f}  y {d[1]:+.3f}  z {d[2]:+.3f} m)"
  )
  print(
    f"  palm-frame delta x {d_palm[0]:+.3f}  y {d_palm[1]:+.3f}  "
    f"z {d_palm[2]:+.3f} m   (z = height above palm plane)"
  )
  # Fingertip contact summary: pad (指面) vs back (指背) contact per finger.
  ci = cg._classify_contacts(scene)
  n_primary = len(ci.pad_fingers & {"thumb", "index", "middle"})
  print(
    f"# pad_force={ci.pad_force:.2f}N  pad_fingers={ci.n_pad_fingers}  "
    f"back_force={ci.back_force:.2f}N  proximal_force={ci.proximal_force:.2f}N"
  )
  print(
    f"# pad(指面)={sorted(ci.pad_fingers)}  back(指背)={sorted(ci.back_fingers)}  "
    f"primary_pads={n_primary}/3  opposition={ci.opposition:.2f}  "
    f"{'OK ✅' if n_primary == 3 and not (ci.back_fingers & {'thumb','index','middle'}) else 'NOT-YET ❌ (need thumb+index+middle all PAD, no back)'}"
  )

  # ---- spin axis, both readings, plus a paste-ready task setup -------------
  axis_name, axis_local = _AXIS_CHOICES[axis_idx % len(_AXIS_CHOICES)]
  world = _axis_in_world(np.asarray(oquat), np.asarray(axis_local))
  palm = _axis_in_palm(np.asarray(oquat), np.asarray(axis_local), scene.y_angle_rad)
  print("-" * 60)
  print("SPIN AXIS")
  print(f"  chosen in OBJECT body frame : {axis_name}  {tuple(axis_local)}")
  print(f"  same axis in WORLD frame    : ({world[0]:+.5f}, {world[1]:+.5f}, {world[2]:+.5f})")
  print(f"  same axis in PALM frame     : ({palm[0]:+.5f}, {palm[1]:+.5f}, {palm[2]:+.5f})")
  print("  The trainer stores the PALM-frame vector and holds it fixed; it does")
  print("  NOT re-read the axis from the object as the object turns.")
  print("-" * 60)
  print("TASK SETUP  (paste into nailong_grasp_constants.py / env_cfgs.py)")
  print(f"OBJECT_SIZE_SCALE = {size_scale:.4f}")
  print("GRASP_JOINT_POS = {")
  for n, v in zip(names, q, strict=True):
    if n in scene.hand_spec.passive_joints:
      continue  # equality-driven, never commanded
    print(f'  ".*_{n.split("right_", 1)[-1]}": {v:.4f},')
  print("}")
  print(f"OBJECT_INIT_POS = ({opos[0]:.4f}, {opos[1]:.4f}, {opos[2]:.4f})")
  print(
    f"OBJECT_INIT_ROT = ({oquat[0]:.4f}, {oquat[1]:.4f}, "
    f"{oquat[2]:.4f}, {oquat[3]:.4f})"
  )
  print(f"SPIN_AXIS_LOCAL = {tuple(float(x) for x in axis_local)}  # {axis_name} in object frame")
  print(f"HAND_Y_DEG = {math.degrees(scene.y_angle_rad):.1f}")
  print("=" * 60 + "\n")


def save_initial_state_npy(
  path: Path | str,
  scene,
  y_angle_deg: float,
  object_name: str,
  size_scale: float,
  mass_kg: float,
  axis_idx: int = 0,
) -> Path:
  """Write the current initial state as a single ``.npy`` file.

  The file stores the same pose ``P`` prints, only machine-readable: the N
  joint angles (``hand_spec.sim_joint_names`` order, mimic-filled), the object
  pose, and the scalar setup (hand y-angle, size scale, mass, object, spin
  axis). ``load_initial_state_npy`` is the inverse.

  The layout is a fixed-position 1-D array so it stays a genuine dense ``.npy``
  (no object dtype / pickle)::

      [0:N]      joint angles q (hand_spec.sim_joint_names order)
      [N:N+3]    object pos xyz
      [N+3:N+7]  object quat wxyz
      [N+7]      hand y-angle (deg)
      [N+8]      object size scale
      [N+9]      object mass (kg)
      [N+10]     axis_idx (float, for the axis label)

  N is the hand's joint count (gaia20 20 -> 31 floats, gaiapro 21 -> 32). It is
  implicit in the layout, so reading a file REQUIRES the matching hand: parsing
  a gaiapro file with the gaia20 spec does not fail, it silently re-slices every
  field. Always pass the same ``--hand`` the file was saved with.

  ``object_name`` is not stored numerically -- it is recoverable from the
  caller's own state, and keeping the array rank-1 dense avoids any pickling.
  """
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  q = scene.data.qpos[scene.joint_qpos_adr]
  a = scene.obj_qpos_adr
  opos = scene.data.qpos[a : a + 3]
  oquat = scene.data.qpos[a + 3 : a + 7]
  arr = np.concatenate(
    [
      np.asarray(q).ravel(),
      np.asarray(opos).ravel(),
      np.asarray(oquat).ravel(),
      np.asarray([y_angle_deg, size_scale, mass_kg, float(axis_idx)]),
    ]
  ).astype(np.float64)
  np.save(path, arr)
  print(
    f"[save] initial state -> {path}  "
    f"({object_name}, {size_scale:.2f}x, {mass_kg:.3f} kg, "
    f"y={y_angle_deg:.1f} deg)"
  )
  return path


def load_initial_state_npy(path: Path | str, hand_spec=None) -> dict:
  """Inverse of ``save_initial_state_npy``: parse the fixed layout back.

  Returns a ``{joint_pos, object_pos, object_quat, hand_y_deg, size_scale,
  mass_kg, axis_idx}`` dict. ``joint_pos`` is keyed by the hand's full joint
  names (from ``hand_spec``) so it binds directly to ``_load_seed_pose``'s seed
  shape.

  ``hand_spec`` must be the hand the file was saved with; it defaults to gaia20
  for the 31-float files written before GaiaPro support existed.

  The joint count is the only free variable in the layout, so the file's total
  length pins it exactly -- a mismatch is rejected rather than silently
  re-slicing. That matters because a gaia20-shaped read of a gaiapro file would
  otherwise "succeed": the joints sit at the front, so you would get the first 20
  of 21 joints and object_pos would be built from the leftover joint angle.
  """
  names = (
    cg.GAIA20_SIM_JOINT_NAMES_20 if hand_spec is None else hand_spec.sim_joint_names
  )
  n = len(names)
  arr = np.load(path)
  if arr.ndim != 1:
    raise ValueError(f"{path}: expected a 1-D array, got ndim={arr.ndim}")
  if arr.size != n + 11:
    by_count = {len(s.sim_joint_names): name for name, s in cg._HAND_SPECS.items()}
    looks_like = by_count.get(arr.size - 11)
    hint = (
      f" -- this is a {arr.size - 11}-joint file, i.e. --hand {looks_like}"
      if looks_like
      else ""
    )
    raise ValueError(
      f"{path}: layout is {n}+11={n + 11} floats for hand "
      f"{'gaia20' if hand_spec is None else hand_spec.name} "
      f"(q + pos3 + quat4 + 4 scalars), got n={arr.size}{hint}"
    )
  joint_pos = {name: float(v) for name, v in zip(names, arr[:n], strict=True)}
  return {
    "joint_pos": joint_pos,
    "object_pos": tuple(float(v) for v in arr[n : n + 3]),
    "object_quat": tuple(float(v) for v in arr[n + 3 : n + 7]),
    "hand_y_deg": float(arr[n + 7]),
    "size_scale": float(arr[n + 8]),
    "mass_kg": float(arr[n + 9]),
    "axis_idx": int(round(float(arr[n + 10]))),
  }


# --------------------------------------------------------------------------- #
# Spin axis
# --------------------------------------------------------------------------- #
# Candidate spin axes, expressed in the OBJECT's own body frame. The training
# task derives its axis from exactly this choice plus the object's saved
# orientation, so what is picked here is what gets trained.
# Imported, not redeclared: the trainer resolves an axis label through this same
# dict, so a label printed by this editor and one passed to make_tip_spin_env_cfg
# cannot mean different things.
from stella_reorientation.tasks.tip_spin.mdp.spin_axis import (  # noqa: E402
  AXIS_CHOICES as _AXIS_CHOICE_MAP,
)

_AXIS_CHOICES: tuple[tuple[str, tuple[float, float, float]], ...] = tuple(
  _AXIS_CHOICE_MAP.items()
)

# Fallback hand y-angle (degrees) when no --from-* seed selects one and no
# explicit --y-angle-deg is given. The deploy default for a bare open-hand edit.
_DEFAULT_HAND_Y_DEG = -40.0


def _quat_to_zyx_euler_deg(q: np.ndarray) -> tuple[float, float, float]:
  """Object-frame ZYX (yaw-pitch-roll) Euler angles, degrees, from a wxyz quat.

  Standard aerospace convention: yaw=about local Z, pitch=about local Y,
  roll=about local X.  Pure numpy, no scipy dependency.
  """
  w, x, y, z = (float(v) for v in q)
  # (yaw)     = atan2(2(wz + xy), 1 - 2(y²+z²))
  # (pitch)    = asin( clamp(2(wy - zx), -1, 1))
  # (roll)     = atan2(2(wx + yz), 1 - 2(x²+y²))
  yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
  pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
  roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
  return yaw, pitch, roll


def _euler_zyx_deg_to_quat(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
  """Object-frame ZYX Euler angles -> wxyz quat.  A local (right-multiplied) rotation.

  q = q_yaw(X) ⊗ q_pitch(Y) ⊗ q_roll(Z)
  """
  yaw = math.radians(yaw_deg)
  pitch = math.radians(pitch_deg)
  roll = math.radians(roll_deg)
  cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
  cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
  cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
  return np.array([
    cy * cp * cr + sy * sp * sr,
    cy * cp * sr - sy * sp * cr,
    cy * sp * cr + sy * cp * sr,
    sy * cp * cr - cy * sp * sr,
  ])


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
  m = np.zeros(9, dtype=np.float64)
  mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
  return m.reshape(3, 3)


def _axis_in_world(obj_quat: np.ndarray, axis_local: np.ndarray) -> np.ndarray:
  """Body-frame axis -> world. R(q) @ a."""
  return _quat_to_mat(obj_quat) @ np.asarray(axis_local, dtype=np.float64)


def _axis_in_palm(
  obj_quat: np.ndarray, axis_local: np.ndarray, y_angle_rad: float
) -> np.ndarray:
  """The constant the trainer actually stores.

  The hand root is R_y(y_angle) in world, so a world direction maps into the palm
  frame by R_y(-y_angle). SpinRateReward computes this once from the saved default
  poses and then holds it fixed, which is why the printout shows it explicitly.
  """
  world = _axis_in_world(obj_quat, axis_local)
  q_hand_inv = np.array(cg.rot_y_quat(-float(y_angle_rad)), dtype=np.float64)
  return _quat_to_mat(q_hand_inv) @ world


def _rotate_world(quat: np.ndarray, axis_world: np.ndarray, angle: float) -> np.ndarray:
  """Apply a WORLD-frame rotation to an orientation: q_new = dq * q (left-multiply).

  World-frame keys left-multiply; a body-frame rotation would right-multiply.
  Getting this backwards is the classic bug here, so the two are never mixed.
  """
  dq = np.zeros(4, dtype=np.float64)
  mujoco.mju_axisAngle2Quat(dq, np.asarray(axis_world, dtype=np.float64), float(angle))
  out = np.zeros(4, dtype=np.float64)
  mujoco.mju_mulQuat(out, dq, np.asarray(quat, dtype=np.float64))
  return out / max(float(np.linalg.norm(out)), 1e-12)


def _rotate_local(quat: np.ndarray, axis_local: np.ndarray, angle: float) -> np.ndarray:
  """Apply an OBJECT-BODY-frame rotation: q_new = q * dq (right-multiply).

  The body frame rotates with the object, so rotating about the body +Z (or
  whichever axis X selected) carries the axis along — exactly what the UP/DOWN
  arrow keys want: spin the object about the currently selected spin axis.
  """
  dq = np.zeros(4, dtype=np.float64)
  mujoco.mju_axisAngle2Quat(
    dq, np.asarray(axis_local, dtype=np.float64), float(angle)
  )
  out = np.zeros(4, dtype=np.float64)
  mujoco.mju_mulQuat(out, np.asarray(quat, dtype=np.float64), dq)
  return out / max(float(np.linalg.norm(out)), 1e-12)


# Trihedron colours for BOTH the object's and the palm's X/Y/Z overlay
# (RGB = +X/+Y/+Z). The two trihedra share the RGB convention so which axis is
# which never depends on who owns the frame; the palm one is drawn at a smaller
# scale, plus a white anchor sphere, so the two frames can't be confused.
_TRIPOD_COLORS = (
  (0.95, 0.25, 0.25, 0.95),  # +X  red
  (0.25, 0.85, 0.30, 0.95),  # +Y  green
  (0.30, 0.45, 0.95, 0.95),  # +Z  blue
)


def _draw_body_trihedron(
  viewer, origin: np.ndarray, quat: np.ndarray, length: float
) -> None:
  """Overlay a body frame's own X/Y/Z (RGB) arrows at ``origin``.

  ``quat`` is the body's WORLD wxyz orientation, so the axes are rotated by it:
  the frame's own axes, drawn where it actually sits. Used twice — object body
  (rotates with the W/A/S/D/Q/E keys and the UP/DOWN roll) and palm root (the
  fixed hand frame the palm-axis task commands).
  """
  scn = viewer.user_scn
  origin = np.asarray(origin, dtype=np.float64)
  for axis_local, color in zip(
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), _TRIPOD_COLORS
  ):
    if scn.ngeom >= scn.maxgeom:
      return
    dir_w = _axis_in_world(np.asarray(quat, dtype=np.float64), np.asarray(axis_local))
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
      g,
      mujoco.mjtGeom.mjGEOM_ARROW,
      np.zeros(3),
      np.zeros(3),
      np.zeros(9),
      np.array(color, dtype=np.float32),
    )
    frm = origin
    to = origin + dir_w * length
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, length * 0.28, frm, to)
    scn.ngeom += 1


def _draw_palm_trihedron(
  viewer, origin: np.ndarray, quat: np.ndarray, length: float
) -> None:
  """Palm-frame X/Y/Z trihedron (white anchor sphere + longer arrows).

  Same RGB convention as the object's trihedron but drawn LONGER (0.7x of the
  spin-axis overlay length, vs the object trihedron's 0.25x), so the palm axes
  stand out past the fingers and up toward the object; the white anchor sphere
  marks the palm origin so which frame is which stays unambiguous. ``quat`` is
  the palm body's WORLD orientation (wxyz).
  """
  scn = viewer.user_scn
  origin = np.asarray(origin, dtype=np.float64)
  _draw_body_trihedron(viewer, origin, quat, length * 0.7)
  if scn.ngeom >= scn.maxgeom:
    return
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(
    g, mujoco.mjtGeom.mjGEOM_SPHERE, np.zeros(3), np.zeros(3),
    np.zeros(9), np.array([0.95, 0.95, 0.95, 0.9], dtype=np.float32),
  )
  g.size[:] = length * 0.14
  g.pos[:] = origin
  scn.ngeom += 1


def _draw_spin_axis(
  viewer, origin: np.ndarray, quat: np.ndarray, axis_world: np.ndarray,
  length: float, axes_on: bool = True, palm_pose: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
  """Overlay the spin axis (red arrow) and both frames' X/Y/Z trihedra.

  ``axes_on`` toggles the object's trihedron (Key T in the viewer); the red spin
  arrow is always drawn. ``quat`` is the object's world quaternion, needed to
  place the object trihedron in the body frame; it does NOT affect the spin
  axis. ``palm_pose``, when given, is ``(xpos, xquat)`` of the hand ROOT body
  (``right_palm_link`` — the palm frame): the smaller palm trihedron is then
  drawn at that origin so you can see the palm's own axes, the frame the palm-
  axis task actually commands, while orientation-relative to the object.
  """
  scn = viewer.user_scn
  scn.ngeom = 0
  if axes_on:
    _draw_body_trihedron(viewer, origin, quat, length * 0.25)
  if palm_pose is not None:
    palm_pos, palm_quat = palm_pose
    _draw_palm_trihedron(viewer, palm_pos, palm_quat, length)
  a = np.asarray(axis_world, dtype=np.float64)
  n = float(np.linalg.norm(a))
  if n < 1e-9:
    return
  a = a / n
  frm = np.asarray(origin, dtype=np.float64) - a * length * 0.5
  to = np.asarray(origin, dtype=np.float64) + a * length * 0.5
  if scn.ngeom >= scn.maxgeom:
    return
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(
    g,
    mujoco.mjtGeom.mjGEOM_ARROW,
    np.zeros(3),
    np.zeros(3),
    np.zeros(9),
    np.array([1.0, 0.15, 0.15, 0.9], dtype=np.float32),
  )
  mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, length * 0.06, frm, to)
  scn.ngeom += 1


# Object start height above the hand's fingertips: clear of the hand so nothing
# interpenetrates at launch. Use I/K/J/L/U/O to bring it down into the grasp.
_OBJECT_START_ABOVE_M = 0.20


def _park_object_above(scene) -> None:
  """Place the object ~20 cm above the fingertip centroid (collision-free)."""
  c = _fingertip_centroid(scene)
  a = scene.obj_qpos_adr
  scene.data.qpos[a : a + 3] = c + np.array([0.0, 0.0, _OBJECT_START_ABOVE_M])
  scene.data.qpos[a + 3 : a + 7] = [1.0, 0.0, 0.0, 0.0]
  scene.data.qvel[:] = 0.0
  mujoco.mj_forward(scene.model, scene.data)


# A relaxed, opened-out starting pose: fingers only lightly flexed and spread,
# so the hand begins "unfurled" and you close it onto the object with the
# sliders. joint_4 of non-thumb fingers is equality-driven and filled in.
_OPEN_SEED: dict[str, float] = {
  "right_thumb_joint_1": 0.0,
  "right_thumb_joint_2": 0.2,
  "right_thumb_joint_3": 0.2,
  "right_thumb_joint_4": 0.2,
  "right_index_joint_2": 0.4,
  "right_index_joint_3": 0.2,
  "right_middle_joint_2": 0.4,
  "right_middle_joint_3": 0.2,
  "right_ring_joint_2": 0.4,
  "right_ring_joint_3": 0.2,
  "right_little_joint_2": 0.4,
  "right_little_joint_3": 0.2,
}


# gaiapro has no hand-tuned seed yet, and its neutral home is all-zero (that IS
# GAIA_PRO_HAND_HOME_KEYFRAME), so it starts from the open home pose and you
# close the fingers in with the sliders.
_OPEN_SEED_BY_HAND: dict[str, dict[str, float]] = {
  "gaia20": _OPEN_SEED,
  "gaiapro": {n: 0.0 for n in cg._HAND_SPECS["gaiapro"].sim_joint_names},
}


def _open_seed_q(scene) -> np.ndarray:
  """Build the relaxed opened-out qpos from the per-hand open seed (mimic-filled)."""
  names = scene.hand_spec.sim_joint_names
  seed = _OPEN_SEED_BY_HAND[scene.hand_spec.name]
  idx = {n: i for i, n in enumerate(names)}
  q = np.zeros(len(names), dtype=np.float64)
  for name, val in seed.items():
    q[idx[name]] = val
  q = scene.hand_spec.fill_passive(q)
  return np.clip(q, scene.raw_lower, scene.raw_upper)


def _load_seed_pose(
  scene, seed: dict | None = None, carry_to_y_deg: float | None = None
) -> None:
  """Set the hand to cg.USER_SEED and place the object at its seed pose.

  Gives the interactive editor a strong 2/3-pad starting grasp so the user only
  has to nudge the last finger onto the object for a full 3-指面 pinch. Gravity
  is left as configured by the caller (start OFF to freeze while adjusting).
  """
  seed = cg.USER_SEED if seed is None else seed
  names = scene.hand_spec.sim_joint_names
  idx = {n: i for i, n in enumerate(names)}
  q = np.zeros(len(names), dtype=np.float64)
  for name, val in seed["joint_pos"].items():
    q[idx[name]] = val
  q = scene.hand_spec.fill_passive(q)
  q = np.clip(q, scene.raw_lower, scene.raw_upper)
  scene.data.qpos[scene.joint_qpos_adr] = q
  scene.data.ctrl[scene.act_ids] = q[scene.act_joint_idx]
  a = scene.obj_qpos_adr
  obj_pos = np.array(seed["object_pos"])
  obj_quat = np.array(seed["object_quat"])
  if carry_to_y_deg is not None and abs(carry_to_y_deg - seed["hand_y_deg"]) > 1e-9:
    # Rigidly carry the object with the wrist: decompose its pose into the hand
    # frame at the seed's angle, then re-place it at the new angle. The grasp
    # geometry is then identical and only the gravity direction has changed.
    import torch as _t

    from stella_reorientation.tasks.tip_spin.mdp.spin_axis import (
      carried_object_pose,
      hand_to_object_offsets,
    )

    ph = _t.tensor(cg._HAND_ROOT_POS, dtype=_t.float64).unsqueeze(0)
    qh0 = _t.tensor(
      cg.rot_y_quat(math.radians(seed["hand_y_deg"])), dtype=_t.float64
    ).unsqueeze(0)
    po = _t.tensor(obj_pos, dtype=_t.float64).unsqueeze(0)
    qo = _t.tensor(obj_quat, dtype=_t.float64).unsqueeze(0)
    r_in_hand, q_in_hand = hand_to_object_offsets(ph, qh0, po, qo)
    qh1 = _t.tensor(
      cg.rot_y_quat(math.radians(carry_to_y_deg)), dtype=_t.float64
    ).unsqueeze(0)
    p_new, q_new = carried_object_pose(ph, qh1, r_in_hand, q_in_hand)
    obj_pos = p_new[0].numpy()
    obj_quat = q_new[0].numpy()
    print(
      f"[carry] grasp rotated {seed['hand_y_deg']:.0f} -> {carry_to_y_deg:.0f} deg; "
      "hand<->object relative pose preserved"
    )
  scene.data.qpos[a : a + 3] = obj_pos
  scene.data.qpos[a + 3 : a + 7] = obj_quat
  scene.data.qvel[:] = 0.0
  mujoco.mj_forward(scene.model, scene.data)


def _object_collision_geom_ids(scene) -> list[int]:
  """Geom ids of the object's collision geoms (contype/conaffinity toggled).

  A list, not an int: an object whose shape is not convex needs several hulls
  (the hammer has a handle hull and a head hull), and toggling only the first
  would leave the rest colliding with the hand while the pose is dialled.
  """
  gids = [
    mujoco.mj_name2id(
      scene.model, mujoco.mjtObj.mjOBJ_GEOM, f"object/{name}"
    )
    for name in cg._object_collision_geom_names(scene.object_name)
  ]
  if -1 in gids:
    raise KeyError(
      f"{scene.object_name}: collision geom(s) "
      f"{cg._object_collision_geom_names(scene.object_name)} not found in the "
      f"scene -- the registry and the asset's spec have drifted apart"
    )
  return gids


def _set_object_collision(scene, gids: list[int], enabled: bool) -> None:
  """Enable/disable every object collision geom so it can't be pushed while editing."""
  for gid in gids:
    scene.model.geom_contype[gid] = 1 if enabled else 0
    scene.model.geom_conaffinity[gid] = 1 if enabled else 0


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--object", default="nailong", choices=sorted(cg._OBJECT_FACTORIES))
  p.add_argument(
    "--hand", default="gaia20", choices=sorted(cg._HAND_SPECS),
    help="Which hand to edit (gaia20 | gaiapro). gaiapro is the 21-joint hand. "
    "Must match the --hand a saved .npy was written with: the joint count is "
    "implicit in the file layout, so the wrong hand re-slices every field "
    "silently instead of failing.",
  )
  p.add_argument(
    "--y-angle-deg", type=float, default=None,
    help="Hand y-angle (wrist pitch about world Y, degrees). ABSOLUTE override "
    "on top of the loaded/saved pose, with the object rigidly carried to it — "
    "same semantics as --pitch-deg on the object. Default -40 deg.",
  )
  p.add_argument(
    "--mass-kg", type=float, default=None,
    help="Object mass in kg. Defaults to the object's registered training "
    "target (nailong 30 g, cube 120 g, dodecahedron/cylinder/strawberry 60 g, "
    "balls 50 g) — see cg._OBJECT_DEFAULT_MASS_KG.",
  )
  p.add_argument("--sim-dt", type=float, default=0.005)
  p.add_argument(
    "--size-scale", type=float, default=None,
    help="uniform object size multiplier (1.0 = authored size). Defaults to "
    "the object's registered training target — 1.0 for everything except the "
    "strawberry (~1.213x to reach a 60 mm belly). Mass is NOT derived from "
    "this; set --mass-kg separately so size and weight vary independently.",
  )
  p.add_argument(
    "--spin-axis", type=str, default="+Z",
    choices=[n for n, _ in _AXIS_CHOICES],
    help="spin axis in the OBJECT body frame; cycle live with X",
  )
  p.add_argument(
    "--from-v4", action="store_true",
    help="Start from the v4 grasp (five fingers, 2.15x nailong). Combine with "
    "--y-angle-deg to carry the WHOLE grasp to another wrist pitch: the object "
    "is re-placed so its pose RELATIVE to the hand is unchanged, which is what "
    "'rotate the setup upright' means. Gravity in the palm frame does change, "
    "so the grip may need re-tuning afterwards.",
  )
  p.add_argument(
    "--from-v3", action="store_true",
    help="Start from the v3 hand-tuned grasp: five fingers on a 2x-size nailong "
    "with the middle finger free. Implies --size-scale 2.0 and the v3 wrist "
    "angle unless those are given explicitly.",
  )
  p.add_argument(
    "--from-seed", action="store_true",
    help="Start from cg.USER_SEED (strong 2/3-pad grasp, object in place) "
    "instead of the open hand + parked object. Defaults to the seed's own "
    "hand_y_deg; an explicit --y-angle-deg overrides it (grasp carried "
    "rigidly). Nudge the last finger to reach a full 3-指面 pinch.",
  )
  p.add_argument(
    "--save-to", type=str, default=None,
    help="Where the C key writes the current initial state as a .npy file "
    "(e.g. cache/agility_ball_initial_state.npy). Defaults to "
    "<repo>/cache/<object>_initial_state.npy.",
  )
  p.add_argument(
    "--from-npy", type=str, default=None, metavar="PATH",
    help="Start from a previously saved .npy (save key C): restores joint "
        "angles + object pose + hand y-angle + size scale + mass. Overrides "
        "--from-v3/--from-v4/--from-seed.",
  )
  p.add_argument(
    "--yaw-deg", type=float, default=None,
    help="Override the OBJECT's own-frame yaw (rotation about its local Z), "
         "applied ON TOP of the loaded/saved pose. ZYX order: yaw(Z)->pitch(Y)->roll(X).",
  )
  p.add_argument(
    "--pitch-deg", type=float, default=None,
    help="Override the object's own-frame pitch (rotation about its local Y). "
         "Applied after yaw, in ZYX (yaw-pitch-roll) order, on top of the loaded pose.",
  )
  p.add_argument(
    "--roll-deg", type=float, default=None,
    help="Override the object's own-frame roll (rotation about its local X). "
         "Applied last in the ZYX (yaw-pitch-roll) convention, on top of the loaded pose.",
  )
  args = p.parse_args()
  args.hand_spec = cg.get_hand_spec(args.hand)
  if args.hand == "gaiapro" and (args.from_v3 or args.from_v4 or args.from_seed):
    raise NotImplementedError(
      "--from-v3/--from-v4/--from-seed 是 gaia20 的种子抓持；gaiapro 请从空手"
      "直接调，或用 --from-npy 重开之前保存的 gaiapro 抓持。"
    )
  args.loaded = None

  # Wrist resolution: an explicit --y-angle-deg is an ABSOLUTE override on every
  # seed (carried rigidly by _load_seed_pose so the grasp stays intact); without
  # it, each --from-* seed contributes its own default angle.
  if args.from_v4:
    y_angle_deg = (
      args.y_angle_deg if args.y_angle_deg is not None else cg.V4_SEED["hand_y_deg"]
    )
    if args.size_scale is None:
      args.size_scale = cg.V4_SEED["size_scale"]
  elif args.from_v3:
    y_angle_deg = (
      args.y_angle_deg if args.y_angle_deg is not None else cg.V3_SEED["hand_y_deg"]
    )
    if args.size_scale is None:  # untouched default -> take the seed's own scale
      args.size_scale = cg.V3_SEED["size_scale"]
  elif args.from_seed:
    y_angle_deg = (
      args.y_angle_deg if args.y_angle_deg is not None else cg.USER_SEED["hand_y_deg"]
    )
  else:
    y_angle_deg = args.y_angle_deg if args.y_angle_deg is not None else _DEFAULT_HAND_Y_DEG

  # Per-object DEFAULT mass / size, for when the user didn't pass --mass-kg /
  # --size-scale. (The --from-v4/--from-v3 branches above already filled
  # size_scale from their seed when it was unset.) Run BEFORE --from-npy, which
  # overrides both from the saved file.
  if args.mass_kg is None:
    args.mass_kg = cg._OBJECT_DEFAULT_MASS_KG[args.object]
  if args.size_scale is None:
    args.size_scale = cg._OBJECT_DEFAULT_SIZE_SCALE[args.object]

  size = {"s": float(args.size_scale)}
  axis_i = {"i": [n for n, _ in _AXIS_CHOICES].index(args.spin_axis)}

  # Default save location: <repo>/cache/<object>_initial_state.npy
  if args.save_to is None:
    args.save_to = str(Path(__file__).resolve().parents[2] / "cache" / f"{args.object}_initial_state.npy")

  # --from-npy: restore a saved initial state (joints + object pose + scalars).
  loaded = None
  if args.from_npy is not None:
    loaded = load_initial_state_npy(args.from_npy, args.hand_spec)
    size["s"] = loaded["size_scale"]
    args.size_scale = size["s"]
    args.mass_kg = loaded["mass_kg"]
    axis_i["i"] = loaded["axis_idx"] % len(_AXIS_CHOICES)
    # The wrist angle: the npy's own hand_y_deg is the default, but an explicit
    # --y-angle-deg overrides it (same absolute-override semantics as
    # --yaw/pitch/roll-deg on the object). The override is carried rigidly by
    # _load_seed_pose via carry_to_y_deg, so the grasp stays intact.
    if args.y_angle_deg is None:
      y_angle_deg = loaded["hand_y_deg"]
    args.from_v4 = args.from_v3 = args.from_seed = False  # npy wins
    args.loaded = loaded  # read back in _session
    print(
      f"[from-npy] {args.from_npy}: y={y_angle_deg:.1f} deg, "
      f"size={size['s']:.3f}, mass={args.mass_kg:.3f} kg, "
      f"axis={_AXIS_CHOICES[axis_i['i']][0]}"
    )
  # Carried across the resize so a rebuild does not lose the pose being edited.
  carry: dict = {}

  while True:
    # The wrist angle never changes mid-session anymore (that is --y-angle-deg's
    # job, launch-time only), so y_angle_deg is constant across rebuilds.
    if _session(args, y_angle_deg, size, axis_i, carry) != "resize":
      return 0


def _session(args, y_angle_deg, size, axis_i, carry) -> str:
  """One viewer session. Returns "resize" if the model must be rebuilt."""
  scene = cg.build_calib_scene(
    math.radians(y_angle_deg), args.mass_kg, args.sim_dt, size["s"],
    object_name=args.object, hand_spec=args.hand_spec,
  )
  if carry:
    scene.data.qpos[scene.joint_qpos_adr] = carry["q20"]
    scene.data.ctrl[scene.act_ids] = carry["q20"][scene.act_joint_idx]
    ca = scene.obj_qpos_adr
    scene.data.qpos[ca : ca + 3] = carry["pos"]
    scene.data.qpos[ca + 3 : ca + 7] = carry["quat"]
    scene.data.qvel[:] = 0.0
    mujoco.mj_forward(scene.model, scene.data)
  elif args.from_npy is not None:
    _load_seed_pose(scene, args.loaded, carry_to_y_deg=y_angle_deg)
  elif args.from_v4:
    # Carry-to target = the RESOLVED y_angle_deg (v4's own default when no
    # explicit override), so --y-angle-deg works identically on every seed.
    _load_seed_pose(scene, cg.V4_SEED, carry_to_y_deg=y_angle_deg)
  elif args.from_v3:
    _load_seed_pose(scene, cg.V3_SEED, carry_to_y_deg=y_angle_deg)
  elif args.from_seed:
    _load_seed_pose(scene, carry_to_y_deg=y_angle_deg)
  else:
    # Seed the hand OPEN (unfurled) so you close it onto the object with sliders.
    q20 = _open_seed_q(scene)
    scene.data.qpos[scene.joint_qpos_adr] = q20
    scene.data.ctrl[scene.act_ids] = q20[scene.act_joint_idx]
    # Park the object ~20 cm above the fingertips so it does not hit the hand at
    # launch; use the I/K/J/L/U/O keys to bring it down into the grasp.
    _park_object_above(scene)

  obj_gids = _object_collision_geom_ids(scene)
  saved_g = scene.model.opt.gravity.copy()
  a = scene.obj_qpos_adr
  hs = args.hand_spec
  print(
    f"[scene] hand={hs.name} — {len(hs.sim_joint_names)} joints, "
    f"{len(hs.action_joint_names)} actuated, "
    f"{len(hs.passive_joints)} equality-driven; object={args.object} "
    f"({args.mass_kg * 1000:.0f} g, scale {size['s']:.3f}); "
    f"save-to={args.save_to}"
  )

  # Authoritative EDIT-mode object pose: adjust position via keys, rotation FIXED.
  # In EDIT mode the object has NO collision and is pinned here every step, so
  # moving the hand sliders never rotates or displaces it. SPACE runs physics;
  # R restores this frozen state.
  edit_obj = {
    "pos": scene.data.qpos[a : a + 3].copy(),
    "quat": scene.data.qpos[a + 3 : a + 7].copy(),  # kept fixed
  }
  # --yaw/pitch/roll-deg: ABSOLUTE object-frame ZYX re-orientation, overriding
  # whatever was loaded (npy seed, v3/v4/from-seed, or hanging pose). The loaded
  # quat is decomposed into (yaw, pitch, roll) = angles about the object's OWN
  # Z/Y/X axes; each angle that was given replaces its decomposed value; the rest
  # are carried over unchanged. Mirrors --y-angle-deg semantics: you say the
  # angles you want, not a delta from the loaded pose.
  if args.yaw_deg is not None or args.pitch_deg is not None or args.roll_deg is not None:
    y, p, r = _quat_to_zyx_euler_deg(edit_obj["quat"])
    y = args.yaw_deg if args.yaw_deg is not None else y
    p = args.pitch_deg if args.pitch_deg is not None else p
    r = args.roll_deg if args.roll_deg is not None else r
    edit_obj["quat"] = _euler_zyx_deg_to_quat(y, p, r)
    print(
      f"[euler] object frame set to yaw={y:.2f} pitch={p:.2f} roll={r:.2f} deg "
      f"(ZYX order, about the object's own axes)"
    )
  mode = {"v": "edit"}  # "edit" (frozen, no collision) or "sim" (physics)
  step = {"m": 0.005}  # object translation step, metres
  rstep = {"r": math.radians(5.0)}  # object rotation step, radians
  axes_on = {"v": True}  # object X/Y/Z triplehedron overlay (T toggles)
  # The key callback runs on the VIEWER thread; mutating model/data there while
  # mj_step runs on the main thread corrupts the constraint allocation (nefc
  # under-allocation -> segfault). So the callback ONLY queues intents here and
  # the main loop (single-threaded with mj_step) applies them.
  pending = {
    "mode": None,
    "delta": np.zeros(3),
    "print": False,
    "save": False,
    "rot": [],       # list of (world_axis, angle) rotations
    "roll": [],      # list of (object_body_axis, angle) — UP/DOWN arrows
    "axis": False,   # cycle spin axis
    "resize": 0.0,   # multiplicative size change
    "rotreset": False,
  }

  def apply_edit() -> None:
    mode["v"] = "edit"
    _set_object_collision(scene, obj_gids, False)
    scene.model.opt.gravity[:] = 0.0
    scene.data.qpos[a : a + 3] = edit_obj["pos"]
    scene.data.qpos[a + 3 : a + 7] = edit_obj["quat"]
    scene.data.qvel[:] = 0.0
    mujoco.mj_forward(scene.model, scene.data)
    print("[mode] EDIT — object frozen, no collision (fixed rot). Adjust freely.")

  def apply_sim() -> None:
    mode["v"] = "sim"
    # Lock the current hand pose: write the manually-dialled joint angles from
    # qpos back into ctrl. Without this the position servos snap every joint
    # back to ctrl on the first physics step -- and since gaiapro starts from an
    # all-zero ctrl (dragging the Joint sliders changes qpos, not Control), the
    # fingers would be yanked straight open the instant gravity comes on.
    scene.data.ctrl[scene.act_ids] = scene.data.qpos[scene.joint_qpos_adr][
      scene.act_joint_idx
    ]
    _set_object_collision(scene, obj_gids, True)
    scene.model.opt.gravity[:] = saved_g
    scene.data.qvel[:] = 0.0
    mujoco.mj_forward(scene.model, scene.data)
    print("[mode] SIM — physics ON, ctrl locked to current grasp. R=restore.")

  apply_edit()  # start frozen

  _KEY_DELTA = {
    "i": (0.0, 1.0, 0.0), "k": (0.0, -1.0, 0.0),
    "j": (-1.0, 0.0, 0.0), "l": (1.0, 0.0, 0.0),
    "u": (0.0, 0.0, 1.0), "o": (0.0, 0.0, -1.0),
  }
  # WORLD-frame rotation keys: (axis, sign). Applied by left-multiplication.
  _KEY_ROT = {
    "w": ((1.0, 0.0, 0.0), +1.0), "s": ((1.0, 0.0, 0.0), -1.0),
    "a": ((0.0, 1.0, 0.0), +1.0), "d": ((0.0, 1.0, 0.0), -1.0),
    "q": ((0.0, 0.0, 1.0), +1.0), "e": ((0.0, 0.0, 1.0), -1.0),
  }

  def key_cb(keycode: int) -> None:
    # VIEWER-THREAD context: only queue intents / adjust plain-Python state.
    ch = chr(keycode) if 0 <= keycode < 0x110000 else ""
    lc = ch.lower()
    if lc == "p":
      pending["print"] = True
    elif lc == "c":
      pending["save"] = True
    elif keycode == 32:  # SPACE — start physics simulation
      pending["mode"] = "sim"
    elif lc == "r":  # restore frozen no-collision edit state
      pending["mode"] = "edit"
    elif lc in _KEY_DELTA:
      pending["delta"] = pending["delta"] + np.array(_KEY_DELTA[lc]) * step["m"]
    elif ch == "-":
      step["m"] = max(0.0005, step["m"] / 2.0)
      print(f"[step] object move step = {step['m'] * 1000:.1f} mm")
    elif ch in ("=", "+"):
      step["m"] = min(0.04, step["m"] * 2.0)
      print(f"[step] object move step = {step['m'] * 1000:.1f} mm")
    elif lc in _KEY_ROT:
      ax, sign = _KEY_ROT[lc]
      pending["rot"].append((ax, sign * rstep["r"]))
    elif keycode in (264, 265):  # GLFW UP(265)/DOWN(264) — roll about the object's
      # own body axis currently selected by X. Queued only: applied in the main
      # loop with a right-multiply (_rotate_local), unlike the world W/A/S/D/Q/E.
      sign = +1.0 if keycode == 265 else -1.0
      pending["roll"].append(
        (tuple(_AXIS_CHOICES[axis_i["i"]][1]), sign * rstep["r"])
      )
    elif ch == "[":
      rstep["r"] = max(math.radians(0.5), rstep["r"] / 2.0)
      print(f"[step] object rotation step = {math.degrees(rstep['r']):.1f} deg")
    elif ch == "]":
      rstep["r"] = min(math.radians(45.0), rstep["r"] * 2.0)
      print(f"[step] object rotation step = {math.degrees(rstep['r']):.1f} deg")
    elif lc == "x":
      pending["axis"] = True
    elif lc == "t":
      axes_on["v"] = not axes_on["v"]
      print(
        "[axes] object X/Y/Z trihedron overlay "
        + ("ON" if axes_on["v"] else "OFF")
      )
    elif ch == "1":
      pending["resize"] = pending["resize"] - 1.0
    elif ch == "2":
      pending["resize"] = pending["resize"] + 1.0
    elif ch == "0":
      pending["rotreset"] = True

  def drain_pending() -> None:
    # MAIN-THREAD context: safe to mutate model/data (no concurrent mj_step).
    delta = pending["delta"]
    if np.any(delta):
      edit_obj["pos"] = edit_obj["pos"] + delta
      pending["delta"] = np.zeros(3)
      if mode["v"] == "sim":
        print("[note] position saved; press R to restore & apply (in SIM now).")
    if pending["rot"]:
      for ax, ang in pending["rot"]:
        edit_obj["quat"] = _rotate_world(edit_obj["quat"], np.array(ax), ang)
      pending["rot"] = []
      if mode["v"] == "sim":
        print("[note] rotation saved; press R to restore & apply (in SIM now).")
    if pending["roll"]:
      for ax, ang in pending["roll"]:
        edit_obj["quat"] = _rotate_local(edit_obj["quat"], np.array(ax), ang)
      pending["roll"] = []
      if mode["v"] == "sim":
        print("[note] roll saved; press R to restore & apply (in SIM now).")
    if pending["rotreset"]:
      edit_obj["quat"] = np.array([1.0, 0.0, 0.0, 0.0])
      pending["rotreset"] = False
      print("[rot] object rotation reset to identity")
    if pending["axis"]:
      axis_i["i"] = (axis_i["i"] + 1) % len(_AXIS_CHOICES)
      pending["axis"] = False
      nm, loc = _AXIS_CHOICES[axis_i["i"]]
      w = _axis_in_world(edit_obj["quat"], np.array(loc))
      print(
        f"[axis] spin axis = {nm} in the OBJECT body frame "
        f"-> world ({w[0]:+.3f}, {w[1]:+.3f}, {w[2]:+.3f})"
      )
    if pending["mode"] == "sim" and mode["v"] != "sim":
      apply_sim()
    elif pending["mode"] == "edit":
      apply_edit()
    pending["mode"] = None
    if pending["print"]:
      _print_pose(scene, axis_i["i"], size["s"])
      pending["print"] = False
    if pending["save"]:
      save_initial_state_npy(
        Path(args.save_to),
        scene,
        y_angle_deg,
        args.object,
        size["s"],
        args.mass_kg,
        axis_idx=axis_i["i"],
      )
      pending["save"] = False

  print(
    "[pose-editor] EDIT mode: object frozen & mass-free (fixed rotation).\n"
    "  Drag left 'Control' sliders to shape the hand — the object won't move.\n"
    "  I/K = +/- Y   J/L = +/- X   U/O = +/- Z   - / = : step   "
    "[ / ] = rot step  W/S/A/D/Q/E = WORLD rotation  "
    "UP/DOWN = roll about axis X selects  SPACE = sim  R = restore frozen  "
    "P = print  C = save .npy  T = toggle X/Y/Z axes  close window to exit."
  )
  dt = scene.model.opt.timestep
  with mujoco.viewer.launch_passive(
    scene.model, scene.data, key_callback=key_cb, show_left_ui=True
  ) as v:
    while v.is_running():
      if pending["resize"]:
        # Changing mesh scale means recompiling the model, so it cannot be done
        # from the viewer thread or mid-step. Save the pose, leave the session,
        # and main() rebuilds and re-enters with the same state.
        factor = 1.1 ** pending["resize"]
        size["s"] = float(np.clip(size["s"] * factor, 0.2, 6.0))
        carry["q20"] = scene.data.qpos[scene.joint_qpos_adr].copy()
        carry["pos"] = edit_obj["pos"].copy()
        carry["quat"] = edit_obj["quat"].copy()
        print(f"[size] object size scale = {size['s']:.3f} (rebuilding model)")
        return "resize"
      drain_pending()
      if mode["v"] == "edit":
        # Pin the object so hand-slider contact can never move/rotate it.
        scene.data.qpos[a : a + 3] = edit_obj["pos"]
        scene.data.qpos[a + 3 : a + 7] = edit_obj["quat"]
        scene.data.qvel[:] = 0.0
      mujoco.mj_step(scene.model, scene.data)
      _draw_spin_axis(
        v,
        scene.data.qpos[a : a + 3],
        scene.data.qpos[a + 3 : a + 7],
        _axis_in_world(
          scene.data.qpos[a + 3 : a + 7],
          np.array(_AXIS_CHOICES[axis_i["i"]][1]),
        ),
        0.12 * max(size["s"], 0.5),
        axes_on=axes_on["v"],
        # The palm frame = hand ROOT body (right_palm_link): the axes the
        # palm-axis task commands, drawn smaller with a white anchor sphere.
        palm_pose=(
          scene.data.xpos[scene.palm_body_id],
          scene.data.xquat[scene.palm_body_id],
        ),
      )
      v.sync()
      time.sleep(dt)
  return "done"


if __name__ == "__main__":
  raise SystemExit(main())
