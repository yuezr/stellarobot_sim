# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Page through a grasp cache in the native MuJoCo viewer, one row at a time.

``cache/<stem>_n<N>.npy`` is an ``(N_rows, n_joints + 11)`` stack of the SAME row
layout ``pose_editor``'s C key saves (``npy_grasp_io``: joints, object pos, object
quat, hand y-angle, size, mass, axis), so every row is a complete pose and this
tool is a pager over them: it writes row ``i`` into a hand + object scene and lets
UP/DOWN step through.

It reads and never writes -- no .npy, no manifest, no scene cache. Nothing here
can change what training sees.

THE NUMBER IN THE CORNER
------------------------
The overlay text shows, for every row, the angle between the object's own
``--axis`` and the PALM NORMAL. For the hammer ``--axis z`` IS the handle
(``HAMMER_HANDLE_AXIS_LOCAL``),
so that angle is exactly the quantity the gate's ``handle_not_perpendicular``
screen thresholds -- and the threshold shown beside it is read from the manifest
next to the .npy rather than duplicated here, so the verdict is the one the cache
actually claims. 90 deg = the handle lies in the palm plane; 0 deg = it points
straight out of the palm face. (The identity pose measures 90, not 0: the natural
mistake, so the overlay arrows are there to check it against.)

It is recomputed from the live sim, not from the gate's npz: the palm frame is the
hand ROOT body (``right_palm_link``) and its +X IS the palm normal -- corroborated
three ways in this repo (``adapter.PALM_CONTACT_NORMAL``, the canonical box's
x in [0.055, 0.100], and the collector's ``COLLECTOR_MIN_PALM_FRAME_X_M``).

Keys (focus the viewer window):
  UP / DOWN     next / previous row
  RIGHT / LEFT  +10 / -10 rows
  HOME / END    first / last row
  R             re-apply the current row (undo a SPACE release)
  SPACE         toggle physics: release the object and watch whether it holds
  Q / ESC       quit

The wrist angle is baked into the model at compile time (``build_calib_scene``
takes ``y_angle_rad``), so a cache whose ``hand_y_deg`` column varies would need a
rebuild -- a new window -- per row. Every collector cache takes that column from
one tuned grasp and is constant; a varying one is refused up front instead of
being rendered at the wrong wrist.

Usage:
  ./.pixi/envs/deploy/bin/python scripts/tools/view_grasp_cache.py
  ./.pixi/envs/deploy/bin/python scripts/tools/view_grasp_cache.py --row 40
  ./.pixi/envs/deploy/bin/python scripts/tools/view_grasp_cache.py \
      --cache cache/<stem>_n<N>.npy --object <registry name>
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

# Reuse the calibration tool's scene assembler + hand/object registries.
import calibrate_grasp as cg  # noqa: E402  (same scripts/tools dir on sys.path)
import mujoco
import mujoco.viewer
import numpy as np
from stella_reorientation.assets.objects.inhand_object.npy_grasp_io import (
  grasp_row_slices,
  grasp_row_width,
)

# GLFW key codes as the viewer passes them through (raw codes, not characters).
_KEY_ESC = 256
_KEY_RIGHT, _KEY_LEFT, _KEY_DOWN, _KEY_UP = 262, 263, 264, 265
_KEY_HOME, _KEY_END = 268, 269
_KEY_SPACE = 32

_DEFAULT_CACHE = (
  Path(__file__).resolve().parents[2]
  / "cache"
  / "cube_grasps_gaiapro_hammer_n20000.npy"
)

_AXIS_VECTORS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}

_COLOR_AXIS = (0.95, 0.25, 0.25, 0.95)  # the object's own --axis (hammer: handle)
_COLOR_NORMAL = (0.30, 0.45, 0.95, 0.95)  # the palm normal
# Overlay lengths in m. The axis arrow runs +/- this far from the object's
# origin, so it has to clear the 172 mm hammer, whose origin is its bbox centre.
_AXIS_ARROW_HALF = 0.15
_NORMAL_ARROW_LEN = 0.18
_ARROW_WIDTH = 0.008


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
  """Row-major 3x3 ``world_from_body`` for a wxyz quaternion."""
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, np.asarray(quat, dtype=np.float64))
  return m.reshape(3, 3)


def _body_rotation(data: mujoco.MjData, body_id: int) -> np.ndarray:
  """``world_from_body`` for a body, from the last kinematics pass."""
  return _quat_to_mat(data.xquat[body_id])


def _read_manifest(cache_path: Path) -> dict | None:
  """The manifest written beside ``cache_path``, or ``None`` when there is none.

  A screened cache carries one (``grasp_cache.validate_qualified_cache`` is its
  reader); a cache the in-repo collector wrote does not. Absence is not an error
  here -- this tool pages through whatever rows the file holds either way -- but
  it does mean there is no claim to show the display against.
  """
  side = Path(f"{cache_path}.json")
  if not side.is_file():
    return None
  return json.loads(side.read_text())


def _apply_row(scene: cg.CalibScene, row: np.ndarray, cols: dict) -> None:
  """Write one cache row into the scene and forward the kinematics.

  Mirrors ``reset_grasp_from_cache`` at reset, minus the wrist pitch draw: joints
  and object pose, both as-is. ``ctrl`` is set to the same joints so a later SPACE
  does not snap the fingers open -- the actuators are position servos tracking
  ``ctrl``, not the ``qpos`` written here (the same reason ``pose_editor`` locks
  ctrl before switching to SIM).
  """
  joints = np.asarray(row[cols["joint_pos"]], dtype=np.float64)
  scene.data.qpos[scene.joint_qpos_adr] = joints
  a = scene.obj_qpos_adr
  scene.data.qpos[a : a + 3] = row[cols["object_pos"]]
  scene.data.qpos[a + 3 : a + 7] = row[cols["object_quat"]]
  scene.data.qvel[:] = 0.0
  scene.data.ctrl[scene.act_ids] = joints[scene.act_joint_idx]
  mujoco.mj_forward(scene.model, scene.data)


def _palm_frame_metrics(
  scene: cg.CalibScene, axis_local: np.ndarray
) -> tuple[float, float]:
  """``(angle_deg, palm_frame_x_m)`` for the object in the scene, right now.

  ``angle_deg`` is between the object's own ``axis_local`` and the palm NORMAL.
  The sign is folded by the ``abs``: a handle has two ends and 90 deg ("in the
  palm plane") is 90 deg whichever end is measured -- the same fold the gate's
  ``handle_perpendicularity_deg`` applies. Written out here rather than calling
  that function because it is hardcoded to the hammer's handle axis while this
  takes any; for ``axis_local = +z`` on the hammer the two agree to 2e-6 deg
  (float32) across all 190 shipped rows, and to 1e-14 with the same transform in
  float64. Re-check that if either side's geometry is ever touched.

  ``palm_frame_x_m`` is the object's position along that same normal, the "how
  far off the palm" quantity the collector thresholds at 0.04 m.
  """
  r_palm = _body_rotation(scene.data, scene.palm_body_id)
  a = scene.obj_qpos_adr
  p_obj = np.asarray(scene.data.qpos[a : a + 3], dtype=np.float64)
  r_obj = _quat_to_mat(np.asarray(scene.data.qpos[a + 3 : a + 7], dtype=np.float64))
  axis_palm = r_palm.T @ (r_obj @ np.asarray(axis_local, dtype=np.float64))
  p_palm = np.asarray(scene.data.xpos[scene.palm_body_id], dtype=np.float64)
  palm_x = float((r_palm.T @ (p_obj - p_palm))[0])
  cos = min(1.0, abs(float(axis_palm[0])))
  return math.degrees(math.acos(cos)), palm_x


def _arrow(scn, frm: np.ndarray, to: np.ndarray, color: tuple) -> None:
  """Append one arrow to the viewer's user scene (silently, if it is full)."""
  if scn.ngeom >= scn.maxgeom:
    return
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(
    g,
    mujoco.mjtGeom.mjGEOM_ARROW,
    np.zeros(3),
    np.zeros(3),
    np.zeros(9),
    np.array(color, dtype=np.float32),
  )
  mujoco.mjv_connector(
    g,
    mujoco.mjtGeom.mjGEOM_ARROW,
    _ARROW_WIDTH,
    np.asarray(frm, dtype=np.float64),
    np.asarray(to, dtype=np.float64),
  )
  scn.ngeom += 1


def _draw_overlay(viewer, scene: cg.CalibScene, axis_local: np.ndarray) -> None:
  """Red = the object's own axis, blue = the palm normal, both from the object.

  These are the two directions the printed angle is measured between, so the
  number can be checked against the picture instead of taken on faith. They share
  the object's origin and both overshoot the mesh, which is what makes them
  visible at all -- overlay geoms are depth-tested, so an arrow drawn from the
  centre outward is hidden inside an opaque object for its whole length.
  """
  scn = viewer.user_scn
  scn.ngeom = 0
  a = scene.obj_qpos_adr
  p_obj = np.asarray(scene.data.qpos[a : a + 3], dtype=np.float64)
  r_obj = _quat_to_mat(np.asarray(scene.data.qpos[a + 3 : a + 7], dtype=np.float64))
  axis_world = r_obj @ np.asarray(axis_local, dtype=np.float64)
  normal_world = _body_rotation(scene.data, scene.palm_body_id)[:, 0]
  # The axis arrow runs through the object (+/-), so both ends clear the mesh.
  _arrow(
    scn,
    p_obj - axis_world * _AXIS_ARROW_HALF,
    p_obj + axis_world * _AXIS_ARROW_HALF,
    _COLOR_AXIS,
  )
  _arrow(scn, p_obj, p_obj + normal_world * _NORMAL_ARROW_LEN, _COLOR_NORMAL)


def _browse(scene: cg.CalibScene, rows: np.ndarray, cols: dict, ctx: dict) -> None:
  """Page through ``rows`` until the window closes."""
  total = rows.shape[0]
  axis_local = np.asarray(_AXIS_VECTORS[ctx["axis"]], dtype=np.float64)
  state = {"row": ctx["start_row"], "sim": False}
  move = {"n": 0}
  goto = {"i": None}
  reapply = {"v": False}
  quit_ = {"v": False}

  def key_cb(keycode: int) -> None:
    # VIEWER-THREAD context: queue intents only. The main thread runs mj_step and
    # is the only one allowed to touch model/data.
    ch = chr(keycode) if 0 <= keycode < 0x110000 else ""
    lc = ch.lower()
    if keycode == _KEY_UP:
      move["n"] += 1
    elif keycode == _KEY_DOWN:
      move["n"] -= 1
    elif keycode == _KEY_RIGHT:
      move["n"] += 10
    elif keycode == _KEY_LEFT:
      move["n"] -= 10
    elif keycode == _KEY_HOME:
      goto["i"] = 0
    elif keycode == _KEY_END:
      goto["i"] = total - 1
    elif lc == "r":
      reapply["v"] = True
    elif keycode == _KEY_SPACE:
      state["sim"] = not state["sim"]
      print(
        "[mode] SIM -- released; watch whether the fingers hold it."
        if state["sim"]
        else "[mode] VIEW -- frozen at the cache row."
      )
    elif lc == "q" or keycode == _KEY_ESC:
      quit_["v"] = True

  print(
    "[cache-view] UP/DOWN = row +/-1   LEFT/RIGHT = -/+10   HOME/END = first/last\n"
    "             SPACE = release to physics   R = re-apply row   Q/ESC = quit\n"
    f"             red arrow = the object's own +{ctx['axis'].upper()} "
    "(the hammer's handle); blue = the palm normal. The corner shows the angle."
  )

  with mujoco.viewer.launch_passive(
    scene.model, scene.data, key_callback=key_cb, show_left_ui=True
  ) as v:
    v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    v.cam.lookat[:] = scene.data.xpos[scene.palm_body_id]
    v.cam.distance = 0.45
    v.cam.azimuth = 135.0
    v.cam.elevation = -20.0
    dt = scene.model.opt.timestep

    def apply() -> None:
      _apply_row(scene, rows[state["row"]], cols)
      state["sim"] = False

    apply()
    while v.is_running() and not quit_["v"]:
      target = goto["i"]
      if target is None and move["n"]:
        target = state["row"] + move["n"]
      if target is not None or reapply["v"]:
        if target is not None:
          state["row"] = int(np.clip(target, 0, total - 1))
        move["n"] = 0
        goto["i"] = None
        reapply["v"] = False
        apply()
      if state["sim"]:
        mujoco.mj_step(scene.model, scene.data)
      # In view mode nothing steps, so ``data`` still holds exactly the row
      # ``apply`` wrote -- no re-pin needed, and the Control sliders (which write
      # ctrl) cannot move it.
      angle, palm_x = _palm_frame_metrics(scene, axis_local)
      limit = ctx["min_angle"]
      head = (
        f"row {state['row']}/{total - 1}"
        f"{'   [SIM]' if state['sim'] else ''}"
      )
      body = f"axis vs palm normal  {angle:5.1f} deg"
      if limit is not None:
        body += f"  ({'OK' if angle >= limit - 1e-6 else 'BELOW'} {limit:.1f})"
      body += f"   palm-frame x {palm_x * 1000:6.1f} mm"
      v.set_texts(
        (
          mujoco.mjtFontScale.mjFONTSCALE_150,
          mujoco.mjtGridPos.mjGRID_TOPLEFT,
          head,
          body,
        )
      )
      _draw_overlay(v, scene, axis_local)
      v.sync()
      time.sleep(dt)


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--cache", default=str(_DEFAULT_CACHE), help="the .npy to browse")
  p.add_argument(
    "--object", default=None, choices=sorted(cg._OBJECT_FACTORIES),
    help="which in-hand object the rows were collected on. Default: the "
    "manifest's family_name. A mismatch is refused rather than rendered -- the "
    "rows carry the OBJECT's pose, so a foreign object builds a scene where the "
    "grasp is nowhere near it (and says nothing about it while doing so).",
  )
  p.add_argument(
    "--hand", default="gaiapro", choices=sorted(cg._HAND_SPECS),
    help="which hand the cache was collected for. The joint count is implicit in "
    "the row width, so the wrong hand re-slices every field silently.",
  )
  p.add_argument("--row", type=int, default=0, help="row to open on (clamped)")
  p.add_argument(
    "--axis", default="z", choices=sorted(_AXIS_VECTORS),
    help="the object's OWN body axis to measure against the palm normal. z is "
    "the default because z IS the hammer's handle (HAMMER_HANDLE_AXIS_LOCAL); "
    "the sign does not matter (folded by an abs).",
  )
  p.add_argument("--sim-dt", type=float, default=0.005)
  args = p.parse_args()

  cache_path = Path(args.cache).expanduser()
  if not cache_path.is_file():
    raise SystemExit(f"{cache_path}: no such cache")

  hand_spec = cg.get_hand_spec(args.hand)
  n_joints = len(hand_spec.sim_joint_names)
  width = grasp_row_width(n_joints)
  rows = np.load(cache_path)
  if rows.ndim != 2 or rows.shape[1] != width:
    raise SystemExit(
      f"{cache_path}: expected an (N, {width}) cache for the {args.hand} hand "
      f"({n_joints} joints + 11 trailing), got shape {tuple(rows.shape)}. A "
      "wrong-hand or wrong-generation file re-slices into plausible joint angles "
      "and a plausible object pose, so this is refused rather than reshaped."
    )
  cols = grasp_row_slices(n_joints)

  manifest = _read_manifest(cache_path)
  if manifest is None:
    object_name = args.object or "hammer"
    size_scale = float(rows[0][cols["size_scale"]][0])
    mass_kg = float(rows[0][cols["mass_kg"]][0])
    min_angle = None
    print(
      f"[cache] {cache_path.name}: {rows.shape[0]} rows, NO manifest -- nothing "
      "claims these rows passed a gate; showing what the file holds."
    )
  else:
    object_name = manifest["family_name"]
    if args.object is not None and args.object != object_name:
      raise SystemExit(
        f"{cache_path}: --object {args.object} but the manifest says "
        f"family_name={object_name!r}."
      )
    if int(manifest.get("row_width", width)) != width or (
      int(manifest.get("joint_count", n_joints)) != n_joints
    ):
      raise SystemExit(
        f"{cache_path}: the manifest describes a "
        f"{manifest.get('joint_count')}-joint / {manifest.get('row_width')}-wide "
        f"cache, but {args.hand} rows are {n_joints}+11={width} wide."
      )
    if int(manifest["row_count"]) != rows.shape[0]:
      print(
        f"[warn] the manifest says {manifest['row_count']} rows, the payload has "
        f"{rows.shape[0]}; the manifest and the .npy are not a pair."
      )
    # The manifest is the ASSET the cache was screened against, and the loader
    # checks the scene against it -- so it, not the row columns, is what to build.
    size_scale = float(manifest["size_scale"])
    mass_kg = float(manifest["mass_kg"])
    min_angle = manifest.get("min_handle_perpendicularity_deg")
    print(
      f"[cache] {cache_path.name}: {manifest['row_count']} rows, "
      f"{manifest['qualification_status']!r} "
      f"(evidence {manifest['qualification_evidence_id']!r})"
    )
    # The contact screen's two, when the manifest carries them. Printed next to
    # the angle one because they are the same kind of fact -- what the gate
    # guaranteed about every row below -- and because a reader comparing two
    # caches needs to see which criterion changed.
    if "min_tip_contact_frac" in manifest:
      print(
        f"[cache] the gate required >= {manifest['min_tip_contacts']} fingertips "
        f"for >= {manifest['min_tip_contact_frac']:.2f} of the hold"
      )
    for col, want in (("size_scale", size_scale), ("mass_kg", mass_kg)):
      got = np.unique(np.asarray(rows[:, cols[col]], dtype=np.float64))
      if got.size != 1 or abs(float(got[0]) - want) > 1e-6:
        print(
          f"[warn] {col}: the rows say {got.tolist()}, the manifest says {want}. "
          "Building from the manifest; a disagreement here means the payload and "
          "the manifest are not a pair."
        )

  y_degs = np.unique(np.asarray(rows[:, cols["hand_y_deg"]], dtype=np.float64))
  if y_degs.size != 1:
    raise SystemExit(
      f"{cache_path}: hand_y_deg takes {y_degs.size} distinct values "
      f"({y_degs[:4].tolist()}...). The wrist angle is baked into the model at "
      "compile time, so browsing it would mean one rebuild -- one window -- per "
      "row. Split the cache by wrist angle, or add the per-row rebuild here."
    )
  hand_y_deg = float(y_degs[0])

  scene = cg.build_calib_scene(
    y_angle_rad=math.radians(hand_y_deg),
    mass_kg=mass_kg,
    sim_dt=args.sim_dt,
    size_scale=size_scale,
    object_name=object_name,
    hand_spec=hand_spec,
  )
  print(
    f"[scene] {object_name} ({mass_kg * 1000:.0f} g, scale {size_scale:.3f}) on "
    f"the {args.hand} hand, hand_y={hand_y_deg:.1f} deg"
  )

  _browse(
    scene,
    rows,
    cols,
    {
      "axis": args.axis,
      "min_angle": min_angle,
      "start_row": int(np.clip(args.row, 0, rows.shape[0] - 1)),
    },
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
