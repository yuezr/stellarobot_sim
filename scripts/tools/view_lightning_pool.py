# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Page through a Lightning Grasp candidate pool in the native MuJoCo viewer.

``grasp_synthesis/lightning_grasp/run.py`` writes a JSONL of *geometric
candidates*: one line per upstream solution carrying ``q_rad`` (the 21 hand
joints), the object pose, and the contact set the search optimised against. This
tool is a pager over those lines -- UP/DOWN step through them and each one is
written into a hand + object scene.

WHY NOT view_grasp_cache.py
---------------------------
That tool pages a 32-column ``.npy`` cache, and a cache row has no contact data:
it can show you the pose and the palm-frame numbers, but not *where* the search
thought the fingers would land. A pool candidate has the contact set, and this is
the stage where that is the interesting part -- the pool is the input to the paper
gate, so what you want to see is whether the contacts the search optimised are on
the handle (good) or balanced on the head and the butt (a pinch that will not
survive the 2 s hold).

It reads and never writes -- no .npy, no manifest, no scene cache. Nothing here
can change what training sees, and nothing here is a qualification: a pool
candidate is ``stage: geometric_candidate_only``, with no ``q_cmd`` and no dynamic
certification, which is exactly what the gate exists to add.

THE NUMBER IN THE CORNER
------------------------
The angle between the hammer's own handle axis (``HAMMER_HANDLE_AXIS_LOCAL``) and
the PALM NORMAL -- the quantity the gate's ``handle_not_perpendicular`` screen
thresholds at 60 deg. 90 deg = the handle lies in the palm plane; 0 deg = it
points straight out of the palm face. It is recomputed from the live sim, not
from the pool file.

WHAT THE ARROWS ARE
-------------------
  red    the object's own +Z, i.e. the handle, drawn through the object
  blue   the palm normal, drawn from the object
  green  the contact targets the search optimised (`contact_target_pos_base_m`),
         which are points ON the object; the search's claimed touch points.

THE BOX
-------
The translucent box is the task's goal box (``GOAL_BOX_MIN_M`` /
``GOAL_BOX_MAX_M``), in the palm frame: x out along the palm normal, y lateral, z
along the fingers. ``--box in`` (the default) shows only candidates whose object
origin lands inside it and ``--box out`` only those that do not; the corner always
says which, along with how far outside on the worst axis.

Note that this is the *literal* box, and ``goal_sampling`` warns in its own
docstring that raw membership is **stricter than training**: the command term
repairs an illegal anchor with ``project_into_workspace`` rather than discarding
it, which is why the paper gate screens on ``_start_is_repairable`` and not on
membership. So ``--box in`` is a *view* filter for finding poses that need no
repair at all; it is not the set the gate will keep, and it is not a qualification
either way. What it is good for is exactly what the numbers say: most of a pool
lands outside, so paging through it unfiltered is mostly walking past poses the
task would have to move.

Keys (focus the viewer window):
  UP / DOWN     next / previous candidate
  RIGHT / LEFT  +10 / -10 candidates
  HOME / END    first / last candidate
  R             re-apply the current candidate (undo a SPACE release)
  SPACE         toggle physics: release the object and watch whether it holds
  Q / ESC       quit

Usage:
  ./.pixi/envs/deploy/bin/python scripts/tools/view_lightning_pool.py
  ./.pixi/envs/deploy/bin/python scripts/tools/view_lightning_pool.py --row 400
  ./.pixi/envs/deploy/bin/python scripts/tools/view_lightning_pool.py --box all
  ./.pixi/envs/deploy/bin/python scripts/tools/view_lightning_pool.py \
      --pool .tmp/lh-v2-pool.jsonl --size-scale 1.0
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
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  GOAL_BOX_MAX_M,
  GOAL_BOX_MIN_M,
)

# GLFW key codes as the viewer passes them through (raw codes, not characters).
_KEY_ESC = 256
_KEY_RIGHT, _KEY_LEFT, _KEY_DOWN, _KEY_UP = 262, 263, 264, 265
_KEY_HOME, _KEY_END = 268, 269
_KEY_SPACE = 32

_REPO = Path(__file__).resolve().parents[2]
_DEFAULT_POOL = _REPO / ".tmp" / "lh-v2-pool.jsonl"
_WORLD_FROM_BASE = _REPO / ".tmp" / "gaiapro_world_from_base.json"

_AXIS_VECTORS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}

_COLOR_AXIS = (0.95, 0.25, 0.25, 0.95)  # the object's handle axis
_COLOR_NORMAL = (0.30, 0.45, 0.95, 0.95)  # the palm normal
_COLOR_CONTACT = (0.15, 0.90, 0.35, 0.95)  # the search's contact targets
_COLOR_BOX = (0.95, 0.85, 0.20, 0.12)  # the goal box, faint enough to see through
_COLOR_BOX_IN = (0.20, 0.95, 0.35, 0.16)  # ... and tinted by the candidate's verdict
# Overlay lengths in m. The axis arrow runs +/- this far from the object's
# origin, which is its bbox centre, so it has to clear the 172 mm hammer.
_AXIS_ARROW_HALF = 0.15
_NORMAL_ARROW_LEN = 0.18
_ARROW_WIDTH = 0.008
_CONTACT_RADIUS = 0.005


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
  """Row-major 3x3 ``world_from_body`` for a wxyz quaternion."""
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, np.asarray(quat, dtype=np.float64))
  return m.reshape(3, 3)


def _body_rotation(data: mujoco.MjData, body_id: int) -> np.ndarray:
  """``world_from_body`` for a body, from the last kinematics pass."""
  return _quat_to_mat(data.xquat[body_id])


def _load_pool(path: Path, hand_spec: cg.HandSpec) -> list[dict]:
  """Every candidate, refusing a pool this tool would render wrongly.

  Each refusal is a case where the picture would look plausible and be wrong: a
  candidate from another object, another hand's joint order, or a line whose
  ``q_rad`` is not the length the scene's joint vectors are.
  """
  names = list(hand_spec.sim_joint_names)
  out: list[dict] = []
  with path.open() as fh:
    for lineno, line in enumerate(fh, start=1):
      line = line.strip()
      if not line:
        continue
      cand = json.loads(line)
      if list(cand["joint_names"]) != names:
        raise SystemExit(
          f"{path}:{lineno}: joint_names are not the {hand_spec.name} hand's "
          f"({hand_spec.sim_joint_names[:3]}...), so q_rad would be laid into the "
          "wrong joints."
        )
      if len(cand["q_rad"]) != len(names):
        raise SystemExit(
          f"{path}:{lineno}: q_rad has {len(cand['q_rad'])} entries, the "
          f"{hand_spec.name} hand has {len(names)} joints."
        )
      out.append(cand)
  if not out:
    raise SystemExit(f"{path}: no candidates")
  objects = {c["object_id"] for c in out}
  if len(objects) != 1:
    raise SystemExit(
      f"{path}: candidates for {sorted(objects)} in one file. The object pose is "
      "per-candidate, so a mixed pool builds scenes where some grasps are nowhere "
      "near their object -- and says nothing about it while doing so."
    )
  return out


def _resolve_world_from_base(path: Path) -> tuple[np.ndarray, np.ndarray]:
  """``(root_pos, root_quat_wxyz)`` the pool's ``*_base_m`` fields are relative to.

  ``run.py`` bakes this next to the output, and it has to be the same frame
  ``build_calib_scene`` assembles the hand in -- otherwise the pool's *world*
  columns (``object_pos_m``) land somewhere else entirely. Checked rather than
  assumed, because both files are scratch and either can be from an older run.
  """
  if not path.is_file():
    raise SystemExit(
      f"{path}: missing. run.py writes it beside --output; re-run with "
      "--prepare-only to regenerate it."
    )
  blob = json.loads(path.read_text())
  root_pos = np.asarray(blob["root_pos_m"], dtype=np.float64)
  root_quat = np.asarray(blob["root_quat_wxyz"], dtype=np.float64)
  want_pos = np.asarray(cg._HAND_ROOT_POS, dtype=np.float64)
  want_quat = np.asarray(cg.rot_y_quat(_pool_y_angle_rad(path)), dtype=np.float64)
  if not np.allclose(root_pos, want_pos, atol=1e-9) or not np.allclose(
    root_quat, want_quat, atol=1e-9
  ):
    raise SystemExit(
      f"{path}: root {root_pos.tolist()} {root_quat.tolist()} is not the frame "
      f"build_calib_scene makes ({want_pos.tolist()} {want_quat.tolist()}). "
      "Re-run --prepare-only, or fix the y angle this tool derives."
    )
  return root_pos, root_quat


def _repairable_sidecar_path(pool_path: Path) -> Path:
  """Where ``label_pool_repairable.py`` writes its verdicts for this pool."""
  return pool_path.with_suffix(pool_path.suffix + ".repairable.json")


def _load_repairable(pool_path: Path, n_candidates: int) -> np.ndarray:
  """``(N,)`` bool -- the gate's ``unrepairable_anchor`` screen, per candidate.

  Read from the sidecar rather than recomputed: the screen rebuilds the goal
  workspace per candidate (~25 ms each, because the base triangle soup moves with
  the candidate's thumb), which is 5 minutes over a pool this size -- absurd to pay
  inside a viewer's startup. See ``scripts/tools/label_pool_repairable.py``.

  The row count is checked rather than trusted: the sidecar is keyed by pool index,
  so a sidecar from a previous search would silently mislabel every row.
  """
  path = _repairable_sidecar_path(pool_path)
  if not path.is_file():
    raise SystemExit(
      f"{path}: missing -- the repairability screen has not been run on this pool.\n"
      "  ./.pixi/envs/deploy/bin/python scripts/tools/label_pool_repairable.py "
      f"{pool_path}\n"
      "or pass --keep box / --keep all to page it without the screen."
    )
  blob = json.loads(path.read_text())
  if int(blob.get("pool_rows", -1)) != n_candidates:
    raise SystemExit(
      f"{path}: labels {blob.get('pool_rows')} rows but the pool has {n_candidates}. "
      "The sidecar is stale -- re-run label_pool_repairable.py."
    )
  verdict = np.zeros(n_candidates, dtype=bool)
  verdict[np.asarray(blob["repairable"], dtype=np.int64)] = True
  return verdict


def _pool_y_angle_rad(path: Path) -> float:
  """The wrist Y angle the pool was generated at, in radians.

  GaiaPro's base frame is fixed by the task (the tuned grasp's ``hand_y_deg`` is
  -90), so this is a constant rather than something to read per candidate. It is
  taken from the baked world_from_base when that file exists so a future pool at
  another wrist angle fails the check in ``_resolve_world_from_base`` loudly
  instead of rendering at the wrong rotation.
  """
  if path.is_file():
    blob = json.loads(path.read_text())
    quat = np.asarray(blob["root_quat_wxyz"], dtype=np.float64)
    # R_y(theta) has quat (cos, 0, sin, 0); recover theta from the half-angle.
    return 2.0 * math.atan2(float(quat[2]), float(quat[0]))
  return math.radians(-90.0)


def _apply_candidate(
  scene: cg.CalibScene,
  cand: dict,
  root_pos: np.ndarray,
  root_quat: np.ndarray,
) -> None:
  """Write one candidate into the scene and forward the kinematics.

  Mirrors ``reset_grasp_from_cache`` at reset, minus the wrist pitch draw: joints
  and object pose, both as-is. ``ctrl`` is set to the same joints so a later SPACE
  does not snap the fingers open -- the actuators are position servos tracking
  ``ctrl``, not the ``qpos`` written here.

  The object pose is taken from the pool's WORLD columns (``object_pos_m`` /
  ``object_quat_wxyz``), not by re-applying the base-frame transform here: run.py
  already did that conversion and stored both, and re-deriving it would be a
  second implementation of the same frame to keep in agreement.
  """
  joints = np.asarray(cand["q_rad"], dtype=np.float64)
  scene.data.qpos[scene.joint_qpos_adr] = joints
  a = scene.obj_qpos_adr
  scene.data.qpos[a : a + 3] = cand["object_pos_m"]
  scene.data.qpos[a + 3 : a + 7] = cand["object_quat_wxyz"]
  scene.data.qvel[:] = 0.0
  scene.data.ctrl[scene.act_ids] = joints[scene.act_joint_idx]
  mujoco.mj_forward(scene.model, scene.data)


def _palm_frame_metrics(
  scene: cg.CalibScene, axis_local: np.ndarray
) -> tuple[float, float]:
  """``(angle_deg, palm_frame_x_m)`` for the object in the scene, right now.

  ``angle_deg`` is between the object's own ``axis_local`` and the palm NORMAL,
  sign folded by the ``abs`` -- a handle has two ends and 90 deg is 90 deg
  whichever end is measured, the same fold ``handle_perpendicularity_deg``
  applies. ``palm_frame_x_m`` is the object's position along that normal, the
  "how far off the palm" quantity the collector thresholds at 0.04 m.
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


_BOX_MIN = np.asarray(GOAL_BOX_MIN_M, dtype=np.float64)
_BOX_MAX = np.asarray(GOAL_BOX_MAX_M, dtype=np.float64)


def _box_overshoot_m(p_palm_frame: np.ndarray) -> float:
  """How far outside the goal box the worst axis is, in metres (0 = inside).

  The max over axes rather than the Euclidean distance: the box is a box, and
  ``project_into_workspace`` has to close each axis' own gap, so the biggest
  single gap is the move the repair would make.
  """
  return float(np.max(np.maximum(np.maximum(_BOX_MIN - p_palm_frame, p_palm_frame - _BOX_MAX), 0.0)))


def _palm_frame_positions(
  scene: cg.CalibScene, cands: list[dict]
) -> np.ndarray:
  """``(N, 3)`` object origins in the palm frame, for every candidate.

  Straight from the pool's world columns and the palm body's pose -- no
  ``mj_forward`` per candidate. The hand does not move between candidates, so one
  kinematics pass (which ``_apply_candidate`` has already run) fixes the frame for
  all of them; only the object's pose varies.
  """
  r_palm = _body_rotation(scene.data, scene.palm_body_id)
  p_palm = np.asarray(scene.data.xpos[scene.palm_body_id], dtype=np.float64)
  world = np.asarray([c["object_pos_m"] for c in cands], dtype=np.float64)
  return (world - p_palm) @ r_palm


def _box_geom(scn, r_palm: np.ndarray, p_palm: np.ndarray, inside: bool) -> None:
  """Append the goal box to the viewer's user scene, in the palm frame."""
  if scn.ngeom >= scn.maxgeom:
    return
  center = 0.5 * (_BOX_MIN + _BOX_MAX)
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(
    g,
    mujoco.mjtGeom.mjGEOM_BOX,
    (0.5 * (_BOX_MAX - _BOX_MIN)).astype(np.float64),
    p_palm + r_palm @ center,
    np.asarray(r_palm, dtype=np.float64).reshape(9),
    np.array(_COLOR_BOX_IN if inside else _COLOR_BOX, dtype=np.float32),
  )
  scn.ngeom += 1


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


def _sphere(scn, center: np.ndarray, color: tuple) -> None:
  """Append one sphere to the viewer's user scene (silently, if it is full)."""
  if scn.ngeom >= scn.maxgeom:
    return
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(
    g,
    mujoco.mjtGeom.mjGEOM_SPHERE,
    np.full(3, _CONTACT_RADIUS),
    np.asarray(center, dtype=np.float64),
    np.eye(3).reshape(9),
    np.array(color, dtype=np.float32),
  )
  scn.ngeom += 1


def _draw_overlay(
  viewer,
  scene: cg.CalibScene,
  cand: dict,
  axis_local: np.ndarray,
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  overshoot_m: float,
) -> None:
  """The goal box, axes from the object's origin, contacts at their own points.

  The two arrows share the object's origin and both overshoot the mesh, which is
  what makes them visible at all -- overlay geoms are depth-tested, so an arrow
  drawn from the centre outward is hidden inside an opaque object for its whole
  length. The box is drawn faint for the same reason: at full opacity it would
  hide the hand it is supposed to be a frame for.
  """
  scn = viewer.user_scn
  scn.ngeom = 0
  r_palm = _body_rotation(scene.data, scene.palm_body_id)
  p_palm = np.asarray(scene.data.xpos[scene.palm_body_id], dtype=np.float64)
  _box_geom(scn, r_palm, p_palm, inside=overshoot_m <= 0.0)
  a = scene.obj_qpos_adr
  p_obj = np.asarray(scene.data.qpos[a : a + 3], dtype=np.float64)
  r_obj = _quat_to_mat(np.asarray(scene.data.qpos[a + 3 : a + 7], dtype=np.float64))
  axis_world = r_obj @ np.asarray(axis_local, dtype=np.float64)
  normal_world = _body_rotation(scene.data, scene.palm_body_id)[:, 0]
  _arrow(
    scn,
    p_obj - axis_world * _AXIS_ARROW_HALF,
    p_obj + axis_world * _AXIS_ARROW_HALF,
    _COLOR_AXIS,
  )
  _arrow(scn, p_obj, p_obj + normal_world * _NORMAL_ARROW_LEN, _COLOR_NORMAL)

  # The contact targets are in the hand BASE frame; the pool's own world columns
  # are the same frame pushed through this transform, so reuse it rather than
  # guessing where the object is.
  r_root = _quat_to_mat(root_quat)
  for p_base in cand["contact_target_pos_base_m"]:
    _sphere(scn, root_pos + r_root @ np.asarray(p_base, dtype=np.float64), _COLOR_CONTACT)


def _browse(
  scene: cg.CalibScene,
  entries: list[tuple[int, dict, float]],
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  ctx: dict,
) -> None:
  """Page through ``entries`` until the window closes.

  An entry is ``(pool_index, candidate, overshoot_m, repairable)``, where
  ``repairable`` is the gate's verdict or None when the screen was not run. The
  pool index is kept rather than renumbered so a pose found here can be named in
  the pool file -- a filtered list whose rows count 0..N is not something you can
  grep for.
  """
  total = len(entries)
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
        else "[mode] VIEW -- frozen at the candidate."
      )
    elif lc == "q" or keycode == _KEY_ESC:
      quit_["v"] = True

  print(
    "[pool-view] UP/DOWN = candidate +/-1   LEFT/RIGHT = -/+10   HOME/END = first/last\n"
    "            SPACE = release to physics   R = re-apply   Q/ESC = quit\n"
    "            red arrow = the hammer's handle; blue = the palm normal;\n"
    "            green dots = the contact targets the search optimised."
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
      _apply_candidate(scene, entries[state["row"]][1], root_pos, root_quat)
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
      # In view mode nothing steps, so ``data`` still holds exactly what ``apply``
      # wrote -- no re-pin needed, and the Control sliders cannot move it.
      angle, palm_x = _palm_frame_metrics(scene, axis_local)
      pool_idx, cand, overshoot, repairable = entries[state["row"]]
      limit = ctx["min_angle"]
      head = (
        f"pool #{pool_idx}   ({state['row']}/{total - 1} of {ctx['shown']})"
        f"{'   [SIM]' if state['sim'] else ''}"
      )
      if repairable is None:
        body = "repairability: not screened"
      else:
        body = "REPAIRABLE" if repairable else "UNREPAIRABLE -- the gate drops this anchor"
      body += "   in box" if overshoot <= 0.0 else f"   outside box by {overshoot * 1000:5.1f} mm"
      body += f"   handle vs palm normal {angle:5.1f} deg"
      if limit is not None:
        body += f" ({'OK' if angle >= limit - 1e-6 else 'BELOW'} {limit:.1f})"
      body += f"   palm-frame x {palm_x * 1000:6.1f} mm"
      body += f"   contacts {len(cand['contact_link_names'])}: " + ", ".join(
        n.replace("right_", "") for n in cand["contact_link_names"]
      )
      v.set_texts(
        (
          mujoco.mjtFontScale.mjFONTSCALE_150,
          mujoco.mjtGridPos.mjGRID_TOPLEFT,
          head,
          body,
        )
      )
      _draw_overlay(v, scene, cand, axis_local, root_pos, root_quat, overshoot)
      v.sync()
      time.sleep(dt)


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--pool", default=str(_DEFAULT_POOL), help="the .jsonl to browse")
  p.add_argument(
    "--hand", default="gaiapro", choices=sorted(cg._HAND_SPECS),
    help="which hand the pool was searched for. The joint NAMES are checked "
    "against the pool's own, so a wrong hand is refused rather than rendered.",
  )
  p.add_argument(
    "--row", type=int, default=0,
    help="candidate to open on (clamped). With a --keep filter this indexes the "
    "SHOWN list, not the pool file; the corner prints the pool's own number "
    "either way.",
  )
  p.add_argument(
    "--keep", default="repairable",
    choices=("repairable", "unrepairable", "box", "outside", "all"),
    help="which candidates to page through. 'repairable' (default) keeps the ones "
    "the paper gate's own unrepairable_anchor screen accepts -- read from "
    "<pool>.repairable.json, written by scripts/tools/label_pool_repairable.py. "
    "'unrepairable' keeps the rejects (useful for seeing WHY they are rejected). "
    "'box'/'outside' filter on raw goal-box membership instead, which is stricter "
    "than training and needs no sidecar; 'all' pages everything. The pool number "
    "in the corner always refers to the file.",
  )
  p.add_argument(
    "--axis", default="z", choices=sorted(_AXIS_VECTORS),
    help="the object's OWN body axis to measure against the palm normal. z is "
    "the default because z IS the hammer's handle (HAMMER_HANDLE_AXIS_LOCAL); "
    "the sign does not matter (folded by an abs).",
  )
  p.add_argument(
    "--mass-kg", type=float, default=None,
    help="object mass for the scene. Default: the asset's own "
    "(hammer_cfg.HAMMER_DEFAULT_MASS_KG). A pool candidate has no mass column "
    "-- it is geometry-only -- so this only matters for the SPACE physics.",
  )
  p.add_argument(
    "--size-scale", type=float, default=1.0,
    help="object mesh scale. 1.0 (the default) IS the shipped hammer: the mesh "
    "is authored at the training length, so this is a relative multiplier, not "
    "an absolute length.",
  )
  p.add_argument("--sim-dt", type=float, default=0.005)
  args = p.parse_args()

  pool_path = Path(args.pool).expanduser()
  if not pool_path.is_file():
    raise SystemExit(f"{pool_path}: no such pool")

  hand_spec = cg.get_hand_spec(args.hand)
  cands = _load_pool(pool_path, hand_spec)
  print(f"[pool] {pool_path.name}: {len(cands)} candidates, object={cands[0]['object_id']!r}")

  root_pos, root_quat = _resolve_world_from_base(_WORLD_FROM_BASE)

  object_name = cands[0]["object_id"]
  if object_name not in cg._OBJECT_FACTORIES:
    raise SystemExit(
      f"{object_name!r} is not in the object registry "
      f"({sorted(cg._OBJECT_FACTORIES)}); nothing to build the scene from."
    )
  mass_kg = args.mass_kg
  if mass_kg is None:
    mass_kg = cg._OBJECT_DEFAULT_MASS_KG.get(object_name)
    if mass_kg is None:
      raise SystemExit(f"{object_name}: no default mass; pass --mass-kg.")

  scene = cg.build_calib_scene(
    y_angle_rad=_pool_y_angle_rad(_WORLD_FROM_BASE),
    mass_kg=mass_kg,
    sim_dt=args.sim_dt,
    size_scale=args.size_scale,
    object_name=object_name,
    hand_spec=hand_spec,
  )
  print(
    f"[scene] {object_name} ({mass_kg * 1000:.0f} g, scale {args.size_scale:.3f}) on "
    f"the {args.hand} hand, yaw {math.degrees(_pool_y_angle_rad(_WORLD_FROM_BASE)):.1f} deg"
  )

  # `_palm_frame_positions` reads the palm body's pose out of `data`, which is only
  # filled by mj_forward -- so apply one candidate first. Without this every
  # position reads as the compile-time zero and the whole pool looks out of box.
  _apply_candidate(scene, cands[0], root_pos, root_quat)
  palm = _palm_frame_positions(scene, cands)
  overshoot = np.array([_box_overshoot_m(p) for p in palm])
  inside = overshoot <= 0.0

  needs_screen = args.keep in ("repairable", "unrepairable")
  repairable = _load_repairable(pool_path, len(cands)) if needs_screen else None

  def keep(i: int) -> bool:
    if args.keep == "all":
      return True
    if args.keep == "box":
      return bool(inside[i])
    if args.keep == "outside":
      return not bool(inside[i])
    assert repairable is not None
    return bool(repairable[i]) == (args.keep == "repairable")

  entries = [
    (i, cands[i], float(overshoot[i]), None if repairable is None else bool(repairable[i]))
    for i in range(len(cands))
    if keep(i)
  ]

  n_in = int(inside.sum())
  boxed = (
    f"goal box {np.round(_BOX_MIN * 1000, 0).astype(int).tolist()} .. "
    f"{np.round(_BOX_MAX * 1000, 0).astype(int).tolist()} mm (palm frame): "
    f"{n_in}/{len(cands)} inside ({100.0 * n_in / len(cands):.1f} %)"
  )
  if n_in < len(cands):
    boxed += (
      f", worst-axis overshoot of the rest: median "
      f"{np.median(overshoot[~inside]) * 1000:.0f} mm, "
      f"p90 {np.percentile(overshoot[~inside], 90) * 1000:.0f} mm"
    )
  print(f"[box] {boxed}")
  if repairable is not None:
    n_rep = int(repairable.sum())
    # The cross-tab is the whole reason the box filter is not the default. Note it
    # is NOT a containment either way: the two screens disagree in both directions,
    # so neither is a cheaper spelling of the other. Printed rather than asserted,
    # because the counts are the argument -- and because a small sample once made
    # this look like exact containment.
    print(
      f"[screen] gate's unrepairable_anchor screen: {n_rep}/{len(cands)} repairable "
      f"({100.0 * n_rep / len(cands):.1f} %); of the {n_in} in-box, "
      f"{int((inside & repairable).sum())} repairable ({int((inside & ~repairable).sum())} "
      f"in-box rows the screen still rejects); of the {len(cands) - n_in} out-of-box, "
      f"{int((~inside & repairable).sum())} repairable. The box is the stricter "
      "filter by a wide margin; neither set contains the other."
    )
  print(f"[keep] showing {len(entries)}/{len(cands)} ({args.keep})")
  if not entries:
    raise SystemExit(f"--keep {args.keep}: nothing to show.")

  # The gate's threshold, so the printed verdict is the claim the gate actually
  # makes rather than one duplicated here.
  from stella_reorientation.tasks.pose_reach.config.gaiapro_hand import (
    hammer_lightning_constants as hlc,
  )

  _browse(
    scene,
    entries,
    root_pos,
    root_quat,
    {
      "axis": args.axis,
      "min_angle": hlc.LIGHTNING_HAMMER_MIN_HANDLE_PERPENDICULARITY_DEG,
      "start_row": int(np.clip(args.row, 0, len(entries) - 1)),
      "shown": f"{len(entries)} {args.keep}",
    },
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
