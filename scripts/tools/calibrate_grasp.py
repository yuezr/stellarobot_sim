# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Auto-calibrate a stable link_4 (fingertip) grasp of the nailong object.

Phase-1 tool: NO training / command / reward. It assembles a Gaia20 right hand
plus the nailong object into a standalone MuJoCo model, then searches for a hand
Y-rotation (in [-50, -30] deg) + finger joint pose + object pose that lets the
fingertips (link_4 of thumb+index+middle, with ring/little as support) hold the
object stably under gravity. It then probes how much init noise / velocity kick
the best grasp survives, and prints copy-pasteable constants for a future task
config. This tool edits NO repo files (optional --json-out only).

Key facts baked in (verified):
  * Hand joints are ``right_<finger>_joint_<n>``; 16 position actuators named
    ``<joint>_actuator`` (thumb has j4, non-thumb do not).
  * Non-thumb joint_4 is an MJCF equality polynomial of joint_3, auto-solved by
    MuJoCo. We never command it; we predict it via _gaia20_fill_passive_joints
    only to seed the initial qpos.
  * Object collision is the single convex hull of nailong_collision_2000f.stl
    (~15% larger than the true concave shape; acceptable for phase 1).

Examples:
  pixi run calibrate-grasp --n-iter 20 --search random --settle-time 0.8   # dry
  pixi run calibrate-grasp --search cem --n-iter 200 --settle-time 1.5     # full
  pixi run calibrate-grasp --view --view-seconds 8                         # watch
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np
from stella_reorientation.assets.objects.inhand_object.agility_ball_cfg import (
  get_agility_ball_cfg,
)
from stella_reorientation.assets.objects.inhand_object.ball_4cm_cfg import (
  get_ball_4cm_cfg,
)
from stella_reorientation.assets.objects.inhand_object.cube_cfg import (
  get_cube_cfg,
)
from stella_reorientation.assets.objects.inhand_object.cylinder_cfg import (
  get_cylinder_cfg,
)
from stella_reorientation.assets.objects.inhand_object.dodecahedron_cfg import (
  get_dodecahedron_cfg,
)
from stella_reorientation.assets.objects.inhand_object.hammer_cfg import (
  get_hammer_cfg,
)
from stella_reorientation.assets.objects.inhand_object.nailong_cfg import (
  get_nailong_object_cfg,
)
from stella_reorientation.assets.objects.inhand_object.object_cfg import (
  get_inhand_object_cfg,
)
from stella_reorientation.assets.objects.inhand_object.strawberry_cfg import (
  get_strawberry_cfg,
)
from stella_reorientation.assets.objects.inhand_object.strawberry_grasp_constants import (
  STRAWBERRY_MASS_KG,
  STRAWBERRY_SIZE_SCALE,
)
from stella_reorientation.assets.robots.gaiahand20_right.gaiahand20_right_cfg import (
  _get_spec as _get_hand_spec,
)
from stella_reorientation.assets.robots.gaiahand20_right.gaiahand20_right_cfg import (
  _resolve_gaia20_hand_xml,
)
from stella_reorientation.assets.robots.Gaiapro_Right.gaiapro_right_cfg import (
  _get_spec as _get_gaiapro_hand_spec,
)
from stella_reorientation.assets.robots.Gaiapro_Right.gaiapro_right_cfg import (
  _resolve_gaiapro_hand_xml,
)
from stella_reorientation.assets.robots.Gaiapro_Right.joint_names import (
  GAIA_PRO_ACTION_JOINT_NAMES_21,
  GAIA_PRO_SIM_JOINT_NAMES_21,
)

# --------------------------------------------------------------------------- #
# Hand registry: both tools share one scene assembler, but the hand differs.
# ``--hand`` selects one of these. The gaia20 entry reproduces every historical
# hardcoded constant byte-for-byte, so the default behaviour does not change.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HandSpec:
  name: str
  spec_fn: Callable[[], object]  # builds this hand's mujoco.MjSpec
  sim_joint_names: tuple[str, ...]
  action_joint_names: tuple[str, ...]
  fill_passive: Callable[[np.ndarray], np.ndarray]
  tip_link: dict[str, str]  # finger -> "link_4"/"link_5" (the distal fingertip link)
  pad_local_axis: dict[str, tuple[float, float, float]]
  palm_body: str
  base_col_geom: str
  passive_joints: frozenset[str]  # equality/tendon-driven sim joints, never commanded


def _identity_passive(q: np.ndarray) -> np.ndarray:
  """No-op for hands where every joint is independently actuated (gaiapro)."""
  return q


# --------------------------------------------------------------------------- #
# Object registry: every tool selects the in-hand object by NAME.
# --------------------------------------------------------------------------- #
# Both factories share the same call shape (mass, size, sliding_friction,
# friction_scale), so one table covers nailong and the agility ball uniformly.
# The COLLISION MESH carries a different name than the GEOM: the mesh is
# ``agility_ball_collision`` while the geom is ``agility_ball`` (matching the
# nailong's ``nailong`` geom convention), which is what every ``mj_name2id(...,
# "object/<name>")`` in the tools resolves against.
# Target edge for the cube ``tasks/pose_reach`` trains on (mass lives in
# _OBJECT_DEFAULT_MASS_KG). Kept named so the lambda above is not a bare 0.043.
#
# Must equal ``gaiapro_constants._FALLBACK_OBJECT_EDGE_M`` and
# ``shape_families._CUBE_EDGES_M[1]``: the tuning tool's ``size_scale`` is relative
# to THIS edge and the saved npy stores it verbatim, so a mismatch means the saved
# ``size_scale = 1.0`` resolves to a different object than the one that was dialled.
CUBE_REORIENT_EDGE_M = 0.043

_OBJECT_FACTORIES = {
  "nailong": get_nailong_object_cfg,
  "agility_ball": get_agility_ball_cfg,
  "cylinder": get_cylinder_cfg,
  "ball_4cm": get_ball_4cm_cfg,
  "cube": get_cube_cfg,
  "dodecahedron": get_dodecahedron_cfg,
  "strawberry": get_strawberry_cfg,
  # The cube ``tasks/pose_reach`` actually trains on: ``object_cfg``'s in-hand
  # cube (baseline 54 mm / 120 g) resized to the pose_reach target 43 mm / 50 g.
  # NOT the same object as the ``cube`` key above -- that one is the tip-spin
  # cube (tip-spin body is named ``object``, this one's body is ``cube``). The
  # factory takes ``(edge_m, mass_kg)`` rather than the standard
  # ``(mass, size, sliding_friction, friction_scale)``, so it is adapted here;
  # its friction is left at the XML's own values (pose_reach runs the object at
  # priority 0, i.e. hand-dominated).
  "cube_reorient": lambda mass, scale, _sf, _fs: get_inhand_object_cfg(
    edge_m=CUBE_REORIENT_EDGE_M * scale, mass_kg=mass
  ),
  # The hex-shaft plastic hammer ``tasks/pose_reach`` now trains on: the user's
  # ``画个锤子 v2.stl`` since 2026-10-14 (172 mm / 66 g), before it the 215 mm
  # hex-shaft hammer of 2026-10-12, before that the printable claw hammer of
  # 2026-10-08, and before that a MakerWorld 3MF. The STL is authored 172.0 mm
  # long and that IS the training size, so ``hammer_cfg.HAMMER_SIZE_SCALE`` is
  # 0.99876 (i.e. 1.0 up to the mesh's own PCA slack) and ``size_scale=1.0`` here
  # is the authored mesh -- same convention as the strawberry's 60 mm belly.
  "hammer": get_hammer_cfg,
}
# Geom names, ONE TUPLE PER OBJECT even when there is only one: the hammer needs
# three (two handle halves + head hull). One handle prism hull is exact -- the
# handle is a prism -- but its bounding sphere is 73.38 mm, which eats 82 % of the
# ceiling ``mdp/goal_sampling`` tests against (89.09 mm) and leaves almost no
# budget for the goal box; a hull of the whole part is 112.12 mm, past that
# ceiling outright, and no graspable pose clears it. Two halves are 38.11 mm each,
# and the split is free in fidelity: the halves and the head are all exact prisms,
# summing to the mesh's own volume to within 0.01 mm^3, so the collision *is* the
# visual (``hammer_cfg``). Every reader
# below therefore iterates; a tuple of one is the common case, not a special one.
_OBJECT_COLLISION_GEOMS: dict[str, tuple[str, ...]] = {
  "nailong": ("nailong",),
  "agility_ball": ("agility_ball",),
  "cylinder": ("cylinder",),
  "ball_4cm": ("ball_4cm",),
  "cube": ("cube",),
  "dodecahedron": ("dodecahedron",),
  "strawberry": ("strawberry",),
  "cube_reorient": ("cube",),
  # ``hammer`` (the handle's upper half, up to the shoulder), ``hammer_butt`` (its
  # lower half) and ``hammer_head``: all three are collision hulls of the SAME
  # object, so all three count as the object here and must be toggled together in
  # EDIT mode -- disabling only one would leave the rest shoving the hand around
  # while the pose is dialled.
  "hammer": ("hammer", "hammer_butt", "hammer_head"),
}

# Body / freejoint names, for the objects that do NOT follow the ``object`` /
# ``object_freejoint`` convention. Bodies and geoms are SEPARATE MuJoCo
# namespaces, so ``object/cube`` is a BODY for cube_reorient and a GEOM for the
# tip-spin cube -- resolving the wrong one silently binds the wrong thing.
_OBJECT_BODY_NAMES = {"cube_reorient": "cube"}
_OBJECT_FREEJOINT_NAMES = {"cube_reorient": "cube_freejoint"}

# Per-object DEFAULT mass / size scale, used by pose_editor when the user does
# not pass --mass-kg / --size-scale. Registers the "training target" for each
# object in ONE place so `pose_editor --object <name>` opens at the right size
# and weight without needing --from-npy or remembering magic numbers. Size is
# 1.0 (= authored size IS the target) for every object except the strawberry,
# whose 60 mm belly diameter is reached by scaling its authored 49.48 mm mesh.
_OBJECT_DEFAULT_MASS_KG = {
  "nailong": 0.030,
  "agility_ball": 0.050,
  "cylinder": 0.060,
  "ball_4cm": 0.050,
  "cube": 0.120,
  "dodecahedron": 0.060,
  "strawberry": STRAWBERRY_MASS_KG,
  "cube_reorient": 0.050,
  # 172 mm / 66 g hex-shaft hammer (``画个锤子 v2``, the mesh of 2026-10-14). Solid
  # PLA at this size would be 78 g: 66 g is the intended training weight, 15 % under
  # it, and it is the value ``hammer_cfg.HAMMER_DEFAULT_MASS_KG`` is authored with.
  "hammer": 0.066,
}
_OBJECT_DEFAULT_SIZE_SCALE = {
  "nailong": 1.0,
  "agility_ball": 1.0,
  "cylinder": 1.0,
  "ball_4cm": 1.0,
  "cube": 1.0,
  "dodecahedron": 1.0,
  "strawberry": STRAWBERRY_SIZE_SCALE,
  "cube_reorient": 1.0,
  # 1.0 IS the shipped hammer: the mesh is authored 172.0 mm and
  # ``hammer_cfg.HAMMER_SIZE_SCALE`` is 0.99876, so the tool's ``--size-scale`` is
  # relative to the training size rather than to the mesh.
  "hammer": 1.0,
}


def _resolve_object_cfg(
  object_name: str,
  mass_kg: float,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
):
  """Build an object EntityCfg by name (validated against ``_OBJECT_FACTORIES``)."""
  try:
    factory = _OBJECT_FACTORIES[object_name]
  except KeyError:
    raise KeyError(
      f"Unknown object {object_name!r}; known: {sorted(_OBJECT_FACTORIES)}"
    )
  return factory(mass_kg, size_scale, sliding_friction, friction_scale)


def _object_body_name(object_name: str) -> str:
  """Scene-frame body name of the object's root body (``object/<name>``)."""
  return _OBJECT_BODY_NAMES.get(object_name, "object")


def _object_freejoint_name(object_name: str) -> str:
  """Scene-frame name of the object's freejoint (``object/<name>``)."""
  return _OBJECT_FREEJOINT_NAMES.get(object_name, "object_freejoint")


def _object_collision_geom_names(object_name: str) -> tuple[str, ...]:
  """Geom names of the object's collision hulls, bare (no ``object/`` prefix).

  A tuple because a non-convex object needs more than one hull (the hammer needs
  two). Single-hull objects return a 1-tuple rather than a bare string so every
  caller can iterate unconditionally.
  """
  try:
    return _OBJECT_COLLISION_GEOMS[object_name]
  except KeyError:
    raise KeyError(
      f"Unknown object {object_name!r}; known: {sorted(_OBJECT_COLLISION_GEOMS)}"
    )

# Mimic polynomial + joint ordering. Source of truth:
# deploy/reorient/lib/hand_driver.py (GAIA20_SIM_JOINT_NAMES_20 /
# GAIA20_ACTION_JOINT_NAMES_16 / _GAIA20_PASSIVE_POLY). Inlined here because
# `deploy` is not an installed package (it resolves only via pytest's
# pythonpath), so a plain `python scripts/...` run cannot import it.
GAIA20_SIM_JOINT_NAMES_20 = tuple(
  f"right_{finger}_joint_{n}"
  for finger in ("thumb", "index", "middle", "ring", "little")
  for n in (1, 2, 3, 4)
)
GAIA20_ACTION_JOINT_NAMES_16 = tuple(
  name
  for name in GAIA20_SIM_JOINT_NAMES_20
  if name.startswith("right_thumb") or not name.endswith("joint_4")
)
_GAIA20_PASSIVE_POLY = np.array(
  [0.00056309, 0.16688277, 0.34859814, -0.10241536, 0.04765188],
  dtype=np.float64,
)


def _gaia20_fill_passive_joints(qpos20: np.ndarray) -> np.ndarray:
  """Fill non-thumb finger joint_4 from the MJCF equality polynomial of j3."""
  out = np.asarray(qpos20, dtype=np.float64).copy()
  idx = {name: i for i, name in enumerate(GAIA20_SIM_JOINT_NAMES_20)}
  for finger in ("index", "middle", "ring", "little"):
    x = float(out[idx[f"right_{finger}_joint_3"]])
    out[idx[f"right_{finger}_joint_4"]] = float(
      np.polynomial.polynomial.polyval(x, _GAIA20_PASSIVE_POLY)
    )
  return out


_FINGERS = ("thumb", "index", "middle", "ring", "little")
_HAND_ROOT_POS = (0.0, 0.0, 0.5)
_GRAVITY = (0.0, 0.0, -9.81)



# --------------------------------------------------------------------------- #
# Quaternion / geometry helpers
# --------------------------------------------------------------------------- #
def rot_y_quat(theta_rad: float) -> tuple[float, float, float, float]:
  """Quaternion (w, x, y, z) for a rotation of theta about the +Y axis."""
  return (math.cos(theta_rad / 2.0), 0.0, math.sin(theta_rad / 2.0), 0.0)


def quat_error_rad(q1: np.ndarray, q2: np.ndarray) -> float:
  """Geodesic angle (rad) between two wxyz quaternions."""
  d = abs(float(np.dot(q1, q2)))
  return 2.0 * math.acos(min(1.0, d))


# --------------------------------------------------------------------------- #
# Scene assembly (own assembler — build_reorient_scene uses non-existent names)
# --------------------------------------------------------------------------- #
@dataclass
class CalibScene:
  model: mujoco.MjModel
  data: mujoco.MjData
  y_angle_rad: float
  joint_qpos_adr: np.ndarray  # qpos address per hand_spec.sim_joint_names
  act_ids: np.ndarray  # actuator id per hand_spec.action_joint_names
  act_joint_idx: np.ndarray  # index into the sim-name vec for each actuator
  obj_qpos_adr: int  # freejoint qpos start (pos_xyz, quat_wxyz)
  obj_body_id: int
  palm_body_id: int
  link4_geom_ids: dict[str, int]  # finger -> geom id of the distal (fingertip) *_col
  proximal_geom_ids: set[int]  # palm + link_1 collision geoms
  raw_lower: np.ndarray  # joint lower limits, aligned to hand_spec.sim_joint_names
  raw_upper: np.ndarray  # joint upper limits, aligned to hand_spec.sim_joint_names
  hand_spec: HandSpec  # which hand this scene carries (joint names, tip links, …)
  object_name: str  # which in-hand object this scene carries (registry name)


def build_calib_scene(
  y_angle_rad: float,
  mass_kg: float,
  sim_dt: float,
  size_scale: float = 1.0,
  friction_scale: float = 1.0,
  object_name: str = "nailong",
  hand_spec: HandSpec | None = None,
) -> CalibScene:
  """Compile a hand+object MjModel with the hand rotated y_angle about Y.

  ``object_name`` selects the in-hand object from the shared registry
  (default ``"nailong"``); pass ``"agility_ball"`` for the ball.
  ``hand_spec`` selects the hand from the shared registry (default gaia20, so
  every historical caller keeps its exact behaviour); pass
  ``get_hand_spec("gaiapro")`` for the 21-joint hand.
  ``size_scale`` uniformly rescales the object meshes (1.0 = authored size).
  Mass stays independent so object size and object weight can be varied apart.
  """
  hand_spec = _HAND_SPECS["gaia20"] if hand_spec is None else hand_spec

  spec = mujoco.MjSpec()
  spec.option.timestep = sim_dt
  spec.option.gravity = list(_GRAVITY)

  hand_mj = hand_spec.spec_fn()
  while hand_mj.keys:
    hand_mj.delete(hand_mj.keys[0])
  hand_frame = spec.worldbody.add_frame()
  hand_frame.pos = np.array(_HAND_ROOT_POS)
  hand_frame.quat = np.array(rot_y_quat(y_angle_rad))
  spec.attach(hand_mj, prefix="robot/", frame=hand_frame)

  obj_spec = _resolve_object_cfg(object_name, mass_kg, size_scale).spec_fn()
  while obj_spec.keys:
    obj_spec.delete(obj_spec.keys[0])
  obj_frame = spec.worldbody.add_frame()
  spec.attach(obj_spec, prefix="object/", frame=obj_frame)

  # Merge assets from both entities into the scene spec.
  merged = dict(spec.assets) if spec.assets else {}
  for sub in (hand_mj, obj_spec):
    if sub.assets:
      merged.update(sub.assets)
  spec.assets = merged

  # Ground plane far below the grasp (drop detection only).
  ground = spec.worldbody.add_geom()
  ground.name = "ground"
  ground.type = mujoco.mjtGeom.mjGEOM_PLANE
  ground.size = [2.0, 2.0, 0.1]
  ground.contype = 1
  ground.conaffinity = 1
  ground.group = 1

  model = spec.compile()
  data = mujoco.MjData(model)

  joint_qpos_adr = np.array(
    [model.joint(f"robot/{n}").qposadr[0] for n in hand_spec.sim_joint_names]
  )
  act_ids = np.array(
    [model.actuator(f"robot/{n}_actuator").id for n in hand_spec.action_joint_names]
  )
  name_to_idx = {n: i for i, n in enumerate(hand_spec.sim_joint_names)}
  act_joint_idx = np.array(
    [name_to_idx[n] for n in hand_spec.action_joint_names]
  )
  obj_qpos_adr = int(
    model.joint(f"object/{_object_freejoint_name(object_name)}").qposadr[0]
  )
  obj_body_id = int(model.body(f"object/{_object_body_name(object_name)}").id)
  palm_body_id = int(model.body(f"robot/{hand_spec.palm_body}").id)

  link4_geom_ids = {}
  for f in _FINGERS:
    gid = _try_geom_id(model, f"robot/right_{f}_{hand_spec.tip_link[f]}_col")
    if gid >= 0:
      link4_geom_ids[f] = gid
  proximal_geom_ids = set()
  proximal_geom_ids.add(_try_geom_id(model, f"robot/{hand_spec.base_col_geom}"))
  for f in _FINGERS:
    gid = _try_geom_id(model, f"robot/right_{f}_link_1_col")
    if gid >= 0:
      proximal_geom_ids.add(gid)
  proximal_geom_ids.discard(-1)

  # Joint limits aligned to hand_spec.sim_joint_names, NOT qpos addresses — the
  # hand hinges follow the object freejoint so ids != adrs.
  jnt_ids = np.array(
    [model.joint(f"robot/{n}").id for n in hand_spec.sim_joint_names]
  )
  raw_lower = model.jnt_range[jnt_ids, 0].copy()
  raw_upper = model.jnt_range[jnt_ids, 1].copy()

  return CalibScene(
    model=model,
    data=data,
    y_angle_rad=y_angle_rad,
    joint_qpos_adr=joint_qpos_adr,
    act_ids=act_ids,
    act_joint_idx=act_joint_idx,
    obj_qpos_adr=obj_qpos_adr,
    obj_body_id=obj_body_id,
    palm_body_id=palm_body_id,
    link4_geom_ids=link4_geom_ids,
    proximal_geom_ids=proximal_geom_ids,
    raw_lower=raw_lower,
    raw_upper=raw_upper,
    hand_spec=hand_spec,
    object_name=object_name,
  )


def _try_geom_id(model: mujoco.MjModel, name: str) -> int:
  gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
  return int(gid)


def palm_anchor(scene: CalibScene) -> np.ndarray:
  """World position of the palm at the home configuration (after mj_forward)."""
  mujoco.mj_forward(scene.model, scene.data)
  return scene.data.xpos[scene.palm_body_id].copy()


# --------------------------------------------------------------------------- #
# Candidate parametrization
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GraspCandidate:
  y_angle_deg: float
  thumb_j1: float
  thumb_j2: float
  thumb_j3: float
  index_j1: float  # abduction: converge the fingertip toward the thumb/cage
  index_j2: float
  index_j3: float
  middle_j1: float  # abduction
  middle_j2: float
  middle_j3: float
  support_flex: float  # ring+little j2=j3
  obj_dx: float
  obj_dy: float
  obj_dz: float
  obj_quat: tuple[float, float, float, float]


# Fingertip-cage presets: fingers stand up on joint_2 (the "立指" driver) with
# joint_3/joint_4 kept nearly straight (<=~20deg / 0.35 rad), so the link_4 tips
# cage the object from the side rather than the palm enveloping it. Object is
# anchored near the index link_4 (per the requested start), so obj offsets are
# small and centred on 0.
_PRESETS: dict[str, dict] = {
  "tipcage": dict(
    thumb_j1=0.5, thumb_j2=0.6, thumb_j3=0.55,
    index_j1=-0.25, index_j2=1.40, index_j3=0.65,
    middle_j1=0.15, middle_j2=1.40, middle_j3=0.65,
    support_flex=1.0, obj_dx=0.0, obj_dy=0.0, obj_dz=0.0,
  ),
  "tipcage_wide": dict(
    thumb_j1=0.52, thumb_j2=0.55, thumb_j3=0.5,
    index_j1=-0.2, index_j2=1.25, index_j3=0.6,
    middle_j1=0.1, middle_j2=1.25, middle_j3=0.6,
    support_flex=0.9, obj_dx=0.0, obj_dy=0.0, obj_dz=0.0,
  ),
  "tipcage_deep": dict(
    thumb_j1=0.45, thumb_j2=0.7, thumb_j3=0.6,
    index_j1=-0.3, index_j2=1.50, index_j3=0.75,
    middle_j1=0.2, middle_j2=1.50, middle_j3=0.75,
    support_flex=1.1, obj_dx=0.0, obj_dy=0.0, obj_dz=-0.005,
  ),
}
_IDENTITY_Q = (1.0, 0.0, 0.0, 0.0)


def preset_candidate(name: str, y_angle_deg: float) -> GraspCandidate:
  p = _PRESETS[name]
  return GraspCandidate(y_angle_deg=y_angle_deg, obj_quat=_IDENTITY_Q, **p)


# The saved START grasp is the single source of truth in the repo's asset
# package (``nailong_grasp_constants.NAILONG_GRASP_SEED``). It is the human-tuned
# upright grasp at hand_Y=-60 (thumb pinch, object 竖直). The interactive
# pose_editor loads it via --from-seed so a human can nudge the remaining fingers
# onto the object; CEM refines around it via --refine-seed. object_pos is the
# object's settled world pose.
from stella_reorientation.assets.objects.inhand_object.nailong_grasp_constants import (  # noqa: E402
  NAILONG_GRASP_SEED as _NAILONG_GRASP_SEED,
)
from stella_reorientation.assets.objects.inhand_object import (  # noqa: E402
  nailong_grasp_constants as _grasp,
)

USER_SEED = dict(
  hand_y_deg=_NAILONG_GRASP_SEED["hand_y_deg"],
  joint_pos=dict(_NAILONG_GRASP_SEED["joint_pos"]),
  object_pos=tuple(_NAILONG_GRASP_SEED["object_pos"]),
  object_quat=tuple(_NAILONG_GRASP_SEED["object_quat"]),
)

# The v3 hand-tuned grasp: five fingers on a 2x-size nailong, middle finger free.
# Same shape as USER_SEED plus the size scale, which is part of the pose here --
# these joint angles only make sense against an object of that size.
_V3_JOINTS_16 = {
  k.replace(".*_", "right_"): v
  for k, v in _grasp.NAILONG_V3_GRASP_JOINT_POS.items()
}
_V4_JOINTS_16 = {
  k.replace(".*_", "right_"): v
  for k, v in _grasp.NAILONG_V4_GRASP_JOINT_POS.items()
}
V4_SEED = dict(
  hand_y_deg=-60.0,
  joint_pos=_V4_JOINTS_16,
  object_pos=tuple(_grasp.NAILONG_V4_OBJECT_INIT_POS),
  object_quat=tuple(_grasp.NAILONG_V4_OBJECT_INIT_ROT),
  size_scale=_grasp.NAILONG_V4_SIZE_SCALE,
)

V3_SEED = dict(
  hand_y_deg=-60.0,
  joint_pos=_V3_JOINTS_16,
  object_pos=tuple(_grasp.NAILONG_V3_OBJECT_INIT_POS),
  object_quat=tuple(_grasp.NAILONG_V3_OBJECT_INIT_ROT),
  size_scale=_grasp.NAILONG_V3_SIZE_SCALE,
)


def seed_qpos20(seed: dict, scene: CalibScene) -> np.ndarray:
  """Build the (20,) joint target from a USER_SEED-style dict (mimic-filled)."""
  idx = {n: i for i, n in enumerate(GAIA20_SIM_JOINT_NAMES_20)}
  q = np.zeros(20, dtype=np.float64)
  for name, val in seed["joint_pos"].items():
    q[idx[name]] = val
  q = _gaia20_fill_passive_joints(q)
  return np.clip(q, scene.raw_lower, scene.raw_upper)


def candidate_to_qpos20(cand: GraspCandidate, scene: CalibScene) -> np.ndarray:
  """Build the 20-vec joint targets (non-thumb j4 filled by the mimic poly)."""
  idx = {n: i for i, n in enumerate(GAIA20_SIM_JOINT_NAMES_20)}
  q = np.zeros(20, dtype=np.float64)
  q[idx["right_thumb_joint_1"]] = cand.thumb_j1
  q[idx["right_thumb_joint_2"]] = cand.thumb_j2
  q[idx["right_thumb_joint_3"]] = cand.thumb_j3
  q[idx["right_thumb_joint_4"]] = cand.thumb_j3  # thumb j4 tracks j3
  q[idx["right_index_joint_1"]] = cand.index_j1
  q[idx["right_index_joint_2"]] = cand.index_j2
  q[idx["right_index_joint_3"]] = cand.index_j3
  q[idx["right_middle_joint_1"]] = cand.middle_j1
  q[idx["right_middle_joint_2"]] = cand.middle_j2
  q[idx["right_middle_joint_3"]] = cand.middle_j3
  for f in ("ring", "little"):
    q[idx[f"right_{f}_joint_2"]] = cand.support_flex
    q[idx[f"right_{f}_joint_3"]] = cand.support_flex
  q = _gaia20_fill_passive_joints(q)  # non-thumb j4 = poly(j3)
  return np.clip(q, scene.raw_lower, scene.raw_upper)


def seed_to_candidate(seed: dict) -> GraspCandidate:
  """Map a USER_SEED dict into the GraspCandidate parametrization.

  ring+little collapse to a single ``support_flex`` (their j2); the object pose
  is carried as an ABSOLUTE world pose via obj_dx/dy/dz + obj_quat, flagged by
  the sentinel obj offsets being the world position (see _apply_candidate).
  """
  jp = seed["joint_pos"]
  return GraspCandidate(
    y_angle_deg=seed["hand_y_deg"],
    thumb_j1=jp["right_thumb_joint_1"],
    thumb_j2=jp["right_thumb_joint_2"],
    thumb_j3=jp["right_thumb_joint_3"],
    index_j1=jp.get("right_index_joint_1", 0.0),
    index_j2=jp["right_index_joint_2"],
    index_j3=jp["right_index_joint_3"],
    middle_j1=jp.get("right_middle_joint_1", 0.0),
    middle_j2=jp["right_middle_joint_2"],
    middle_j3=jp["right_middle_joint_3"],
    support_flex=jp["right_ring_joint_2"],
    obj_dx=seed["object_pos"][0],
    obj_dy=seed["object_pos"][1],
    obj_dz=seed["object_pos"][2],
    obj_quat=tuple(seed["object_quat"]),
  )


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
# Score weights, centralised so autoresearch can sweep them. The reward is built
# to enforce the HARD user requirement: the three primary fingers (thumb+index+
# middle) must each grip the object by their PAD (指面), not their back (指背),
# and the object must not tilt/drop.
_W_PRIMARY_PAD = 3.0    # + per primary finger making PAD contact (max 3 -> 9)
_W_PAD_FORCE = 1.5      # + squeeze magnitude (tanh-saturated)
_W_OPPOSITION = 2.0     # + thumb pad opposing index/middle pads (true pinch)
_P_MISSING_PRIMARY = 6.0  # - per primary finger NOT making pad contact
_P_PRIMARY_BACK = 8.0   # - per primary finger touching by its BACK (指背) — hard
_W_BACK_FORCE = 3.0     # - any back-contact force
_W_TILT = 3.0           # - object tilt (rad); strengthened from 0.3
_W_DISP = 5.0           # - object displacement (m)
_W_PROXIMAL = 1.5       # - palm/knuckle (proximal) contact
_W_SPEED = 0.5          # - residual object speed
_P_DROPPED = 100.0      # - object fell


@dataclass(frozen=True)
class GraspScore:
  score: float
  disp: float
  tilt: float
  dropped: bool
  pad_force: float
  back_force: float
  n_pad_fingers: int
  proximal_force: float
  final_speed: float


def _object_pose(scene: CalibScene) -> tuple[np.ndarray, np.ndarray]:
  a = scene.obj_qpos_adr
  return (
    scene.data.qpos[a : a + 3].copy(),
    scene.data.qpos[a + 3 : a + 7].copy(),
  )


def _fingertip_centroid(scene: CalibScene) -> np.ndarray:
  """World centroid of the thumb+index+middle link_4 geoms (grip centre).

  Assumes finger joints are already set and mj_forward/mj_kinematics has run.
  """
  pts = [
    scene.data.geom_xpos[scene.link4_geom_ids[f]]
    for f in ("thumb", "index", "middle")
    if f in scene.link4_geom_ids
  ]
  return np.mean(pts, axis=0)


_OPEN_OFFSET = 0.2  # rad joint_3 opens (tips apart) before curling onto the object


def _open_q20(cand: GraspCandidate, scene: CalibScene) -> np.ndarray:
  """The candidate's target pose but with joint_3 opened by _OPEN_OFFSET so the
  link_4 tips start slightly apart (object not interpenetrating at t=0). The
  grip then curls joint_3 back in to cage the object. joint_2 (standing posture)
  is left at its target."""
  q = candidate_to_qpos20(cand, scene).copy()
  idx = {n: i for i, n in enumerate(GAIA20_SIM_JOINT_NAMES_20)}
  for f in ("thumb", "index", "middle", "ring", "little"):
    j = idx[f"right_{f}_joint_3"]
    q[j] = q[j] - _OPEN_OFFSET
  q = _gaia20_fill_passive_joints(q)
  return np.clip(q, scene.raw_lower, scene.raw_upper)


def _apply_candidate(
  scene: CalibScene,
  cand: GraspCandidate,
  anchor: np.ndarray,
  absolute_obj: bool = False,
):
  """Set the fingers OPEN (so the object does not interpenetrate at t=0) and
  place the object. If ``absolute_obj`` the obj_dx/dy/dz are an ABSOLUTE world
  position (seed-refine path); otherwise they are an offset from the CLOSED-pose
  fingertip grip centroid. ``evaluate`` then closes the fingers onto the object.
  The ``anchor`` arg is a fallback if link_4 geoms are unavailable.
  """
  q_closed = candidate_to_qpos20(cand, scene)
  q_open = _open_q20(cand, scene)
  mujoco.mj_resetData(scene.model, scene.data)
  a = scene.obj_qpos_adr
  if absolute_obj:
    obj_xyz = np.array([cand.obj_dx, cand.obj_dy, cand.obj_dz])
  else:
    # Grip centroid from the CLOSED target pose = where fingers will contact.
    scene.data.qpos[scene.joint_qpos_adr] = q_closed
    mujoco.mj_kinematics(scene.model, scene.data)
    grip = _fingertip_centroid(scene) if scene.link4_geom_ids else anchor
    obj_xyz = grip + np.array([cand.obj_dx, cand.obj_dy, cand.obj_dz])
  # Set fingers OPEN and place the object.
  scene.data.qpos[scene.joint_qpos_adr] = q_open
  scene.data.qpos[a : a + 3] = obj_xyz
  scene.data.qpos[a + 3 : a + 7] = np.array(cand.obj_quat)
  mujoco.mj_forward(scene.model, scene.data)
  scene.data.ctrl[scene.act_ids] = q_open[scene.act_joint_idx]
  return q_closed


# The three PRIMARY fingers that MUST grip the object by their pad (指面), never
# their back (指背) — a hard user requirement. ring/little are support only.
_PRIMARY_FINGERS = ("thumb", "index", "middle")


@dataclass(frozen=True)
class ContactInfo:
  pad_force: float
  back_force: float
  n_pad_fingers: int
  proximal_force: float
  pad_fingers: frozenset[str]  # fingers contacting the object via their pad
  back_fingers: frozenset[str]  # fingers touching the object with their BACK
  opposition: float  # [0,1]: how much the thumb pad opposes index+middle pads


# Pad (指面) direction in each link_4's BODY-LOCAL frame. Verified empirically
# (sweeping joint angles): index/middle/ring/little pads face body +Y, but the
# THUMB link_4 frame is rotated ~90°, so its pad faces body +X. Using +Y for the
# thumb (the old bug) mis-labels thumb pad contact as "back" and reports zero
# opposition even for a genuine pinch.
_PAD_LOCAL_AXIS: dict[str, tuple[float, float, float]] = {
  "thumb": (1.0, 0.0, 0.0),
  "index": (0.0, 1.0, 0.0),
  "middle": (0.0, 1.0, 0.0),
  "ring": (0.0, 1.0, 0.0),
  "little": (0.0, 1.0, 0.0),
}

# GaiaPro's distal links are NOT Gaia20's rotated by a constant, so copying
# Gaia20's axes here would be wrong for four of the five fingers. GaiaPro is
# authored with every finger's long axis along +Z (tip sites sit at
# ``pos="0 0 0.025"``) and every distal hinge on +/-Y -- so the pad must lie on
# +/-X, at 90 deg to Gaia20's +Y.
#
# Both derivations below agree on +X for all five fingers:
#
#   1. CURL MOTION. The pad faces the way the tip travels as the finger closes.
#      For a hinge with body-frame axis `a` at anchor `p`, a point `s` moves as
#      `a x (s - p)`; take the sign from the curled end of the joint range. On
#      GaiaPro this gives +X for all five. Sanity-checked by running the same
#      rule on Gaia20, where it reproduces 4 of the 5 known axes exactly
#      (index/middle/ring/little = +Y); it disagrees only on the Gaia20 thumb,
#      which is left alone here.
#
#   2. MESH GEOMETRY. The pad is a FLAT face, so it dominates the area-weighted
#      face normals of the distal collision hull. Every GaiaPro fingertip's
#      single largest face is (0.995, 0, 0.096) at ~12% of total area, with the
#      next two being the symmetric rounded sides at (0.19, +/-0.966, 0.176).
#
# CAVEAT: `_classify_contacts` tests `dot(contact_normal, pad_dir) > 0`, and
# MuJoCo's contact normal runs geom1 -> geom2, so which physical direction counts
# as "pad" depends on the order MuJoCo picks. These entries are the OUTWARD
# surface normals. If the 'P' verdict in pose_editor reads inverted for GaiaPro
# (a genuine pad pinch printing as BACK), negate all five -- do not re-tune the
# hand to satisfy the label.
_GAIA_PRO_PAD_LOCAL_AXIS: dict[str, tuple[float, float, float]] = {
  f: (1.0, 0.0, 0.0) for f in _FINGERS
}


# --------------------------------------------------------------------------- #
# Hand registry. The gaia20 entry reproduces every historical hardcoded
# constant byte-for-byte, so the default behaviour does not change.
# --------------------------------------------------------------------------- #
_HAND_SPECS: dict[str, HandSpec] = {
  "gaia20": HandSpec(
    name="gaia20",
    spec_fn=lambda: _get_hand_spec(_resolve_gaia20_hand_xml("right")),
    sim_joint_names=GAIA20_SIM_JOINT_NAMES_20,
    action_joint_names=GAIA20_ACTION_JOINT_NAMES_16,
    fill_passive=_gaia20_fill_passive_joints,
    tip_link={f: "link_4" for f in _FINGERS},
    pad_local_axis=_PAD_LOCAL_AXIS,
    palm_body="right_palm_link",
    base_col_geom="right_base_link_col",
    passive_joints=frozenset(GAIA20_SIM_JOINT_NAMES_20)
    - frozenset(GAIA20_ACTION_JOINT_NAMES_16),
  ),
  "gaiapro": HandSpec(
    name="gaiapro",
    spec_fn=lambda: _get_gaiapro_hand_spec(_resolve_gaiapro_hand_xml("right")),
    sim_joint_names=GAIA_PRO_SIM_JOINT_NAMES_21,
    action_joint_names=GAIA_PRO_ACTION_JOINT_NAMES_21,
    fill_passive=_identity_passive,
    # The Pro thumb has FIVE links; its fingertip is link_5, NOT link_4. Note
    # right_thumb_link_4_col also EXISTS in the model, so a Gaia20-shaped
    # `.*_link_4` regex does not error here -- it silently binds the wrong
    # phalanx and every pad/back verdict downstream is wrong.
    tip_link={f: ("link_5" if f == "thumb" else "link_4") for f in _FINGERS},
    pad_local_axis=_GAIA_PRO_PAD_LOCAL_AXIS,
    palm_body="right_palm_link",
    base_col_geom="right_base_link_col",
    passive_joints=frozenset(),
  ),
}


def get_hand_spec(name: str) -> HandSpec:
  """Look up a hand spec by registry key ("gaia20" | "gaiapro")."""
  try:
    return _HAND_SPECS[name]
  except KeyError:
    raise KeyError(f"Unknown hand {name!r}; known: {sorted(_HAND_SPECS)}") from None


def _pad_world_dirs(scene: CalibScene) -> dict[str, np.ndarray]:
  """World-frame pad direction for each distal finger link present in the scene."""
  out = {}
  for f in scene.link4_geom_ids:
    bid = scene.model.body(f"robot/right_{f}_{scene.hand_spec.tip_link[f]}").id
    axis = np.array(scene.hand_spec.pad_local_axis[f], dtype=np.float64)
    out[f] = scene.data.xmat[bid].reshape(3, 3) @ axis
  return out


def _classify_contacts(scene: CalibScene) -> ContactInfo:
  """Classify object<->link_4 contacts into PAD vs BACK, per finger.

  A contact whose normal aligns with the finger's world pad direction
  (``_PAD_LOCAL_AXIS``) is a pad (指面) contact — what we want; anti-aligned is a
  knuckle/back (指背) contact — a HARD disqualifier (the user requires the three
  primary fingers grip by their pad).
  """
  model, data = scene.model, scene.data
  link4_ids = set(scene.link4_geom_ids.values())
  id_to_finger = {v: k for k, v in scene.link4_geom_ids.items()}
  obj_geoms = {
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"object/{name}")
    for name in _object_collision_geom_names(scene.object_name)
  }
  assert -1 not in obj_geoms, (
    f"{scene.object_name}: collision geom(s) "
    f"{_object_collision_geom_names(scene.object_name)} not found in the scene -- "
    f"the registry and the asset's spec have drifted apart"
  )
  buf = np.zeros(6, dtype=np.float64)
  pad_force = 0.0
  back_force = 0.0
  proximal_force = 0.0
  pad_fingers: set[str] = set()
  back_fingers: set[str] = set()
  pad_dir = _pad_world_dirs(scene)
  for i in range(data.ncon):
    c = data.contact[i]
    g1, g2 = int(c.geom1), int(c.geom2)
    obj_side = obj_geoms & {g1, g2}
    if not obj_side:
      continue
    if g1 in obj_geoms and g2 in obj_geoms:
      continue  # object self-contact between its own hulls
    other = g2 if g1 in obj_geoms else g1
    mujoco.mj_contactForce(model, data, i, buf)
    fmag = float(np.linalg.norm(buf[:3]))
    if other in link4_ids:
      finger = id_to_finger[other]
      normal = np.array(c.frame[:3])  # world contact normal
      align = float(np.dot(normal, pad_dir[finger]))
      if abs(align) > 0.35:  # clearly pad or clearly back
        if align > 0:
          pad_force += fmag
          pad_fingers.add(finger)
        else:
          back_force += fmag
          back_fingers.add(finger)
      else:
        # side/edge contact — count softly as pad but do not credit the finger
        pad_force += 0.3 * fmag
    elif other in scene.proximal_geom_ids:
      proximal_force += fmag

  # Opposition: a genuine pinch has the thumb pad facing the index/middle pads,
  # i.e. thumb_pad_dir · mean(index,middle pad_dir) ~ -1. Map to [0,1].
  opposition = 0.0
  others = [pad_dir[f] for f in ("index", "middle") if f in pad_dir]
  if "thumb" in pad_dir and others:
    d = float(np.dot(pad_dir["thumb"], np.mean(others, axis=0)))
    opposition = max(0.0, -d)
  return ContactInfo(
    pad_force=pad_force,
    back_force=back_force,
    n_pad_fingers=len(pad_fingers),
    proximal_force=proximal_force,
    pad_fingers=frozenset(pad_fingers),
    back_fingers=frozenset(back_fingers),
    opposition=opposition,
  )


def _grip_ctrl(scene: CalibScene, q20: np.ndarray, overclose: float) -> np.ndarray:
  """Actuator targets that squeeze the fingertip cage. The distal joint_3 is the
  squeeze driver: over-closing it curls the link_4 tips INWARD toward each other
  (over-closing the proximal joint_2 instead just swings the whole finger up and
  retracts the tips). joint_2 holds the standing posture at its target."""
  ctrl = q20[scene.act_joint_idx].copy()
  for i, name in enumerate(GAIA20_ACTION_JOINT_NAMES_16):
    if name.endswith("joint_3"):
      ctrl[i] = ctrl[i] + overclose
  return np.clip(
    ctrl, scene.raw_lower[scene.act_joint_idx], scene.raw_upper[scene.act_joint_idx]
  )


def _settle_grip(
  scene: CalibScene,
  cand: GraspCandidate,
  anchor: np.ndarray,
  settle_time: float,
  overclose: float,
  grip_warmup_s: float,
  kick_speed: float = 0.0,
  rng: np.random.Generator | None = None,
  absolute_obj: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
  """Place, cage (gravity off), then hold (gravity on); optional velocity kick.

  Returns (pos0, quat0, pos1, quat1, ok) where ok=False means the sim blew up.
  """
  q20 = _apply_candidate(scene, cand, anchor, absolute_obj=absolute_obj)
  mujoco.mj_forward(scene.model, scene.data)
  if not np.all(np.isfinite(scene.data.qpos)):
    z = np.zeros(3)
    return z, np.array([1.0, 0, 0, 0]), z, np.array([1.0, 0, 0, 0]), False
  pos0, quat0 = _object_pose(scene)

  dt = scene.model.opt.timestep
  n_steps = max(1, int(round(settle_time / dt)))
  warmup_steps = max(1, int(round(grip_warmup_s / dt)))
  ctrl_grip = _grip_ctrl(scene, q20, overclose)

  saved_g = scene.model.opt.gravity.copy()
  scene.model.opt.gravity[:] = 0.0
  for _ in range(warmup_steps):
    scene.data.ctrl[scene.act_ids] = ctrl_grip
    mujoco.mj_step(scene.model, scene.data)
  scene.model.opt.gravity[:] = saved_g
  for _ in range(n_steps):
    scene.data.ctrl[scene.act_ids] = ctrl_grip
    mujoco.mj_step(scene.model, scene.data)
    if not np.all(np.isfinite(scene.data.qpos)):
      pos1, quat1 = _object_pose(scene)
      return pos0, quat0, pos1, quat1, False

  if kick_speed > 0.0 and rng is not None:
    d = rng.normal(size=3)
    d /= np.linalg.norm(d) + 1e-9
    a = scene.model.joint(
      f"object/{_object_freejoint_name(scene.object_name)}"
    ).dofadr[0]
    scene.data.qvel[a : a + 3] += kick_speed * d
    for _ in range(int(round(0.5 / dt))):
      scene.data.ctrl[scene.act_ids] = ctrl_grip
      mujoco.mj_step(scene.model, scene.data)

  pos1, quat1 = _object_pose(scene)
  return pos0, quat0, pos1, quat1, np.all(np.isfinite(scene.data.qpos))


def evaluate(
  scene: CalibScene,
  cand: GraspCandidate,
  anchor: np.ndarray,
  settle_time: float,
  drop_margin: float = 0.05,
  overclose: float = 0.25,
  grip_warmup_s: float = 0.15,
  absolute_obj: bool = False,
) -> GraspScore:
  pos0, quat0, pos1, quat1, ok = _settle_grip(
    scene, cand, anchor, settle_time, overclose, grip_warmup_s,
    absolute_obj=absolute_obj,
  )
  if not ok:
    return GraspScore(
      -math.inf, math.inf, math.inf, True, 0.0, 0.0, 0, 0.0, math.inf
    )

  disp = float(np.linalg.norm(pos1 - pos0))
  tilt = quat_error_rad(quat0, quat1)
  dropped = bool((pos0[2] - pos1[2]) > drop_margin)
  final_speed = float(np.linalg.norm(scene.data.cvel[scene.obj_body_id][3:]))
  ci = _classify_contacts(scene)

  # --- Hard user requirements (gate the score) ---------------------------- #
  #  * The 3 PRIMARY fingers (thumb+index+middle) MUST each grip by their PAD
  #    (指面), never their back (指背). Any primary back-contact, or fewer than
  #    3 primary pads, is a near-disqualification.
  n_primary_pad = len(ci.pad_fingers & set(_PRIMARY_FINGERS))
  primary_back = len(ci.back_fingers & set(_PRIMARY_FINGERS))
  missing_primary = 3 - n_primary_pad  # 0 is the goal

  score = (
    # reward a full 3-primary-pad pinch, ramping steeply toward 3
    _W_PRIMARY_PAD * n_primary_pad
    + _W_PAD_FORCE * math.tanh(ci.pad_force / 3.0)
    + _W_OPPOSITION * ci.opposition
    # penalties
    - _P_MISSING_PRIMARY * missing_primary
    - _P_PRIMARY_BACK * primary_back           # 指背接触：硬扣分
    - _W_BACK_FORCE * math.tanh(ci.back_force / 3.0)
    - _W_TILT * tilt                            # 强化：压低翻转
    - _W_DISP * disp
    - _W_PROXIMAL * math.tanh(ci.proximal_force / 3.0)
    - _W_SPEED * final_speed
    - (_P_DROPPED if dropped else 0.0)
  )
  return GraspScore(
    score, disp, tilt, dropped, ci.pad_force, ci.back_force, ci.n_pad_fingers,
    ci.proximal_force, final_speed,
  )


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
_SEARCH_RANGES = dict(
  # Fingertip-cage with a mild distal curl: joint_2 is the flexion driver
  # (fingers stand up), joint_3 is allowed a mild ~25-30deg curl (0.4-0.55 rad)
  # so the tips converge enough to cage the small object, while joint_4 stays
  # small (equality-driven from joint_3, so it stays modest). This keeps the
  # fingertip-cage character (not a palm envelope). thumb_j1 opposes the thumb.
  # index/middle joint_1 (abduction) lets the fingertips CONVERGE toward the
  # thumb into a true tripod pinch (the key DOF for 3-pad contact).
  thumb_j1=(0.2, 0.52), thumb_j2=(0.45, 0.8), thumb_j3=(0.3, 0.7),
  index_j1=(-0.65, 0.1), index_j2=(1.1, 1.55), index_j3=(0.5, 0.85),
  middle_j1=(-0.3, 0.5), middle_j2=(1.1, 1.55), middle_j3=(0.5, 0.85),
  support_flex=(0.7, 1.3),
  # Offsets are relative to the fingertip grip centroid, so they are small.
  obj_dx=(-0.015, 0.015), obj_dy=(-0.015, 0.015), obj_dz=(-0.015, 0.015),
)
_CAND_FIELDS = list(_SEARCH_RANGES.keys())


def _cand_from_vec(vec: np.ndarray, y_deg: float) -> GraspCandidate:
  kw = {f: float(vec[i]) for i, f in enumerate(_CAND_FIELDS)}
  return GraspCandidate(y_angle_deg=y_deg, obj_quat=_IDENTITY_Q, **kw)


def _vec_from_cand(cand: GraspCandidate) -> np.ndarray:
  return np.array([getattr(cand, f) for f in _CAND_FIELDS], dtype=np.float64)


# Seed-refine bounds: joint fields use the joint soft-ish ranges below; object
# fields are ABSOLUTE world coordinates near the seed, so they get a wide box.
_SEED_JOINT_BOUNDS = dict(
  thumb_j1=(-0.5, 0.5), thumb_j2=(-0.5, 1.2), thumb_j3=(0.0, 1.5),
  index_j1=(-0.65, 0.34), index_j2=(0.2, 1.5), index_j3=(0.2, 1.4),
  middle_j1=(-0.5, 0.5), middle_j2=(0.2, 1.5), middle_j3=(0.2, 1.4),
  support_flex=(0.2, 1.2),
)


def _CAND_BOUNDS_SEED() -> tuple[np.ndarray, np.ndarray]:
  """(lo, hi) arrays for the seed-refine CEM (joints bounded, object ±3 cm)."""
  lo, hi = [], []
  for f in _CAND_FIELDS:
    if f in _SEED_JOINT_BOUNDS:
      lo.append(_SEED_JOINT_BOUNDS[f][0])
      hi.append(_SEED_JOINT_BOUNDS[f][1])
    else:  # obj_dx/dy/dz are absolute world coords near the seed
      lo.append(-1.0)
      hi.append(1.0)
  return np.array(lo), np.array(hi)


def _cand_from_vec_seed(
  vec: np.ndarray, y_deg: float, obj_quat: tuple
) -> GraspCandidate:
  """Build a candidate for the seed-refine path (keeps the seed's obj_quat)."""
  kw = {f: float(vec[i]) for i, f in enumerate(_CAND_FIELDS)}
  return GraspCandidate(y_angle_deg=y_deg, obj_quat=obj_quat, **kw)


def _clip_vec(vec: np.ndarray) -> np.ndarray:
  lo = np.array([_SEARCH_RANGES[f][0] for f in _CAND_FIELDS])
  hi = np.array([_SEARCH_RANGES[f][1] for f in _CAND_FIELDS])
  return np.clip(vec, lo, hi)


def seed_candidates(y_deg: float, n: int, rng: np.random.Generator):
  cands = [preset_candidate(name, y_deg) for name in _PRESETS]
  lo = np.array([_SEARCH_RANGES[f][0] for f in _CAND_FIELDS])
  hi = np.array([_SEARCH_RANGES[f][1] for f in _CAND_FIELDS])
  for _ in range(max(0, n - len(cands))):
    cands.append(_cand_from_vec(rng.uniform(lo, hi), y_deg))
  return cands


def cem_refine(scene, anchor, elites, settle_time, rng, gens=6, pop=30, frac=0.2):
  mean = np.mean([_vec_from_cand(c) for _, c in elites], axis=0)
  std = np.std([_vec_from_cand(c) for _, c in elites], axis=0) + 0.1
  best = elites[0]
  for _ in range(gens):
    samples = [_clip_vec(rng.normal(mean, std)) for _ in range(pop)]
    scored = []
    for v in samples:
      c = _cand_from_vec(v, scene.y_angle_rad * 180 / math.pi)
      scored.append((evaluate(scene, c, anchor, settle_time), c))
    scored.sort(key=lambda t: t[0].score, reverse=True)
    if scored[0][0].score > best[0].score:
      best = scored[0]
    n_elite = max(2, int(pop * frac))
    elite_vecs = np.array([_vec_from_cand(c) for _, c in scored[:n_elite]])
    mean = elite_vecs.mean(0)
    std = elite_vecs.std(0) + 0.02
  return best


# --------------------------------------------------------------------------- #
# Robustness probe
# --------------------------------------------------------------------------- #
@dataclass
class RobustnessReport:
  init_pos_noise_m: float
  init_ori_noise_deg: float
  disturb_speed_max: float
  tables: str


def probe_robustness(
  scene, anchor, best_cand, settle_time, rng,
  absolute_obj: bool = False, overclose: float = 0.25,
) -> RobustnessReport:
  lines = []

  def success(cand, kick_speed=0.0):
    pos0, quat0, pos1, quat1, ok = _settle_grip(
      scene, cand, anchor, settle_time, overclose, 0.15,
      kick_speed=kick_speed, rng=rng, absolute_obj=absolute_obj,
    )
    return (
      ok
      and (pos0[2] - pos1[2]) < 0.05
      and float(np.linalg.norm(pos1 - pos0)) < 0.03
      and quat_error_rad(quat0, quat1) < 0.7
    )

  # Init position-noise sweep.
  best_pos = 0.0
  lines.append("init pos-noise:")
  for lvl in (0.0025, 0.005, 0.0075, 0.010, 0.015, 0.020):
    ok = 0
    for _ in range(8):
      c = replace(
        best_cand,
        obj_dx=best_cand.obj_dx + rng.uniform(-lvl, lvl),
        obj_dy=best_cand.obj_dy + rng.uniform(-lvl, lvl),
        obj_dz=best_cand.obj_dz + rng.uniform(-lvl, lvl),
      )
      ok += success(c)
    rate = ok / 8
    lines.append(f"  {lvl*1000:5.1f} mm : {rate*100:3.0f}%")
    if rate >= 0.9:
      best_pos = lvl

  # Velocity-kick sweep.
  best_kick = 0.0
  lines.append("velocity kick:")
  for spd in (0.02, 0.05, 0.10, 0.15, 0.20):
    ok = sum(success(best_cand, kick_speed=spd) for _ in range(8))
    rate = ok / 8
    lines.append(f"  {spd:4.2f} m/s : {rate*100:3.0f}%")
    if rate >= 0.9:
      best_kick = spd

  return RobustnessReport(
    init_pos_noise_m=best_pos,
    init_ori_noise_deg=5.0,
    disturb_speed_max=best_kick,
    tables="\n".join(lines),
  )


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def format_handoff(cand, score, robust, ci=None) -> str:
  q = rot_y_quat(math.radians(cand.y_angle_deg))
  lines = [
    "=" * 62,
    "BEST GRASP  (paste into gaia20_constants.py for phase 2)",
    "=" * 62,
    f"hand Y-rotation : {cand.y_angle_deg:.1f} deg",
    f"  ROBOT_ROOT_ROT = ({q[0]:.5f}, 0.0, {q[3]:.5f}, 0.0)",
    "",
    "GAIA20_NAILONG_JOINT_POS = {",
    f'  ".*_thumb_joint_1": {cand.thumb_j1:.3f},',
    f'  ".*_thumb_joint_2": {cand.thumb_j2:.3f},',
    f'  ".*_thumb_joint_3": {cand.thumb_j3:.3f},',
    f'  ".*_thumb_joint_4": {cand.thumb_j3:.3f},',
    f'  ".*_index_joint_1": {cand.index_j1:.3f},  ".*_index_joint_2": {cand.index_j2:.3f},  ".*_index_joint_3": {cand.index_j3:.3f},',
    f'  ".*_middle_joint_1": {cand.middle_j1:.3f}, ".*_middle_joint_2": {cand.middle_j2:.3f}, ".*_middle_joint_3": {cand.middle_j3:.3f},',
    f'  ".*_ring_joint_2": {cand.support_flex:.3f},  ".*_ring_joint_3": {cand.support_flex:.3f},',
    f'  ".*_little_joint_2": {cand.support_flex:.3f}, ".*_little_joint_3": {cand.support_flex:.3f},',
    "  # ring/little joint_1 default 0.0 (abduction);",
    "  # non-thumb joint_4 is equality-driven (poly of joint_3) — do not set.",
    "}",
    "",
    f"object offset from palm (m): dx={cand.obj_dx:+.4f} dy={cand.obj_dy:+.4f} dz={cand.obj_dz:+.4f}",
    "",
    "recommended init / disturbance ranges:",
    f"  reset_object_pose pos_noise  = {robust.init_pos_noise_m:.4f}  (m)",
    "  reset joints jitter          = +/- 0.05 rad (typical)",
    f"  object_disturbance_force max = {robust.disturb_speed_max:.3f}  (m/s)",
    f"    safety-margined (x0.7)     = {robust.disturb_speed_max*0.7:.3f}",
    "",
    "score breakdown:",
    f"  score={score.score:.3f} disp={score.disp*1000:.1f}mm tilt={math.degrees(score.tilt):.1f}deg"
    f" dropped={score.dropped}",
    f"  pad_force={score.pad_force:.2f}N pad_fingers={score.n_pad_fingers}"
    f" back_force={score.back_force:.2f}N proximal={score.proximal_force:.2f}N",
    (
      f"  pad(指面)={sorted(ci.pad_fingers)} back(指背)={sorted(ci.back_fingers)}"
      f" primary_pads={len(ci.pad_fingers & set(_PRIMARY_FINGERS))}/3"
      f" opposition={ci.opposition:.2f}"
      if ci is not None else ""
    ),
    "-" * 62,
    "robustness sweep:",
    robust.tables,
    "=" * 62,
  ]
  return "\n".join(lines)


# --------------------------------------------------------------------------- #
# View mode
# --------------------------------------------------------------------------- #
def view_best(scene, cand, anchor, settle_time, view_seconds):
  import mujoco.viewer

  # Cage the object with gravity off first (same as evaluate), then show it
  # holding under gravity in the interactive viewer.
  q20 = _apply_candidate(scene, cand, anchor)
  ctrl = _grip_ctrl(scene, q20, overclose=0.25)
  dt = scene.model.opt.timestep
  saved_g = scene.model.opt.gravity.copy()
  scene.model.opt.gravity[:] = 0.0
  for _ in range(int(round(0.15 / dt))):
    scene.data.ctrl[scene.act_ids] = ctrl
    mujoco.mj_step(scene.model, scene.data)
  scene.model.opt.gravity[:] = saved_g
  print(f"[viewer] showing best grasp for {view_seconds}s. Close to exit early.")
  try:
    with mujoco.viewer.launch_passive(scene.model, scene.data) as v:
      t0 = time.time()
      while v.is_running() and (time.time() - t0) < view_seconds:
        scene.data.ctrl[scene.act_ids] = ctrl
        mujoco.mj_step(scene.model, scene.data)
        v.sync()
        time.sleep(dt)
  except KeyboardInterrupt:
    print("[viewer] interrupted.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--object", default="nailong", choices=sorted(_OBJECT_FACTORIES))
  p.add_argument("--mass-kg", type=float, default=0.030)
  p.add_argument("--n-iter", type=int, default=200)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--settle-time", type=float, default=1.5)
  p.add_argument("--sim-dt", type=float, default=0.005)
  p.add_argument("--search", choices=["random", "cem"], default="cem")
  p.add_argument("--y-angle-deg-min", type=float, default=-50.0)
  p.add_argument("--y-angle-deg-max", type=float, default=-30.0)
  p.add_argument("--y-steps", type=int, default=5)
  p.add_argument("--top-k", type=int, default=5)
  p.add_argument("--preset", choices=list(_PRESETS), default=None)
  p.add_argument("--view", action="store_true")
  p.add_argument("--view-seconds", type=float, default=8.0)
  p.add_argument("--json-out", type=Path, default=None)
  p.add_argument(
    "--refine-seed", action="store_true",
    help="Refine the built-in USER_SEED grasp (CEM around it) instead of "
    "the global preset search. Uses the seed's hand Y-angle and absolute "
    "object pose.",
  )
  p.add_argument("--overclose", type=float, default=0.25)
  p.add_argument(
    "--hand", choices=sorted(_HAND_SPECS), default="gaia20",
    help="Which hand to assemble (gaia20 | gaiapro). The 21-joint gaiapro's "
    "CEM/search path is not implemented yet — use pose_editor --hand gaiapro.",
  )
  args = p.parse_args()

  if args.hand == "gaiapro":
    raise NotImplementedError(
      "calibrate_grasp 的搜索/CEM 目前只支持 gaia20。gaiapro 请先用 "
      "pose_editor.py --hand gaiapro 手动调好抓持；CEM 精修后续再加。"
    )

  rng = np.random.default_rng(args.seed)

  if args.refine_seed:
    best_s, best_c, best_scene = _run_seed_refine(USER_SEED, args, rng)
  else:
    best_s, best_c, best_scene = _run_preset_search(args, rng)

  anchor = palm_anchor(best_scene)
  robust = probe_robustness(
    best_scene, anchor, best_c, args.settle_time, rng,
    absolute_obj=args.refine_seed, overclose=args.overclose,
  )
  # Re-settle the winner once to capture its per-finger pad/back contact detail.
  _settle_grip(
    best_scene, best_c, anchor, args.settle_time, args.overclose, 0.15,
    absolute_obj=args.refine_seed,
  )
  best_ci = _classify_contacts(best_scene)
  handoff = format_handoff(best_c, best_s, robust, best_ci)
  print("\n" + handoff)

  if args.json_out is not None:
    args.json_out.write_text(
      json.dumps(
        {
          "y_angle_deg": best_c.y_angle_deg,
          "candidate": best_c.__dict__,
          "score": best_s.__dict__,
          "init_pos_noise_m": robust.init_pos_noise_m,
          "disturb_speed_max": robust.disturb_speed_max,
        },
        indent=2,
        default=float,
      )
    )
    print(f"\nWrote {args.json_out}")

  if args.view:
    view_best(best_scene, best_c, anchor, args.settle_time, args.view_seconds)

  return 0


def _run_preset_search(args, rng):
  """Global search: presets + random/CEM across the hand Y-angle grid."""
  y_degs = list(
    np.linspace(args.y_angle_deg_min, args.y_angle_deg_max, args.y_steps)
  )
  n_per_y = max(len(_PRESETS), args.n_iter // max(1, len(y_degs)))
  global_best = None
  for y_deg in y_degs:
    scene = build_calib_scene(
      math.radians(y_deg), args.mass_kg, args.sim_dt, object_name=args.object
    )
    anchor = palm_anchor(scene)
    if args.preset is not None:
      cands = [preset_candidate(args.preset, y_deg)]
    else:
      cands = seed_candidates(y_deg, n_per_y, rng)
    scored = [(evaluate(scene, c, anchor, args.settle_time), c) for c in cands]
    scored.sort(key=lambda t: t[0].score, reverse=True)
    elites = scored[: args.top_k]
    if args.search == "cem" and args.preset is None:
      best_s, best_c = cem_refine(scene, anchor, elites, args.settle_time, rng)
    else:
      best_s, best_c = elites[0]
    print(
      f"[y={y_deg:+.1f}deg] best score={best_s.score:.3f} "
      f"disp={best_s.disp * 1000:.1f}mm pad_fingers={best_s.n_pad_fingers} "
      f"dropped={best_s.dropped}"
    )
    if global_best is None or best_s.score > global_best[0].score:
      global_best = (best_s, best_c, scene)
  assert global_best is not None
  return global_best


def _run_seed_refine(seed: dict, args, rng):
  """CEM refinement in a small neighbourhood of a hand-shaped USER_SEED."""
  y_deg = seed["hand_y_deg"]
  scene = build_calib_scene(
    math.radians(y_deg), args.mass_kg, args.sim_dt, object_name=args.object
  )
  anchor = palm_anchor(scene)
  seed_cand = seed_to_candidate(seed)

  def ev(c):
    return evaluate(
      scene, c, anchor, args.settle_time,
      overclose=args.overclose, absolute_obj=True,
    )

  best = (ev(seed_cand), seed_cand)
  print(
    f"[seed] y={y_deg:+.1f}deg score={best[0].score:.3f} "
    f"disp={best[0].disp * 1000:.1f}mm pad_fingers={best[0].n_pad_fingers} "
    f"dropped={best[0].dropped}"
  )
  # Small-neighbourhood diagonal Gaussian around the seed vector.
  mean = _vec_from_cand(seed_cand)
  # per-field std: joints tight, object position tight, keep quat fixed.
  std = np.array(
    [0.12 if not f.startswith("obj_") else 0.008 for f in _CAND_FIELDS]
  )
  gens = max(4, args.n_iter // 40)
  pop = 30
  for g in range(gens):
    samples = [np.clip(rng.normal(mean, std), *_CAND_BOUNDS_SEED()) for _ in range(pop)]
    scored = []
    for v in samples:
      c = _cand_from_vec_seed(v, y_deg, seed_cand.obj_quat)
      scored.append((ev(c), c))
    scored.sort(key=lambda t: t[0].score, reverse=True)
    if scored[0][0].score > best[0].score:
      best = scored[0]
    n_elite = max(2, int(pop * 0.25))
    mean = np.mean([_vec_from_cand(c) for _, c in scored[:n_elite]], axis=0)
    std = np.std([_vec_from_cand(c) for _, c in scored[:n_elite]], axis=0) + 0.01
    print(
      f"[seed gen {g}] best score={best[0].score:.3f} "
      f"disp={best[0].disp * 1000:.1f}mm pad_fingers={best[0].n_pad_fingers} "
      f"dropped={best[0].dropped}"
    )
  return best[0], best[1], scene


if __name__ == "__main__":
  raise SystemExit(main())
