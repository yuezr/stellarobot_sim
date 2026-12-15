# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Agility ball in-hand object config.

Mirrors ``nailong_cfg.py`` for the 敏捷球 (agility ball). Unlike the nailong it
needs no visual decimation: the authored STL is a watertight 10,998-face mesh,
well under MuJoCo's 200k face cap, so the same file serves as both the visual
and the collision mesh. The object keeps its authored size (millimetres ->
metres, no rescale): the STL was re-oriented (2026-08-23) so the 6 bump tips
sit on the +-x/+-y/+-z body axes — bbox extents are 7.5 x 7.5 x 7.5 cm,
volume ~102.9 cm^3 (unchanged by the rotation).

Measured on the real object:
  * mass: 50 g  (density ~0.49 g/cm3; solid PLA is ~1.24 g/cm3, so the ball
    must be printed with low infill / hollow to weigh this little)
  * surface: hard PLA (3D-printed, PLA BASIC). Rigid -- it does NOT deform.
    The hand's fingertips (what actually touches it) are RUBBER, so the
    ball<->hand pair is PLA-on-rubber, dominated by the rubber hand geom
    (friction 0.7, priority 1). The tilt-test mu = tan(20 deg) ~ 0.36 is
    ball-on-PLA and only applies where the ball rides a hard surface (floor);
    the torsional term is a placeholder pending a spin-behaviour check.

MuJoCo treats the single collision mesh as its convex hull. For this oblate
ball the hull inflates the true volume by ~20% (the two flat caps), which is
acceptable for phase-1 grasp calibration — a V-HACD multi-hull is a future
improvement, same as nailong.

NOTE (task coupling): the tip-spin task parameterizes the object by
``object_collision_geom`` (default ``"nailong"``). When this object is swapped
into the training env via ``cfg.scene.entities["object"]``, the task must be
re-pointed with ``object_collision_geom="agility_ball"`` (see the task-side
registry work). The inventory geom ``agility_ball`` is the new name.
"""

from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from mjlab.entity import EntityCfg

# self_objects lives at repo_root/src/stella_reorientation/assets/self_objects.
# This file is at repo_root/src/stella_reorientation/assets/objects/inhand_object.
_ASSETS_DIR = Path(__file__).resolve().parents[2]
_SELF_OBJECTS_DIR = _ASSETS_DIR / "self_objects"

# Single watertight mesh serves both visual and collision (10,998 faces, well
# under MuJoCo's 200k face cap, so no decimation — unlike nailong).
AGILITY_BALL_STL: Path = _SELF_OBJECTS_DIR / "agility_ball.stl"

assert AGILITY_BALL_STL.exists(), (
  f"Missing agility ball STL: {AGILITY_BALL_STL}"
)

# Watertight mesh volume (measured): 1.0292e-4 m^3.
AGILITY_BALL_VOLUME_M3 = 1.0292e-4
# Phase-1 default mass: the measured 50 g of the real ball.
AGILITY_BALL_DEFAULT_MASS_KG = 0.050
AGILITY_BALL_DENSITY_KGM3 = (
  AGILITY_BALL_DEFAULT_MASS_KG / AGILITY_BALL_VOLUME_M3  # ~486, for ref
)  # ~0.49 g/cm3 — implies low-infill / hollow print (solid PLA would be ~1.24).

# Friction for HARD PLA (rigid, no deformation), contacted by RUBBER fingertips.
# The ball<->hand pair is PLA-on-rubber: MuJoCo takes the element-wise MAX of
# the two priority=1 geoms, and the rubber hand (sliding 0.7) wins the sliding
# component, so the effective ball<->hand sliding is 0.7 -- correct for
# rubber-on-hard plastic. The ball's own sliding mu (0.36, measured by a
# PLA-on-PLA tilt test at ~20 deg) therefore only applies to ball<->floor.
#
# torsional (friction[1]) couples fingertip rotation to ball spin. The hand
# geoms leave torsional at the MuJoCo default 5e-3, so the BALL's value wins
# the max here -- the ball torsional IS the effective twist grip. 0.06 is a
# placeholder for rubber-on-hard-PLA twist (between hard-on-hard ~5e-3 and the
# old rubber-on-rubber nailong 0.10); finalise it against measured spin
# behaviour (NOT check_grasp, whose caging hold is friction-insensitive).
# The same hand-geom priority rule applies: objects MUST share the fingers'
# priority=1 or MuJoCo takes the finger friction and ignores the object's.
_AGILITY_BALL_FRICTION = (0.36, 0.06, 0.0001)
_AGILITY_BALL_SOLREF = (0.008, 1.0)
_AGILITY_BALL_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
_AGILITY_BALL_CONDIM = 3
_AGILITY_BALL_PRIORITY = 1

# Placeholder init state; the grasp-calibration tool searches the real values.
AGILITY_BALL_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.55),
  rot=(1.0, 0.0, 0.0, 0.0),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _bbox_center_offset_mm() -> list[float]:
  """Authored bbox-centre offset (mm) used as ``mesh.refpos`` (pre-scale)."""
  mesh = trimesh.load(AGILITY_BALL_STL, force="mesh")
  lo, hi = mesh.bounds
  return [float((lo[i] + hi[i]) * 0.5) for i in range(3)]


def _get_spec(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Build the agility ball object spec (freejoint body, visual + collision).

  Args:
    size_scale: uniform linear scale on both meshes. 1.0 is the real ball
      (~7.5 x 7.5 x 7.5 cm, tip-to-tip on the three axes). ``refpos`` is applied
      by MuJoCo BEFORE ``scale``, so the bbox-center recentring (authored in
      millimetres) survives rescaling.

      Mass is NOT derived from the scale: geometric scaling would give mass a
      cube law (2x linear = 8x mass), which changes the grasp problem far more
      than the size does; keeping mass an independent argument makes "bigger
      object, same weight" measurable on its own.
    friction_scale: multiplies ALL THREE friction components (sliding, torsional,
      rolling) uniformly. Torsional is exactly the component an enclosing grip
      relies on to resist spin about the contact normal; scaling only sliding
      would leave the friction model inconsistent (same note as nailong).
    sliding_friction: absolute override of the sliding component, applied AFTER
      ``friction_scale``. Used by ``evaluate_robustness.py``-style sweeps.
  """
  mass = AGILITY_BALL_DEFAULT_MASS_KG if mass_kg is None else mass_kg
  scale = float(size_scale)
  if scale <= 0.0:
    raise ValueError(f"size_scale must be > 0, got {scale}")
  if float(friction_scale) <= 0.0:
    raise ValueError(f"friction_scale must be > 0, got {friction_scale}")
  offset = _bbox_center_offset_mm()
  stl = AGILITY_BALL_STL

  spec = mujoco.MjSpec()

  visual = spec.add_mesh()
  visual.name = "agility_ball_visual"
  visual.file = str(stl)
  visual.scale = [1e-3 * scale] * 3
  visual.refpos = offset

  collision = spec.add_mesh()
  collision.name = "agility_ball_collision"
  collision.file = str(stl)
  collision.scale = [1e-3 * scale] * 3
  collision.refpos = offset

  # Embed mesh bytes so per-world duplication stays self-contained.
  spec.assets = {stl.name: stl.read_bytes()}

  body = spec.worldbody.add_body()
  body.name = "object"
  body.add_freejoint()
  # Name the freejoint explicitly so tooling can resolve it by name.
  body.first_joint().name = "object_freejoint"

  gv = body.add_geom()
  gv.name = "agility_ball_visual"
  gv.type = mujoco.mjtGeom.mjGEOM_MESH
  gv.meshname = "agility_ball_visual"
  gv.contype = 0
  gv.conaffinity = 0
  gv.density = 0.0
  gv.group = 2
  gv.rgba = [0.95, 0.75, 0.15, 1.0]

  gc = body.add_geom()
  gc.name = "agility_ball"
  gc.type = mujoco.mjtGeom.mjGEOM_MESH
  gc.meshname = "agility_ball_collision"
  gc.contype = 1
  gc.conaffinity = 1
  gc.condim = _AGILITY_BALL_CONDIM
  gc.priority = _AGILITY_BALL_PRIORITY
  friction = [c * float(friction_scale) for c in _AGILITY_BALL_FRICTION]
  if sliding_friction is not None:
    friction[0] = float(sliding_friction)
  gc.friction = friction
  gc.solref = list(_AGILITY_BALL_SOLREF)
  gc.solimp = list(_AGILITY_BALL_SOLIMP)
  gc.group = 3
  gc.mass = mass

  site = body.add_site()
  site.name = "agility_ball_center"
  site.group = 4

  return spec


def get_agility_ball_cfg(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> EntityCfg:
  """Build the agility ball in-hand object EntityCfg (analogous to nailong).

  ``size_scale`` uniformly rescales the meshes; mass stays independent so the
  effect of size can be separated from the effect of weight. ``friction_scale``
  uniformly scales all three friction components, for modelling an object less
  grippy than the calibrated one.
  """
  return EntityCfg(
    init_state=AGILITY_BALL_OBJECT_INIT_STATE,
    spec_fn=partial(
      _get_spec, mass_kg, size_scale, sliding_friction, friction_scale
    ),
  )