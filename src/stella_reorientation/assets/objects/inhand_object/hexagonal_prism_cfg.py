# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""40 mm across-flats, 50 mm high regular hexagonal prism for GaiaPro.

The geometry is a centred, convex, watertight mesh shared by visual and
collision geoms. The first-pass density matches the tuned pose_reach cube
(43 mm edge, 50 g), not the older 54 mm / 120 g XML baseline. Friction,
contact dimension and solver parameters follow that XML's collision geom.
These are simulation assumptions until a physical prism is measured.
"""

import math
from functools import partial
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg

PRISM_ACROSS_FLATS_M = 0.040
PRISM_HEIGHT_M = 0.050
PRISM_VOLUME_M3 = (
  math.sqrt(3.0) / 2.0 * PRISM_ACROSS_FLATS_M**2 * PRISM_HEIGHT_M
)
REFERENCE_CUBE_EDGE_M = 0.043
REFERENCE_CUBE_MASS_KG = 0.050
PRISM_DEFAULT_MASS_KG = (
  REFERENCE_CUBE_MASS_KG / REFERENCE_CUBE_EDGE_M**3 * PRISM_VOLUME_M3
)

PRISM_MESH = Path(__file__).resolve().parent / "meshes" / "hexagonal_prism_40x50.obj"

PRISM_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.55),
  rot=(1.0, 0.0, 0.0, 0.0),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _get_spec(mass_kg: float | None = None) -> mujoco.MjSpec:
  """Build the isolated object; this does not change the cube training scene."""
  mass = PRISM_DEFAULT_MASS_KG if mass_kg is None else float(mass_kg)
  if mass <= 0.0:
    raise ValueError(f"mass_kg must be positive, got {mass}")

  spec = mujoco.MjSpec()
  for name in ("hexagonal_prism_visual", "hexagonal_prism_collision"):
    mesh = spec.add_mesh()
    mesh.name = name
    mesh.file = str(PRISM_MESH)
  spec.assets = {PRISM_MESH.name: PRISM_MESH.read_bytes()}

  body = spec.worldbody.add_body()
  body.name = "object"
  body.add_freejoint()
  body.first_joint().name = "object_freejoint"

  visual = body.add_geom()
  visual.name = "hexagonal_prism_visual"
  visual.type = mujoco.mjtGeom.mjGEOM_MESH
  visual.meshname = "hexagonal_prism_visual"
  visual.contype = 0
  visual.conaffinity = 0
  visual.density = 0.0
  visual.group = 2
  visual.rgba = [0.65, 0.65, 0.72, 1.0]

  collision = body.add_geom()
  collision.name = "hexagonal_prism"
  collision.type = mujoco.mjtGeom.mjGEOM_MESH
  collision.meshname = "hexagonal_prism_collision"
  collision.contype = 1
  collision.conaffinity = 2
  collision.condim = 3
  collision.priority = 0
  collision.friction = [0.3, 0.005, 0.0001]
  collision.solref = [0.015, 1.0]
  collision.solimp = [0.85, 0.85, 0.001, 0.5, 2.0]
  collision.group = 3
  collision.mass = mass

  centre = body.add_site()
  centre.name = "hexagonal_prism_center"
  centre.group = 4
  return spec


def get_hexagonal_prism_cfg(mass_kg: float | None = None) -> EntityCfg:
  """An independent object asset; the prism does not reuse the cube grasp."""
  return EntityCfg(
    init_state=PRISM_INIT_STATE,
    spec_fn=partial(_get_spec, mass_kg),
  )
