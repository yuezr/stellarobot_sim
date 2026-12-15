# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Plain 4cm-radius ball in-hand object config (d=80mm).

The HORA grasp-cache center: a shape-agnostic solid sphere used to COLLECT the
stable-grasp cache (its symmetry means any fingertip cage closes on it), which
training later applies to per-env fixed cylinders/scales (see the hora chain in
``docs/tasks/...``).

Single watertight trimesh icosphere (5120 faces, mm authorship, origin-centred)
serves as BOTH visual and collision mesh -- no decimation.

Authored geometry: centred at origin, radius 40 mm -> bbox [-40,-40,-40] .. [40,40,40].
"""

from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from mjlab.entity import EntityCfg

_ASSETS_DIR = Path(__file__).resolve().parents[2]
_SELF_OBJECTS_DIR = _ASSETS_DIR / "self_objects"

BALL_4CM_STL: Path = _SELF_OBJECTS_DIR / "ball_4cm.stl"
assert BALL_4CM_STL.exists(), f"Missing ball_4cm STL: {BALL_4CM_STL}"

# Sphere volume (m^3): 4/3*pi*0.04^3 = 2.6808e-4.
BALL_4CM_VOLUME_M3 = 2.6808e-4
# The hora chain spec: 4cm ball at 50 g (spongy, like a ping-pong / hollow shell).
BALL_4CM_DEFAULT_MASS_KG = 0.050

# Contact params start AS the other objects'; a sphere is a point contact, so
# expect minor re-tuning in check_grasp.
_BALL_4CM_FRICTION = (1.6, 0.10, 0.0001)
_BALL_4CM_SOLREF = (0.008, 1.0)
_BALL_4CM_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
_BALL_4CM_CONDIM = 3
_BALL_4CM_PRIORITY = 1

# Placeholder init state; the grasp-calibration tool searches the real values.
BALL_4CM_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.55),
  rot=(1.0, 0.0, 0.0, 0.0),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _bbox_center_offset_mm() -> list[float]:
  """Authored bbox-centre offset (mm) used as ``mesh.refpos`` (pre-scale)."""
  mesh = trimesh.load(BALL_4CM_STL, force="mesh")
  lo, hi = mesh.bounds
  return [float((lo[i] + hi[i]) * 0.5) for i in range(3)]


def _get_spec(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Build the 4cm-ball object spec (freejoint body, visual + collision)."""
  mass = BALL_4CM_DEFAULT_MASS_KG if mass_kg is None else mass_kg
  scale = float(size_scale)
  if scale <= 0.0:
    raise ValueError(f"size_scale must be > 0, got {scale}")
  if float(friction_scale) <= 0.0:
    raise ValueError(f"friction_scale must be > 0, got {friction_scale}")
  offset = _bbox_center_offset_mm()  # (0, 0, 0) for the origin-centred ball
  stl = BALL_4CM_STL

  spec = mujoco.MjSpec()

  visual = spec.add_mesh()
  visual.name = "ball_4cm_visual"
  visual.file = str(stl)
  visual.scale = [1e-3 * scale] * 3
  visual.refpos = offset

  collision = spec.add_mesh()
  collision.name = "ball_4cm_collision"
  collision.file = str(stl)
  collision.scale = [1e-3 * scale] * 3
  collision.refpos = offset

  # Embed the mesh bytes so per-world duplication is self-contained.
  spec.assets = {stl.name: stl.read_bytes()}

  body = spec.worldbody.add_body()
  body.name = "object"
  body.add_freejoint()
  body.first_joint().name = "object_freejoint"

  gv = body.add_geom()
  gv.name = "ball_4cm_visual"
  gv.type = mujoco.mjtGeom.mjGEOM_MESH
  gv.meshname = "ball_4cm_visual"
  gv.contype = 0
  gv.conaffinity = 0
  gv.density = 0.0
  gv.group = 2
  gv.rgba = [0.85, 0.35, 0.35, 1.0]

  gc = body.add_geom()
  gc.name = "ball_4cm"
  gc.type = mujoco.mjtGeom.mjGEOM_MESH
  gc.meshname = "ball_4cm_collision"
  gc.contype = 1
  gc.conaffinity = 1
  gc.condim = _BALL_4CM_CONDIM
  gc.priority = _BALL_4CM_PRIORITY
  friction = [c * float(friction_scale) for c in _BALL_4CM_FRICTION]
  if sliding_friction is not None:
    friction[0] = float(sliding_friction)
  gc.friction = friction
  gc.solref = list(_BALL_4CM_SOLREF)
  gc.solimp = list(_BALL_4CM_SOLIMP)
  gc.group = 3
  gc.mass = mass

  site = body.add_site()
  site.name = "ball_4cm_center"
  site.group = 4

  return spec


def get_ball_4cm_cfg(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> EntityCfg:
  """4cm-ball in-hand object EntityCfg (mirrors ``get_agility_ball_cfg``)."""
  return EntityCfg(
    init_state=BALL_4CM_OBJECT_INIT_STATE,
    spec_fn=partial(
      _get_spec, mass_kg, size_scale, sliding_friction, friction_scale
    ),
  )
