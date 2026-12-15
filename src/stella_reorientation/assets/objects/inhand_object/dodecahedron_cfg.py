# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Regular dodecahedron (十二面体) in-hand object config.

Mirrors ``agility_ball_cfg.py`` for a regular dodecahedron: 12 pentagonal faces,
20 vertices, icosahedral symmetry. Circumscribed-sphere diameter (vertex to
opposite vertex) is 70 mm, i.e. ``get_*_cfg(size_scale=1.0)`` puts every vertex
on a 35 mm radius; the axis-aligned bbox is ~65.4 mm (+-32.70 mm on each
axis, since no vertex pair lines up with the body axes).

The watertight 36-triangle mesh (12 pentagons triangulated, mm authorship,
origin-centred) serves as BOTH the visual and the collision mesh — well under
MuJoCo's 200k face cap, so no decimation. Unlike the oblate agility ball (whose
single convex hull inflates its true volume ~20 %), a dodecahedron is ALREADY
convex: MuJoCo's collision hull is the dodecahedron itself, so there is no hull
inflation to account for.

Mass / material:
  * mass: 60 g at size_scale=1.0 (the requested default). The watertight mesh
    volume is 1.1941e-4 m^3 (119.4 cm^3), so this is ~0.5025 g/cm^3 — well under
    the buoyancy-neutral density of water (1.0) and less than half of solid PLA
    (~1.24 g/cm^3), i.e. hitting 60 g at 70 mm needs a distinctly low-infill /
    hollow hard-PLA print (a solid PLA part would be ~148 g).
  * surface: HARD PLA — same assumption as the agility ball, contacted by RUBBER
    fingertips. MuJoCo combines the two priority=1 geoms element-wise by MAX, so
    the rubber hand's sliding 0.7 governs ball<->hand sliding; the object's own
    sliding 0.36 (PLA tilt-test ~20 deg) only applies where a face rides a hard
    surface (floor). Torsional 0.06 is the ball's placeholder for
    rubber-on-hard-PLA twist, pending a spin-behaviour check.

NOTE (task coupling): like the agility ball, this object is parameterized by
``object_collision_geom="dodecahedron"`` when swapped into the tip-spin env via
``cfg.scene.entities["object"]``. See ``spin_object.py`` for the registry entry
(the collision geom is ``object/dodecahedron``).
"""

from functools import partial
from pathlib import Path

import mujoco
import trimesh
from mjlab.entity import EntityCfg

# self_objects lives at repo_root/src/stella_reorientation/assets/self_objects.
# This file is at repo_root/src/stella_reorientation/assets/objects/inhand_object.
_ASSETS_DIR = Path(__file__).resolve().parents[2]
_SELF_OBJECTS_DIR = _ASSETS_DIR / "self_objects"

# Single watertight mesh serves both visual and collision (36 faces).
DODECAHEDRON_STL: Path = _SELF_OBJECTS_DIR / "dodecahedron.stl"

assert DODECAHEDRON_STL.exists(), (
  f"Missing dodecahedron STL: {DODECAHEDRON_STL}"
)

# Watertight mesh volume (measured): 1.1941e-4 m^3 == 119.4 cm^3.
DODECAHEDRON_VOLUME_M3 = 1.1941e-4
# Phase-1 default mass: the requested 60 g.
DODECAHEDRON_DEFAULT_MASS_KG = 0.060
DODECAHEDRON_DENSITY_KGM3 = (
  DODECAHEDRON_DEFAULT_MASS_KG / DODECAHEDRON_VOLUME_M3  # ~502, for ref
)  # ~0.5025 g/cm3 — low-infill/hollow hard-PLA (solid PLA would be ~1.24 g/cm3).

# Friction for HARD PLA (rigid, no deformation), contacted by RUBBER fingertips.
# Same semantics as ``agility_ball_cfg`` — see that module for the full rationale:
# the ball<->hand pair is PLA-on-rubber, MuJoCo takes the element-wise MAX of the
# equal-priority geoms, and the rubber hand (sliding 0.7) wins sliding while the
# object's torsional 0.06 governs the twist grip. Objects MUST share the fingers'
# priority=1 or MuJoCo takes the finger friction and ignores the object's.
_DODECAHEDRON_FRICTION = (0.36, 0.06, 0.0001)
_DODECAHEDRON_SOLREF = (0.008, 1.0)
_DODECAHEDRON_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
_DODECAHEDRON_CONDIM = 3
_DODECAHEDRON_PRIORITY = 1

# Placeholder init state; the grasp-calibration tool searches the real values.
DODECAHEDRON_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.55),
  rot=(1.0, 0.0, 0.0, 0.0),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _bbox_center_offset_mm() -> list[float]:
  """Authored bbox-centre offset (mm) used as ``mesh.refpos`` (pre-scale)."""
  mesh = trimesh.load(DODECAHEDRON_STL, force="mesh")
  lo, hi = mesh.bounds
  return [float((lo[i] + hi[i]) * 0.5) for i in range(3)]


def _get_spec(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Build the dodecahedron object spec (freejoint body, visual + collision).

  Args:
    size_scale: uniform linear scale on both meshes. 1.0 is the authored size
      (circumscribed-sphere diameter 70 mm). ``refpos`` is applied by MuJoCo
      BEFORE ``scale``, so the bbox-centre recentring (authored in millimetres)
      survives rescaling. Mass is NOT derived from the scale (cube law); kept
      independent so "bigger object, same weight" is measurable on its own.
    friction_scale: multiplies ALL THREE friction components uniformly (same
      note as nailong/ball — scaling only sliding leaves the torsional twist-grip
      inconsistent).
    sliding_friction: absolute override of the sliding component, applied AFTER
      ``friction_scale`` (used by robustness-sweep tooling).
  """
  mass = DODECAHEDRON_DEFAULT_MASS_KG if mass_kg is None else mass_kg
  scale = float(size_scale)
  if scale <= 0.0:
    raise ValueError(f"size_scale must be > 0, got {scale}")
  if float(friction_scale) <= 0.0:
    raise ValueError(f"friction_scale must be > 0, got {friction_scale}")
  offset = _bbox_center_offset_mm()
  stl = DODECAHEDRON_STL

  spec = mujoco.MjSpec()

  visual = spec.add_mesh()
  visual.name = "dodecahedron_visual"
  visual.file = str(stl)
  visual.scale = [1e-3 * scale] * 3
  visual.refpos = offset

  collision = spec.add_mesh()
  collision.name = "dodecahedron_collision"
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
  gv.name = "dodecahedron_visual"
  gv.type = mujoco.mjtGeom.mjGEOM_MESH
  gv.meshname = "dodecahedron_visual"
  gv.contype = 0
  gv.conaffinity = 0
  gv.density = 0.0
  gv.group = 2
  gv.rgba = [0.45, 0.55, 0.85, 1.0]

  gc = body.add_geom()
  gc.name = "dodecahedron"
  gc.type = mujoco.mjtGeom.mjGEOM_MESH
  gc.meshname = "dodecahedron_collision"
  gc.contype = 1
  gc.conaffinity = 1
  gc.condim = _DODECAHEDRON_CONDIM
  gc.priority = _DODECAHEDRON_PRIORITY
  friction = [c * float(friction_scale) for c in _DODECAHEDRON_FRICTION]
  if sliding_friction is not None:
    friction[0] = float(sliding_friction)
  gc.friction = friction
  gc.solref = list(_DODECAHEDRON_SOLREF)
  gc.solimp = list(_DODECAHEDRON_SOLIMP)
  gc.group = 3
  gc.mass = mass

  site = body.add_site()
  site.name = "dodecahedron_center"
  site.group = 4

  return spec


def get_dodecahedron_cfg(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> EntityCfg:
  """Build the dodecahedron in-hand object EntityCfg (analogous to nailong/ball).

  ``size_scale`` uniformly rescales the meshes; mass stays independent so the
  effect of size can be separated from the effect of weight. ``friction_scale``
  uniformly scales all three friction components.
  """
  return EntityCfg(
    init_state=DODECAHEDRON_OBJECT_INIT_STATE,
    spec_fn=partial(
      _get_spec, mass_kg, size_scale, sliding_friction, friction_scale
    ),
  )