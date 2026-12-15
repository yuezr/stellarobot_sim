# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Strawberry (草莓) in-hand object config.

Mirrors ``dodecahedron_cfg.py`` for a printable strawberry. The mesh is
``self_objects/obj_2_Strawberry.stl_2.stl`` — a watertight, winding-consistent
STL authored in **millimetres** (4919 verts / 9834 faces), a real strawberry
shape rather than a convex proxy. A single mesh serves BOTH visual and collision,
matching the dodecahedron's 1:1 factory (no decimation — 9834 << 200k cap).

  * size: 48.2 x 46.3 x 58.1 mm box. NOT near-spherical: the height axis (+Z,
    58.1 mm base-to-tip) is ~19% longer than the widest cross-section, so the
    body HAS a clear principal axis. Spin is commanded in the ``object`` frame
    ``+Z`` (the mesh's authored height axis), same as cube/dodecahedron.
  * widest cross-section: 49.5 mm diameter at z ~= 15.5 mm (the "belly"); mesh and
    its convex hull agree within rounding here, so "diameter" is unambiguous.
    The 60 mm target diameter is applied in ``strawberry_grasp_constants.py`` via
    ``STRAWBERRY_SIZE_SCALE`` (= 60 / 49.5 ~ 1.213).
  * convexity: the mesh is NOT convex (tip/shoulder dimples). MuJoCo treats the
    single collision mesh as its convex hull (same pattern as ``nailong_cfg``),
    inflating the true volume by only ~6.7% (57.1 -> 60.9 cm^3); the visible
    geometry keeps the authored strawberry surface. No separate hull file ships
    for now — a V-HACD multi-hull is a future improvement.

Mass / material:
  * mass: 60 g (independent of size_scale, same as ball/dodecahedron). Watertight
    mesh volume 5.7056e-5 m^3 (57.06 cm^3) -> ~1.05 g/cm^3, near water density,
    i.e. a low-infill / hollow PLA print (solid PLA ~1.24 g/cm^3 would be ~71 g).
  * surface: HARD PLA — same assumption as the agility ball / dodecahedron,
    contacted by RUBBER fingertips. MuJoCo combines the two priority=1 geoms
    element-wise by MAX, so the rubber hand's sliding 0.7 governs strawberry<->hand
    sliding; the object's own sliding 0.36 (PLA tilt-test ~20 deg) only applies
    where a face rides a hard surface (floor). Torsional 0.06 is the placeholder
    for rubber-on-hard-PLA twist, pending a spin-behaviour check.

NOTE (task coupling): like the dodecahedron, this object is parameterized by
``object_collision_geom="strawberry"`` when swapped into the tip-spin env via
``cfg.scene.entities["object"]``. See ``spin_object.py`` for the registry entry
(the collision geom is ``object/strawberry``).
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

# Single watertight mesh serves both visual and collision (4919 verts / 9834
# faces, non-convex — MuJoCo treats the collision geom as its convex hull).
STRAWBERRY_STL: Path = _SELF_OBJECTS_DIR / "obj_2_Strawberry.stl_2.stl"

assert STRAWBERRY_STL.exists(), (
  f"Missing strawberry STL: {STRAWBERRY_STL}"
)

# Watertight mesh volume (measured): 5.7056e-5 m^3 == 57.06 cm^3.
STRAWBERRY_VOLUME_M3 = 5.7056e-5
# Default mass: 60 g (~1.05 g/cm3, a low-infill/hollow PLA print; solid PLA
# ~1.24 g/cm3 would be ~71 g). Kept independent of size_scale, same as the
# ball/dodecahedron.
STRAWBERRY_DEFAULT_MASS_KG = 0.060
STRAWBERRY_DENSITY_KGM3 = (
  STRAWBERRY_DEFAULT_MASS_KG / STRAWBERRY_VOLUME_M3  # ~1052, for ref
)  # ~1.05 g/cm3 — low-infill/hollow hard-PLA.

# Friction for HARD PLA (rigid, no deformation), contacted by RUBBER fingertips.
# Same semantics as ``agility_ball_cfg`` / ``dodecahedron_cfg`` — see those modules
# for the full rationale: the strawberry<->hand pair is PLA-on-rubber, MuJoCo takes
# the element-wise MAX of the equal-priority geoms, and the rubber hand (sliding
# 0.7) wins sliding while the object's torsional 0.06 governs the twist grip.
# Objects MUST share the fingers' priority=1 or MuJoCo takes the finger friction
# and ignores the object's.
_STRAWBERRY_FRICTION = (0.36, 0.06, 0.0001)
_STRAWBERRY_SOLREF = (0.008, 1.0)
_STRAWBERRY_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
_STRAWBERRY_CONDIM = 3
_STRAWBERRY_PRIORITY = 1

# Placeholder init state; the grasp-calibration tool searches the real values.
STRAWBERRY_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.55),
  rot=(1.0, 0.0, 0.0, 0.0),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _bbox_center_offset_mm() -> list[float]:
  """Authored bbox-centre offset (mm) used as ``mesh.refpos`` (pre-scale)."""
  mesh = trimesh.load(STRAWBERRY_STL, force="mesh")
  lo, hi = mesh.bounds
  return [float((lo[i] + hi[i]) * 0.5) for i in range(3)]


def _get_spec(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Build the strawberry object spec (freejoint body, visual + collision).

  Args:
    size_scale: uniform linear scale on both meshes. 1.0 is the authored size
      (48.2 x 46.3 x 58.1 mm). ``refpos`` is applied by MuJoCo BEFORE ``scale``,
      so the bbox-centre recentring (authored in millimetres) survives rescaling.
      Mass is NOT derived from the scale (cube law); kept independent so "bigger
      object, same weight" is measurable on its own.
    friction_scale: multiplies ALL THREE friction components uniformly (same
      note as nailong/ball — scaling only sliding leaves the torsional twist-grip
      inconsistent).
    sliding_friction: absolute override of the sliding component, applied AFTER
      ``friction_scale`` (used by robustness-sweep tooling).
  """
  mass = STRAWBERRY_DEFAULT_MASS_KG if mass_kg is None else mass_kg
  scale = float(size_scale)
  if scale <= 0.0:
    raise ValueError(f"size_scale must be > 0, got {scale}")
  if float(friction_scale) <= 0.0:
    raise ValueError(f"friction_scale must be > 0, got {friction_scale}")
  offset = _bbox_center_offset_mm()
  stl = STRAWBERRY_STL

  spec = mujoco.MjSpec()

  visual = spec.add_mesh()
  visual.name = "strawberry_visual"
  visual.file = str(stl)
  visual.scale = [1e-3 * scale] * 3
  visual.refpos = offset

  collision = spec.add_mesh()
  collision.name = "strawberry_collision"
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
  gv.name = "strawberry_visual"
  gv.type = mujoco.mjtGeom.mjGEOM_MESH
  gv.meshname = "strawberry_visual"
  gv.contype = 0
  gv.conaffinity = 0
  gv.density = 0.0
  gv.group = 2
  gv.rgba = [0.8, 0.1, 0.1, 1.0]

  gc = body.add_geom()
  gc.name = "strawberry"
  gc.type = mujoco.mjtGeom.mjGEOM_MESH
  gc.meshname = "strawberry_collision"
  gc.contype = 1
  gc.conaffinity = 1
  gc.condim = _STRAWBERRY_CONDIM
  gc.priority = _STRAWBERRY_PRIORITY
  friction = [c * float(friction_scale) for c in _STRAWBERRY_FRICTION]
  if sliding_friction is not None:
    friction[0] = float(sliding_friction)
  gc.friction = friction
  gc.solref = list(_STRAWBERRY_SOLREF)
  gc.solimp = list(_STRAWBERRY_SOLIMP)
  gc.group = 3
  gc.mass = mass

  site = body.add_site()
  site.name = "strawberry_center"
  site.group = 4

  return spec


def get_strawberry_cfg(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> EntityCfg:
  """Build the strawberry in-hand object EntityCfg (analogous to the dodecahedron).

  ``size_scale`` uniformly rescales the meshes; mass stays independent so the
  effect of size can be separated from the effect of weight. ``friction_scale``
  uniformly scales all three friction components.
  """
  return EntityCfg(
    init_state=STRAWBERRY_OBJECT_INIT_STATE,
    spec_fn=partial(
      _get_spec, mass_kg, size_scale, sliding_friction, friction_scale
    ),
  )