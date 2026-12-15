# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Nailong in-hand object config.

Mirrors ``object_cfg.py`` (the DEX cube) but builds the spec in Python so the
custom STL meshes can be embedded and recentred. The object keeps its authored
size (millimetres -> metres, no rescale): extents ~= 2.9 x 2.2 x 3.6 cm.

Two meshes are used:
  - visual   : self_objects/nailong.3mf.stl  (1.5M faces) -> decimated once to
               self_objects/nailong_visual_150k.stl (MuJoCo caps meshes at 200k
               faces, so the raw high-poly mesh cannot be loaded directly)
  - collision: self_objects/nailong_collision_2000f.stl  (1998 faces, watertight)

Both are scaled mm->m and recentred by the same authored bbox-centre offset so
they stay aligned. MuJoCo treats the single collision mesh as its convex hull
(this inflates the true volume by ~15% around the neck; acceptable for the
phase-1 grasp calibration — a V-HACD multi-hull is a future improvement).

NOTE (phase-2 coupling): the reorient DR events hardcode ``body_names=("cube",)``
/ ``geom_names=("cube",)`` in ``reorient_terms.py`` and ``env_cfgs.py``. Swapping
this object into the training env means either renaming those references to
``("nailong",)`` or naming this collision geom ``cube``. The phase-1 calibration
tool does not import the RL env, so it is unaffected.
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

NAILONG_VISUAL_STL: Path = _SELF_OBJECTS_DIR / "nailong.3mf.stl"
NAILONG_COLLISION_STL: Path = _SELF_OBJECTS_DIR / "nailong_collision_2000f.stl"
# Decimated cache of the visual mesh (MuJoCo rejects meshes above 200k faces).
NAILONG_VISUAL_CACHE_STL: Path = _SELF_OBJECTS_DIR / "nailong_visual_150k.stl"
_VISUAL_FACE_CAP = 150_000
# The collision hull is a hard runtime dependency; the 1.5M-face authored visual
# mesh is NOT. Only the decimated cache is needed to build the model, and that is
# what ships, so requiring the 72 MB source here would break a fresh clone for no
# benefit. Regenerating the cache (see ``_ensure_visual_cache``) is the only thing
# the source is needed for.
assert NAILONG_COLLISION_STL.exists(), (
  f"Missing nailong collision STL: {NAILONG_COLLISION_STL}"
)
assert NAILONG_VISUAL_CACHE_STL.exists() or NAILONG_VISUAL_STL.exists(), (
  f"Need either the decimated visual cache ({NAILONG_VISUAL_CACHE_STL.name}) or "
  f"the authored source ({NAILONG_VISUAL_STL.name}) in {_SELF_OBJECTS_DIR}"
)

# Watertight collision-mesh volume (measured): 9.04e-6 m^3.
NAILONG_VOLUME_M3 = 9.042e-6
# Phase-1 default mass. 30 g settles predictably and is still fingertip-graspable.
# True-density alternative: ~8 g (NAILONG_VOLUME_M3 * ~900 kg/m^3 foam).
NAILONG_DEFAULT_MASS_KG = 0.030
NAILONG_DENSITY_KGM3 = NAILONG_DEFAULT_MASS_KG / NAILONG_VOLUME_M3  # ~3318, for ref

# Contact params tuned for a stable in-hand grip (was mirrored from cube.xml).
# Grip notes (measured in calibrate_grasp hold-time tests, seed pose, fixed ctrl):
#   * The object MUST share the fingers' contact priority (hand geoms use
#     priority=1); with the old priority=0 MuJoCo took the finger friction and
#     ignored the object's entirely. priority=1 combines friction element-wise.
#   * A stiffer, less-penetrating contact (solref/solimp) was the biggest lever:
#     hold time ~2.1s -> ~4.0s. Raising sliding mu (0.3 -> 1.0) helps only once
#     the fingers actually squeeze; adding torsional/rolling friction (condim 4/6)
#     did NOT help this fingertip-shelf grip, so condim stays 3.
# friction = (sliding, torsional, rolling).
# Sliding 0.3 -> 1.0 during calibration, then 1.0 -> 1.6 for the v4 five-finger
# grasp. Hand geoms are mu=0.7 at equal contact priority, and MuJoCo combines
# equal-priority friction element-wise by MAX, so the effective coefficient is
# the object's -- raising it here is what actually changes hand<->object contact.
# Torsional friction matters more now than it did for the fingertip-shelf grasp
# (condim 4/6 measured useless there): a five-finger enclosing grip resists
# spin-about-the-contact-normal, so 0.05 -> 0.10.
_NAILONG_FRICTION = (1.6, 0.10, 0.0001)
_NAILONG_SOLREF = (0.008, 1.0)
_NAILONG_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
_NAILONG_CONDIM = 3
_NAILONG_PRIORITY = 1

# Placeholder init state; the grasp-calibration tool searches the real values.
NAILONG_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.55),
  rot=(1.0, 0.0, 0.0, 0.0),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _bbox_center_offset_mm() -> list[float]:
  """Authored bbox-centre offset (mm) used as ``mesh.refpos`` (pre-scale)."""
  mesh = trimesh.load(NAILONG_COLLISION_STL, force="mesh")
  lo, hi = mesh.bounds
  return [float((lo[i] + hi[i]) * 0.5) for i in range(3)]


def _ensure_visual_cache() -> Path:
  """Return a MuJoCo-loadable visual STL, decimating the high-poly source once.

  The authored ``nailong.3mf.stl`` has ~1.5M faces; MuJoCo caps mesh faces at
  200k. Decimate to <=150k and cache next to the source so this cost is paid at
  most once. The cache is regenerated if missing.
  """
  if NAILONG_VISUAL_CACHE_STL.exists():
    return NAILONG_VISUAL_CACHE_STL
  if not NAILONG_VISUAL_STL.exists():
    raise FileNotFoundError(
      f"Cannot build the visual mesh: neither the cache "
      f"({NAILONG_VISUAL_CACHE_STL}) nor the authored source "
      f"({NAILONG_VISUAL_STL}) is present."
    )
  # Imported lazily: this is the only code path that needs it, and it never runs
  # when the cache ships with the repo, so it must not be an install-time
  # dependency for everyone else.
  import fast_simplification

  mesh = trimesh.load(NAILONG_VISUAL_STL, force="mesh")
  if len(mesh.faces) > _VISUAL_FACE_CAP:
    reduction = 1.0 - _VISUAL_FACE_CAP / len(mesh.faces)
    verts, faces = fast_simplification.simplify(
      np.asarray(mesh.vertices, np.float32),
      np.asarray(mesh.faces, np.int32),
      reduction,
    )
    mesh = trimesh.Trimesh(verts, faces, process=False)
  mesh.export(NAILONG_VISUAL_CACHE_STL, file_type="stl")
  return NAILONG_VISUAL_CACHE_STL


def _get_spec(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Build the nailong object spec (freejoint body, visual + collision geoms).

  Args:
    size_scale: uniform linear scale on both meshes. 1.0 is the authored size
      (~2.9 x 2.2 x 3.6 cm). ``refpos`` is applied by MuJoCo BEFORE ``scale``, so
      it stays in authored millimetres and the recentring survives rescaling.

      Mass is NOT derived from the scale. Geometric scaling would give mass a
      cube law (2x linear = 8x mass = 240 g), which changes the grasp problem far
      more than the size does; keeping mass an independent argument makes "bigger
      object, same weight" measurable on its own.
    friction_scale: multiplies ALL THREE friction components (sliding, torsional,
      rolling) uniformly. For modelling a physical object less grippy than the
      calibrated value -- scaling only sliding leaves the friction model
      inconsistent, since torsional is exactly the component an enclosing grip
      relies on to resist spin about the contact normal (see the note above).
    sliding_friction: absolute override of the sliding component, applied AFTER
      ``friction_scale``. Used by ``evaluate_robustness.py`` to sweep mu at fixed
      explicit values.
  """
  mass = NAILONG_DEFAULT_MASS_KG if mass_kg is None else mass_kg
  scale = float(size_scale)
  if scale <= 0.0:
    raise ValueError(f"size_scale must be > 0, got {scale}")
  if float(friction_scale) <= 0.0:
    raise ValueError(f"friction_scale must be > 0, got {friction_scale}")
  offset = _bbox_center_offset_mm()
  visual_stl = _ensure_visual_cache()

  spec = mujoco.MjSpec()

  visual = spec.add_mesh()
  visual.name = "nailong_visual"
  visual.file = str(visual_stl)
  visual.scale = [1e-3 * scale] * 3
  visual.refpos = offset

  collision = spec.add_mesh()
  collision.name = "nailong_collision"
  collision.file = str(NAILONG_COLLISION_STL)
  collision.scale = [1e-3 * scale] * 3
  collision.refpos = offset

  # Embed mesh bytes so per-world duplication stays self-contained.
  spec.assets = {
    visual_stl.name: visual_stl.read_bytes(),
    NAILONG_COLLISION_STL.name: NAILONG_COLLISION_STL.read_bytes(),
  }

  body = spec.worldbody.add_body()
  body.name = "object"
  body.add_freejoint()
  # Name the freejoint explicitly so tooling can resolve it by name.
  body.first_joint().name = "object_freejoint"

  gv = body.add_geom()
  gv.name = "nailong_visual"
  gv.type = mujoco.mjtGeom.mjGEOM_MESH
  gv.meshname = "nailong_visual"
  gv.contype = 0
  gv.conaffinity = 0
  gv.density = 0.0
  gv.group = 2
  gv.rgba = [0.95, 0.75, 0.15, 1.0]

  gc = body.add_geom()
  gc.name = "nailong"
  gc.type = mujoco.mjtGeom.mjGEOM_MESH
  gc.meshname = "nailong_collision"
  gc.contype = 1
  gc.conaffinity = 1
  gc.condim = _NAILONG_CONDIM
  gc.priority = _NAILONG_PRIORITY
  friction = [c * float(friction_scale) for c in _NAILONG_FRICTION]
  if sliding_friction is not None:
    friction[0] = float(sliding_friction)
  gc.friction = friction
  gc.solref = list(_NAILONG_SOLREF)
  gc.solimp = list(_NAILONG_SOLIMP)
  gc.group = 3
  gc.mass = mass

  site = body.add_site()
  site.name = "nailong_center"
  site.group = 4

  return spec


def get_nailong_object_cfg(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> EntityCfg:
  """Build the nailong in-hand object EntityCfg (analogous to the cube).

  ``size_scale`` uniformly rescales the meshes; mass stays independent so the
  effect of size can be separated from the effect of weight. ``friction_scale``
  uniformly scales all three friction components, for modelling an object less
  grippy than the calibrated one.
  """
  return EntityCfg(
    init_state=NAILONG_OBJECT_INIT_STATE,
    spec_fn=partial(
      _get_spec, mass_kg, size_scale, sliding_friction, friction_scale
    ),
  )
