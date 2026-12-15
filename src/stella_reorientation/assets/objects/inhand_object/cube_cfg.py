# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The 54 mm cube as a tip-spin in-hand object (方块).

Contrast with ``object_cfg.py``, whose ``get_inhand_object_cfg`` serves the
**reorient** task. That config reuses ``xmls/cube.xml`` verbatim: body ``cube``,
collision geom ``cube`` at ``priority=0`` so the hand's contact params always win.
Both of those are exactly backwards for tip-spin:

  * tip-spin addresses the object as entity ``object`` + body ``object`` (the
    ``object_body`` / ``object_collision_geom`` convention shared by nailong,
    agility ball, cylinder and ball_4cm), which is why the tooling hardcodes
    ``object/object`` and ``object/object_freejoint``;
  * a sustained spin consumes friction, and ``object_friction`` DR only bites
    when the object shares the fingers' ``priority=1`` (equal priority -> MuJoCo
    combines element-wise by MAX, so the object's own friction governs). At the
    reorient ``priority=0`` the hand's mu 0.7 wins and the object's friction is
    inert.

So this module loads the very same ``cube.xml`` geometry but retargets it in
place: body -> ``object``, freejoint -> ``object_freejoint``, visual -> ``cube_visual``,
and the box collision geom -> priority 1 with the contact params below. The
geometry (54 mm edge, 120 g) is unchanged from ``cube.xml``.

Contact params are the shared hard-PLA values (``(0.36, 0.06, 0.0001)``, stiff
solref/solimp, condim 3) -- same assumption as ball/dodecahedron/strawberry: a
printed PLA part contacted by RUBBER fingertips. A cube presents EDGE and FACE
contacts rather than the ball's point contact, so expect to re-tune in
``check_grasp``, exactly as the cylinder did.
"""

from functools import partial
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg

from .object_cfg import BASELINE_EDGE_M, BASELINE_MASS_KG, INHAND_OBJECT_XML

assert INHAND_OBJECT_XML.exists(), f"Missing in-hand object XML: {INHAND_OBJECT_XML}"

CUBE_DEFAULT_MASS_KG: float = BASELINE_MASS_KG  # 0.120, from cube.xml
# Authored size scale: 1.0 == the 54 mm cube cube.xml describes.
CUBE_SIZE_SCALE: float = 1.0

# Contact params — hard PLA, matching ball/dodecahedron/strawberry/cylinder.
_CUBE_FRICTION = (0.36, 0.06, 0.0001)
_CUBE_SOLREF = (0.008, 1.0)
_CUBE_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
_CUBE_CONDIM = 3
_CUBE_PRIORITY = 1

# Placeholder init state; the tip-spin env overrides this with the grasp
# (``cube_grasp_constants`` / a pose_editor npy). Kept here only so the EntityCfg
# carries a sane default.
CUBE_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.55),
  rot=(1.0, 0.0, 0.0, 0.0),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _get_spec(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Load ``cube.xml`` retargeted for tip-spin (body ``object``, priority 1).

  ``size_scale`` uniformly rescales the box collision and the visual mesh (1.0 =
  the 54 mm baseline); mass stays independent (``mass_kg`` or the 120 g default),
  matching the nailong/ball semantics. ``friction_scale`` multiplies all three
  friction components; ``sliding_friction`` is an absolute override applied after.
  """
  mass = CUBE_DEFAULT_MASS_KG if mass_kg is None else mass_kg
  scale = float(size_scale)
  if scale <= 0.0:
    raise ValueError(f"size_scale must be > 0, got {scale}")
  if float(friction_scale) <= 0.0:
    raise ValueError(f"friction_scale must be > 0, got {friction_scale}")
  half = (BASELINE_EDGE_M / 2.0) * scale

  spec = mujoco.MjSpec.from_file(str(INHAND_OBJECT_XML))

  # --- body / freejoint -> the tip-spin naming convention ---
  spec.body("cube").name = "object"
  spec.joint("cube_freejoint").name = "object_freejoint"

  # --- mesh + visual geom -> "cube_visual" (validate_tip_spin_grasp strips
  #     visuals by the "<object>_visual" name) ---
  for m in spec.meshes:
    if m.name == "cube_mesh":
      m.name = "cube_visual"
      m.scale = [half, half, half]

  for g in spec.geoms:
    if g.type == mujoco.mjtGeom.mjGEOM_MESH:
      # visual mesh geom (cube.xml leaves it unnamed)
      g.name = "cube_visual"
      g.meshname = "cube_visual"
    elif g.name == "cube":
      # collision box: retune for spin, match nailong/ball contact semantics
      g.size = [half, half, half]
      g.mass = mass
      g.priority = _CUBE_PRIORITY
      g.condim = _CUBE_CONDIM
      # cube.xml's <default class="cube"> sets conaffinity=2 for reorient; tip-spin
      # objects collide at conaffinity=1 (same bitmask as the fingers).
      g.conaffinity = 1
      g.contype = 1
      friction = [c * float(friction_scale) for c in _CUBE_FRICTION]
      if sliding_friction is not None:
        friction[0] = float(sliding_friction)
      g.friction = friction
      g.solref = list(_CUBE_SOLREF)
      g.solimp = list(_CUBE_SOLIMP)

  return spec


def get_cube_cfg(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> EntityCfg:
  """Build the tip-spin cube EntityCfg (the 54 mm / 120 g cube from ``cube.xml``).

  Mirrors ``get_nailong_object_cfg`` / ``get_agility_ball_cfg`` in signature so it
  drops into the shared object registry unchanged.
  """
  return EntityCfg(
    init_state=CUBE_OBJECT_INIT_STATE,
    spec_fn=partial(
      _get_spec, mass_kg, size_scale, sliding_friction, friction_scale
    ),
  )