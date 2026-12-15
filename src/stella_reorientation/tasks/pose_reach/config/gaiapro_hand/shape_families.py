# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The ten shape-size families a single pose_reach policy is trained on.

POISE's geometry-conditioned policy trains one actor jointly over several
shape-size combinations with **no categorical identity input**, so the geometry
itself has to reach the actor -- through the BPS descriptor
(:mod:`stella_reorientation.assets.objects.inhand_object.bps`). This module is
the other half of that contract: it says which geometries exist, what to call
them, and how to build each one.

Composition -- ``cube`` x3 sizes, ``cylinder`` x3 sizes, four mesh objects::

    cube_38   cube_43   cube_48        # box collision  -> analytic BPS, size DR
    cyl_42    cyl_51    cyl_60         # native cylinder -> analytic BPS, size DR
    dodecahedron  nailong  ball_4cm    # mesh collision -> frozen BPS, no size DR
    hammer                             # mesh collision, 3 hulls -> same

Honest note on fidelity: POISE's nine are Cube / Hexagonal Prism / Square
Bifrustum / Hammer. This repo has no hexagonal prism or bifrustum asset, so what
is replicated here is the **size x shape axes**, not those nine specific shapes.
The hammer was the last POISE shape without an asset and has since been added,
but it is a *printable plastic hammer*, and a reshaped one, not POISE's hammer --
so it extends the mesh
row rather than completing POISE's set.

**Which family is trained today is a separate question from which exist**, and
:data:`TRAINED_FAMILY` is the answer. Only that one entity is built into the
scene (``env_cfgs``); the rest are declared here so their ``shape_id``s mean what
they will mean at K=10, exactly as the nine-family migration did before them.

Why ``collision_kind`` matters (verified in mjwarp, not assumed):

  * ``"box"`` / ``"cylinder"`` -- native primitives. GJK reads ``geom.size``
    (``collision_gjk.py:103-134``), so per-world ``dr.geom_size`` is live and the
    BPS descriptor can be computed analytically from the size the env actually
    holds.
  * ``"mesh"`` -- GJK reads ``geom.vert[geom.vertadr + i]`` and never
    ``geom.size`` (``collision_gjk.py:136+``), so a per-world size write is a
    **silent no-op**. Size variation for these is baked into separate entities at
    build time, and their BPS comes from a frozen offline table.

The cube family deliberately comes from ``object_cfg.get_inhand_object_cfg``
(the **reorient** cube: body ``cube``, box geom ``cube``, ``priority=0``,
``conaffinity=2``) rather than the tip-spin ``cube_cfg`` (body ``object``). That
is the cube pose_reach has always trained on, and the tuned grasp
(``cache/cube_initial_state_gaiapro.npy``) plus the reward margins were
calibrated against it -- switching factories would invalidate the grasp. Its
builder is therefore an adapter, which is why ``ShapeFamily.build`` is a
zero-argument callable instead of a uniform signature.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

from mjlab.entity import EntityCfg

from stella_reorientation.assets.objects.inhand_object import (
  ball_4cm_cfg,
  cylinder_cfg,
  dodecahedron_cfg,
  hammer_cfg,
  nailong_cfg,
  object_cfg,
)

from .gaiapro_constants import (
  GAIAPRO_POSE_REACH_CUBE_EDGE_M,
  GAIAPRO_POSE_REACH_CUBE_MASS_KG,
)

# --- parking (all four facts below measured on GPU, see tests/test_shape_probe_gpu.py)
#
# 1. ``sim.reset(env_ids)`` restores ``qpos0`` for every free body
#    (``mujoco_warp/_src/io.py:1616``).
# 2. ``cfg.init_state`` does **not** reach ``qpos0``. It only fills the entity's
#    keyframe (``entity.py:325`` -> merged ``key_qpos``), whereas ``qpos0`` is the
#    *asset XML's* authored pose -- so two instances of the same asset have
#    **bit-identical** ``qpos0``. Parking therefore cannot be a model property:
#    a reset event must rewrite **all K** objects every reset. This is the one
#    thing that must never be "optimised" into writing only the active family.
# 3. Masking by ``contype``/``conaffinity`` is not an option: the collision-pair
#    list is built once at ``put_model`` and has **no world axis**
#    (``nxn_geom_pair_filtered`` is 1-D; ``geom_contype`` tiles to ``(nworld,)``,
#    which cannot even express a per-(world, geom) value).
# 4. ``body_gravcomp`` *is* live per-world (``_src/passive.py:291``) -- but only if
#    the model already has a gravcomp body, because ``passive.py:871`` gates the
#    kernel on ``m.ngravcomp``, which is frozen at **spec compile** time. So every
#    object body is authored with ``gravcomp=1.0`` (see ``park_spec_hook``), and
#    the per-world buffer switches the active family back to 0.
#
# The layout is a 3-wide grid, not a vertical stack: parked objects must not
# touch each other, and a 43 mm cube's bounding radius (0.037) means a stack would
# need > 0.075 m of clearance per step -- 1.6 m of height over ten families, which
# bloats ``stat.extent`` and the viewer. The grid is 0.30 m across and grows a row
# per three families (today 4 rows, 0.45 m tall) instead.
# ``test_park_layout_clears_the_bounding_spheres`` checks the pitch against the
# compiled ``geom_rbound`` rather than trusting the constant.
#
# ``PARK_GRID_SIDE`` is the grid's WIDTH; the row count follows ``NUM_SHAPES``.
PARK_Z = 0.85
PARK_GRID_PITCH = 0.15
PARK_GRID_SIDE = 3


@dataclass(frozen=True, slots=True)
class ShapeFamily:
  """One trainable geometry: how to build it, name it, and find its cache."""

  name: str
  """Registry key and the suffix of ``entity_name``."""

  build: Callable[[], EntityCfg]
  """Zero-argument builder. A closure, because the cube's factory takes
  ``edge_m`` while the other eight take ``size_scale`` (see the module docstring)."""

  body_name: str
  """Body name *inside* the entity's own spec (also the contact-sensor pattern)."""

  free_joint_name: str
  """Free-joint name inside the spec: ``cube_freejoint`` for the reorient cube,
  ``object_freejoint`` for the eight tip-spin-style objects."""

  collision_geom_name: str
  """Collision geom name inside the spec; the contact sensors address it."""

  visual_mesh_name: str
  """Visual mesh geom name, for the goal ghost and viewers."""

  collision_kind: str
  """``"box"`` | ``"cylinder"`` | ``"mesh"`` -- gates per-env size DR."""

  size_scale: float
  """Scale baked into the spec at build time (the size this family's cache is
  collected and validated at)."""

  asset_key: str
  """Which XML this family instantiates. Families sharing a key are the *same*
  asset at different sizes, which has a consequence worth knowing: ``qpos0`` is
  authored by the asset, not by ``init_state``, so same-asset families share a
  ``qpos0`` bit-for-bit. Six of the nine are two assets x3, which is precisely why
  parking has to run in a reset event rather than live in the model."""

  cache_glob: str | None
  """``cache/`` glob for this family's grasp cache, or None if it has none.
  A family without a cache falls back to its own tuned grasp, which is what lets
  the nine-family refactor land before all nine collections exist."""

  handle_axis_local: tuple[float, float, float] | None = None
  """The family's handle direction in its own **body** frame, or ``None``.

  Only the hammer has one; the cubes, cylinders and the rest are lumps with no
  distinguished axis, so ``None`` is the honest answer rather than a made-up
  one. Read by the goal sampler
  (``InHandPoseReachCommandCfg.handle_axis_local``), which uses it to keep goals
  from parking the handle on the fingers -- a question that only means something
  for a family that has a handle to park."""

  @property
  def entity_name(self) -> str:
    return f"object_{self.name}"

  @property
  def is_primitive_collision(self) -> bool:
    """True when per-world ``geom_size`` actually reaches the collider."""
    return self.collision_kind in ("box", "cylinder")

  def park_pos(self, index: int) -> tuple[float, float, float]:
    """Resting position for family ``index``, in the env frame.

    Used **twice** and both are load-bearing: as ``init_state.pos`` (so the
    keyframe is sane, which matters for ``--play`` runs whose reset events are
    disabled) and by the reset event's ``park_env`` (which is the path that
    actually holds, since ``qpos0`` is shared -- see ``PARK_Z``). One source of
    truth for both, deliberately.
    """
    col, row = index % PARK_GRID_SIDE, index // PARK_GRID_SIDE
    centre = (PARK_GRID_SIDE - 1) / 2.0
    return (
      (col - centre) * PARK_GRID_PITCH,
      (row - centre) * PARK_GRID_PITCH,
      PARK_Z,
    )


# The cube's box comes from cube.xml at 54 mm; pose_reach scales it to the *cube's*
# tuned size instead (``GAIAPRO_POSE_REACH_CUBE_EDGE_M``), so the three sizes
# straddle that.
#
# Anchored to the cube's own tuned grasp on purpose, in two places:
#   * ``cube_43``'s edge must equal the cube's tuned edge, or ``TRAINED_CUBE_FAMILY``
#     stops meaning "the rung the cube families' masses are derived from" -- the
#     literal name would become a lie that nothing reports.
#     ``test_shape_families_contract`` asserts the equality, so a re-tune at a
#     different size fails loudly instead of silently building differently-sized
#     cubes than the ones in the cache.
#   * mass comes from the cube's tuned mass at the *same density*, not from the
#     XML's baseline density. Those differ: the tuned object is 0.050 kg at 43 mm
#     where the baseline density (762 kg/m^3, cube.xml's 54 mm / 0.120 kg) gives
#     0.0606 kg.
#
# Deliberately **not** read from ``GAIAPRO_POSE_REACH_OBJECT_*`` (the trained
# family's): the trained family is a hammer, whose "edge" is meaningless. Reading
# the trained family here would silently re-mass every cube rung to the hammer's
# density the day the trained object changed -- a change nothing would report.
#
# **Renaming a rung is part of resizing it**: the number in the name is the edge in
# mm, and ``SHAPE_NAMES`` order feeds ``shape_id`` and the BPS table rows.
_CUBE_EDGES_M = (0.038, 0.043, 0.048)
_TUNED_EDGE_M = GAIAPRO_POSE_REACH_CUBE_EDGE_M
_TUNED_MASS_KG = GAIAPRO_POSE_REACH_CUBE_MASS_KG
# The cylinder is authored at d=60mm/h=60mm (``cylinder_cfg``). Scales stay at or
# below 1.0: 60 mm is already near the span a GaiaPro grip closes on, so the axis
# goes *down* rather than up.
_CYLINDER_SCALES = (0.70, 0.85, 1.00)


def _cube_family(name: str, edge_m: float) -> ShapeFamily:
  return ShapeFamily(
    name=name,
    # Same density as the tuned object, so a size variant is the same material
    # rather than a same-mass object of different bulk -- and so the anchor
    # family reproduces the tuned mass exactly (see ``_CUBE_EDGES_M``).
    build=lambda edge_m=edge_m: object_cfg.get_inhand_object_cfg(
      edge_m=edge_m,
      mass_kg=_TUNED_MASS_KG * (edge_m / _TUNED_EDGE_M) ** 3,
    ),
    body_name="cube",
    free_joint_name="cube_freejoint",
    collision_geom_name="cube",
    visual_mesh_name="cube_mesh",
    collision_kind="box",
    size_scale=edge_m / object_cfg.BASELINE_EDGE_M,
    asset_key="cube",
    cache_glob=f"cube_grasps_gaiapro_{name}_n*.npy",
  )


def _cylinder_family(name: str, scale: float) -> ShapeFamily:
  return ShapeFamily(
    name=name,
    build=lambda scale=scale: cylinder_cfg.get_cylinder_cfg(size_scale=scale),
    body_name="object",
    free_joint_name="object_freejoint",
    collision_geom_name="cylinder",
    visual_mesh_name="cylinder_visual",
    collision_kind="cylinder",
    size_scale=scale,
    asset_key="cylinder",
    cache_glob=f"cube_grasps_gaiapro_{name}_n*.npy",
  )


def _mesh_family(
  name: str,
  build: Callable[[], EntityCfg],
  collision_geom_name: str,
  handle_axis_local: tuple[float, float, float] | None = None,
) -> ShapeFamily:
  return ShapeFamily(
    name=name,
    build=build,
    body_name="object",
    free_joint_name="object_freejoint",
    collision_geom_name=collision_geom_name,
    visual_mesh_name=f"{collision_geom_name}_visual",
    collision_kind="mesh",
    size_scale=1.0,
    asset_key=name,
    cache_glob=f"cube_grasps_gaiapro_{name}_n*.npy",
    handle_axis_local=handle_axis_local,
  )


SHAPE_FAMILIES: tuple[ShapeFamily, ...] = (
  _cube_family("cube_38", _CUBE_EDGES_M[0]),
  _cube_family("cube_43", _CUBE_EDGES_M[1]),
  _cube_family("cube_48", _CUBE_EDGES_M[2]),
  _cylinder_family("cyl_42", _CYLINDER_SCALES[0]),
  _cylinder_family("cyl_51", _CYLINDER_SCALES[1]),
  _cylinder_family("cyl_60", _CYLINDER_SCALES[2]),
  _mesh_family("dodecahedron", dodecahedron_cfg.get_dodecahedron_cfg, "dodecahedron"),
  _mesh_family("nailong", nailong_cfg.get_nailong_object_cfg, "nailong"),
  _mesh_family("ball_4cm", ball_4cm_cfg.get_ball_4cm_cfg, "ball_4cm"),
  _mesh_family(
    "hammer",
    hammer_cfg.get_hammer_cfg,
    "hammer",
    handle_axis_local=hammer_cfg.HAMMER_HANDLE_AXIS_LOCAL,
  ),
)

TRAINED_FAMILY: str = "hammer"
"""The one family pose_reach trains on **today** -- the object the scene builds.

Everything downstream that used to ask "what is the object?" reads this instead:
``pose_reach_terms._TRAINED_FAMILY`` (contact sensors + the DR that must address
the collision geom), ``env_cfgs`` (the single entity it instantiates),
``grasp_gen_env_cfgs`` (whose grasp gets collected), and
``gaiapro_constants.TRAINED_FAMILY`` (whose tuned ``.npy`` is read).

Note the two independent meanings in this module, which is why both names exist:

  * :data:`TRAINED_FAMILY` -- **which geometry the run uses**. Changing it swaps
    the object; nothing else has to be renamed.
  * :data:`TRAINED_CUBE_FAMILY` -- **which rung of the cube ladder is the cube
    anchor**. Purely a property of the cube families (their masses are derived
    from that rung's density), so it stays put when the trained object changes.

Collapsing the two into one name is what would let a hammer run silently resize
the cube rungs."""

TRAINED_CUBE_FAMILY: str = "cube_43"
"""The cube rung the cube families are sized and weighted around.

The reorient cube's XML is authored at 54 mm and the cube's own tuned grasp
(``cache/cube_initial_state_gaiapro.npy``) carries the ``size_scale`` it was
collected at, so the ladder straddles *this* geometry: a 43 mm cube. Its edge and
mass are what :data:`_CUBE_EDGES_M` and every cube rung's derived mass hang off.

Unlike :data:`TRAINED_FAMILY` this is a property of the cube families alone, so it
does **not** move when the trained object changes. ``test_shape_families_contract``
checks it against the compiled cube; that assertion is the link between the name
and the geometry, and it is what would fail loudly on a cube re-tune at a new size."""

SHAPE_NAMES: tuple[str, ...] = tuple(f.name for f in SHAPE_FAMILIES)
"""Family names **in registry order**. ``shape_id`` indexes this tuple, and the
BPS table rows are in the same order -- keep the two in lockstep."""

NUM_SHAPES: int = len(SHAPE_FAMILIES)

_BY_NAME = {f.name: f for f in SHAPE_FAMILIES}
_INDEX_BY_NAME = {f.name: i for i, f in enumerate(SHAPE_FAMILIES)}


def index_of(name: str) -> int:
  """A family's position in :data:`SHAPE_NAMES` -- the value a ``shape_id`` holds."""
  try:
    return _INDEX_BY_NAME[name]
  except KeyError:
    raise KeyError(
      f"unknown shape family {name!r}; known: {', '.join(SHAPE_NAMES)}"
    ) from None


def family_of(name: str) -> ShapeFamily:
  """Look up a family by name, with the valid names in the error."""
  try:
    return _BY_NAME[name]
  except KeyError:
    raise KeyError(
      f"unknown shape family {name!r}; known: {', '.join(SHAPE_NAMES)}"
    ) from None


def shape_entities() -> dict[str, EntityCfg]:
  """``{entity_name: cfg}`` for all nine families, each at its park pose.

  The scene's object entities, in registry order (the order matters: it fixes the
  free-joint ``qpos`` layout, and ``SHAPE_NAMES``/the BPS table rows share it).

  Each family gets its **own** ``EntityCfg`` instance -- a shared one would make
  every object the same entity and, more subtly, make ``init_state`` writes alias.
  Only ``pos`` is overridden; ``rot``/``joint_pos`` stay as the asset authored them,
  so a family's park orientation is its grasp orientation and not an invented one.
  """
  entities: dict[str, EntityCfg] = {}
  for index, family in enumerate(SHAPE_FAMILIES):
    cfg = family.build()
    state = copy.deepcopy(cfg.init_state)
    state.pos = family.park_pos(index)
    cfg.init_state = state
    entities[family.entity_name] = cfg
  return entities


def park_spec_hook(spec) -> None:
  """Author ``gravcomp = 1`` on every family's root body, before compile.

  Not optional, and not placeable anywhere else: ``mujoco_warp`` gates its whole
  gravity-compensation kernel on ``m.ngravcomp`` (``_src/passive.py:871``), which
  is frozen when the spec compiles. Writing ``body_gravcomp`` on the compiled
  ``MjModel`` afterwards leaves ``ngravcomp`` at 0, and the per-world buffer is
  then never read -- a silent no-op that looks exactly like "the parked object
  fell out of the world". Measured: ``ngravcomp`` 0 -> K with this hook.

  The per-world ``body_gravcomp`` buffer (written at startup) is what switches the
  *active* family back to 0, so it is held by the hand rather than by antigravity.

  Install via ``SceneCfg.spec_fn``, which runs after every entity is attached and
  before compilation.
  """
  missing = []
  for family in SHAPE_FAMILIES:
    body = spec.body(f"{family.entity_name}/{family.body_name}")
    if body is None:
      missing.append(f"{family.entity_name}/{family.body_name}")
      continue
    body.gravcomp = 1.0
  if missing:
    raise KeyError(
      f"park_spec_hook: no such body in the spec: {missing}. Every family must be "
      f"attached before this hook runs -- a partly-built scene would leave objects "
      f"un-parked, which is an interpenetration explosion rather than an error."
    )


def shape_ids_for(
  num_envs: int, families: tuple[str, ...] = SHAPE_NAMES
) -> list[int]:
  """Balanced per-env family assignment over ``families``.

  Returns indices into :data:`SHAPE_NAMES` -- the *registry* index, not the
  position within ``families``. That distinction is what lets the K=1 and K=9
  runs address the same channel: a BPS table row or an observation slot keyed by
  ``shape_id`` means the same geometry either way, and growing the scene from one
  family to nine does not renumber anything.

  ``families`` exists so a scene that builds a subset (the K=1 step of the
  nine-family migration) samples only what it built. With the default it reduces
  to ``arange(num_envs) % NUM_SHAPES``.

  Balanced rather than random on purpose -- a random draw can starve a family for
  a whole run, and the point of the exercise is that every family is trained.
  """
  if not families:
    raise ValueError("shape_ids_for needs at least one family")
  ids = [index_of(name) for name in families]
  return [ids[i % len(ids)] for i in range(num_envs)]
