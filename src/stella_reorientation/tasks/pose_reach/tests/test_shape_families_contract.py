# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Registry guards for the ten shape-size families.

Every assertion here defends against a failure that is **silent in the sim**:

  * a declared body/geom/mesh name that does not exist -> contact sensors resolve
    to zero slots (``_resolve_primary_names`` returns ``([], [])`` without
    raising for ``mode in ("geom","body")``, ``sensor/contact_sensor.py:443-470``)
    and the whole task quietly learns nothing;
  * a nonzero ``geom_pos`` on the collision geom -> the BPS descriptor is computed
    in the wrong frame, i.e. a plausible number that describes a shifted object;
  * two families sharing a park height -> ten objects coincident at ``qpos0``,
    which is an interpenetration explosion, not a subtle bias;
  * a ``collision_kind`` that disagrees with the compiled geom type -> per-world
    size DR is applied to a mesh (silent no-op) and the descriptor then lies.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (
  GAIAPRO_POSE_REACH_CUBE_EDGE_M,
  GAIAPRO_POSE_REACH_CUBE_MASS_KG,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  NUM_SHAPES,
  PARK_GRID_PITCH,
  SHAPE_FAMILIES,
  SHAPE_NAMES,
  TRAINED_CUBE_FAMILY,
  TRAINED_FAMILY,
  family_of,
  shape_ids_for,
)

# mjGEOM_* -> the ``collision_kind`` the registry must declare for that geom.
_GEOM_TYPE_TO_KIND = {
  mujoco.mjtGeom.mjGEOM_BOX: "box",
  mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
  mujoco.mjtGeom.mjGEOM_MESH: "mesh",
}


@pytest.fixture(scope="module")
def models():
  """Compile every family's spec once (a few of them load STLs)."""
  return {f.name: f.build().spec_fn().compile() for f in SHAPE_FAMILIES}


def test_registry_is_ten_families_in_declared_order() -> None:
  assert NUM_SHAPES == 10
  assert SHAPE_NAMES == tuple(f.name for f in SHAPE_FAMILIES)
  assert len(set(SHAPE_NAMES)) == NUM_SHAPES
  # shape_id indexes SHAPE_NAMES and the BPS table rows share that order.
  assert SHAPE_NAMES[0] == "cube_38"


def test_every_family_declares_names_that_exist(models) -> None:
  """The empty-pattern guard: a name that resolves to nothing breaks the task
  without an exception."""
  for family in SHAPE_FAMILIES:
    model = models[family.name]
    body_ids = [
      i for i in range(model.nbody) if model.body(i).name == family.body_name
    ]
    assert len(body_ids) == 1, (
      f"{family.name}: declared body_name {family.body_name!r} matched "
      f"{len(body_ids)} bodies in its own spec, expected exactly 1"
    )

    geom_names = {model.geom(i).name for i in range(model.ngeom)}
    assert family.collision_geom_name in geom_names, (
      f"{family.name}: collision geom {family.collision_geom_name!r} not in "
      f"{sorted(geom_names)}"
    )
    mesh_names = {model.mesh(i).name for i in range(model.nmesh)}
    assert family.visual_mesh_name in mesh_names, (
      f"{family.name}: visual mesh {family.visual_mesh_name!r} not in "
      f"{sorted(mesh_names)} -- the goal ghost would silently disappear"
    )


def test_collision_kind_matches_the_compiled_geom_type(models) -> None:
  """Gates per-world size DR. A mismatch means DR is a silent no-op."""
  for family in SHAPE_FAMILIES:
    model = models[family.name]
    gid = next(
      i
      for i in range(model.ngeom)
      if model.geom(i).name == family.collision_geom_name
    )
    # ``.type`` views as a length-1 array, and ``mjtGeom`` takes a scalar.
    actual = _GEOM_TYPE_TO_KIND[mujoco.mjtGeom(int(model.geom(gid).type[0]))]
    assert actual == family.collision_kind, (
      f"{family.name}: declared collision_kind={family.collision_kind!r} but the "
      f"compiled geom is {actual!r}"
    )
    # The gate itself: only primitives may claim per-env size jitter.
    assert family.is_primitive_collision == (actual != "mesh")


def test_collision_geom_frame_is_the_descriptor_frame(models) -> None:
  """The BPS canonical frame is the collision geom's local frame -- NOT the body's.

  ``nailong`` is why this is a test rather than an assumption: its collision geom
  is **rotated ~90 deg** relative to its body (``|quat - identity|`` = 0.706) and
  offset ~1 mm in z. Every other family is exactly at the origin with identity
  rotation. So a descriptor computed in the *body* frame would describe a
  nailong lying on a different face -- wrong, plausible, and invisible.

  The contract this pins is therefore: the frame is well-defined (unit
  quaternion), and the vertex data the descriptor uses is the compiled
  ``mesh_vert`` -- the very vertices GJK collides -- so no reimplementation of
  MuJoCo's mesh transform can drift.
  """
  for family in SHAPE_FAMILIES:
    model = models[family.name]
    gid = next(
      i
      for i in range(model.ngeom)
      if model.geom(i).name == family.collision_geom_name
    )
    quat = np.asarray(model.geom(gid).quat).ravel()
    assert abs(np.linalg.norm(quat) - 1.0) < 1e-9, (
      f"{family.name}: geom quat {quat} is not a unit quaternion"
    )

  # The primitive families really are centred in their geom frame, so an analytic
  # SDF measured from the geom origin is exact. A stray ``pos`` on a primitive
  # spec would not break the sim, but it would mean someone moved the primitive
  # off-centre and the analytic path silently stopped matching the collider.
  for family in SHAPE_FAMILIES:
    if not family.is_primitive_collision:
      continue
    model = models[family.name]
    gid = next(
      i
      for i in range(model.ngeom)
      if model.geom(i).name == family.collision_geom_name
    )
    assert np.allclose(model.geom(gid).pos, 0.0, atol=1e-9), (
      f"{family.name}: primitive collision geom pos={model.geom(gid).pos}"
    )
    assert np.allclose(model.geom(gid).quat, (1.0, 0.0, 0.0, 0.0), atol=1e-9), (
      f"{family.name}: primitive collision geom quat={model.geom(gid).quat}"
    )


def test_mesh_families_expose_vertices_for_the_offline_table(models) -> None:
  """The frozen BPS table is built from the compiled ``mesh_vert``.

  A mesh collision geom with no vertices would make the offline generator emit a
  table of garbage distances without raising.
  """
  for family in SHAPE_FAMILIES:
    if family.collision_kind != "mesh":
      continue
    model = models[family.name]
    gid = next(
      i
      for i in range(model.ngeom)
      if model.geom(i).name == family.collision_geom_name
    )
    # MjModel views read back as length-1 arrays; the explicit int() keeps the
    # slicing below scalar (numpy refuses an array index).
    meshid = int(np.asarray(model.geom(gid).dataid).ravel()[0])
    assert meshid >= 0, f"{family.name}: collision geom has no mesh (dataid={meshid})"
    nvert = int(np.asarray(model.mesh_vertnum).ravel()[meshid])
    assert nvert > 0, f"{family.name}: mesh has {nvert} vertices"
    adr = int(np.asarray(model.mesh_vertadr).ravel()[meshid])
    verts = model.mesh_vert[adr : adr + nvert]
    assert np.isfinite(verts).all()


def test_each_family_has_exactly_one_free_joint(models) -> None:
  """One free joint per family keeps ``free_joint_q_adr`` 7 slots wide.

  The accessor writes ``qpos[env_ids[:, None], q_adr]`` with a (n, 7) index
  tensor; a family carrying two free joints would mis-slice silently.
  """
  for family in SHAPE_FAMILIES:
    model = models[family.name]
    assert model.njnt == 1, f"{family.name}: expected 1 joint, got {model.njnt}"
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert model.nq == 7 and model.nv == 6, (
      f"{family.name}: free joint should give nq=7/nv=6, got {model.nq}/{model.nv}"
    )
    assert model.joint(0).name == family.free_joint_name


def test_park_positions_are_pairwise_distinct() -> None:
  """Nine coincident bodies at ``qpos0`` is an interpenetration explosion.

  ``reset_data`` restores ``qpos0`` for every free body on every reset
  (``mujoco_warp/_src/io.py:1616``), and ``qpos0`` is *identical* for two
  instances of the same asset -- ``init_state`` reaches only the keyframe
  (``entity.py:325``). So distinct park poses are produced by the reset event,
  and this pins the poses it uses.
  """
  poses = [f.park_pos(i) for i, f in enumerate(SHAPE_FAMILIES)]
  assert len(set(poses)) == NUM_SHAPES
  # Clear of the hand, which works around z ~= 0.5, and of the goal ghost.
  assert all(p[2] > 0.7 for p in poses)


def test_park_layout_clears_the_bounding_spheres(models) -> None:
  """Parked objects must not touch each other -- checked against the real radii.

  A 43 mm cube's ``geom_rbound`` is 0.037, so two neighbours need > 0.075 m of
  separation. This is why the layout is a grid rather than a vertical stack:
  the pitch is the lever, and it is verified against the compiled model instead
  of a hand-computed constant that a future asset swap would invalidate.
  """
  radii = []
  for family in SHAPE_FAMILIES:
    model = models[family.name]
    gid = next(
      i
      for i in range(model.ngeom)
      if model.geom(i).name == family.collision_geom_name
    )
    radii.append(float(model.geom_rbound[gid]))

  poses = [f.park_pos(i) for i, f in enumerate(SHAPE_FAMILIES)]
  worst = None
  for i in range(NUM_SHAPES):
    for j in range(i + 1, NUM_SHAPES):
      gap = float(np.linalg.norm(np.subtract(poses[i], poses[j])))
      clearance = gap - (radii[i] + radii[j])
      if worst is None or clearance < worst[0]:
        worst = (clearance, SHAPE_NAMES[i], SHAPE_NAMES[j])
  assert worst is not None
  assert worst[0] > 0.0, (
    f"{worst[1]} and {worst[2]} overlap when parked -- clearance {worst[0]:.4f} m. "
    f"Raise PARK_GRID_PITCH (currently {PARK_GRID_PITCH} m)."
  )


def test_trained_family_is_a_registry_entry() -> None:
  """``TRAINED_FAMILY`` must resolve; it is what ``env_cfgs`` builds the scene from.

  This is deliberately a *weaker* claim than the cube anchor below, because the
  two names mean different things and move independently. ``TRAINED_FAMILY`` is
  the object the policy is being trained on -- today a hammer, previously the
  43 mm cube. ``TRAINED_CUBE_FAMILY`` is the rung the *cube ladder* is sized and
  weighted around, and it does not follow the trained object: a swap must not
  silently re-mass the cube rungs. So there is no assertion here that the two
  are equal -- there used to be one object serving both roles, and collapsing
  them back into a single name is exactly the bug this split prevents.
  """
  family = family_of(TRAINED_FAMILY)
  assert family.name == TRAINED_FAMILY
  assert TRAINED_FAMILY in SHAPE_NAMES


def test_cube_ladder_anchor_reproduces_the_tuned_cube(models) -> None:
  """The anchor: the cube ladder's middle rung must *be* the tuned 43 mm cube.

  ``TRAINED_CUBE_FAMILY`` is what the cube families' sizing and weighting comments
  point at, and ``GAIAPRO_POSE_REACH_CUBE_EDGE_M`` / ``_CUBE_MASS_KG`` are the
  cache-derived scalars. Two links, both checked here against the **compiled**
  model rather than against the registry's own arithmetic:

    * ``test_gaiapro_grasp_source`` pins cache -> resolved constant;
    * this pins resolved constant -> compiled geometry.

  Break either and the name becomes a lie nothing reports: a re-tune at a
  different size would leave the registry baking the old one, and the run would
  train with DR sized around an object no cached grasp was verified against --
  which fails looking like "the cache got worse", not like a units bug.

  Note this is the *cube's* own cache, resolved independently of the trained
  object. Swapping ``TRAINED_FAMILY`` must leave every number in this test
  unchanged; if a hammer run moves one, the two resolution groups got crossed.
  """
  family = family_of(TRAINED_CUBE_FAMILY)
  assert family.asset_key == "cube", f"{TRAINED_CUBE_FAMILY} is no longer a cube"
  model = models[family.name]

  gid = next(
    i for i in range(model.ngeom) if model.geom(i).name == family.collision_geom_name
  )
  # A box's geom_size is the half-extent, so a 43 mm cube compiles to 0.0215.
  half = np.asarray(model.geom(gid).size).ravel()[:3]
  assert np.allclose(half, half[0], atol=1e-9), (
    f"{family.name}: collision box is not cubic -- half-extents {half}"
  )
  assert abs(2.0 * float(half[0]) - GAIAPRO_POSE_REACH_CUBE_EDGE_M) < 1e-9, (
    f"{family.name}: compiles to a {2.0 * float(half[0]) * 1e3:.2f} mm object but "
    f"the tuned grasp's cache is for {GAIAPRO_POSE_REACH_CUBE_EDGE_M * 1e3:.2f} mm"
  )

  bid = next(i for i in range(model.nbody) if model.body(i).name == family.body_name)
  mass = float(np.asarray(model.body_mass).ravel()[bid])
  # Motionless free bodies are authored massless here, so the object's mass lives
  # on the one body the family declares; a zero would mean this checked nothing.
  assert mass > 0.0, f"{family.name}: root body {family.body_name!r} has no mass"
  assert abs(mass - GAIAPRO_POSE_REACH_CUBE_MASS_KG) < 1e-9, (
    f"{family.name}: compiles to {mass:.6f} kg but the tuned grasp is for "
    f"{GAIAPRO_POSE_REACH_CUBE_MASS_KG:.6f} kg"
  )


def test_shape_ids_are_balanced() -> None:
  """Every family must be trained; a random draw could starve one for a run."""
  ids = shape_ids_for(NUM_SHAPES * 4 + 3)
  assert ids[:NUM_SHAPES] == list(range(NUM_SHAPES))
  counts = np.bincount(ids, minlength=NUM_SHAPES)
  assert counts.max() - counts.min() <= 1


def test_family_of_rejects_unknown_names() -> None:
  assert family_of("cube_43").collision_geom_name == "cube"
  # ``hammer`` was the canonical unknown here until the hammer was registered as
  # the tenth family. Use a name no asset swap is likely to introduce, so this
  # does not have to be rewritten again the next time the registry grows.
  with pytest.raises(KeyError, match="unknown shape family"):
    family_of("no_such_family")


def test_cache_globs_are_per_family_and_unique() -> None:
  """A shared glob would let two families sample each other's cache -- plausible
  joints, wrong object, and nothing raises."""
  globs = [f.cache_glob for f in SHAPE_FAMILIES]
  assert all(g is not None for g in globs)
  assert len(set(globs)) == NUM_SHAPES
  for family in SHAPE_FAMILIES:
    assert family.name in family.cache_glob
