# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Plastic hammer (塑料锤子) in-hand object config.

Asset: ``self_objects/画个锤子 v2.stl``, a 172 mm hex-shaft hammer drawn by the
user on 2026-10-14. It replaces ``plastic_hammer.stl`` (215 mm, the trained object
2026-10-12 .. 2026-10-14), which had itself replaced the MakerWorld "塑料锤子" 3MF
that was the trained object from 2026-10-08 (``plastic_hammer.3mf``, "by Bukaj",
design ``CNa985519e2c021d``, ``License: BY-SA`` recorded in its own metadata).
Both earlier files are left on disk but are **no longer loaded**: the 3MF's
attribution travels inside it, so deleting the loader does not orphan the licence.
The family name ``hammer`` and every geom / mesh / body / site name below are
deliberately unchanged, so nothing downstream moves with it (contact sensors, the
tuning tool's registries, park and reset wiring all resolve by these names).

**A tuned grasp npy and a collected grasp cache do NOT survive this swap.** Both
carry object poses, and replaying the old ones puts this hammer at the previous
object's grip -- silently, since nothing cross-checks a pose against a mesh. The
third derived artifact, the collision digest, is the loud one: it is baked into
the cache manifest and a stale one refuses to load instead of quietly misfiring.

The part is a T, and both of its arms are convex prisms
-------------------------------------------------------
24 verts / 44 faces -- a triangle soup that is watertight and winding-consistent
once coincident verts are merged -- authored in **millimetres**, long axis the
authored **z**. bbox 50.00 x 31.18 x 172.00 mm, volume **62.08 cm^3**. Two
hexagonal prisms, with **nothing scaled**: ``HAMMER_HANDLE_CROSS_SCALE`` is 1.0,
so the part is exactly what was drawn.

  * **handle** -- axis z, z in [0, 145]. Cross-section a regular hexagon
    **18.00 mm across corners (x) by 15.588 mm across flats (y)** -- note the
    hexagon is turned the *other* way from the hammer this replaces, whose 34 mm
    extent was the across-flats one -- area 210.4 mm^2, so 30.51 cm^3 (49.2 %).
  * **head** -- axis x, x in [-26.206, 23.794] (50 mm long). Cross-section the
    hexagon in the (y, z) plane -- **31.177 mm across corners in y by 27.00 mm
    across flats in z** -- spanning z in [145, 172], so 31.57 cm^3 (50.9 %). Both
    its underside (z = 145) and its top (z = 172) are therefore flat **faces**,
    50.00 x 15.588 mm rectangles, and its y-extremes are ridge lines at
    y = +-15.588 mm, z = 158.5. The hammer this replaces had it the other way
    round: ridge lines at the z-extremes and flat faces at the y ones.

**The two prisms meet exactly, and neither overlaps the other.** The arms occupy
disjoint z ranges, [0, 145] and [145, 172], so they share no volume at all; and
the handle's top face -- its section at z = 145, |x| <= 9.0 and |y| <= 7.794 --
lands inside the head's underside rectangle (|x| <= 26.2, |y| <= 7.794), matching
it on the y edges and sitting well inside it in x. The volumes close:
30 512.62 + 31 566.63 = **62 079.24 mm^3**, the mesh's measured volume to within
0.01 mm^3, against 62 081 analytically. The hammer this replaces could not say that:
its handle ran *through* the head and the overlap was 8.43 cm^3, and thinning it
left a 5.7 % ridge dent the hulls did not follow.

Why the collision is THREE meshes and not one or two
----------------------------------------------------
``mdp/goal_sampling`` tests the object's ``geom_rbound`` against a **fixed**
ceiling of 89.09 mm taken from the goal box, and that radius grows with the
square of a piece's length. For the three prism hulls below the compiled
``geom_rbound`` is the half-diagonal of the hull's own bounding box, up to the
re-centring MuJoCo applies to each mesh before measuring it (measured, on the
compiled model -- within 0.05 mm, since these hulls are nearly symmetric about
their centres):

  ====================  =================  ==========
                        z range (mm)       rbound
  ====================  =================  ==========
  one hull of the lot   0 .. 172           112.12 mm
  the handle prism      0 .. 145            73.38 mm
  ``hammer_butt``       0 .. 72.5           38.11 mm
  ``hammer``            72.5 .. 145         38.11 mm
  ``hammer_head``       145 .. 172          32.37 mm
  ====================  =================  ==========

A single hull of the whole part is past the ceiling outright -- 112.12 mm compiled,
90.91 mm analytically, against a ceiling of 89.09 mm either way -- so it is not an
option at all: there is no pose in the goal box where the object's centre (which
sits tens of millimetres from the palm when the hand holds it, re-measured in
``gaiapro_constants``) clears 112.12 mm of ``base_clearance``, and
``project_into_workspace`` would drag the goal out of the hand trying.

That settles one-versus-many but not two-versus-three. The bare handle prism at
73.38 mm *does* fit under the ceiling -- and eats **82 % of it**, leaving 15.7 mm
of slack for the entire goal box to be sampled from. Cutting the handle at its own
midpoint halves that to 38.11 mm (43 % of the ceiling), which is what buys the
goal-sampling budget back, and the split costs nothing because a straight prism
splits losslessly:

  * ``hammer``      -- the handle's **upper** half, 72.5 to 145. This continues to
    be the primary collision geom, and the piece the body origin lands in (the
    origin is the bbox centre, z = 86.0).
  * ``hammer_butt`` -- the lower half, 0 to 72.5. Split off the first only to halve
    its ``rbound``, not for fidelity: a prism splits losslessly.
  * ``hammer_head`` -- the head prism, 145 to 172. Its own hull, because one hull
    of the whole part fills in the concave crotch between the two arms.

**All three hulls are exact, and the split covers the part with zero phantom
material.** Both arms are convex prisms, so a convex hull of either *is* the
prism, and the cut planes land on the modelled rings -- the three hull volumes sum
to 15 256.31 + 15 256.31 + 31 566.63 = **62 079.24 mm^3, the mesh's own volume to
within 0.01 mm^3** (measured, on the compiled model). This is the first hammer for
which that is true; the one this
replaces needed a paragraph to argue about a 5.7 % ridge dent. The halves really
are equal, which is what keeps the larger ``rbound`` as small as it can be -- and
the top half reaches z = 145, the head's underside, because that is where this
handle actually ends (the earlier hammer's handle ran on into the head, which is
why its cut plane went to 198 and not to the underside). The overlap with the head
hull is not even a hair: the two share one plane and no volume.
``_assert_handle_is_a_prism`` re-runs at import the check that the handle really
is a prism, because the meshes below are built by *translating* the butt ring
rather than by re-cutting the section, and that is only exact while the handle
really is one (scaling x and y by one factor preserves it).

Both cut planes are **absolute authored z, not fractions of the length**: they are
planes of the modelled part (the head's underside at 145, and the handle's own
midpoint at 72.5). A fraction would slide the moment anything about the size
changed, and a plane that lands off those rings cuts a *degenerate* hull that
would collide as a thin plate and let the hand pass straight through, with no
error raised.

Size and mass
-------------
``size_scale=1.0`` is this hammer **at the size it was drawn**: the target length
is the mesh's own 172.0 mm, so ``HAMMER_SIZE_SCALE`` comes out **0.99876** and the
assert at the foot of this file is what keeps it there.
``HAMMER_TARGET_LENGTH_M`` still exists, and is still the only knob a size change
should move: ``HAMMER_NATIVE_LENGTH_MM`` is *derived* from the mesh
(``_pca_length_mm``) rather than written down, so a stale length cannot survive a
mesh swap -- the object would come out silently at the wrong size instead of
failing to build.

Mass: HARD PLA, same assumption and the same friction numbers as
``dodecahedron_cfg`` / ``agility_ball_cfg`` -- PLA-vs-rubber, the hand's sliding
0.7 governs the grip and the object's torsional 0.06 governs the twist. The
training mass is **66 g** (``HAMMER_DEFAULT_MASS_KG``, the user's number for this
drawing, 2026-10-14). This mesh is 62.08 cm^3, so solid PLA would be **78 g** and
66 g implies a density of **1.06 kg/L** -- about 85 % of solid PLA by volume, i.e.
a part that reads as printed rather than hollow. That is deliberately *heavier per
volume* than the hammer it replaces (50 g over 159.8 cm^3 = 0.313 kg/L): mass and
size stay separate knobs (``_get_spec`` takes ``mass_kg`` independently of
``size_scale``), so the 66 g is a literal and not derived from the mesh. It is the
intended training weight, not a measured print.

Inertia comes from the **true watertight mesh** (``explicitinertial``), not from
the hull volumes, so the heavy head stays far from the grasp point -- here the two
agree anyway, since the hulls do not double-count anything. **The head has to stay
in this read**: taken from the grasped piece alone the centre of mass would sit at
that piece's own midpoint (z = 108.75 or 36.25) instead of at the real
**z = 116.23 mm**. The head is 50.9 % of the volume and sits at the far end, so the
centre of mass lands 67.6 % of the way along from the butt and 30.2 mm past the
bbox centre -- the grip carries a head-end bias, which is the point of training on
a hammer. At 66 g the principal moments are
**9.768e-6 / 1.8234e-4 / 1.8763e-4 kg m^2** (smallest about the long axis z, the
two transverse ones split by the hexagon's 18.00 vs 15.588 mm).

Why vertices are baked in (``uservert``/``userface``), not loaded from files
--------------------------------------------------------------------------
MuJoCo's mesh loaders **re-centre and PCA-align every mesh independently**. A
four-mesh proxy loaded by filename therefore lands in four unrelated frames -- the
visual and each hull each get their own rotation. (Measured on the asset this one
replaces: the hulls came back centred on the body origin while the visual sat
24 mm off in z, so the union of the hulls did not reconstruct the object at all.
The same thing is visible on this one in the compiled model: ``hammer_head``
returns with quat (0.5, 0.5, 0.5, 0.5) and ``hammer_visual`` with
(0.7071, -0.0038, -0.0038, 0.7071) -- the small tilt being this mesh's own PCA
axis, which is 0.35 deg off z -- while the two handle hulls come back identity;
and it is ``geom_pos``, 36.74 mm for the visual against 22.72 mm for ``hammer``,
that puts each back where it belongs.)

So all four meshes are shifted by the SAME bbox-centre offset and pre-scaled to
metres, then handed to MuJoCo as raw vertex arrays -- the convention
``object_lib._spec_factory`` already uses for the same reason. That also keeps
``spec.compile()`` honest when mjlab rebinds ``meshname`` per world.
"""

from functools import partial
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from mjlab.entity import EntityCfg

# self_objects lives at repo_root/src/stella_reorientation/assets/self_objects.
# This file is at repo_root/src/stella_reorientation/assets/objects/inhand_object.
_ASSETS_DIR = Path(__file__).resolve().parents[2]
_SELF_OBJECTS_DIR = _ASSETS_DIR / "self_objects"

HAMMER_STL: Path = _SELF_OBJECTS_DIR / "画个锤子 v2.stl"

assert HAMMER_STL.exists(), f"Missing hammer STL: {HAMMER_STL}"

#: The mesh's own overall length (mm), asserted below rather than trusted: it is
#: the one number the shipped size is pinned to, and a mesh swap that moved it
#: would otherwise resize the object silently.
HAMMER_AUTHORED_LENGTH_MM = 172.0

#: Target overall length (m) along the object's long axis (the authored z). 1:1
#: with the mesh today; **this is the only knob a size change should move** --
#: ``HAMMER_SIZE_SCALE`` derives from it and every baked mesh shares that.
HAMMER_TARGET_LENGTH_M = 0.172

#: The handle's direction in the object **body** frame, i.e. the axis a caller
#: means by "the hammer's long axis". It is +z because the body origin is the
#: visual mesh's bbox centre and that bbox measures 49.94 x 31.14 x 171.79 mm --
#: the 172 mm extent is the handle, and it is symmetric about the origin
#: (z in +-86 mm) with the head on the +z half. Sign is therefore arbitrary
#: for a direction test; callers that care about which end is the head add it.
#:
#: Read off the mesh rather than trusted: ``_assert_handle_is_a_prism`` below
#: already pins the section along z, and the lightning route's
#: "handle perpendicular to the palm normal" screen is the first thing to depend
#: on the axis being this one. A mesh swap that reoriented the part would move
#: every cached object pose out from under that screen silently. (Checked on the
#: swap to this mesh: its PCA long axis is (0.0062, 0, -1.0), i.e. 0.35 deg off
#: -z, so this constant survives unchanged.)
HAMMER_HANDLE_AXIS_LOCAL = (0.0, 0.0, 1.0)

#: Authored z of the head's flat underside -- the plane the head hull is cut on.
#: On this mesh that plane really is a face: a 50.00 x 15.588 mm rectangle, the
#: bottom of the head's hexagonal section.
HAMMER_HEAD_UNDERSIDE_MM = 145.0
#: Authored z of the top of the handle prism, and the plane the upper handle half
#: is cut on. It equals ``HAMMER_HEAD_UNDERSIDE_MM`` here, and that equality is
#: the shape of this drawing rather than a coincidence: the handle stops where the
#: head's underside starts, so the two arms are disjoint prisms sharing one plane.
#: (The hammer this replaces had the handle running *into* the head, which is why
#: its two cut planes were 17 mm apart.) A drawing whose handle ran on into the
#: head would need this raised to wherever it stopped, and the head hull would
#: then be a union of two prisms rather than one -- see the docstring.
HAMMER_HANDLE_TOP_MM = 145.0
#: The handle's own cut, *derived* rather than written down so the two halves stay
#: equal (equal halves are what keep the larger ``rbound`` as small as it can be).
#: It lands inside the handle's vertex-free stretch -- this mesh has no vertex
#: between z = 0 and z = 145 -- where any plane sections the same prism. But
#: ``_assert_handle_is_a_prism`` is what makes that a checked property of this mesh
#: instead of an assumption.
HAMMER_HANDLE_SPLIT_MM = 0.5 * HAMMER_HANDLE_TOP_MM

#: Handle cross-section scale, about the handle's own axis. 1.0 is the authored
#: mesh; **this is the knob for "make the handle thinner"**. It moves every handle
#: vertex in x and y together, so the handle stays a *regular* hexagonal prism --
#: which the hull construction depends on (``_assert_handle_is_a_prism``).
#:
#: **1.0 here: the part is trained exactly as drawn.** The hammer this replaces was
#: scaled to 0.724 to buy back goal-sampling budget (a thinner handle, a smaller
#: ``rbound``), at the cost of denting the head where the two prisms met; this
#: drawing has already made the handle slender -- 18.00 x 15.588 mm across corners
#: and flats, against that one's 34.00 x 39.26 mm *before* scaling -- so there is
#: nothing left to buy. Its compiled ``rbound`` is 38.11 mm against the goal box's
#: 89.09 mm ceiling, a margin of 50.98 mm.
#:
#: **Here the upper bound is the load-bearing one.** The handle's top face sits
#: inside the head's underside rectangle and matches it exactly on the y edges, so
#: scaling *up* past 1.0 would push the handle's top ring outside the head's
#: underside and the handle hull would acquire phantom material at z = 145 that the
#: drawing does not have. Scaling down stays exact (the handle withdraws from the
#: head's edge, and the union is unchanged) -- 0.5 is a sanity floor against a
#: degenerate needle, not a geometric cliff. Both still build, so the range is
#: asserted rather than left to the comment.
HAMMER_HANDLE_CROSS_SCALE = 1.0

assert 0.5 <= HAMMER_HANDLE_CROSS_SCALE <= 1.0, (
  f"HAMMER_HANDLE_CROSS_SCALE = {HAMMER_HANDLE_CROSS_SCALE}: above 1.0 the handle "
  f"pokes out past the head's underside and the handle hull gains phantom "
  f"material, at or below 0.5 the section is a needle -- see the constant's comment"
)

#: Training mass (kg), the user's number for this drawing (2026-10-14). Solid PLA
#: at this size would be 78 g, so 66 g is 15 % under it -- see the docstring. Kept a
#: literal, not derived from the mesh: mass and size are separate knobs (``_get_spec``).
HAMMER_DEFAULT_MASS_KG = 0.066

# Friction for HARD PLA (rigid, no deformation), contacted by RUBBER fingertips.
# Same semantics as ``dodecahedron_cfg``/``agility_ball_cfg`` -- see those modules
# for the full rationale. Objects MUST share the fingers' priority=1 or MuJoCo
# takes the finger friction and ignores the object's.
_HAMMER_FRICTION = (0.36, 0.06, 0.0001)
_HAMMER_SOLREF = (0.008, 1.0)
_HAMMER_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
_HAMMER_CONDIM = 3
_HAMMER_PRIORITY = 1

# Vertex-selection tolerance, mm. The mesh's rings sit exactly on the authored
# planes, but they arrive as float32-ish text and a cut plane is compared against
# them, so selection is by near-equality rather than by dict lookup.
_PLANE_TOL_MM = 1e-6

# Placeholder init state; the grasp-calibration tool searches the real values.
HAMMER_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.55),
  rot=(1.0, 0.0, 0.0, 0.0),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _load_stl_mesh(path: Path) -> trimesh.Trimesh:
  """The STL's mesh, in its authored millimetre frame.

  ``process=True`` merges the triangle soup's coincident vertices (132 -> 24),
  which is what makes ``volume`` / ``center_mass`` / ``moment_inertia`` meaningful
  below and what the ring selection in ``_split_meshes`` reads.
  """
  mesh = trimesh.load(path, process=True)
  if not isinstance(mesh, trimesh.Trimesh):
    raise TypeError(f"{path}: expected a single mesh, got {type(mesh).__name__}")
  return mesh


def _thin_handle(mesh: trimesh.Trimesh, scale: float) -> trimesh.Trimesh:
  """Scale the handle's cross-section about its own axis; the head does not move.

  ``HAMMER_HANDLE_CROSS_SCALE`` is applied here, to the *mesh*, so the visual and
  all three hulls are built from the same thinned part. The two x/y coordinates of
  every handle vertex are scaled by the same factor, so the section stays a regular
  hexagon and every handle corner edge stays vertical -- which is what
  ``_assert_handle_is_a_prism`` and the ring-translation hulls need.

  Which vertices are "the handle" is *derived*, not listed by index: the head is the
  prism along x, so it owns the mesh's x extremes (|x| = 26.21 mm), while every handle
  vertex sits well inside half of that (|x| <= 9.00 mm). The selection is asserted to
  be 12 vertices -- this mesh's two handle rings, 6 each, one at the butt and one at
  ``HAMMER_HANDLE_TOP_MM`` -- so a mesh swap fails here instead of quietly scaling the
  head, which would be the one thing this transform must never touch. (The head's own
  underside corners sit at |x| = 25 mm, so they stay out of the selection.)
  """
  verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
  x_abs = np.abs(verts[:, 0])
  is_handle = x_abs < 0.5 * x_abs.max()
  if int(is_handle.sum()) != 12:
    raise ValueError(
      f"{int(is_handle.sum())} hammer vertices look like the handle, not 12 "
      f"(the head's are at |x| = {x_abs.max():.2f} mm) -- this mesh is not the one "
      f"HAMMER_HANDLE_CROSS_SCALE was written against"
    )
  verts[is_handle, :2] *= scale
  # ``process=False``: the topology is unchanged (no two vertices are moved onto
  # each other), and re-processing would re-order the faces the hulls are cut from.
  thinned = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)
  if not thinned.is_watertight:
    raise ValueError("thinning the handle broke the mesh's watertightness")
  return thinned


def _pca_length_mm(mesh: trimesh.Trimesh) -> float:
  """Length along the mesh's own PCA long axis, in authored millimetres.

  Derived at import rather than written down: a hardcoded length would leave
  ``HAMMER_SIZE_SCALE`` compensating for the wrong object after a mesh swap -- the
  hammer would come out silently at the wrong size instead of failing to build.
  """
  verts = np.asarray(mesh.vertices, dtype=np.float64)
  centred = verts - verts.mean(axis=0)
  _, eigvecs = np.linalg.eigh(np.cov(centred.T))
  long_axis = eigvecs[:, int(np.argmax(np.var(centred @ eigvecs, axis=0)))]
  station = centred @ long_axis
  return float(station.max() - station.min())


def _cut_ring(mesh: trimesh.Trimesh, zc: float) -> np.ndarray:
  """The closed cross-section where the mesh's *edges* cross ``z = zc``.

  Used to check that the handle really is a prism rather than to build the hulls:
  the handle's side wall has no vertices in it at all between its two rings (see
  the docstring), so a vertex subset taken at ``zc`` would say nothing about the
  section there. Intersecting the edges gets the real section, and for a prism
  between two modelled rings that intersection *is* the exact cross-section -- no
  approximation, and no ``shapely``/``rtree`` (neither is installed here, so
  trimesh's own plane-slicing helpers are unusable).
  """
  verts = np.asarray(mesh.vertices, dtype=np.float64)
  faces = np.asarray(mesh.faces, dtype=np.int64)
  edges = np.unique(
    np.sort(
      np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
    ),
    axis=0,
  )
  a, b = verts[edges[:, 0]], verts[edges[:, 1]]
  crossing = ((a[:, 2] - zc) * (b[:, 2] - zc)) < 0.0
  frac = ((zc - a[crossing, 2]) / (b[crossing, 2] - a[crossing, 2]))[:, None]
  return a[crossing] + frac * (b[crossing] - a[crossing])


def _assert_handle_is_a_prism(mesh: trimesh.Trimesh, ring: np.ndarray) -> None:
  """Fail loudly unless the handle's section is constant up to the head.

  The hulls below are built by *translating* the butt ring to the cut planes, which
  is exact only while the handle is a prism. The stations stay below
  ``HAMMER_HEAD_UNDERSIDE_MM``, above which the head's own edges enter the cut and
  the section is the head's 50 x 15.588 mm rectangle rather than the handle alone.
  """
  want = np.ptp(ring[:, :2], axis=0)
  for frac in (0.25, 0.5, 0.75):
    zc = frac * HAMMER_HEAD_UNDERSIDE_MM
    got = np.ptp(_cut_ring(mesh, zc)[:, :2], axis=0)
    if not np.allclose(got, want, atol=1e-6):
      raise ValueError(
        f"hammer handle is not a prism: section at z={zc:.2f} mm is "
        f"{got.round(4)} but the butt ring is {want.round(4)}. The hulls are "
        f"built by translating that ring, so they would be wrong."
      )


def _split_meshes(
  mesh: trimesh.Trimesh,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh, trimesh.Trimesh, np.ndarray]:
  """Cut the mesh into (neck, butt, head hulls, bbox-centre offset).

  Three pieces, not one or two, because of ``geom_rbound`` -- see the docstring's
  table. Halving the handle gives two pieces at 38.11 mm and the head is a convex
  prism in its own right at 32.37 mm, all well inside the goal box's fixed 89.09 mm
  ceiling. The two single-hull options are much worse: the whole part compiles to
  112.12 mm and fails outright, and the bare handle prism, while it would fit at
  73.38 mm, would eat 82 % of the ceiling for nothing.

  **On this mesh the three hulls are exact.** Their volumes sum to the mesh's own
  62 079.24 mm^3 to within 0.01 mm^3 -- no phantom material and no overlap -- because
  the handle really does stop at the head's underside and the handle's top ring sits
  inside the head's section. (The hammer this replaces could not manage that: its
  handle ran on into the head, and any plane cut there left the shoulder wedges
  either uncovered or double-counted.)

  * **neck** -- the handle's upper half, ``HAMMER_HANDLE_SPLIT_MM`` to
    ``HAMMER_HANDLE_TOP_MM``. This keeps the name ``hammer`` (``shape_families``
    derives ``hammer_visual`` from it), and it is the piece the body origin lands
    in.
  * **butt** -- the lower half, ``hammer_butt``.
  * **head** -- the head prism, ``hammer_head``, cut at ``HAMMER_HEAD_UNDERSIDE_MM``.
    Its hull is taken over the vertices at or above that plane, which is the head
    *and* the handle's top ring -- the latter sits inside the head's section, so
    the hull comes out as the head prism exactly.

  The handle's two halves are built from the butt ring translated to the two cut
  planes rather than by re-cutting: the handle is a prism (checked by
  ``_assert_handle_is_a_prism``), so translation is exact, and an edge-plane cut
  would be the wrong tool here anyway -- ``HAMMER_HANDLE_TOP_MM`` is exactly where
  the head's slanted faces begin, so the cut there returns the head's own edges.

  Every value comes back in the mesh's own millimetre frame, so the caller can
  shift them by one common offset and have them stay coincident.
  """
  verts = np.asarray(mesh.vertices, dtype=np.float64)
  z = verts[:, 2]

  ring = verts[np.abs(z - z.min()) < _PLANE_TOL_MM]
  _assert_handle_is_a_prism(mesh, ring)

  def _prism(z_lo: float, z_hi: float) -> trimesh.Trimesh:
    return trimesh.convex.convex_hull(
      np.vstack([ring + [0.0, 0.0, z_lo], ring + [0.0, 0.0, z_hi]])
    )

  neck = _prism(HAMMER_HANDLE_SPLIT_MM, HAMMER_HANDLE_TOP_MM)
  butt = _prism(float(z.min()), HAMMER_HANDLE_SPLIT_MM)
  head = trimesh.convex.convex_hull(
    verts[z >= HAMMER_HEAD_UNDERSIDE_MM - _PLANE_TOL_MM]
  )

  lo, hi = np.asarray(mesh.bounds[0]), np.asarray(mesh.bounds[1])
  return neck, butt, head, (lo + hi) * 0.5


_VISUAL_MESH = _thin_handle(_load_stl_mesh(HAMMER_STL), HAMMER_HANDLE_CROSS_SCALE)
#: Authored (PCA) length, millimetres -- derived, never written down.
HAMMER_NATIVE_LENGTH_MM = _pca_length_mm(_VISUAL_MESH)
#: Folded into ``_get_spec`` so ``size_scale=1.0`` is the shipped hammer. 0.99876
#: today: the mesh's bbox length is its authored 172.0 mm exactly, but this is
#: measured along PCA, and its axis is 0.35 deg off z, which stretches the projected
#: extent to 172.214 mm.
HAMMER_SIZE_SCALE = (HAMMER_TARGET_LENGTH_M * 1e3) / HAMMER_NATIVE_LENGTH_MM
_NECK_HULL, _BUTT_HULL, _HEAD_HULL, _BBOX_CENTRE_MM = _split_meshes(_VISUAL_MESH)

# The target length is the mesh's own, so ``HAMMER_SIZE_SCALE`` is 1 up to the
# mesh's own PCA-vs-bbox slack -- 0.99876 today, a 0.21 mm correction on 172 mm.
# It exists to keep one knob for size. This is what makes that a checked statement
# rather than a comment: swap the mesh and the object would train at the wrong
# size silently, because nothing downstream re-measures a mesh's length.
assert abs(HAMMER_NATIVE_LENGTH_MM - HAMMER_AUTHORED_LENGTH_MM) < 0.5, (
  f"hammer mesh is {HAMMER_NATIVE_LENGTH_MM:.3f} mm long, not "
  f"{HAMMER_AUTHORED_LENGTH_MM} -- update HAMMER_AUTHORED_LENGTH_MM, "
  f"HAMMER_TARGET_LENGTH_M and the docstring together"
)
#: ``hammer`` is the primary collision geom -- the one ``mdp/goal_sampling`` tests
#: the object's clearance against -- so the body origin (the bbox centre) has to
#: land inside it. If a mesh swap moved the centre past the handle's midpoint, the
#: criterion would silently be measured on a piece the origin is not in.
assert float(_NECK_HULL.bounds[0][2]) <= _BBOX_CENTRE_MM[2] <= float(
  _NECK_HULL.bounds[1][2]
), (
  f"body origin z = {_BBOX_CENTRE_MM[2]:.2f} mm is not inside the ``hammer`` hull "
  f"({_NECK_HULL.bounds[0][2]:.2f} .. {_NECK_HULL.bounds[1][2]:.2f})"
)


def _quat_from_mat(mat: np.ndarray) -> np.ndarray:
  quat = np.zeros(4, dtype=np.float64)
  mujoco.mju_mat2Quat(quat, np.asarray(mat, dtype=np.float64).reshape(9))
  if quat[0] < 0:
    quat *= -1.0
  return quat


def _inertial(
  mesh_m: trimesh.Trimesh, mass_kg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Explicit ``(ipos, inertia, iquat)`` from the true watertight mesh.

  ``mesh_m`` must already be in metres and origin-shifted; division by its own
  volume means the returned inertia is exactly the one for ``mass_kg``, whatever
  the mesh's scale.
  """
  body = mesh_m.copy()
  if float(body.volume) < 0.0:
    body.invert()
  volume = float(body.volume)
  if not np.isfinite(volume) or volume <= 0.0:
    raise ValueError(f"Cannot compute hammer inertial: volume {volume}")

  density = float(mass_kg) / volume
  ipos = np.asarray(body.center_mass, dtype=np.float64)
  tensor = np.asarray(body.moment_inertia, dtype=np.float64) * density
  tensor = 0.5 * (tensor + tensor.T)

  principal, axes = np.linalg.eigh(tensor)
  order = np.argsort(principal)
  principal = np.maximum(principal[order], np.finfo(np.float64).eps)
  axes = axes[:, order]
  if np.linalg.det(axes) < 0.0:
    axes[:, 0] *= -1.0
  return ipos, principal, _quat_from_mat(axes)


def _get_spec(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Build the hammer object spec (freejoint body, visual mesh + 3 hull geoms).

  Args:
    size_scale: uniform linear scale on all four meshes, **relative to the
      shipped target** (``HAMMER_SIZE_SCALE`` is already folded in). 1.0 is the
      training size.
    friction_scale: multiplies ALL THREE friction components uniformly (same note
      as nailong/ball -- scaling only sliding leaves the torsional twist-grip
      inconsistent).
    sliding_friction: absolute override of the sliding component, applied AFTER
      ``friction_scale`` (used by robustness-sweep tooling).
  """
  mass = HAMMER_DEFAULT_MASS_KG if mass_kg is None else mass_kg
  if float(size_scale) <= 0.0:
    raise ValueError(f"size_scale must be > 0, got {size_scale}")
  if float(friction_scale) <= 0.0:
    raise ValueError(f"friction_scale must be > 0, got {friction_scale}")
  scale_m = 1e-3 * float(size_scale) * HAMMER_SIZE_SCALE

  def _bake(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Authored millimetres -> metres, recentred on the SHARED bbox centre."""
    baked = mesh.copy()
    baked.apply_translation(-_BBOX_CENTRE_MM)
    baked.apply_scale(scale_m)
    return baked

  visual = _bake(_VISUAL_MESH)
  ipos, inertia, iquat = _inertial(visual, float(mass))

  spec = mujoco.MjSpec()
  spec.assets = {}

  def _add_mesh(name: str, mesh: trimesh.Trimesh) -> None:
    m = spec.add_mesh()
    m.name = name
    m.uservert = np.asarray(mesh.vertices, dtype=np.float32).ravel()
    m.userface = np.asarray(mesh.faces, dtype=np.int32).ravel()

  _add_mesh("hammer_visual", visual)
  _add_mesh("hammer", _bake(_NECK_HULL))
  _add_mesh("hammer_butt", _bake(_BUTT_HULL))
  _add_mesh("hammer_head", _bake(_HEAD_HULL))

  body = spec.worldbody.add_body()
  body.name = "object"
  body.add_freejoint()
  # Name the freejoint explicitly so tooling can resolve it by name.
  body.first_joint().name = "object_freejoint"
  # Inertia from the true mesh, so the hull geometry never reaches the dynamics.
  body.explicitinertial = 1
  body.mass = float(mass)
  body.ipos = ipos
  body.inertia = inertia
  body.iquat = iquat

  gv = body.add_geom()
  gv.name = "hammer_visual"
  gv.type = mujoco.mjtGeom.mjGEOM_MESH
  gv.meshname = "hammer_visual"
  gv.contype = 0
  gv.conaffinity = 0
  gv.mass = 0.0
  gv.group = 2
  gv.rgba = [0.55, 0.57, 0.62, 1.0]

  friction = [c * float(friction_scale) for c in _HAMMER_FRICTION]
  if sliding_friction is not None:
    friction[0] = float(sliding_friction)

  for geom_name, mesh_name, rgba in (
    ("hammer", "hammer", [0.55, 0.57, 0.62, 1.0]),
    ("hammer_butt", "hammer_butt", [0.55, 0.57, 0.62, 1.0]),
    ("hammer_head", "hammer_head", [0.62, 0.55, 0.45, 1.0]),
  ):
    gc = body.add_geom()
    gc.name = geom_name
    gc.type = mujoco.mjtGeom.mjGEOM_MESH
    gc.meshname = mesh_name
    gc.contype = 1
    gc.conaffinity = 1
    gc.condim = _HAMMER_CONDIM
    gc.priority = _HAMMER_PRIORITY
    gc.friction = friction
    gc.solref = list(_HAMMER_SOLREF)
    gc.solimp = list(_HAMMER_SOLIMP)
    gc.group = 3
    gc.mass = 0.0
    gc.rgba = rgba

  site = body.add_site()
  site.name = "hammer_center"
  site.group = 4

  return spec


def hammer_collision_mesh_digest(size_scale: float = 1.0) -> str:
  """``sha256`` over the three baked collision hulls, in geom registration order.

  A fingerprint of **what actually collides**, for caches that must prove they
  were qualified against this geometry. Hashing the STL instead would miss a change
  to ``HAMMER_HANDLE_CROSS_SCALE`` (the handle-thinning knob: same source mesh, a
  thinner handle, different hulls) and hashing the collision *geoms* is not
  possible before ``spec.compile()`` re-binds them per world.

  Vertices are hashed at float64 in metres, after the same translation and scale
  ``_get_spec`` applies, so the digest is a property of the collidable shapes
  alone. Faces are deliberately not hashed: hull triangulation is an artifact of
  trimesh's Qhull call, not of the shape, and it would make the digest churn on a
  trimesh upgrade while the collision geometry stood still.
  """
  scale_m = 1e-3 * float(size_scale) * HAMMER_SIZE_SCALE
  digest = hashlib.sha256()
  for name, hull in (
    ("hammer", _NECK_HULL),
    ("hammer_butt", _BUTT_HULL),
    ("hammer_head", _HEAD_HULL),
  ):
    verts = np.asarray(hull.vertices, dtype=np.float64)
    verts = (verts - np.asarray(_BBOX_CENTRE_MM, dtype=np.float64)) * scale_m
    digest.update(name.encode("utf-8"))
    digest.update(np.ascontiguousarray(verts, dtype="<f8").tobytes())
  return digest.hexdigest()


def get_hammer_cfg(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> EntityCfg:
  """Build the hammer in-hand object EntityCfg (analogous to dodecahedron/ball).

  ``size_scale`` uniformly rescales the meshes; mass stays independent so the
  effect of size can be separated from the effect of weight. ``friction_scale``
  uniformly scales all three friction components.
  """
  return EntityCfg(
    init_state=HAMMER_OBJECT_INIT_STATE,
    spec_fn=partial(_get_spec, mass_kg, size_scale, sliding_friction, friction_scale),
  )
