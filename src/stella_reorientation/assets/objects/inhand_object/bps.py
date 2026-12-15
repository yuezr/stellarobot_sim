# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Basis Point Set (BPS) shape descriptor -- POISE's geometry conditioning.

A fixed set of query points is shared by every object, expressed in that object's
**canonical frame**; each entry of the descriptor is the normalized distance from
one query point to the nearest object surface. The resulting ordered vector
``z_O`` has the same dimension and spatial structure across objects, so one actor
can be trained jointly over several geometries with **no categorical identity
input** -- it has to read the geometry to know what it is holding.

Two decisions here are load-bearing and easy to "clean up" wrongly later.

**The canonical frame is the collision geom's local frame, not the body's.**
``nailong``'s collision geom is rotated ~90 deg relative to its body and offset
~1 mm (every other family is exactly at the origin). A descriptor computed in the
body frame would describe a nailong resting on a different face: wrong, plausible
and invisible. Meshes are therefore read from the compiled ``mesh_vert`` -- the
exact vertices GJK collides (``mujoco_warp/_src/collision_gjk.py:136+``) -- so the
descriptor describes the geometry that is actually being simulated, with no
reimplementation of MuJoCo's mesh transform to drift.

**Entries are divided by a FIXED global radius, so size stays encoded.**
``z_i = |d_i| / R_BPS``, never by the object's own extent. The paper has one actor
serving nine shape-size combinations with no identity input, while its domain
randomization varies object scale only over U[0.975, 1.025] (+/-, 2.5%). If the
descriptor were normalized per-object, the nine combinations would collapse to
three and nothing else in the observation could recover the size -- the 2.5% DR
cannot account for the millimetre-to-centimetre spread between families. So
``z_O`` must make size readable, which requires the fixed denominator.

This does **not** conflict with ``obs_normalization``: that is a *statistical*
whitening applied afterwards to equalize channel scale, exactly as ``body_pos_rel``
is scaled by 5.0 before whitening. Here is a *geometric* normalization that
encodes size. Two normalizations, two jobs.

Distances are **unsigned** on both paths. With ``R_BPS`` = 0.06 m some query
points fall inside the larger shapes, and mixing signed (primitives) with unsigned
(meshes) would be an inconsistency the actor cannot see but the normalizer would.
"""

from __future__ import annotations

import math

import numpy as np
import torch

BPS_DIM: int = 64
"""Descriptor length. Fixed at 64 by the paper (Sec V-A); the ONNX input layout
depends on it, so changing it invalidates every exported policy."""

R_BPS: float = 0.06
"""Query-sphere radius in metres, a **fixed global constant** (see the module
docstring). Large enough to enclose the largest training family's half-diagonal
without saturating channels, small enough that the descriptor varies over the
surface it describes."""

_GOLDEN = (1.0 + math.sqrt(5.0)) / 2.0


def fibonacci_sphere(n: int = BPS_DIM, radius: float = R_BPS) -> np.ndarray:
  """``(n, 3)`` near-uniform points on a sphere, in closed form and without RNG.

  Deterministic by construction: the index -> channel map is a fixed, documented
  contract, so an exported ONNX policy's input layout needs no sidecar.
  """
  i = np.arange(n, dtype=np.float64)
  z = 1.0 - 2.0 * (i + 0.5) / n
  r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
  theta = 2.0 * math.pi * i / _GOLDEN
  return radius * np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=-1)


_QUERY_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def query_points(device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
  """``(64, 3)`` query points on ``device``, cached per (device, dtype)."""
  key = (str(device), str(dtype))
  cached = _QUERY_CACHE.get(key)
  if cached is None:
    cached = torch.from_numpy(fibonacci_sphere()).to(device=device, dtype=dtype)
    _QUERY_CACHE[key] = cached
  return cached


def primitive_bps(
  geom_size: torch.Tensor,
  collision_kind: str,
  points: torch.Tensor,
) -> torch.Tensor:
  """Unsigned BPS for a native primitive, from its **live** ``geom_size``.

  Computed analytically per env rather than read from a table, so the descriptor
  stays truthful under per-env size randomization: the actor sees the geometry it
  is actually holding, not the nominal one. Cost is ~10 flops x 64 points.

  Args:
    geom_size: ``(..., 3)`` the geom's MuJoCo size vector (box: half-extents;
      cylinder: ``[radius, half_length, _]``).
    collision_kind: ``"box"`` or ``"cylinder"``.
    points: ``(64, 3)`` query points in the geom's local frame.

  Returns:
    ``(..., P)`` unsigned normalized distances, ``P = points.shape[0]`` -- which
    is ``BPS_DIM`` for the canonical set, but the function does not assume it
    (a caller may probe a different point set, e.g. to check a single direction).
  """
  size = geom_size
  while size.dim() < 2:
    size = size.unsqueeze(0)
  lead = size.shape[:-1]
  p = points.reshape((1,) * len(lead) + points.shape)  # (..., 64, 3)

  if collision_kind == "box":
    half = size[..., None, :]  # (..., 1, 3)
    q = p.abs() - half
    outside = q.clamp(min=0.0).norm(dim=-1)
    inside = q.max(dim=-1).values.clamp(max=0.0)
    dist = outside + inside
  elif collision_kind == "cylinder":
    # MuJoCo cylinder: size = [radius, half_length], symmetry axis = local +Z.
    radius = size[..., 0][..., None, None]  # (..., 1, 1)
    half_len = size[..., 1][..., None, None]
    d_radial = p[..., :2].norm(dim=-1) - radius.squeeze(-1)
    d_axial = p[..., 2].abs() - half_len.squeeze(-1)
    outside = (
      d_radial.clamp(min=0.0) ** 2 + d_axial.clamp(min=0.0) ** 2
    ).sqrt()
    # Inside term is min(max(d_radial, d_axial), 0), NOT min(d_radial, d_axial):
    # taking the plain minimum makes a point sitting exactly on the lateral
    # surface come out at one radius deep, because its axial coordinate is
    # negative while its radial one is zero.
    inside = torch.maximum(d_radial, d_axial).clamp(max=0.0)
    dist = outside + inside
  else:
    raise ValueError(
      f"no analytic BPS for collision_kind={collision_kind!r}; "
      f"mesh families use the frozen table (scripts/gen_bps_table.py)"
    )

  return dist.abs().reshape(lead + (points.shape[0],)) / R_BPS


def _closest_points_on_triangles(
  points: np.ndarray, triangles: np.ndarray
) -> np.ndarray:
  """Closest point on each triangle to each query point.

  Vectorized branch-free form of the standard barycentric-region algorithm
  (Ericson, *Real-Time Collision Detection*, sec. 5.1.5): the seven Voronoi
  regions of a triangle are computed as masks and combined with ``np.where``,
  most-specific last.

  **Offline reference implementation.** The task needs the same quantity on the
  training path and cannot use this one: NumPy, and ``(P, T, 3)`` at once. Its
  torch sibling is ``goal_sampling._nearest_base_point``, written in the
  branch-free "min over the four candidates" style of the distance-only query it
  sits beside, and the two are held together by
  ``test_goal_sampling_contract.TestTheNearestBasePoint``'s
  ``test_returns_a_point_at_that_distance``, which compares distances and not
  coordinates (the nearest point is not unique on a tie, and the two
  implementations resolve ties by different rules).

  Args:
    points: ``(P, 3)``.
    triangles: ``(T, 3, 3)``.

  Returns:
    ``(P, T, 3)`` closest points.
  """
  p = points[:, None, :]
  a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
  ab, ac = (b - a)[None], (c - a)[None]

  ap, bp, cp = p - a[None], p - b[None], p - c[None]
  d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
  d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
  d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)

  va = d3 * d6 - d5 * d4
  vb = d5 * d2 - d1 * d6
  vc = d1 * d4 - d3 * d2

  # Interior: barycentric combination. Guarded against a degenerate triangle.
  denom = va + vb + vc
  safe = np.where(np.abs(denom) > 0.0, denom, 1.0)
  interior = a[None] + ab * (vb / safe)[..., None] + ac * (vc / safe)[..., None]
  result = np.where((np.abs(denom) > 0.0)[..., None], interior, a[None])

  # Edges AB, AC, BC -- each replaces the interior value where its mask holds.
  t_ab = np.where(d1 != d3, d1 / np.where(d1 != d3, d1 - d3, 1.0), 0.0)
  result = np.where(
    ((vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0))[..., None],
    a[None] + ab * t_ab[..., None],
    result,
  )
  t_ac = np.where(d2 != d6, d2 / np.where(d2 != d6, d2 - d6, 1.0), 0.0)
  result = np.where(
    ((vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0))[..., None],
    a[None] + ac * t_ac[..., None],
    result,
  )
  bc_denom = (d4 - d3) + (d5 - d6)
  t_bc = np.where(
    bc_denom != 0.0, (d4 - d3) / np.where(bc_denom != 0.0, bc_denom, 1.0), 0.0
  )
  result = np.where(
    ((va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0))[..., None],
    b[None] + (c - b)[None] * t_bc[..., None],
    result,
  )

  # Vertices, which win over every edge region.
  result = np.where(((d1 <= 0.0) & (d2 <= 0.0))[..., None], a[None], result)
  result = np.where(((d3 >= 0.0) & (d4 <= d3))[..., None], b[None], result)
  result = np.where(((d6 >= 0.0) & (d5 <= d6))[..., None], c[None], result)
  return result


def mesh_bps_from_vertices(
  vertices: np.ndarray,
  faces: np.ndarray,
  points: np.ndarray | None = None,
  face_chunk: int = 2048,
) -> np.ndarray:
  """``(64,)`` unsigned BPS for a mesh, from **compiled** vertex/face arrays.

  Offline only (``scripts/gen_bps_table.py``): keeps mesh math off the training
  path, makes the table bit-reproducible across machines, and follows the repo's
  existing "cache the heavy mesh work offline" pattern (``nailong_cfg``).

  Deliberately no trimesh: its ``proximity.closest_point`` pulls in ``rtree``
  (not installed in the deploy env), and the distance itself is a few lines of
  numpy. Fewer moving parts on the path that defines a committed artifact.

  Args:
    vertices: ``(V, 3)`` in the **geom-local** frame.
    faces: ``(F, 3)`` vertex indices.
    points: ``(64, 3)`` query points; defaults to the canonical set.
    face_chunk: faces per batch, bounding the ``(64, chunk, 3)`` temporaries.
  """
  pts = fibonacci_sphere() if points is None else np.asarray(points, dtype=np.float64)
  verts = np.asarray(vertices, dtype=np.float64)
  tri = verts[np.asarray(faces, dtype=np.int64)]

  best = np.full(pts.shape[0], np.inf)
  for start in range(0, tri.shape[0], face_chunk):
    chunk = tri[start : start + face_chunk]
    closest = _closest_points_on_triangles(pts, chunk)  # (P, chunk, 3)
    best = np.minimum(best, np.linalg.norm(closest - pts[:, None, :], axis=-1).min(1))
  return best / R_BPS


def dead_channel_report(table: np.ndarray, tol: float = 1e-6) -> list[int]:
  """Indices of descriptor channels with no variance across families.

  A channel constant across the batch whitens to **exactly 0** under
  ``EmpiricalNormalization`` (eps=1e-2 floors the denominator, so near-constant
  channels are amplified ~100x at worst -- the risk is a *dead input*, not
  instability). A dead channel means ``R_BPS`` is too large for the family set or
  two families are geometrically near-identical: a design bug worth failing on
  rather than papering over by dropping channels.
  """
  if table.ndim != 2:
    raise ValueError(f"expected a (K, {BPS_DIM}) table, got shape {table.shape}")
  return [i for i in range(table.shape[1]) if float(table[:, i].std()) <= tol]
