"""CPU-only pair audit of GaiaPro visual STL surfaces and collision proxies.

The visible-mesh result is a triangle-surface comparison of the meshes loaded
from the MJCF. Collision results are reported separately from MuJoCo's compiled
convex proxies; those proxies are runtime shapes, not visual-mesh ground truth.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass

import mujoco
import numpy as np

with redirect_stdout(sys.stderr):
  from audit_collision_geometry import (
    _pair_filter_reason,
    _pair_rule,
    _pose_profiles,
    _section_geometries,
    _world_triangles,
  )
  from validate_geometry import build_model

_ROBOT_PREFIX = "robot/"
_INTERSECTION_TOLERANCE_M = 1e-9
_DEFAULT_LEAF_TRIANGLES = 8


@dataclass(slots=True)
class _BVHNode:
  lower: np.ndarray
  upper: np.ndarray
  indices: np.ndarray | None = None
  left: _BVHNode | None = None
  right: _BVHNode | None = None


def _build_bvh(triangles: np.ndarray, indices: np.ndarray | None = None) -> _BVHNode:
  if indices is None:
    indices = np.arange(len(triangles), dtype=np.int64)
  selected = triangles[indices]
  lower = selected.min(axis=(0, 1))
  upper = selected.max(axis=(0, 1))
  if len(indices) <= _DEFAULT_LEAF_TRIANGLES:
    return _BVHNode(lower, upper, indices=indices)

  centers = selected.mean(axis=1)
  axis = int(np.argmax(np.ptp(centers, axis=0)))
  order = np.argsort(centers[:, axis], kind="mergesort")
  midpoint = len(order) // 2
  if midpoint == 0 or midpoint == len(order):
    return _BVHNode(lower, upper, indices=indices)
  return _BVHNode(
    lower,
    upper,
    left=_build_bvh(triangles, indices[order[:midpoint]]),
    right=_build_bvh(triangles, indices[order[midpoint:]]),
  )


def _aabb_distance_squared(first: _BVHNode, second: _BVHNode) -> float:
  gap = np.maximum(
    np.maximum(first.lower - second.upper, second.lower - first.upper), 0.0
  )
  return float(np.dot(gap, gap))


def _point_triangle_closest(point: np.ndarray, triangle: np.ndarray) -> np.ndarray:
  """Closest point on one non-degenerate triangle, using Voronoi regions."""
  a, b, c = triangle
  ab, ac, ap = b - a, c - a, point - a
  d1, d2 = float(ab @ ap), float(ac @ ap)
  if d1 <= 0.0 and d2 <= 0.0:
    return a

  bp = point - b
  d3, d4 = float(ab @ bp), float(ac @ bp)
  if d3 >= 0.0 and d4 <= d3:
    return b

  vc = d1 * d4 - d3 * d2
  if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
    return a + (d1 / (d1 - d3)) * ab

  cp = point - c
  d5, d6 = float(ab @ cp), float(ac @ cp)
  if d6 >= 0.0 and d5 <= d6:
    return c

  vb = d5 * d2 - d1 * d6
  if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
    return a + (d2 / (d2 - d6)) * ac

  va = d3 * d6 - d5 * d4
  if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
    return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)

  denominator = va + vb + vc
  if abs(denominator) <= np.finfo(np.float64).tiny:
    # Degenerate input is not expected for compiled visual meshes. Keep the
    # distance query defined by falling back to the three triangle edges.
    candidates = []
    for start, end in ((a, b), (b, c), (c, a)):
      edge = end - start
      length_squared = float(edge @ edge)
      amount = (
        0.0
        if length_squared == 0.0
        else float(np.clip((point - start) @ edge / length_squared, 0.0, 1.0))
      )
      candidates.append(start + amount * edge)
    return min(
      candidates, key=lambda candidate: float((point - candidate) @ (point - candidate))
    )
  inverse = 1.0 / denominator
  v, w = vb * inverse, vc * inverse
  return a + ab * v + ac * w


def _segment_segment_closest(
  p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Closest points between two finite segments, including zero-length edges."""
  first, second = p1 - p0, q1 - q0
  first_sq, second_sq = float(first @ first), float(second @ second)
  relative = p0 - q0
  if first_sq <= 1e-30 and second_sq <= 1e-30:
    return p0, q0
  if first_sq <= 1e-30:
    t = float(np.clip((second @ relative) / second_sq, 0.0, 1.0))
    return p0, q0 + t * second
  if second_sq <= 1e-30:
    s = float(np.clip(-(first @ relative) / first_sq, 0.0, 1.0))
    return p0 + s * first, q0

  cross = float(first @ second)
  first_offset, second_offset = float(first @ relative), float(second @ relative)
  denominator = first_sq * second_sq - cross * cross
  s = (
    0.0
    if denominator <= 1e-30
    else float(
      np.clip(
        (cross * second_offset - first_offset * second_sq) / denominator, 0.0, 1.0
      )
    )
  )
  t = (cross * s + second_offset) / second_sq
  if t < 0.0:
    t = 0.0
    s = float(np.clip(-first_offset / first_sq, 0.0, 1.0))
  elif t > 1.0:
    t = 1.0
    s = float(np.clip((cross - first_offset) / first_sq, 0.0, 1.0))
  return p0 + s * first, q0 + t * second


def _triangles_intersect(
  first: np.ndarray, second: np.ndarray, tolerance_m: float
) -> bool:
  """Triangle SAT, with face/edge axes needed for coplanar triangles."""
  first_edges = (first[1] - first[0], first[2] - first[1], first[0] - first[2])
  second_edges = (second[1] - second[0], second[2] - second[1], second[0] - second[2])
  first_normal = np.cross(first_edges[0], first[1] - first[2])
  second_normal = np.cross(second_edges[0], second[1] - second[2])
  axes = [first_normal, second_normal]
  axes.extend(np.cross(a, b) for a in first_edges for b in second_edges)
  axes.extend(np.cross(first_normal, edge) for edge in second_edges)
  axes.extend(np.cross(second_normal, edge) for edge in first_edges)

  for axis in axes:
    axis_length = float(np.linalg.norm(axis))
    if axis_length <= 1e-15:
      continue
    first_projection = first @ axis
    second_projection = second @ axis
    allowance = tolerance_m * axis_length
    if (
      first_projection.max() < second_projection.min() - allowance
      or second_projection.max() < first_projection.min() - allowance
    ):
      return False
  return True


def _triangle_pair_distance_squared(
  first: np.ndarray,
  second: np.ndarray,
  tolerance_m: float = _INTERSECTION_TOLERANCE_M,
) -> tuple[float, np.ndarray | None, np.ndarray | None, bool]:
  """Return triangle-surface distance and closest witnesses when separated."""
  if _triangles_intersect(first, second, tolerance_m):
    if _triangles_intersect(first, second, 0.0):
      # SAT establishes overlap but does not compute a point on the
      # intersection. Do not fabricate a contact location from the centroids.
      return 0.0, None, None, True

  best_squared = float("inf")
  best_first = first[0]
  best_second = second[0]
  for point in first:
    closest = _point_triangle_closest(point, second)
    distance_squared = float((point - closest) @ (point - closest))
    if distance_squared < best_squared:
      best_squared, best_first, best_second = distance_squared, point, closest
  for point in second:
    closest = _point_triangle_closest(point, first)
    distance_squared = float((point - closest) @ (point - closest))
    if distance_squared < best_squared:
      best_squared, best_first, best_second = distance_squared, closest, point
  for first_start, first_end in zip(first, np.roll(first, -1, axis=0), strict=True):
    for second_start, second_end in zip(
      second, np.roll(second, -1, axis=0), strict=True
    ):
      first_point, second_point = _segment_segment_closest(
        first_start, first_end, second_start, second_end
      )
      distance_squared = float(
        (first_point - second_point) @ (first_point - second_point)
      )
      if distance_squared < best_squared:
        best_squared, best_first, best_second = (
          distance_squared,
          first_point,
          second_point,
        )
  return best_squared, best_first, best_second, False


def _mesh_surface_relation(
  first_triangles: np.ndarray,
  second_triangles: np.ndarray,
  *,
  tolerance_m: float = _INTERSECTION_TOLERANCE_M,
) -> dict:
  """BVH-accelerated closest distance between two triangulated surfaces."""
  for name, triangles in (("first", first_triangles), ("second", second_triangles)):
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
      raise ValueError(f"{name} mesh must be a non-empty (n, 3, 3) triangle array")
    if not np.isfinite(triangles).all():
      raise ValueError(f"{name} mesh triangles must be finite")
  if not np.isfinite(tolerance_m) or tolerance_m < 0:
    raise ValueError("tolerance_m must be finite and nonnegative")

  first_root = _build_bvh(first_triangles)
  second_root = _build_bvh(second_triangles)
  queue: list[tuple[float, int, _BVHNode, _BVHNode]] = []
  serial = itertools.count()
  heapq.heappush(
    queue,
    (
      _aabb_distance_squared(first_root, second_root),
      next(serial),
      first_root,
      second_root,
    ),
  )
  best_squared = float("inf")
  best_first = best_second = np.zeros(3, dtype=np.float64)
  best_triangles = (-1, -1)
  witnesses_available = True
  tested_leaf_triangle_pairs = 0
  intersection_found = False

  # A triangle intersection proves the minimum surface distance is zero. Do
  # not keep visiting the many overlapping BVH branches after that witness.
  while queue and not intersection_found:
    lower_bound, _, first_node, second_node = heapq.heappop(queue)
    if lower_bound > best_squared:
      break
    if first_node.indices is not None and second_node.indices is not None:
      for first_index in first_node.indices:
        for second_index in second_node.indices:
          tested_leaf_triangle_pairs += 1
          distance_squared, witness_first, witness_second, intersects = (
            _triangle_pair_distance_squared(
              first_triangles[int(first_index)],
              second_triangles[int(second_index)],
              tolerance_m,
            )
          )
          if distance_squared < best_squared:
            best_squared = distance_squared
            best_first, best_second = witness_first, witness_second
            best_triangles = (int(first_index), int(second_index))
          if intersects:
            intersection_found = True
            best_squared = 0.0
            witnesses_available = False
            best_triangles = (int(first_index), int(second_index))
            break
        if intersection_found:
          break
      if intersection_found:
        break
      continue

    first_is_leaf = first_node.indices is not None
    second_is_leaf = second_node.indices is not None
    if not first_is_leaf and (
      second_is_leaf
      or np.prod(first_node.upper - first_node.lower)
      >= np.prod(second_node.upper - second_node.lower)
    ):
      child_pairs = ((first_node.left, second_node), (first_node.right, second_node))
    else:
      child_pairs = ((first_node, second_node.left), (first_node, second_node.right))
    for child_first, child_second in child_pairs:
      assert child_first is not None and child_second is not None
      child_bound = _aabb_distance_squared(child_first, child_second)
      if child_bound <= best_squared:
        heapq.heappush(queue, (child_bound, next(serial), child_first, child_second))

  relation = (
    "intersecting_or_touching"
    if best_squared <= tolerance_m * tolerance_m
    else "separated"
  )
  return {
    "surface_relation": relation,
    "minimum_surface_distance_m": float(np.sqrt(max(best_squared, 0.0))),
    "intersection_tolerance_m": float(tolerance_m),
    "intersection_found_by_triangle_sat": bool(intersection_found),
    "closest_triangle_indices": list(best_triangles),
    "closest_witness_points_world_m": (
      [best_first.tolist(), best_second.tolist()] if witnesses_available else None
    ),
    "tested_triangle_pairs": tested_leaf_triangle_pairs,
  }


def _focus_body(body_name: str) -> bool:
  local = body_name.removeprefix(_ROBOT_PREFIX)
  if local == "right_palm_link":
    return True
  if local.startswith("right_thumb_link_"):
    return True
  return any(
    local.startswith(f"right_{finger}_link_") and local.rsplit("_", 1)[-1] in {"1", "2"}
    for finger in ("index", "middle", "ring", "little")
  )


def _candidate_section_pairs(
  model, sections: list[dict], limit: int
) -> tuple[list[tuple[dict, dict]], int]:
  excluded = {int(value) for value in model.exclude_signature}
  explicit, focused = [], []
  for first, second in itertools.combinations(sections, 2):
    reason = _pair_filter_reason(
      model, first["collision_geom_id"], second["collision_geom_id"], excluded
    )
    if reason == "explicit_mjcf_exclude":
      explicit.append((first, second))
    elif _focus_body(first["body"]) and _focus_body(second["body"]):
      focused.append((first, second))
  candidates = explicit + focused
  return candidates[:limit], len(candidates)


def _contact_geom_pairs(data) -> set[tuple[int, int]]:
  return {
    tuple(sorted((int(contact.geom1), int(contact.geom2))))
    for contact in data.contact[: data.ncon]
  }


def _case_tags(
  visual_relation: str,
  proxy_contact: bool,
  filter_reason: str | None,
  contact_generated: bool,
) -> list[str]:
  tags = []
  visual_intersects = visual_relation == "intersecting_or_touching"
  if visual_intersects and filter_reason:
    tags.append("visible_surface_intersection_but_filtered")
  if visual_intersects and not contact_generated:
    tags.append("visible_surface_intersection_but_no_contact_generated")
  if visual_relation == "separated" and proxy_contact:
    tags.append("visible_surface_separated_but_convex_proxy_contact")
  return tags


def audit_model(
  model,
  *,
  pose_name: str = "configured_keyframe",
  max_pairs: int = 96,
  intersection_tolerance_m: float = _INTERSECTION_TOLERANCE_M,
) -> dict:
  """Compare focused visible mesh pairs and report their runtime collision rule."""
  if max_pairs < 1:
    raise ValueError("max_pairs must be positive")
  profiles = {row["name"]: row for row in _pose_profiles(model)}
  if pose_name not in profiles:
    raise ValueError(f"Unknown pose {pose_name!r}; choose from {', '.join(profiles)}")

  data = mujoco.MjData(model)
  data.qpos[:] = profiles[pose_name]["qpos"]
  mujoco.mj_forward(model, data)
  sections = _section_geometries(model)
  selected_pairs, candidate_count = _candidate_section_pairs(model, sections, max_pairs)
  excluded = {int(value) for value in model.exclude_signature}
  contacts = _contact_geom_pairs(data)
  pair_rows = []
  for first, second in selected_pairs:
    first_visual_id, second_visual_id = (
      first["visual_geom_id"],
      second["visual_geom_id"],
    )
    first_collision_id, second_collision_id = (
      first["collision_geom_id"],
      second["collision_geom_id"],
    )
    first_visual = _world_triangles(
      data, first_visual_id, first["visual_triangles_local"]
    )
    second_visual = _world_triangles(
      data, second_visual_id, second["visual_triangles_local"]
    )
    visual = _mesh_surface_relation(
      first_visual,
      second_visual,
      tolerance_m=intersection_tolerance_m,
    )

    fromto = np.zeros(6, dtype=np.float64)
    proxy_distance = float(
      mujoco.mj_geomDistance(
        model,
        data,
        first_collision_id,
        second_collision_id,
        1.0,
        fromto,
      )
    )
    proxy_margin = float(
      model.geom_margin[first_collision_id] + model.geom_margin[second_collision_id]
    )
    proxy_contact = proxy_distance <= proxy_margin
    collision_key = tuple(sorted((first_collision_id, second_collision_id)))
    contact_generated = collision_key in contacts
    rule = _pair_rule(model, first_collision_id, second_collision_id, excluded)
    pair_rows.append(
      {
        "bodies": [first["body"], second["body"]],
        "visual_meshes": [first["visual_mesh_name"], second["visual_mesh_name"]],
        "visual_triangle_counts": [
          len(first["visual_triangles_local"]),
          len(second["visual_triangles_local"]),
        ],
        "visual_surface": visual,
        "collision_pair": rule,
        "compiled_convex_proxy": {
          "signed_distance_m": proxy_distance,
          "combined_margin_m": proxy_margin,
          "overlap_or_contact_by_distance": bool(proxy_contact),
          "witness_points_world_m": fromto.reshape(2, 3).tolist(),
          "interpretation": "MuJoCo compiled convex proxy only; not visible STL truth",
        },
        "mujoco_forward_contact_generated": bool(contact_generated),
        "case_tags": _case_tags(
          visual["surface_relation"],
          proxy_contact,
          rule["filter_reason"],
          contact_generated,
        ),
      }
    )

  tag_counts: dict[str, int] = {}
  for row in pair_rows:
    for tag in row["case_tags"]:
      tag_counts[tag] = tag_counts.get(tag, 0) + 1
  return {
    "stage": "gaia_pro_visual_surface_vs_compiled_proxy_pair_audit",
    "pose": pose_name,
    "cpu_only": True,
    "selection": {
      "focus": "all explicit MJCF excludes plus pairs among palm, all thumb links, and index/middle/ring/little links 1-2",
      "candidate_pair_count": candidate_count,
      "reported_pair_count": len(pair_rows),
      "truncated": len(pair_rows) < candidate_count,
    },
    "summary": {
      "mujoco_forward_contact_count_all_geoms": int(data.ncon),
      "case_tag_counts": tag_counts,
    },
    "limitations": [
      "Visible evidence is exact triangle-surface distance/intersection on MuJoCo-compiled visual STL triangles in float64, accelerated by an AABB BVH; it does not classify closed-solid containment.",
      "Distances within intersection_tolerance_m are reported as intersecting_or_touching; numeric tolerance is 1e-9 m by default, plus float64 and source-mesh discretization error.",
      "For an SAT-confirmed triangle intersection, closest_witness_points_world_m is null: the SAT test proves overlap but does not compute a point on the intersection. A tolerance-only near pair retains its measured closest-point witnesses.",
      "MuJoCo compiled convex collision meshes and mj_geomDistance describe the runtime proxy only; proxy overlap/contact is not a claim about visible STL intersection.",
      "mj_forward contacts are a single static pose observation, not integrated dynamics or a grasp-quality result.",
    ],
    "pairs": pair_rows,
  }


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--pose",
    default="configured_keyframe",
    choices=("configured_keyframe", "all_range_min", "all_range_mid", "all_range_max"),
  )
  parser.add_argument("--max-pairs", type=int, default=96)
  parser.add_argument("--intersection-tolerance-mm", type=float, default=1e-6)
  return parser


def main(argv: list[str] | None = None) -> None:
  args = _parser().parse_args(argv)
  if args.intersection_tolerance_mm < 0:
    raise SystemExit("--intersection-tolerance-mm must be nonnegative")
  with redirect_stdout(sys.stderr):
    model = build_model()
  report = audit_model(
    model,
    pose_name=args.pose,
    max_pairs=args.max_pairs,
    intersection_tolerance_m=args.intersection_tolerance_mm / 1000.0,
  )
  print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
  main()
