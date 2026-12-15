"""CPU-only GaiaPro/MuJoCo check for Lightning geometry-only candidates.

This is a geometric diagnostic, not a force-closure or training-cache validator.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from adapter import FINGERTIP_LINKS, JOINT_NAMES
from mjlab.scene import Scene, SceneCfg
from scipy.spatial.transform import Rotation
from stella_reorientation.assets.objects.inhand_object.hexagonal_prism_cfg import (
    PRISM_ACROSS_FLATS_M,
    PRISM_HEIGHT_M,
    get_hexagonal_prism_cfg,
)
from stella_reorientation.assets.robots import get_gaiapro_hand_cfg
from stella_reorientation.tasks.pose_reach.scripts.prism_grasp_scene import (
    PRISM_GRASP_ROBOT_INIT_STATE,
)


def build_model():
    cfg = SceneCfg(num_envs=1, env_spacing=2.0)
    cfg.entities = {"robot": get_gaiapro_hand_cfg(), "object": get_hexagonal_prism_cfg()}
    cfg.entities["robot"].init_state = PRISM_GRASP_ROBOT_INIT_STATE
    return Scene(cfg, device="cpu").compile()


def _array(row: dict, key: str, shape: tuple[int, ...]) -> np.ndarray:
    result = np.asarray(row[key], dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{key} must have finite shape {shape}")
    return result


def _prism_surface_distance(points_local: np.ndarray) -> np.ndarray:
    """Euclidean point-to-surface distance for the asset's centred regular hexagon."""
    angles = np.arange(6) * (math.pi / 3)
    radius = PRISM_ACROSS_FLATS_M / math.sqrt(3)
    vertices = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    start = vertices
    edges = np.roll(vertices, -1, axis=0) - start
    offsets = points_local[:, None, :2] - start[None, :, :]
    t = np.clip(np.sum(offsets * edges[None, :, :], axis=2) / np.sum(edges**2, axis=1), 0.0, 1.0)
    nearest = start[None, :, :] + t[:, :, None] * edges[None, :, :]
    edge_distance = np.linalg.norm(points_local[:, None, :2] - nearest, axis=2).min(axis=1)
    cross = edges[None, :, 0] * offsets[:, :, 1] - edges[None, :, 1] * offsets[:, :, 0]
    inside_xy = (cross >= -1e-12).all(axis=1)
    cap_clearance = PRISM_HEIGHT_M / 2 - np.abs(points_local[:, 2])
    inside_z = cap_clearance >= 0
    return np.where(
        inside_xy & inside_z,
        np.minimum(edge_distance, cap_clearance),
        np.hypot(np.where(inside_xy, 0.0, edge_distance), np.maximum(-cap_clearance, 0.0)),
    )


def _mesh_hull_triangles(model, geom_id: int) -> np.ndarray:
    """Return a mesh geom's compiled convex-collision hull triangles locally."""
    if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError(f"Fingertip collision geom {geom_id} is not a mesh")
    mesh_id = int(model.geom_dataid[geom_id])
    if mesh_id < 0:
        raise ValueError(f"Fingertip collision geom {geom_id} has no mesh data")
    graph_adr = int(model.mesh_graphadr[mesh_id])
    if graph_adr < 0:
        raise ValueError(f"Fingertip collision mesh {mesh_id} has no compiled convex hull")

    graph = model.mesh_graph
    if graph_adr + 2 > len(graph):
        raise ValueError(f"Fingertip collision mesh {mesh_id} has invalid convex-hull data")
    num_vertices, num_faces = (int(value) for value in graph[graph_adr : graph_adr + 2])
    # The graph ends with 3 vertex IDs per triangulated hull face.
    face_adr = graph_adr + 2 + 3 * num_vertices + 3 * num_faces
    face_end = face_adr + 3 * num_faces
    if num_vertices < 4 or num_faces < 4 or face_end > len(graph):
        raise ValueError(f"Fingertip collision mesh {mesh_id} has invalid convex-hull data")

    vertex_adr = int(model.mesh_vertadr[mesh_id])
    vertex_count = int(model.mesh_vertnum[mesh_id])
    vertices = np.asarray(model.mesh_vert[vertex_adr : vertex_adr + vertex_count], dtype=np.float64)
    face_indices = np.asarray(graph[face_adr:face_end], dtype=np.int64).reshape(-1, 3)
    if (
        vertices.shape != (vertex_count, 3)
        or not np.isfinite(vertices).all()
        or face_indices.min() < 0
        or face_indices.max() >= vertex_count
    ):
        raise ValueError(f"Fingertip collision mesh {mesh_id} has invalid vertices or hull faces")
    triangles = vertices[face_indices]
    if not np.isfinite(triangles).all():
        raise ValueError(f"Fingertip collision mesh {mesh_id} has non-finite hull triangles")
    return triangles


def _point_triangle_surface_distance(point_local: np.ndarray, triangles: np.ndarray) -> float:
    """Return exact Euclidean distance from one point to a triangle surface."""
    point = np.asarray(point_local, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all() or triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
        raise ValueError("Expected a finite 3D point and a non-empty array of triangles")
    if not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError("Expected a finite 3D point and a non-empty array of triangles")

    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    normal_sq = np.einsum("ij,ij->i", normal, normal)
    point_from_a = point - a
    signed_numerator = np.einsum("ij,ij->i", point_from_a, normal)
    valid_plane = normal_sq > np.finfo(np.float64).eps
    projected = np.zeros_like(point_from_a)
    projected[valid_plane] = (
        point_from_a[valid_plane] - signed_numerator[valid_plane, None] / normal_sq[valid_plane, None] * normal[valid_plane]
    )
    d00 = np.einsum("ij,ij->i", ab, ab)
    d01 = np.einsum("ij,ij->i", ab, ac)
    d11 = np.einsum("ij,ij->i", ac, ac)
    d20 = np.einsum("ij,ij->i", projected, ab)
    d21 = np.einsum("ij,ij->i", projected, ac)
    denominator = d00 * d11 - d01**2
    valid_barycentric = valid_plane & (denominator > np.finfo(np.float64).eps)
    v = np.zeros_like(denominator)
    w = np.zeros_like(denominator)
    v[valid_barycentric] = (
        d11[valid_barycentric] * d20[valid_barycentric] - d01[valid_barycentric] * d21[valid_barycentric]
    ) / denominator[valid_barycentric]
    w[valid_barycentric] = (
        d00[valid_barycentric] * d21[valid_barycentric] - d01[valid_barycentric] * d20[valid_barycentric]
    ) / denominator[valid_barycentric]
    inside = valid_barycentric & (v >= 0) & (w >= 0) & (v + w <= 1)
    best_distance_sq = np.full(len(triangles), np.inf)
    best_distance_sq[inside] = signed_numerator[inside] ** 2 / normal_sq[inside]

    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        edge_sq = np.einsum("ij,ij->i", edge, edge)
        t = np.zeros_like(edge_sq)
        nonzero = edge_sq > np.finfo(np.float64).eps
        t[nonzero] = np.clip(
            np.einsum("ij,ij->i", point - start[nonzero], edge[nonzero]) / edge_sq[nonzero],
            0.0,
            1.0,
        )
        closest = start + t[:, None] * edge
        edge_distance_sq = np.einsum("ij,ij->i", point - closest, point - closest)
        best_distance_sq = np.minimum(best_distance_sq, edge_distance_sq)
    return float(np.sqrt(max(float(best_distance_sq.min()), 0.0)))


def _point_to_geom_surface_distance(model, data, geom_id: int, point_world: np.ndarray) -> float:
    """Measure to the compiled MuJoCo collision hull, not a link-frame proxy."""
    triangles = _mesh_hull_triangles(model, geom_id)
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    point_local = rotation.T @ (np.asarray(point_world, dtype=np.float64) - data.geom_xpos[geom_id])
    return _point_triangle_surface_distance(point_local, triangles)


def measure_candidate(
    model,
    row: dict,
    *,
    max_contact_error_m: float,
    max_penetration_m: float,
    max_target_surface_gap_m: float = 0.002,
    max_fingertip_surface_distance_m: float = 0.002,
) -> dict:
    """Forward at reset (no time step), compare paired hand/object contact points."""
    if (
        not np.isfinite(
            [
                max_contact_error_m,
                max_penetration_m,
                max_target_surface_gap_m,
                max_fingertip_surface_distance_m,
            ]
        ).all()
        or min(
            max_contact_error_m,
            max_penetration_m,
            max_target_surface_gap_m,
            max_fingertip_surface_distance_m,
        )
        < 0
    ):
        raise ValueError("Geometry thresholds must be finite and nonnegative")
    if row.get("stage") != "geometric_candidate_only" or row.get("object_id") != "hexagonal_prism_40x50":
        raise ValueError("Expected Lightning geometry-only hexagonal-prism candidate")
    if row.get("joint_names") != list(JOINT_NAMES):
        raise ValueError("joint_names do not match GaiaPro simulation order")
    names = row.get("contact_link_names")
    if not isinstance(names, list) or not names or any(name not in FINGERTIP_LINKS for name in names):
        raise ValueError("contact_link_names must identify enabled GaiaPro fingertips")
    k = len(names)
    q = _array(row, "q_rad", (len(JOINT_NAMES),))
    pos = _array(row, "object_pos_m", (3,))
    quat = _array(row, "object_quat_wxyz", (4,))
    if not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-3):
        raise ValueError("object_quat_wxyz must be normalized")
    targets = _array(row, "contact_target_pos_base_m", (k, 3))
    points = _array(row, "contact_pos_link_m", (k, 3))
    normals_base = _array(row, "contact_target_normal_base", (k, 3))
    normals_link = _array(row, "contact_normal_link", (k, 3))

    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[0]
    for name, angle in zip(JOINT_NAMES, q, strict=True):
        joint = model.joint(f"robot/{name}")
        if angle < joint.range[0] - 1e-6 or angle > joint.range[1] + 1e-6:
            raise ValueError(f"q_rad outside joint limit: {name}")
        data.qpos[int(joint.qposadr[0])] = angle
    object_qadr = int(model.joint("object/object_freejoint").qposadr[0])
    data.qpos[object_qadr : object_qadr + 3] = pos
    data.qpos[object_qadr + 3 : object_qadr + 7] = quat
    mujoco.mj_forward(model, data)

    # The URDF right_base_link is the MJCF right_palm_link; verify against the
    # same nominal root pose used by the exporter before using its coordinates.
    palm = model.body("robot/right_palm_link").id
    expected_rot = Rotation.from_quat(np.asarray(PRISM_GRASP_ROBOT_INIT_STATE.rot)[[1, 2, 3, 0]]).as_matrix()
    base_rot = data.xmat[palm].reshape(3, 3)
    base_pos = data.xpos[palm]
    if not np.allclose(base_pos, PRISM_GRASP_ROBOT_INIT_STATE.pos, atol=1e-6) or not np.allclose(
        base_rot, expected_rot, atol=1e-6
    ):
        raise ValueError("MuJoCo palm and exported world-from-base frame disagree")

    target_world = targets @ base_rot.T + base_pos
    object_rot = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    target_local = (target_world - pos) @ object_rot
    surface_distances = _prism_surface_distance(target_local)
    hand_world = np.empty_like(target_world)
    normal_dots = []
    fingertip_surface_checks = []
    for i, name in enumerate(names):
        body = model.body(f"robot/{name}").id
        link_rot = data.xmat[body].reshape(3, 3)
        hand_world[i] = data.xpos[body] + link_rot @ points[i]
        normal_dots.append(float(np.dot(link_rot @ normals_link[i], base_rot @ normals_base[i])))
        collision_geoms = [
            geom_id
            for geom_id in range(model.ngeom)
            if model.geom_bodyid[geom_id] == body and (model.geom(geom_id).name or "").endswith("_col")
        ]
        if len(collision_geoms) != 1:
            raise ValueError(f"Expected exactly one fingertip collision geom for {name}; found {len(collision_geoms)}")
        geom_id = collision_geoms[0]
        distance = _point_to_geom_surface_distance(model, data, geom_id, hand_world[i])
        fingertip_surface_checks.append(
            {
                "contact_index": i,
                "contact_link_name": name,
                "collision_geom_name": model.geom(geom_id).name,
                "distance_m": distance,
                "threshold_m": float(max_fingertip_surface_distance_m),
                "within_threshold": bool(distance <= max_fingertip_surface_distance_m),
            }
        )
    errors = np.linalg.norm(hand_world - target_world, axis=1)

    object_geom = model.geom("object/hexagonal_prism").id
    hand_geoms = {
        i for i in range(model.ngeom) if model.geom(i).name.startswith("robot/") and model.geom(i).name.endswith("_col")
    }
    distances = [
        float(contact.dist)
        for contact in data.contact[: data.ncon]
        if object_geom in (contact.geom1, contact.geom2)
        and (contact.geom1 in hand_geoms or contact.geom2 in hand_geoms)
    ]
    penetration = max((max(0.0, -distance) for distance in distances), default=0.0)
    return {
        "stage": "geometry_checked_only",
        "max_contact_error_m": float(errors.max()),
        "contact_error_m": errors.tolist(),
        "max_target_surface_gap_m": float(surface_distances.max()),
        "target_surface_gap_m": surface_distances.tolist(),
        "contact_normal_dots": normal_dots,
        "fingertip_surface_checks": fingertip_surface_checks,
        "max_fingertip_surface_distance_m": max(check["distance_m"] for check in fingertip_surface_checks),
        "max_fingertip_surface_distance_threshold_m": float(max_fingertip_surface_distance_m),
        "hand_object_contact_count": len(distances),
        "max_initial_penetration_m": penetration,
        # This checks object-surface/paired-FK alignment and initial penetration,
        # not actual fingertip contact, retention, or force closure.
        "pass": bool(
            errors.max() <= max_contact_error_m
            and surface_distances.max() <= max_target_surface_gap_m
            and all(check["within_threshold"] for check in fingertip_surface_checks)
            and penetration <= max_penetration_m
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Diagnostic JSONL, not training cache")
    parser.add_argument("--max-contact-error-m", type=float, default=0.002)
    parser.add_argument("--max-penetration-m", type=float, default=0.0002)
    parser.add_argument("--max-target-surface-gap-m", type=float, default=0.002)
    parser.add_argument("--max-fingertip-surface-distance-m", type=float, default=0.002)
    args = parser.parse_args()
    if (
        not np.isfinite(
            [
                args.max_contact_error_m,
                args.max_penetration_m,
                args.max_target_surface_gap_m,
                args.max_fingertip_surface_distance_m,
            ]
        ).all()
        or min(
            args.max_contact_error_m,
            args.max_penetration_m,
            args.max_target_surface_gap_m,
            args.max_fingertip_surface_distance_m,
        )
        < 0
    ):
        parser.error("thresholds must be finite and nonnegative")
    model = build_model()
    rows = [json.loads(line) for line in args.candidates.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        parser.error("candidate JSONL is empty")
    results = [
        measure_candidate(
            model,
            row,
            max_contact_error_m=args.max_contact_error_m,
            max_penetration_m=args.max_penetration_m,
            max_target_surface_gap_m=args.max_target_surface_gap_m,
            max_fingertip_surface_distance_m=args.max_fingertip_surface_distance_m,
        )
        for row in rows
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for index, result in enumerate(results):
            stream.write(json.dumps({"row": index, **result}, allow_nan=False) + "\n")
    passed = sum(result["pass"] for result in results)
    print(f"Geometry checked: {passed}/{len(rows)} pass; diagnostics: {args.output}")
    if passed != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
