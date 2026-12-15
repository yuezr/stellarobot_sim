"""CPU-only sampled audit of GaiaPro visible meshes and compiled collision hulls.

This is a repeatable geometry/contact diagnostic, not a physical-accuracy or
grasp-quality certificate. Sampled surface maxima are screening measurements,
not continuum Hausdorff bounds; MuJoCo's compiled convex hull is treated as the
runtime collision shape, not as ground truth for the manufactured hand.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import mujoco
import numpy as np

with redirect_stdout(sys.stderr):
    from adapter import JOINT_NAMES, REPO_ROOT
    from validate_geometry import (
        _mesh_hull_triangles,
        _point_triangle_surface_distance,
        build_model,
    )

_ROBOT_PREFIX = "robot/"
_COLLISION_SUFFIX = "_col"
_OBJECT_GEOM_NAME = "object/hexagonal_prism"
_MJCF_RELATIVE_PATH = "src/stella_reorientation/assets/robots/Gaiapro_Right/gaiapro_right.xml"


def _mesh_name(model, mesh_id: int) -> str:
    return model.mesh(mesh_id).name or f"mesh[{mesh_id}]"


def _visual_triangles(model, geom_id: int) -> np.ndarray:
    """Return the compiled render-mesh triangles, in that mesh's geom frame."""
    if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
        raise ValueError(f"Visual geom {geom_id} is not a mesh")
    mesh_id = int(model.geom_dataid[geom_id])
    if mesh_id < 0:
        raise ValueError(f"Visual geom {geom_id} has no compiled mesh")
    vertex_start = int(model.mesh_vertadr[mesh_id])
    vertex_count = int(model.mesh_vertnum[mesh_id])
    face_start = int(model.mesh_faceadr[mesh_id])
    face_count = int(model.mesh_facenum[mesh_id])
    vertices = np.asarray(model.mesh_vert[vertex_start : vertex_start + vertex_count], dtype=np.float64)
    faces = np.asarray(model.mesh_face[face_start : face_start + face_count], dtype=np.int64)
    if vertex_count < 3 or face_count < 1 or faces.size != 3 * face_count:
        raise ValueError(f"Visual mesh {mesh_id} has invalid compiled triangles")
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= vertex_count:
        raise ValueError(f"Visual mesh {mesh_id} has invalid vertices or face indices")
    return vertices[faces.reshape(-1, 3)]


def _world_triangles(data, geom_id: int, triangles: np.ndarray) -> np.ndarray:
    rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    return triangles @ rotation.T + np.asarray(data.geom_xpos[geom_id], dtype=np.float64)


def _body_frame_points(model, data, body_id: int, geom_id: int, points: np.ndarray) -> np.ndarray:
    geom_rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    world = points @ geom_rotation.T + np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    body_rotation = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(3, 3)
    return (world - np.asarray(data.xpos[body_id], dtype=np.float64)) @ body_rotation


def _sample_surface(
    triangles: np.ndarray, sample_count: int, rng: np.random.Generator
) -> np.ndarray:
    """Area-weighted, uniform-on-triangle samples with deterministic RNG input."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
        raise ValueError("triangles must be a non-empty (n, 3, 3) array")
    if not np.isfinite(triangles).all():
        raise ValueError("triangles must be finite")
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    valid = np.isfinite(areas) & (areas > np.finfo(np.float64).eps)
    if not valid.any():
        raise ValueError("triangles have no non-degenerate surface area")
    valid_triangles = triangles[valid]
    probabilities = areas[valid] / areas[valid].sum()
    selected = rng.choice(len(valid_triangles), size=sample_count, p=probabilities)
    chosen = valid_triangles[selected]
    root_u = np.sqrt(rng.random(sample_count))
    v = rng.random(sample_count)
    return (
        (1.0 - root_u)[:, None] * chosen[:, 0]
        + (root_u * (1.0 - v))[:, None] * chosen[:, 1]
        + (root_u * v)[:, None] * chosen[:, 2]
    )


def _distance_stats(points: np.ndarray, target_triangles: np.ndarray, tolerance_m: float) -> dict:
    distances = np.asarray(
        [_point_triangle_surface_distance(point, target_triangles) for point in points],
        dtype=np.float64,
    )
    return {
        "sample_count": int(len(distances)),
        "target_triangle_count": int(len(target_triangles)),
        "mean_m": float(distances.mean()),
        "p95_m": float(np.percentile(distances, 95)),
        "max_sampled_m": float(distances.max()),
        "fraction_within_tolerance": float(np.mean(distances <= tolerance_m)),
    }


def _bounds(points: np.ndarray) -> dict:
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    return {"min_m": lower.tolist(), "max_m": upper.tolist(), "extent_m": (upper - lower).tolist()}


def _mesh_graph_counts(model, geom_id: int) -> tuple[int, int]:
    mesh_id = int(model.geom_dataid[geom_id])
    graph_adr = int(model.mesh_graphadr[mesh_id])
    if graph_adr < 0 or graph_adr + 2 > len(model.mesh_graph):
        raise ValueError(f"Collision mesh {mesh_id} has no compiled convex-hull graph")
    vertex_count, face_count = (int(value) for value in model.mesh_graph[graph_adr : graph_adr + 2])
    return vertex_count, face_count


def _section_geometries(model) -> list[dict]:
    sections = []
    for body_id in range(model.nbody):
        body_name = model.body(body_id).name or ""
        if not body_name.startswith(_ROBOT_PREFIX):
            continue
        local_name = body_name.removeprefix(_ROBOT_PREFIX)
        if local_name != "right_palm_link" and "_link_" not in local_name:
            continue
        geom_start = int(model.body_geomadr[body_id])
        geom_end = geom_start + int(model.body_geomnum[body_id])
        geom_ids = range(geom_start, geom_end)
        visuals = [g for g in geom_ids if int(model.geom_group[g]) == 1]
        colliders = [
            g for g in range(geom_start, geom_end)
            if (model.geom(g).name or "").endswith(_COLLISION_SUFFIX)
        ]
        if len(visuals) != 1 or len(colliders) != 1:
            raise ValueError(
                f"Expected one group-1 visual and one *_col geom on {body_name}; "
                f"found {len(visuals)} and {len(colliders)}"
            )
        visual_id, collision_id = visuals[0], colliders[0]
        visual_mesh_id = int(model.geom_dataid[visual_id])
        collision_mesh_id = int(model.geom_dataid[collision_id])
        visual_triangles = _visual_triangles(model, visual_id)
        collision_triangles = _mesh_hull_triangles(model, collision_id)
        hull_vertices, hull_faces = _mesh_graph_counts(model, collision_id)
        if hull_faces != len(collision_triangles):
            raise ValueError(f"Compiled hull face count does not match {model.geom(collision_id).name}")
        sections.append(
            {
                "body_id": body_id,
                "body": body_name,
                "label": local_name,
                "visual_geom_id": visual_id,
                "collision_geom_id": collision_id,
                "visual_triangles_local": visual_triangles,
                "collision_triangles_local": collision_triangles,
                "visual_mesh_id": visual_mesh_id,
                "collision_mesh_id": collision_mesh_id,
                "visual_mesh_name": _mesh_name(model, visual_mesh_id),
                "collision_mesh_name": _mesh_name(model, collision_mesh_id),
                "hull_vertex_count": hull_vertices,
                "hull_face_count": hull_faces,
            }
        )
    if not sections:
        raise ValueError("No GaiaPro robot sections were found in the compiled model")
    return sections


def _measure_section_geometry(model, data, section: dict, sample_count: int, seed: int, tolerance_m: float) -> dict:
    visual_id = section["visual_geom_id"]
    collision_id = section["collision_geom_id"]
    visual_local = section["visual_triangles_local"]
    collision_local = section["collision_triangles_local"]
    visual_world = _world_triangles(data, visual_id, visual_local)
    collision_world = _world_triangles(data, collision_id, collision_local)
    visual_rng = np.random.default_rng(seed)
    collision_rng = np.random.default_rng(seed + 1)
    visual_samples = _sample_surface(visual_world, sample_count, visual_rng)
    collision_samples = _sample_surface(collision_world, sample_count, collision_rng)
    visual_to_hull = _distance_stats(visual_samples, collision_world, tolerance_m)
    hull_to_visual = _distance_stats(collision_samples, visual_world, tolerance_m)
    body_id = section["body_id"]
    visual_body_points = _body_frame_points(
        model, data, body_id, visual_id, visual_local.reshape(-1, 3)
    )
    collision_body_points = _body_frame_points(
        model, data, body_id, collision_id, collision_local.reshape(-1, 3)
    )
    visual_bounds = _bounds(visual_body_points)
    collision_bounds = _bounds(collision_body_points)
    visual_min = np.asarray(visual_bounds["min_m"])
    visual_max = np.asarray(visual_bounds["max_m"])
    collision_min = np.asarray(collision_bounds["min_m"])
    collision_max = np.asarray(collision_bounds["max_m"])
    visual_outside_collision_aabb = np.maximum(
        collision_min - visual_min, visual_max - collision_max
    ).clip(min=0.0)
    sampled_symmetric_max = max(
        visual_to_hull["max_sampled_m"], hull_to_visual["max_sampled_m"]
    )
    return {
        "visual": {
            "mesh": section["visual_mesh_name"],
            "triangle_count": int(len(visual_local)),
            "body_frame_aabb": visual_bounds,
        },
        "effective_collision_hull": {
            "mesh": section["collision_mesh_name"],
            "compiled_hull_vertex_count": section["hull_vertex_count"],
            "compiled_hull_triangle_count": section["hull_face_count"],
            "body_frame_aabb": collision_bounds,
        },
        "directional_sampled_surface_distance": {
            "visual_to_collision_hull": visual_to_hull,
            "collision_hull_to_visual": hull_to_visual,
        },
        "visual_outside_collision_aabb_m": visual_outside_collision_aabb.tolist(),
        "sampled_symmetric_max_m": float(sampled_symmetric_max),
        "sampled_within_tolerance": bool(sampled_symmetric_max <= tolerance_m),
        "screening_only": True,
    }


def _mask_compatible(model, first: int, second: int) -> bool:
    return bool(
        (int(model.geom_contype[first]) & int(model.geom_conaffinity[second]))
        or (int(model.geom_contype[second]) & int(model.geom_conaffinity[first]))
    )


def _pair_filter_reason(model, first: int, second: int, excluded: set[int]) -> str | None:
    body1, body2 = sorted((int(model.geom_bodyid[first]), int(model.geom_bodyid[second])))
    if body1 * 65536 + body2 in excluded:
        return "explicit_mjcf_exclude"
    if body1 == body2:
        return "same_body_default_filter"
    if model.body_parentid[body1] == body2 or model.body_parentid[body2] == body1:
        return "parent_child_default_filter"
    if not _mask_compatible(model, first, second):
        return "collision_mask_incompatible"
    return None


def _pair_rule(model, first: int, second: int, excluded: set[int]) -> dict:
    reason = _pair_filter_reason(model, first, second, excluded)
    return {
        "geoms": [model.geom(first).name or f"geom[{first}]", model.geom(second).name or f"geom[{second}]"],
        "bodies": [model.body(int(model.geom_bodyid[first])).name, model.body(int(model.geom_bodyid[second])).name],
        "masks": [
            [int(model.geom_contype[first]), int(model.geom_conaffinity[first])],
            [int(model.geom_contype[second]), int(model.geom_conaffinity[second])],
        ],
        "eligible_for_contact": reason is None,
        "filter_reason": reason,
    }


def _explicit_excludes(model, section_geom_by_body: dict[int, int]) -> list[dict]:
    signatures = {int(value) for value in model.exclude_signature}
    output = []
    for first in range(model.nbody):
        for second in range(first + 1, model.nbody):
            signature = first * 65536 + second
            if signature not in signatures:
                continue
            body_names = [model.body(first).name or f"body[{first}]", model.body(second).name or f"body[{second}]"]
            row = {"bodies": body_names, "compiled_signature": signature}
            if first in section_geom_by_body and second in section_geom_by_body:
                row["collision_pair"] = _pair_rule(
                    model, section_geom_by_body[first], section_geom_by_body[second], signatures
                )
            output.append(row)
    return output


def _pose_profiles(model) -> list[dict]:
    key_qpos = np.asarray(model.key_qpos[0], dtype=np.float64).copy()
    profiles = [{"name": "configured_keyframe", "joint_range_fraction": None, "qpos": key_qpos}]
    for name, fraction in (("all_range_min", 0.0), ("all_range_mid", 0.5), ("all_range_max", 1.0)):
        qpos = key_qpos.copy()
        for joint_name in JOINT_NAMES:
            joint = model.joint(f"robot/{joint_name}")
            lower, upper = (float(value) for value in joint.range)
            qpos[int(joint.qposadr[0])] = lower + fraction * (upper - lower)
        profiles.append({"name": name, "joint_range_fraction": fraction, "qpos": qpos})
    return profiles


def _distance(model, data, first: int, second: int, distance_cap_m: float) -> tuple[float, np.ndarray]:
    fromto = np.zeros(6, dtype=np.float64)
    value = float(mujoco.mj_geomDistance(model, data, first, second, distance_cap_m, fromto))
    return value, fromto.reshape(2, 3).copy()


def _pose_observation(
    model,
    data,
    sections: list[dict],
    object_geom: int,
    self_pairs: list[tuple[int, int, str | None]],
    excluded: set[int],
    *,
    distance_cap_m: float,
    near_pair_m: float,
) -> dict:
    section_by_geom = {section["collision_geom_id"]: section for section in sections}
    section_observations = {
        section["body"]: {
            "body": section["body"],
            "object_pair": None,
            "self_contact_count": 0,
            "object_contact_count": 0,
            "minimum_eligible_self_pair_distance_m": None,
            "minimum_explicitly_excluded_self_pair_distance_m": None,
        }
        for section in sections
    }
    near_pairs = []
    distance_query_count = 0
    object_rules = {}
    for section in sections:
        geom_id = section["collision_geom_id"]
        distance, witnesses = _distance(model, data, geom_id, object_geom, distance_cap_m)
        distance_query_count += 1
        rule = _pair_rule(model, geom_id, object_geom, excluded)
        object_rules[section["body"]] = rule
        section_observations[section["body"]]["object_pair"] = {
            "distance_m": distance,
            "eligible_for_contact": rule["eligible_for_contact"],
            "filter_reason": rule["filter_reason"],
            "may_be_capped": bool(distance >= distance_cap_m - 1e-12),
        }
        if distance <= near_pair_m:
            near_pairs.append({
                "family": "hand_object",
                **rule,
                "distance_m": distance,
                "witness_points_world_m": witnesses.tolist(),
                "may_be_capped": bool(distance >= distance_cap_m - 1e-12),
            })

    pair_distances = []
    for first, second, reason in self_pairs:
        distance, witnesses = _distance(model, data, first, second, distance_cap_m)
        distance_query_count += 1
        body_names = (
            model.body(int(model.geom_bodyid[first])).name,
            model.body(int(model.geom_bodyid[second])).name,
        )
        pair_distances.append((first, second, reason, distance, witnesses, body_names))
        for body_name in body_names:
            observation = section_observations[body_name]
            key = (
                "minimum_explicitly_excluded_self_pair_distance_m"
                if reason == "explicit_mjcf_exclude"
                else "minimum_eligible_self_pair_distance_m"
            )
            if reason is None or reason == "explicit_mjcf_exclude":
                prior = observation[key]
                observation[key] = distance if prior is None else min(prior, distance)
        if distance <= near_pair_m:
            near_pairs.append({
                "family": "hand_hand",
                **_pair_rule(model, first, second, excluded),
                "distance_m": distance,
                "witness_points_world_m": witnesses.tolist(),
                "may_be_capped": bool(distance >= distance_cap_m - 1e-12),
            })

    contact_rows = []
    contact_counts = Counter()
    maximum_penetration = {"hand_hand_m": 0.0, "hand_object_m": 0.0}
    for contact in data.contact[: data.ncon]:
        first, second = int(contact.geom1), int(contact.geom2)
        first_is_hand = first in section_by_geom
        second_is_hand = second in section_by_geom
        if not (first_is_hand and second_is_hand) and not (
            (first == object_geom and second_is_hand) or (second == object_geom and first_is_hand)
        ):
            continue
        family = "hand_hand" if first_is_hand and second_is_hand else "hand_object"
        distance = float(contact.dist)
        row = {
            "family": family,
            "geoms": [model.geom(first).name, model.geom(second).name],
            "distance_m": distance,
            "position_world_m": np.asarray(contact.pos, dtype=np.float64).tolist(),
            "normal_world": np.asarray(contact.frame[:3], dtype=np.float64).tolist(),
        }
        contact_rows.append(row)
        contact_counts[family] += 1
        maximum_penetration["hand_hand_m" if family == "hand_hand" else "hand_object_m"] = max(
            maximum_penetration["hand_hand_m" if family == "hand_hand" else "hand_object_m"],
            max(0.0, -distance),
        )
        if family == "hand_hand":
            for geom_id in (first, second):
                section_observations[section_by_geom[geom_id]["body"]]["self_contact_count"] += 1
        else:
            hand_geom = second if first == object_geom else first
            section_observations[section_by_geom[hand_geom]["body"]]["object_contact_count"] += 1

    reason_counts = Counter(reason or "eligible" for _, _, reason in self_pairs)
    near_reason_counts = Counter(
        row["filter_reason"] or "eligible" for row in near_pairs
    )
    return {
        "contact_model": "MuJoCo mj_forward; no integration or actuator dynamics",
        "object_pose_world": {
            "position_m": np.asarray(data.qpos[int(model.joint("object/object_freejoint").qposadr[0]) :][:3]).tolist(),
            "quaternion_wxyz": np.asarray(
                data.qpos[
                    int(model.joint("object/object_freejoint").qposadr[0]) + 3 :
                    int(model.joint("object/object_freejoint").qposadr[0]) + 7
                ]
            ).tolist(),
        },
        "contact_counts": {
            "hand_hand": int(contact_counts["hand_hand"]),
            "hand_object": int(contact_counts["hand_object"]),
            "maximum_penetration_m": maximum_penetration,
        },
        "pair_distance_query_count": distance_query_count,
        "self_pair_filter_counts": dict(sorted(reason_counts.items())),
        "near_pair_filter_counts": dict(sorted(near_reason_counts.items())),
        "near_pairs": near_pairs,
        "contacts": contact_rows,
        "sections": list(section_observations.values()),
    }


def audit_model(
    model,
    *,
    samples_per_direction: int = 32,
    seed: int = 1729,
    shell_tolerance_m: float = 0.002,
    distance_cap_m: float = 0.25,
    near_pair_m: float = 0.005,
) -> dict:
    """Audit every visible/collision section and four deterministic joint poses."""
    if samples_per_direction < 1:
        raise ValueError("samples_per_direction must be positive")
    if not np.isfinite([shell_tolerance_m, distance_cap_m, near_pair_m]).all():
        raise ValueError("distance and tolerance settings must be finite")
    if shell_tolerance_m < 0 or distance_cap_m <= 0 or near_pair_m < 0:
        raise ValueError("tolerance and near-pair distance must be nonnegative; cap must be positive")

    started = time.perf_counter()
    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[0]
    mujoco.mj_forward(model, data)
    sections = _section_geometries(model)
    section_geom_by_body = {section["body_id"]: section["collision_geom_id"] for section in sections}
    collision_ids = [section["collision_geom_id"] for section in sections]
    excluded = {int(value) for value in model.exclude_signature}
    explicit = _explicit_excludes(model, section_geom_by_body)
    object_geom = int(model.geom(_OBJECT_GEOM_NAME).id)

    geometry_started = time.perf_counter()
    for index, section in enumerate(sections):
        section["geometry_audit"] = _measure_section_geometry(
            model,
            data,
            section,
            samples_per_direction,
            seed + 2 * index,
            shell_tolerance_m,
        )
    geometry_duration = time.perf_counter() - geometry_started

    self_pairs = []
    pair_reason_counts = Counter()
    self_pair_rules = []
    for first, second in itertools.combinations(collision_ids, 2):
        reason = _pair_filter_reason(model, first, second, excluded)
        self_pairs.append((first, second, reason))
        pair_reason_counts[reason or "eligible"] += 1
        if reason == "explicit_mjcf_exclude":
            self_pair_rules.append(_pair_rule(model, first, second, excluded))
    object_pair_rules = [
        _pair_rule(model, section["collision_geom_id"], object_geom, excluded)
        for section in sections
    ]

    profile_rows = []
    pose_started = time.perf_counter()
    for profile in _pose_profiles(model):
        data.qpos[:] = profile["qpos"]
        mujoco.mj_forward(model, data)
        joint_q = [
            float(data.qpos[int(model.joint(f"robot/{name}").qposadr[0])])
            for name in JOINT_NAMES
        ]
        observation = _pose_observation(
            model,
            data,
            sections,
            object_geom,
            self_pairs,
            excluded,
            distance_cap_m=distance_cap_m,
            near_pair_m=near_pair_m,
        )
        profile_rows.append(
            {
                "name": profile["name"],
                "joint_range_fraction": profile["joint_range_fraction"],
                "joint_names": list(JOINT_NAMES),
                "joint_q_rad": joint_q,
                **observation,
            }
        )
        for section in sections:
            pose_section = next(
                row for row in observation["sections"] if row["body"] == section["body"]
            )
            section.setdefault("pose_observations", []).append(
                {"pose": profile["name"], **pose_section}
            )
    pose_duration = time.perf_counter() - pose_started

    section_reports = []
    for section in sections:
        geometry = section["geometry_audit"]
        report = {
            "body": section["body"],
            "visual_geom": model.geom(section["visual_geom_id"]).name or section["visual_mesh_name"],
            "collision_geom": model.geom(section["collision_geom_id"]).name,
            "contype_conaffinity": [
                int(model.geom_contype[section["collision_geom_id"]]),
                int(model.geom_conaffinity[section["collision_geom_id"]]),
            ],
            **geometry,
            "pose_observations": section["pose_observations"],
        }
        if section["label"] == "right_palm_link":
            report["palm_scope_note"] = (
                "The visible right_base_link STL and right_base_link_collision convex mesh are separate assets. "
                "Only the latter is the palm collision boundary used by MuJoCo; visible STL portions outside "
                "that collider are not represented in palm contacts. Use the reported directional samples and "
                "AABB overhang as diagnostics, not as proof that the simplified palm shell is complete. "
                "Palm-to-finger pairs in explicit_excludes are filtered before contact generation."
            )
        section_reports.append(report)

    elapsed = time.perf_counter() - started
    within_tolerance_count = sum(row["sampled_within_tolerance"] for row in section_reports)
    caveats = [
        "Surface samples are deterministic and area-weighted; each sampled point is measured against target triangles, but the sampled maximum is not a continuum Hausdorff bound.",
        "The visible STL tessellation and compiled MuJoCo convex collision hull are both approximations of the manufactured hand; neither is declared ground truth.",
        "Joint range min/mid/max are synthetic kinematic poses. Each pose uses mj_forward only, keeps the configured object pose, and advances no simulation time.",
        "mj_geomDistance queries are also emitted for explicitly excluded or mask-incompatible pairs to reveal geometric proximity; those queries do not imply runtime contact eligibility.",
        "Actual contacts are the contacts produced by the compiled MuJoCo model at the listed static poses; they do not establish force closure, retention, or grasp success.",
    ]
    return {
        "stage": "gaia_pro_collision_geometry_audit_only",
        "source_mjcf": _MJCF_RELATIVE_PATH,
        "sampling": {
            "method": "deterministic area-weighted triangle-surface sampling",
            "seed": int(seed),
            "samples_per_direction_per_section": int(samples_per_direction),
            "shell_tolerance_m": float(shell_tolerance_m),
            "screening_gate": "sampled_symmetric_max_m <= shell_tolerance_m; not a proof of full-surface fit",
        },
        "model": {
            "body_count": int(model.nbody),
            "geom_count": int(model.ngeom),
            "mesh_count": int(model.nmesh),
            "section_count": len(section_reports),
            "collision_distance_cap_m": float(distance_cap_m),
            "near_pair_threshold_m": float(near_pair_m),
        },
        "summary": {
            "sampled_sections_within_tolerance": int(within_tolerance_count),
            "sampled_sections_outside_tolerance": int(len(section_reports) - within_tolerance_count),
            "explicit_mjcf_exclude_count": len(explicit),
            "pose_count": len(profile_rows),
            "static_contact_counts_by_pose": {
                row["name"]: row["contact_counts"] for row in profile_rows
            },
        },
        "collision_filtering": {
            "self_pair_filter_counts": dict(sorted(pair_reason_counts.items())),
            "explicit_excludes": explicit,
            "explicit_excluded_collision_pairs": self_pair_rules,
            "hand_object_pair_rules": object_pair_rules,
            "mask_compatibility_is_not_a_contact_guarantee": True,
        },
        "sections": section_reports,
        "poses": profile_rows,
        "performance": {
            "geometry_sampling_seconds": float(geometry_duration),
            "pose_contact_sampling_seconds": float(pose_duration),
            "total_seconds": float(elapsed),
            "pose_distance_queries": int(sum(row["pair_distance_query_count"] for row in profile_rows)),
        },
        "limitations": caveats,
    }


def _launch_overlay(model, report: dict) -> None:
    import mujoco.viewer

    profiles = _pose_profiles(model)
    data = mujoco.MjData(model)
    data.qpos[:] = profiles[0]["qpos"]
    mujoco.mj_forward(model, data)
    requested = {"pose": 0}

    def key_callback(key: int) -> None:
        if ord("1") <= key <= ord("4"):
            requested["pose"] = key - ord("1")

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        visible = viewer.opt.geomgroup.copy()
        visible[1] = True
        visible[3] = True
        viewer.opt.geomgroup[:] = visible
        viewer.opt.flags[int(mujoco.mjtVisFlag.mjVIS_TRANSPARENT)] = True
        base_rgba = model.geom_rgba.copy()
        for geom_id in range(model.ngeom):
            group = int(model.geom_group[geom_id])
            geom_name = model.geom(geom_id).name or ""
            if group == 1:
                base_rgba[geom_id] = (0.82, 0.88, 0.96, 0.24)
            elif group == 3 and geom_name == _OBJECT_GEOM_NAME:
                base_rgba[geom_id] = (1.0, 0.47, 0.08, 0.28)
            elif group == 3 and geom_name.endswith(_COLLISION_SUFFIX):
                base_rgba[geom_id] = (0.05, 0.78, 0.95, 0.48)
        model.geom_rgba[:] = base_rgba
        object_qadr = int(model.joint("object/object_freejoint").qposadr[0])
        viewer.cam.lookat[:] = data.qpos[object_qadr : object_qadr + 3]
        viewer.cam.distance = 0.38
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -20.0
        current = -1
        while viewer.is_running():
            selected = requested["pose"]
            if selected != current:
                data.qpos[:] = profiles[selected]["qpos"]
                mujoco.mj_forward(model, data)
                current = selected
            pose_row = report["poses"][selected]
            with viewer.lock():
                model.geom_rgba[:] = base_rgba
                viewer.set_texts(
                    (
                        int(mujoco.mjtFontScale.mjFONTSCALE_150),
                        int(mujoco.mjtGridPos.mjGRID_TOPLEFT),
                        (
                            "GaiaPro visible STL / compiled collision hull overlay\n"
                            f"Pose: {pose_row['name']} ({selected + 1}/4)\n"
                            f"MuJoCo contacts: hand-hand={pose_row['contact_counts']['hand_hand']}, "
                            f"hand-object={pose_row['contact_counts']['hand_object']}\n"
                            "Visible: translucent pale | collision: cyan | object: orange"
                        ),
                        "1–4: configured keyframe / all-joint range min, mid, max",
                    )
                )
            viewer.sync()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="JSON report path; omit to write JSON to stdout")
    parser.add_argument("--samples-per-direction", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--shell-tolerance-mm", type=float, default=2.0)
    parser.add_argument("--distance-cap-mm", type=float, default=250.0)
    parser.add_argument("--near-pair-mm", type=float, default=5.0)
    parser.add_argument("--view", action="store_true", help="open a translucent STL/collision overlay after the CPU audit")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    with redirect_stdout(sys.stderr):
        model = build_model()
    report = audit_model(
        model,
        samples_per_direction=args.samples_per_direction,
        seed=args.seed,
        shell_tolerance_m=args.shell_tolerance_mm / 1000.0,
        distance_cap_m=args.distance_cap_mm / 1000.0,
        near_pair_m=args.near_pair_mm / 1000.0,
    )
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output is None:
        print(serialized)
    else:
        output_path = args.output if args.output.is_absolute() else REPO_ROOT / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
        print(f"Collision geometry audit: {output_path}", file=sys.stderr)
    if args.view:
        _launch_overlay(model, report)


if __name__ == "__main__":
    main()
