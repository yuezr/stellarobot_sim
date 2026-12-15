"""Strict MuJoCo collision checking and local repair for Lightning diagnostics.

This tool is deliberately not a cache generator.  It keeps the object pose and
Lightning contact targets fixed, optimizes only GaiaPro's 21 joint angles, and
accepts a repaired row only when explicit MuJoCo signed-distance checks and
contact correspondence checks pass.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from adapter import FINGERTIP_LINKS, JOINT_NAMES
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from validate_geometry import (
    _point_to_geom_surface_distance,
    _prism_surface_distance,
    build_model,
)

DIAGNOSTIC_STAGES = frozenset(
    {
        "pre_filter_diagnostic_only",
        "contact_adjustment_diagnostic_only",
        "repaired_contact_diagnostic_only",
    }
)


def _as_array(row: dict, key: str, shape: tuple[int, ...]) -> np.ndarray:
    value = np.asarray(row[key], dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{key} must have finite shape {shape}")
    return value


def _collision_geoms(model) -> tuple[tuple[int, ...], int]:
    hand = tuple(
        geom_id
        for geom_id in range(model.ngeom)
        if (model.geom(geom_id).name or "").startswith("robot/")
        and (model.geom(geom_id).name or "").endswith("_col")
        and int(model.geom_contype[geom_id]) != 0
        and int(model.geom_conaffinity[geom_id]) != 0
    )
    object_geom = int(model.geom("object/hexagonal_prism").id)
    if not hand:
        raise ValueError("GaiaPro model has no enabled hand collision geoms")
    return hand, object_geom


def _joint_bounds(model) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = [], []
    for name in JOINT_NAMES:
        joint = model.joint(f"robot/{name}")
        lower.append(float(joint.range[0]))
        upper.append(float(joint.range[1]))
    return np.asarray(lower), np.asarray(upper)


def _set_state(model, data, q: np.ndarray, row: dict) -> None:
    data.qpos[:] = model.key_qpos[0]
    for name, angle in zip(JOINT_NAMES, q, strict=True):
        joint = model.joint(f"robot/{name}")
        data.qpos[int(joint.qposadr[0])] = float(angle)
    pos = _as_array(row, "object_pos_m", (3,))
    quat = _as_array(row, "object_quat_wxyz", (4,))
    if not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-3):
        raise ValueError("object_quat_wxyz must be normalized")
    qadr = int(model.joint("object/object_freejoint").qposadr[0])
    data.qpos[qadr : qadr + 3] = pos
    data.qpos[qadr + 3 : qadr + 7] = quat
    mujoco.mj_forward(model, data)


def _row_contract(row: dict) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    if row.get("stage") not in DIAGNOSTIC_STAGES:
        raise ValueError("Only Lightning diagnostic poses are accepted")
    names = row.get("contact_link_names")
    if not isinstance(names, list) or not names or any(name not in FINGERTIP_LINKS for name in names):
        raise ValueError("contact_link_names must identify enabled GaiaPro fingertips")
    if len(set(names)) != len(names):
        raise ValueError("contact_link_names must be unique")
    q = _as_array(row, "q_rad", (len(JOINT_NAMES),))
    targets = _as_array(row, "target_pos_base_m", (len(names), 3)) if "target_pos_base_m" in row else _as_array(
        row, "contact_target_pos_base_m", (len(names), 3)
    )
    points = _as_array(row, "contact_pos_link_m", (len(names), 3))
    return q, names, targets, points


def _contact_world(model, data, names: list[str], points: np.ndarray) -> np.ndarray:
    result = np.empty((len(names), 3), dtype=np.float64)
    for index, name in enumerate(names):
        body = model.body(f"robot/{name}").id
        result[index] = data.xpos[body] + data.xmat[body].reshape(3, 3) @ points[index]
    return result


def _target_world(model, data, targets: np.ndarray) -> np.ndarray:
    palm = model.body("robot/right_palm_link").id
    base_rot = data.xmat[palm].reshape(3, 3)
    return targets @ base_rot.T + data.xpos[palm]


def _signed_distances(model, data, hand_geoms: tuple[int, ...], object_geom: int) -> dict:
    fromto = np.zeros(6, dtype=np.float64)
    exclusions = {int(signature) for signature in model.exclude_signature}

    def enabled(first: int, second: int) -> bool:
        body1, body2 = sorted((int(model.geom_bodyid[first]), int(model.geom_bodyid[second])))
        if body1 == body2 or model.body_parentid[body2] == body1 or model.body_parentid[body1] == body2:
            return False
        if body1 * 65536 + body2 in exclusions:
            return False
        return bool(
            (int(model.geom_contype[first]) & int(model.geom_conaffinity[second]))
            or (int(model.geom_contype[second]) & int(model.geom_conaffinity[first]))
        )

    object_distances = []
    self_distances = []
    for hand_geom in hand_geoms:
        object_distances.append(
            float(mujoco.mj_geomDistance(model, data, hand_geom, object_geom, 0.25, fromto))
        )
    for index, first in enumerate(hand_geoms):
        for second in hand_geoms[index + 1 :]:
            if not enabled(first, second):
                continue
            self_distances.append(
                {
                    "geoms": [model.geom(first).name, model.geom(second).name],
                    "distance_m": float(mujoco.mj_geomDistance(model, data, first, second, 0.25, fromto)),
                }
            )
    return {
        "min_object_distance_m": min(object_distances),
        "min_self_distance_m": min((item["distance_m"] for item in self_distances), default=0.25),
        "object_distances_m": object_distances,
        "self_distances": self_distances,
    }


def evaluate_q(
    model,
    data,
    row: dict,
    q: np.ndarray,
    *,
    max_contact_error_m: float,
    min_clearance_m: float,
) -> dict:
    q0, names, targets, points = _row_contract(row)
    del q0
    _set_state(model, data, q, row)
    hand_world = _contact_world(model, data, names, points)
    target_world = _target_world(model, data, targets)
    contact_error = np.linalg.norm(hand_world - target_world, axis=1)
    object_quat = _as_array(row, "object_quat_wxyz", (4,))
    object_rotation = Rotation.from_quat(object_quat[[1, 2, 3, 0]]).as_matrix()
    target_local = (target_world - _as_array(row, "object_pos_m", (3,))) @ object_rotation
    target_surface_gaps = _prism_surface_distance(target_local)
    fingertip_surface_gaps = []
    for index, name in enumerate(names):
        body = model.body(f"robot/{name}").id
        tip_geoms = [
            geom_id for geom_id in range(model.ngeom)
            if int(model.geom_bodyid[geom_id]) == body
            and (model.geom(geom_id).name or "").endswith("_col")
        ]
        if len(tip_geoms) != 1:
            raise ValueError(f"Expected exactly one fingertip collision geom for {name}")
        fingertip_surface_gaps.append(_point_to_geom_surface_distance(model, data, tip_geoms[0], hand_world[index]))
    hand_geoms, object_geom = _collision_geoms(model)
    distances = _signed_distances(model, data, hand_geoms, object_geom)
    return {
        "contact_error_m": contact_error.tolist(),
        "max_contact_error_m": float(contact_error.max()),
        "max_target_surface_gap_m": float(target_surface_gaps.max()),
        "max_fingertip_surface_gap_m": float(max(fingertip_surface_gaps)),
        "min_object_distance_m": distances["min_object_distance_m"],
        "min_self_distance_m": distances["min_self_distance_m"],
        "max_object_penetration_m": max(0.0, -distances["min_object_distance_m"]),
        "max_self_penetration_m": max(0.0, -distances["min_self_distance_m"]),
        "object_distances_m": distances["object_distances_m"],
        "worst_self_pairs": sorted(distances["self_distances"], key=lambda item: item["distance_m"])[:5],
        "pass": bool(
            contact_error.max() <= max_contact_error_m
            and target_surface_gaps.max() <= 0.002
            and max(fingertip_surface_gaps) <= 0.002
            and distances["min_object_distance_m"] >= min_clearance_m
            and distances["min_self_distance_m"] >= min_clearance_m
        ),
    }


def repair_row(
    model,
    row: dict,
    *,
    max_contact_error_m: float,
    min_clearance_m: float,
    max_iterations: int,
    q_regularization: float,
    collision_weight: float,
) -> dict:
    data = mujoco.MjData(model)
    q0, _, _, _ = _row_contract(row)
    lower, upper = _joint_bounds(model)
    if np.any(q0 < lower - 1e-6) or np.any(q0 > upper + 1e-6):
        raise ValueError("q_rad is outside MuJoCo joint limits")
    baseline = evaluate_q(
        model, data, row, q0,
        max_contact_error_m=max_contact_error_m, min_clearance_m=min_clearance_m,
    )

    def objective(q: np.ndarray) -> float:
        metrics = evaluate_q(
            model,
            data,
            row,
            q,
            max_contact_error_m=max_contact_error_m,
            min_clearance_m=min_clearance_m,
        )
        contact = np.asarray(metrics["contact_error_m"])
        object_violation = max(0.0, min_clearance_m - metrics["min_object_distance_m"])
        self_violation = max(0.0, min_clearance_m - metrics["min_self_distance_m"])
        return float(
            1_000.0 * np.dot(contact, contact)
            + q_regularization * np.dot(q - q0, q - q0)
            + collision_weight * (object_violation**2 + self_violation**2)
        )

    result = minimize(
        objective,
        q0,
        method="L-BFGS-B",
        bounds=list(zip(lower, upper, strict=True)),
        options={"maxiter": max_iterations, "ftol": 1e-14, "gtol": 1e-8, "maxls": 20},
    )
    metrics = evaluate_q(
        model,
        data,
        row,
        result.x,
        max_contact_error_m=max_contact_error_m,
        min_clearance_m=min_clearance_m,
    )
    output = dict(row)
    output.update(
        {
            "stage": "repaired_contact_diagnostic_only" if metrics["pass"] else "rejected",
            "q_rad": np.asarray(result.x, dtype=np.float64).tolist(),
            "repair": {
                "initial_metrics": baseline,
                "success": bool(metrics["pass"]),
                "optimizer_success": bool(result.success),
                "optimizer_message": str(result.message),
                "iterations": int(result.nit),
                "objective": float(result.fun),
                "metrics": metrics,
                "max_contact_error_m": max_contact_error_m,
                "min_clearance_m": min_clearance_m,
            },
        }
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--resolved-urdf", type=Path,
        help="Required for older diagnostics without link names; upstream tree IDs follow URDF link order",
    )
    parser.add_argument("--max-rows", type=int, default=5)
    parser.add_argument("--max-contact-error-m", type=float, default=0.002)
    parser.add_argument("--min-clearance-m", type=float, default=0.0)
    parser.add_argument("--max-iterations", type=int, default=80)
    parser.add_argument("--q-regularization", type=float, default=0.02)
    parser.add_argument("--collision-weight", type=float, default=100000.0)
    args = parser.parse_args()
    if (args.max_rows < 1 or args.max_iterations < 1
            or not np.isfinite([args.min_clearance_m, args.max_contact_error_m,
                                args.q_regularization, args.collision_weight]).all()
            or min(args.min_clearance_m, args.max_contact_error_m,
                   args.q_regularization, args.collision_weight) < 0):
        parser.error("counts must be positive and thresholds/weights finite and nonnegative")
    model = build_model()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.max_rows]
    if not rows:
        parser.error("input JSONL is empty")
    if args.resolved_urdf is not None:
        # Upstream KinematicsTree.build_from_urdf enumerates urdfpy.URDF.links
        # in file order.  The resolved URDF must be the one used in this run.
        links = [link.attrib["name"] for link in ET.parse(args.resolved_urdf).findall("./link")]
        if not links or len(links) != len(set(links)):
            parser.error("resolved URDF link list must be nonempty and unique")
        for row in rows:
            ids = row.get("contact_link_id_upstream")
            if ids is None or not isinstance(ids, list) or not all(type(i) is int and 0 <= i < len(links) for i in ids):
                parser.error("diagnostic has missing/invalid upstream link IDs")
            names = [links[i] for i in ids]
            if "contact_link_names" in row and row["contact_link_names"] != names:
                parser.error("diagnostic link names disagree with resolved URDF")
            row["contact_link_names"] = names
    args.output.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0
    with args.output.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows):
            repaired = repair_row(
                model,
                row,
                max_contact_error_m=args.max_contact_error_m,
                min_clearance_m=args.min_clearance_m,
                max_iterations=args.max_iterations,
                q_regularization=args.q_regularization,
                collision_weight=args.collision_weight,
            )
            repaired["row"] = index
            stream.write(json.dumps(repaired, allow_nan=False) + "\n")
            accepted += int(repaired["stage"] == "repaired_contact_diagnostic_only")
    print(f"Strict contact repair: {accepted}/{len(rows)} accepted; diagnostics: {args.output}")


if __name__ == "__main__":
    main()
