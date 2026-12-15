"""Test contact-preserving, collision-constrained local IK on Lightning rows.

This is a diagnostic experiment, not a grasp/cache exporter. The optimizer is
not trusted: only an independent strict MuJoCo check may mark a row feasible.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from repair_contact_adjustments import (
    _collision_geoms,
    _contact_world,
    _joint_bounds,
    _row_contract,
    _set_state,
    _signed_distances,
    _target_world,
    evaluate_q,
)
from scipy.optimize import minimize
from validate_geometry import build_model


def constrain_row(model, row: dict, *, max_contact_error_m: float = 0.002, max_iterations: int = 60) -> dict:
    """Keep the prism pose fixed; impose per-contact and per-geom inequalities."""
    if max_iterations < 1 or not np.isfinite(max_contact_error_m) or max_contact_error_m < 0:
        raise ValueError("Invalid constrained IK limits")
    original, names, targets, local_points = _row_contract(row)
    lower, upper = _joint_bounds(model)
    if np.any(original < lower - 1e-6) or np.any(original > upper + 1e-6):
        raise ValueError("q_rad is outside MuJoCo joint limits")
    data = mujoco.MjData(model)
    hand_geoms, object_geom = _collision_geoms(model)
    baseline = evaluate_q(model, data, row, original, max_contact_error_m=max_contact_error_m, min_clearance_m=0.0)
    cache_q: np.ndarray | None = None
    cache_constraints: np.ndarray | None = None

    def inequalities(q: np.ndarray) -> np.ndarray:
        nonlocal cache_q, cache_constraints
        if cache_q is not None and np.array_equal(q, cache_q):
            assert cache_constraints is not None
            return cache_constraints
        _set_state(model, data, q, row)
        errors = _contact_world(model, data, names, local_points) - _target_world(model, data, targets)
        distances = _signed_distances(model, data, hand_geoms, object_geom)
        result = np.concatenate(
            (
                (max_contact_error_m**2 - np.einsum("ij,ij->i", errors, errors)) * 1e6,
                np.asarray(distances["object_distances_m"]) * 1e3,
                np.asarray([pair["distance_m"] for pair in distances["self_distances"]]) * 1e3,
            )
        )
        cache_q, cache_constraints = q.copy(), result
        return result

    result = minimize(
        lambda q: float(np.dot(q - original, q - original)),
        original,
        method="SLSQP",
        bounds=list(zip(lower, upper, strict=True)),
        constraints=[{"type": "ineq", "fun": inequalities}],
        options={"maxiter": max_iterations, "ftol": 1e-9, "eps": 1e-5},
    )
    final = evaluate_q(model, data, row, result.x, max_contact_error_m=max_contact_error_m, min_clearance_m=0.0)
    output = dict(row)
    output.update(
        {
            "stage": "constrained_contact_diagnostic_only" if final["pass"] else "rejected",
            "q_rad": result.x.tolist(),
            "constrained_ik": {
                "initial_metrics": baseline,
                "final_metrics": final,
                "optimizer_success": bool(result.success),
                "optimizer_message": str(result.message),
                "iterations": int(result.nit),
                "max_contact_error_m": max_contact_error_m,
            },
        }
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--resolved-urdf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-rows", type=int, default=5)
    parser.add_argument("--max-iterations", type=int, default=60)
    parser.add_argument("--max-contact-error-m", type=float, default=0.002)
    args = parser.parse_args()
    if args.max_rows < 1:
        parser.error("max-rows must be positive")
    links = [link.attrib["name"] for link in ET.parse(args.resolved_urdf).findall("./link")]
    if not links or len(set(links)) != len(links):
        parser.error("resolved URDF link names must be unique and nonempty")
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        parser.error("input JSONL is empty")
    model = build_model()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows[: args.max_rows]):
            ids = row.get("contact_link_id_upstream")
            if not isinstance(ids, list) or not all(type(i) is int and 0 <= i < len(links) for i in ids):
                parser.error(f"row {index}: invalid upstream link IDs")
            names = [links[i] for i in ids]
            if "contact_link_names" in row and row["contact_link_names"] != names:
                parser.error(f"row {index}: contact link names disagree with URDF")
            row["contact_link_names"] = names
            outcome = constrain_row(
                model, row, max_contact_error_m=args.max_contact_error_m, max_iterations=args.max_iterations,
            )
            outcome["row"] = index
            stream.write(json.dumps(outcome, allow_nan=False) + "\n")
            count += int(outcome["stage"] == "constrained_contact_diagnostic_only")
    print(f"Constrained contact IK: {count}/{min(len(rows), args.max_rows)} feasible; diagnostics: {args.output}")


if __name__ == "__main__":
    main()
