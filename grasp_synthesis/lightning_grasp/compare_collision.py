"""Compare upstream prefilter poses with GaiaPro MuJoCo collision contacts.

This is diagnostic only; a no-contact pose is not a successful grasp.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from adapter import JOINT_NAMES
from validate_geometry import build_model


def measure_contacts(model, row: dict) -> dict:
    if row.get("stage") not in {
        "pre_filter_diagnostic_only",
        "contact_adjustment_diagnostic_only",
    }:
        raise ValueError("Only Lightning diagnostic poses are accepted")
    q = np.asarray(row["q_rad"], dtype=np.float64)
    pos = np.asarray(row["object_pos_m"], dtype=np.float64)
    quat = np.asarray(row["object_quat_wxyz"], dtype=np.float64)
    if q.shape != (len(JOINT_NAMES),) or pos.shape != (3,) or quat.shape != (4,):
        raise ValueError("Invalid pre-filter pose dimensions")
    if not all(np.isfinite(array).all() for array in (q, pos, quat)) or not np.isclose(np.linalg.norm(quat), 1, atol=1e-5):
        raise ValueError("Non-finite or non-unit pre-filter pose")

    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[0]
    for name, angle in zip(JOINT_NAMES, q, strict=True):
        joint = model.joint(f"robot/{name}")
        if angle < joint.range[0] - 1e-6 or angle > joint.range[1] + 1e-6:
            raise ValueError(f"Joint outside limit: {name}")
        data.qpos[int(joint.qposadr[0])] = angle
    qadr = int(model.joint("object/object_freejoint").qposadr[0])
    data.qpos[qadr : qadr + 3] = pos
    data.qpos[qadr + 3 : qadr + 7] = quat
    mujoco.mj_forward(model, data)

    hand_geoms = {
        i for i in range(model.ngeom)
        if model.geom(i).name.startswith("robot/") and model.geom(i).name.endswith("_col")
    }
    object_geom = model.geom("object/hexagonal_prism").id
    hand_pairs = []
    object_pairs = []
    for contact in data.contact[: data.ncon]:
        geom_ids = (int(contact.geom1), int(contact.geom2))
        pair = set(geom_ids)
        geom_rules = [
            {
                "name": model.geom(geom_id).name,
                "contype": int(model.geom_contype[geom_id]),
                "conaffinity": int(model.geom_conaffinity[geom_id]),
            }
            for geom_id in geom_ids
        ]
        record = {
            "geoms": [rule["name"] for rule in geom_rules],
            "geom_rules": geom_rules,
            "distance_m": float(contact.dist),
        }
        if pair.issubset(hand_geoms):
            hand_pairs.append(record)
        elif object_geom in pair and pair.intersection(hand_geoms):
            object_pairs.append(record)
    return {
        "stage": "collision_comparison_only",
        "hand_contacts": hand_pairs,
        "object_contacts": object_pairs,
        "max_hand_penetration_m": max((max(0.0, -p["distance_m"]) for p in hand_pairs), default=0.0),
        "max_object_penetration_m": max((max(0.0, -p["distance_m"]) for p in object_pairs), default=0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefilter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = build_model()
    with args.prefilter.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as destination:
        for index, line in enumerate(source):
            result = measure_contacts(model, json.loads(line))
            result["row"] = index
            destination.write(json.dumps(result, allow_nan=False) + "\n")
    print(f"MuJoCo contact comparison: {args.output}")


if __name__ == "__main__":
    main()
