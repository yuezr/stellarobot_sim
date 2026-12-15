"""Audit GaiaPro visible and physical shells in the compiled prism scene.

Mask compatibility is only a necessary condition for contact: MuJoCo also
excludes same-body/parent-child pairs and may apply explicit contact filters.
This report does not certify mesh fit or a valid grasp.
"""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout

import mujoco
import numpy as np
from adapter import DISABLED_COLLISION_LINKS


def mask_compatible(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return bool((first[0] & second[1]) | (second[0] & first[1]))


def mesh_world_aabb(model, data, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Compiled mesh vertex AABB in the key pose (coarse shell comparison only)."""
    if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError("Shell audit requires mesh geoms")
    mesh_id = int(model.geom_dataid[geom_id])
    start = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    vertices = np.asarray(model.mesh_vert[start : start + count], dtype=np.float64)
    world = vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
    return world.min(axis=0), world.max(axis=0)


def audit(model) -> dict:
    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[0]
    mujoco.mj_forward(model, data)
    object_id = int(model.geom("object/hexagonal_prism").id)
    object_mask = (
        int(model.geom_contype[object_id]),
        int(model.geom_conaffinity[object_id]),
    )
    links = []
    for body_id in range(model.nbody):
        body = model.body(body_id)
        name = body.name or ""
        if not name.startswith("robot/right_") or "_link" not in name:
            continue
        geoms = []
        for geom_id in range(int(model.body_geomadr[body_id]), int(model.body_geomadr[body_id] + model.body_geomnum[body_id])):
            mask = (int(model.geom_contype[geom_id]), int(model.geom_conaffinity[geom_id]))
            geoms.append({
                "name": model.geom(geom_id).name or "(unnamed visual)",
                "group": int(model.geom_group[geom_id]),
                "mask": list(mask),
                "object_mask_compatible": mask_compatible(mask, object_mask),
            })
        physical = [geom for geom in geoms if geom["name"].endswith("_col")]
        visual_ids = [geom_id for geom_id in range(int(model.body_geomadr[body_id]), int(model.body_geomadr[body_id] + model.body_geomnum[body_id])) if int(model.geom_group[geom_id]) == 1]
        physical_ids = [geom_id for geom_id in range(int(model.body_geomadr[body_id]), int(model.body_geomadr[body_id] + model.body_geomnum[body_id])) if (model.geom(geom_id).name or "").endswith("_col")]
        envelope = None
        if len(visual_ids) == len(physical_ids) == 1:
            visual_min, visual_max = mesh_world_aabb(model, data, visual_ids[0])
            physical_min, physical_max = mesh_world_aabb(model, data, physical_ids[0])
            envelope = {
                "visual_outside_collision_aabb_mm": (
                    np.maximum(physical_min - visual_min, visual_max - physical_max).clip(min=0) * 1000
                ).tolist(),
            }
        links.append({
            "body": name,
            "visual": [geom for geom in geoms if geom["group"] == 1],
            "collision": physical,
            "neutral_pose_aabb": envelope,
            "expected_disabled_by_adapter": name.removeprefix("robot/") in DISABLED_COLLISION_LINKS,
        })
    pairs = []
    for index, first in enumerate(links):
        for second in links[index + 1:]:
            if first["body"].split("_link")[0] == second["body"].split("_link")[0]:
                continue
            for a in first["collision"]:
                for b in second["collision"]:
                    if not mask_compatible(tuple(a["mask"]), tuple(b["mask"])):
                        pairs.append([a["name"], b["name"]])
    return {
        "object": {"name": model.geom(object_id).name, "mask": list(object_mask)},
        "links": links,
        "cross_finger_mask_incompatible_pairs": pairs,
        "caveat": "Mask compatibility is not a contact guarantee; visual and collision mesh agreement is not measured.",
    }


def main() -> None:
    # mjlab's scene builder logs to stdout; reserve stdout for machine-readable JSON.
    with redirect_stdout(sys.stderr):
        from validate_geometry import build_model

        model = build_model()
    report = audit(model)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
