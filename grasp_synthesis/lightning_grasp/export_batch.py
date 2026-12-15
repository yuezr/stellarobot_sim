# SPDX-License-Identifier: Apache-2.0
"""Turn the wrapper's candidate JSONL into the batch the stella importer reads.

``run.py`` exports one JSON object per candidate and never writes the training
cache; ``import_lightning_grasps.py`` reads an upstream ``grasps.npz`` plus
``metadata.json`` and applies the ``world_from_hand_base`` transform itself.
This is the adapter between the two representations, and nothing more: it does
not rank, filter, or qualify anything, and it writes no cache.

The one thing it does take seriously is the object frame, because a candidate
set expressed in the wrong frame imports cleanly and then places the hammer
somewhere else. Two independent derivations are available -- the base-frame
pose the wrapper wrote directly, and ``inv(world_from_base) @ world_pose`` --
so every row is computed both ways and the run fails if they disagree.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_METADATA = {
    "format": "lightning_grasp_batch_v1",
    "robot": "gaiapro_right",
    "object_pose_convention": "object_local_to_hand_base_frame",
    "q_convention": "active_joint_order_in_joint_names",
    "q_units": "radian",
}
#: Agreement tolerance between the two frame derivations. Both are float64
#: round trips of the same rigid transform, so the honest disagreement is at
#: rounding level; anything above this is a frame that is actually different.
_AGREEMENT_M = 1e-6


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number} is not valid JSON: {exc}") from exc
    if not rows:
        raise ValueError(f"{path} contains no candidates")
    return rows


def _homogeneous(position, quaternion_wxyz, label: str) -> np.ndarray:
    position = np.asarray(position, dtype=np.float64)
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    if position.shape != (3,) or quaternion.shape != (4,):
        raise ValueError(f"{label} must be a 3-vector and a wxyz 4-vector")
    norm = float(np.linalg.norm(quaternion))
    if not np.isclose(norm, 1.0, atol=2e-5, rtol=0.0):
        raise ValueError(f"{label} quaternion is not normalized (norm {norm})")
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
    pose[:3, 3] = position
    return pose


def _read_frame(path: Path) -> np.ndarray:
    """The grasp-search scene's world_from_base, cross-checked against the scene.

    ``find`` in the scene module is the same constant the importer falls back to,
    so a frame file that has drifted from it would express every pose in one
    transform while the importer re-expressed them in another -- silently, since
    both are valid rigid transforms.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    frame = _homogeneous(data["root_pos_m"], data["root_quat_wxyz"], "world_from_base")

    from stella_reorientation.tasks.pose_reach.scripts.gaiapro_grasp_scene import (
        GAIA_PRO_GRASP_ROBOT_INIT_STATE,
    )

    state = GAIA_PRO_GRASP_ROBOT_INIT_STATE
    scene = _homogeneous(state.pos, state.rot, "GAIA_PRO_GRASP_ROBOT_INIT_STATE")
    if not np.allclose(frame, scene, atol=1e-9, rtol=0.0):
        raise ValueError(
            f"frame file {path} disagrees with GAIA_PRO_GRASP_ROBOT_INIT_STATE.\n"
            f"  file  : {frame.tolist()}\n"
            f"  scene : {scene.tolist()}\n"
            "The importer transforms object poses with the scene constant, so a "
            "stale frame file here would put every grasp somewhere else."
        )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="candidate JSONL from run.py")
    parser.add_argument("--frame", required=True, type=Path, help="gaiapro_world_from_base.json")
    parser.add_argument("--output", required=True, type=Path, help="grasps.npz for the importer")
    parser.add_argument(
        "--metadata", type=Path, help="metadata JSON (default: <output>.metadata.json)"
    )
    args = parser.parse_args()

    from stella_reorientation.assets.robots.Gaiapro_Right.joint_names import (
        GAIA_PRO_SIM_JOINT_NAMES_21,
    )

    metadata_path = args.metadata or args.output.with_name(args.output.name + ".metadata.json")
    rows = _load_jsonl(args.input)
    frame = _read_frame(args.frame)
    inverse = np.linalg.inv(frame)

    object_ids = {row.get("object_id") for row in rows}
    if len(object_ids) != 1:
        raise ValueError(
            f"candidates mix objects {sorted(object_ids)}; one batch must be one object"
        )
    object_id = object_ids.pop()

    joint_names = list(GAIA_PRO_SIM_JOINT_NAMES_21)
    q = np.empty((len(rows), len(joint_names)), dtype=np.float64)
    base_poses = np.empty((len(rows), 4, 4), dtype=np.float64)
    world_poses = np.empty((len(rows), 4, 4), dtype=np.float64)

    explicit = 0
    worst_position = 0.0
    worst_rotation = 0.0
    for index, row in enumerate(rows):
        if list(row["joint_names"]) != joint_names:
            raise ValueError(
                f"{args.input}:{index + 1} joint order is {row['joint_names']}, "
                f"expected {joint_names}"
            )
        q[index] = np.asarray(row["q_rad"], dtype=np.float64)

        world = _homogeneous(row["object_pos_m"], row["object_quat_wxyz"], f"row {index + 1}")
        world_poses[index] = world
        reconstructed = inverse @ world

        if "object_pos_base_m" in row:
            explicit += 1
            written = _homogeneous(
                row["object_pos_base_m"], row["object_quat_base_wxyz"], f"row {index + 1}"
            )
            worst_position = max(
                worst_position, float(np.abs(written[:3, 3] - reconstructed[:3, 3]).max())
            )
            worst_rotation = max(
                worst_rotation,
                float(np.abs(written[:3, :3] - reconstructed[:3, :3]).max()),
            )
            base_poses[index] = written
        else:
            base_poses[index] = reconstructed

    if explicit and (worst_position > _AGREEMENT_M or worst_rotation > _AGREEMENT_M):
        raise ValueError(
            "the base-frame pose written by run.py disagrees with "
            "inv(world_from_base) @ world_pose beyond rounding: "
            f"max |dpos| = {worst_position:.3e} m, max |dR| = {worst_rotation:.3e}.\n"
            "One of the two frames is wrong; the batch is not safe to import."
        )

    np.savez(
        args.output,
        q=q.astype(np.float32),
        object_pose=base_poses.astype(np.float64),
        source_index=np.arange(len(rows), dtype=np.int64),
        source_group=np.full(len(rows), object_id, dtype="<U16"),
    )

    metadata = dict(_METADATA)
    metadata["joint_names"] = joint_names
    metadata["object_id"] = object_id
    metadata["source"] = {
        "jsonl": args.input.name,
        "frame": args.frame.name,
        "candidate_count": len(rows),
        "base_pose_source": (
            "written_by_run_py" if explicit == len(rows) else "reconstructed_from_world"
        ),
        "max_base_pose_disagreement_m": worst_position,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    base_norm = np.linalg.norm(base_poses[:, :3, 3], axis=1)
    print(
        json.dumps(
            {
                "candidates": len(rows),
                "object_id": object_id,
                "base_pose_source": metadata["source"]["base_pose_source"],
                "cross_check_rows": explicit,
                "max_disagreement_m": worst_position,
                "max_disagreement_R": worst_rotation,
                "base_pose_distance_m": [
                    float(base_norm.min()),
                    float(base_norm.max()),
                ],
                "npz": str(args.output),
                "metadata": str(metadata_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
