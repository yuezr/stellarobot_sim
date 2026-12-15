"""View generated hexagonal-prism grasp candidates in MuJoCo.

This viewer is a static geometry diagnostic.  It does not certify a grasp,
run the controller, or create a training cache.  The default scene uses the
current GaiaPro collision model and the current 40 mm-across-flats,
50 mm-high prism asset.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from adapter import JOINT_NAMES, REPO_ROOT
from scipy.spatial.transform import Rotation
from validate_geometry import build_model

_DEFAULT_CANDIDATES = REPO_ROOT / ".tmp/collision-shell-workspace-s29-n500.jsonl"
_HAND_VISUAL = (0.14, 0.34, 0.58, 0.45)
_HAND_COLLISION = (0.08, 0.82, 0.92, 0.24)
_OBJECT_VISUAL = (1.0, 0.46, 0.08, 0.90)
_OBJECT_COLLISION = (1.0, 0.72, 0.10, 0.28)
_TARGET_COLOR = (0.95, 0.15, 0.18, 0.95)
_NORMAL_COLOR = (1.0, 0.78, 0.12, 0.9)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _read_candidates(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} contains no candidates")
    return rows


def _array(row: dict, key: str, shape: tuple[int, ...]) -> np.ndarray:
    value = np.asarray(row.get(key), dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"candidate field {key!r} must have finite shape {shape}")
    return value


def _validate_candidate(row: dict, index: int) -> None:
    q = _array(row, "q_rad", (len(JOINT_NAMES),))
    _array(row, "object_pos_m", (3,))
    quat = _array(row, "object_quat_wxyz", (4,))
    if not math.isclose(float(np.linalg.norm(quat)), 1.0, abs_tol=1e-4):
        raise ValueError(f"candidate {index} has a non-unit object quaternion")
    if "q_cmd_rad" in row:
        _array(row, "q_cmd_rad", (len(JOINT_NAMES),))
    if row.get("object_id") not in (None, "hexagonal_prism_40x50"):
        raise ValueError(f"candidate {index} is not a hexagonal-prism candidate")
    for joint_name, angle in zip(JOINT_NAMES, q, strict=True):
        if not np.isfinite(angle):
            raise ValueError(f"candidate {index} has a non-finite joint angle: {joint_name}")


def _set_pose(model, data, row: dict, pose_key: str) -> None:
    q = _array(row, pose_key, (len(JOINT_NAMES),))
    data.qpos[:] = model.key_qpos[0]
    for name, angle in zip(JOINT_NAMES, q, strict=True):
        joint = model.joint(f"robot/{name}")
        if angle < joint.range[0] - 1e-6 or angle > joint.range[1] + 1e-6:
            raise ValueError(f"{pose_key}: joint {name} is outside its MuJoCo range")
        data.qpos[int(joint.qposadr[0])] = angle

    object_joint = model.joint("object/object_freejoint")
    qadr = int(object_joint.qposadr[0])
    data.qpos[qadr : qadr + 3] = _array(row, "object_pos_m", (3,))
    data.qpos[qadr + 3 : qadr + 7] = _array(row, "object_quat_wxyz", (4,))
    mujoco.mj_forward(model, data)


def _configure_display(model, viewer, *, show_collision: bool) -> np.ndarray:
    base_rgba = model.geom_rgba.copy()
    viewer.opt.geomgroup[:] = False
    viewer.opt.geomgroup[1:4] = True
    viewer.opt.flags[int(mujoco.mjtVisFlag.mjVIS_TRANSPARENT)] = True

    for geom_id in range(model.ngeom):
        group = int(model.geom_group[geom_id])
        name = model.geom(geom_id).name or ""
        if name == "object/hexagonal_prism_visual":
            model.geom_rgba[geom_id] = _OBJECT_VISUAL
        elif name == "object/hexagonal_prism":
            model.geom_rgba[geom_id] = _OBJECT_COLLISION if show_collision else (0, 0, 0, 0)
        elif group == 1:
            model.geom_rgba[geom_id] = _HAND_VISUAL
        elif group == 3 and name.startswith("robot/"):
            model.geom_rgba[geom_id] = _HAND_COLLISION if show_collision else (0, 0, 0, 0)
    return base_rgba


def _add_sphere(scene, point: np.ndarray, rgba: tuple[float, ...], radius: float) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        [radius, radius, radius],
        point,
        np.eye(3).ravel(),
        rgba,
    )
    scene.ngeom += 1


def _add_line(
    scene,
    start: np.ndarray,
    end: np.ndarray,
    rgba: tuple[float, ...],
    width: float,
) -> None:
    if scene.ngeom >= scene.maxgeom or np.linalg.norm(end - start) < 1e-9:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_LINE,
        np.zeros(3),
        np.zeros(3),
        np.zeros(9),
        rgba,
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, start, end)
    scene.ngeom += 1


def _draw_targets(viewer, row: dict) -> None:
    scene = viewer.user_scn
    scene.ngeom = 0
    contacts = row.get("contacts", [])
    if not isinstance(contacts, list):
        return
    object_pos = _array(row, "object_pos_m", (3,))
    object_quat = _array(row, "object_quat_wxyz", (4,))
    rotation = Rotation.from_quat(object_quat[[1, 2, 3, 0]]).as_matrix()
    for contact in contacts:
        if not isinstance(contact, dict):
            continue
        point_object = np.asarray(contact.get("point_object_m"), dtype=np.float64)
        normal_object = np.asarray(contact.get("normal_object"), dtype=np.float64)
        if point_object.shape != (3,) or normal_object.shape != (3,):
            continue
        if not np.isfinite(point_object).all() or not np.isfinite(normal_object).all():
            continue
        normal_length = float(np.linalg.norm(normal_object))
        if normal_length < 1e-8:
            continue
        point_world = object_pos + rotation @ point_object
        normal_world = rotation @ (normal_object / normal_length)
        _add_sphere(scene, point_world, _TARGET_COLOR, 0.0025)
        _add_line(scene, point_world, point_world + 0.018 * normal_world, _NORMAL_COLOR, 0.002)


def _pose_label(pose_key: str) -> str:
    return "q (reset posture)" if pose_key == "q_rad" else "q_cmd (position target)"


def _print_candidate(index: int, row: dict, pose_key: str, total: int) -> None:
    contacts = row.get("contacts", [])
    source = row.get("source", "unknown")
    print(
        f"[prism-view] candidate {index}/{total - 1} | {_pose_label(pose_key)} "
        f"| contacts={len(contacts) if isinstance(contacts, list) else 0} | source={source}"
    )
    if "q_cmd_rad" in row:
        q = _array(row, "q_rad", (len(JOINT_NAMES),))
        q_cmd = _array(row, "q_cmd_rad", (len(JOINT_NAMES),))
        print(f"  max |q_cmd-q| = {np.abs(q_cmd - q).max():.5f} rad")


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=_DEFAULT_CANDIDATES)
    parser.add_argument("--candidate-index", type=int, default=0)
    parser.add_argument(
        "--pose",
        choices=("q", "q_cmd"),
        default="q",
        help="initially display the reset posture q or the position target q_cmd",
    )
    parser.add_argument(
        "--hide-collision",
        action="store_true",
        help="start without the cyan collision shell",
    )
    parser.add_argument("--no-view", action="store_true", help="validate and print rows only")
    return parser


def main() -> None:
    args = _make_parser().parse_args()
    candidate_path = _resolve(args.candidates)
    rows = _read_candidates(candidate_path)
    for index, row in enumerate(rows):
        _validate_candidate(row, index)
    if not 0 <= args.candidate_index < len(rows):
        raise ValueError(
            f"--candidate-index must be in [0, {len(rows) - 1}], got {args.candidate_index}"
        )

    print(f"[prism-view] candidates: {candidate_path}")
    print(f"[prism-view] loaded {len(rows)} candidate(s) using the current MuJoCo model")
    model = build_model()
    data = mujoco.MjData(model)
    requested = {
        "index": args.candidate_index,
        "pose": "q_cmd_rad" if args.pose == "q_cmd" and "q_cmd_rad" in rows[args.candidate_index] else "q_rad",
        "show_collision": not args.hide_collision,
    }

    def load() -> None:
        row = rows[requested["index"]]
        _set_pose(model, data, row, requested["pose"])
        _print_candidate(requested["index"], row, requested["pose"], len(rows))

    load()
    if args.no_view:
        return

    def key_callback(key: int) -> None:
        if key == ord("["):
            requested["index"] = max(0, requested["index"] - 1)
        elif key == ord("]"):
            requested["index"] = min(len(rows) - 1, requested["index"] + 1)
        elif key == ord("q"):
            requested["pose"] = "q_rad"
        elif key == ord("m") and "q_cmd_rad" in rows[requested["index"]]:
            requested["pose"] = "q_cmd_rad"
        elif key == ord("c"):
            requested["show_collision"] = not requested["show_collision"]

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        _configure_display(model, viewer, show_collision=requested["show_collision"])
        last_state = None
        viewer.cam.lookat[:] = _array(rows[requested["index"]], "object_pos_m", (3,))
        viewer.cam.distance = 0.30
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -20.0
        while viewer.is_running():
            state = (
                requested["index"],
                requested["pose"],
                requested["show_collision"],
            )
            if state != last_state:
                if requested["pose"] == "q_cmd_rad" and "q_cmd_rad" not in rows[requested["index"]]:
                    requested["pose"] = "q_rad"
                load()
                _configure_display(model, viewer, show_collision=requested["show_collision"])
                viewer.cam.lookat[:] = _array(rows[requested["index"]], "object_pos_m", (3,))
                last_state = (
                    requested["index"],
                    requested["pose"],
                    requested["show_collision"],
                )
            model.geom_rgba[:] = model.geom_rgba
            _draw_targets(viewer, rows[requested["index"]])
            row = rows[requested["index"]]
            pose_name = _pose_label(requested["pose"])
            source = row.get("source", "unknown")
            with viewer.lock():
                viewer.set_texts(
                    (
                        int(mujoco.mjtFontScale.mjFONTSCALE_150),
                        int(mujoco.mjtGridPos.mjGRID_TOPLEFT),
                        (
                            "GaiaPro hexagonal-prism candidate | STATIC\n"
                            f"candidate {requested['index']}/{len(rows) - 1} | {pose_name}\n"
                            f"collision shell: {'ON' if requested['show_collision'] else 'OFF'}\n"
                            f"source: {source}\n"
                            "[/]: candidate   q: q_rad   m: q_cmd_rad   c: collision shell\n"
                            "red points: generated contact targets; yellow: outward normals"
                        ),
                        "",
                    )
                )
            viewer.sync()
            time.sleep(1 / 30)


if __name__ == "__main__":
    main()
