# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Import upstream Lightning Grasp candidates into a non-training artifact.

The upstream batch stores the object pose as ``object_local -> hand_base``.
PoseReach stores object poses in the current environment/world frame, so this
tool applies an explicit ``world_from_hand_base`` transform and writes an
intermediate artifact.  It deliberately does not write the 32-column PoseReach
cache format or mark any candidate as qualified for training.

The rest of the route is ``validate_lightning_import.py`` (static geometry
screen) and then ``validate_lightning_paper_gate.py`` (2 s dynamic hold, which is
what actually writes the cache).  Nothing here decides whether a grasp is good;
it decides whether the file is *readable* and *in the right frame*, and fails
loudly when it is not -- a mis-framed candidate set would otherwise import
cleanly and put every object in the wrong place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from stella_reorientation.assets.robots.Gaiapro_Right.joint_names import (
  GAIA_PRO_SIM_JOINT_NAMES_21,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.hammer_lightning_constants import (
  LIGHTNING_HAMMER_HAND_Y_DEG,
)
from stella_reorientation.tasks.pose_reach.scripts.gaiapro_grasp_scene import (
  GAIA_PRO_GRASP_ROBOT_INIT_STATE,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[5]
_GAIAPRO_XML = (
  _PROJECT_ROOT / "src/stella_reorientation/assets/robots/Gaiapro_Right/gaiapro_right.xml"
)

_EXPECTED_METADATA = {
  "format": "lightning_grasp_batch_v1",
  "robot": "gaiapro_right",
  "object_pose_convention": "object_local_to_hand_base_frame",
  "q_convention": "active_joint_order_in_joint_names",
  "q_units": "radian",
}
_OPTIONAL_ARRAYS = (
  "source_group",
  "source_index",
  "ranking_score",
  "candidate_pool_index",
)
_Q_COMMAND_KEYS = ("q_cmd_rad", "q_cmd")


def _resolve_project_path(value: str | Path) -> Path:
  path = Path(value).expanduser()
  return path if path.is_absolute() else _PROJECT_ROOT / path


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def _finite_array(value: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
  array = np.asarray(value)
  if shape is not None and array.shape != shape:
    raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
  if not np.issubdtype(array.dtype, np.number):
    raise ValueError(f"{name} must be numeric")
  array = array.astype(np.float64, copy=False)
  if not np.isfinite(array).all():
    raise ValueError(f"{name} contains non-finite values")
  return array


def _validate_rotation_matrices(poses: np.ndarray) -> None:
  rotations = poses[:, :3, :3]
  identity = np.eye(3, dtype=np.float64)
  products = np.einsum("nij,nkj->nik", rotations, rotations)
  determinants = np.linalg.det(rotations)
  if not np.allclose(products, identity[None], atol=2e-5, rtol=0.0):
    raise ValueError("object_pose contains a non-orthonormal rotation matrix")
  if not np.allclose(determinants, 1.0, atol=2e-5, rtol=0.0):
    raise ValueError("object_pose contains a rotation with determinant != +1")
  if not np.allclose(poses[:, 3, :], [0.0, 0.0, 0.0, 1.0], atol=2e-5, rtol=0.0):
    raise ValueError("object_pose must use homogeneous last rows [0, 0, 0, 1]")


def validate_metadata(metadata: dict[str, Any]) -> tuple[str, ...]:
  """Validate the upstream metadata and return its active joint order."""
  if not isinstance(metadata, dict):
    raise ValueError("metadata must be a JSON object")
  for key, expected in _EXPECTED_METADATA.items():
    if metadata.get(key) != expected:
      raise ValueError(
        f"metadata.{key} must be {expected!r}, got {metadata.get(key)!r}"
      )
  names = metadata.get("joint_names")
  if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
    raise ValueError("metadata.joint_names must be a list of strings")
  active_names = tuple(names)
  expected_names = tuple(GAIA_PRO_SIM_JOINT_NAMES_21)
  if active_names != expected_names:
    raise ValueError(
      "metadata.joint_names does not match the GaiaPro 21-joint contract: "
      f"expected {expected_names}, got {active_names}"
    )
  return active_names


def _validate_optional_array(name: str, value: np.ndarray, count: int) -> np.ndarray:
  if value.shape != (count,):
    raise ValueError(f"{name} must have shape ({count},), got {value.shape}")
  if name == "source_group":
    if value.dtype.kind not in {"U", "S"}:
      raise ValueError("source_group must be a string array")
    return value.astype(str)
  if not np.issubdtype(value.dtype, np.number):
    raise ValueError(f"{name} must be numeric")
  if not np.isfinite(value.astype(np.float64)).all():
    raise ValueError(f"{name} contains non-finite values")
  if name in {"source_index", "candidate_pool_index"}:
    if not np.equal(value, np.floor(value)).all():
      raise ValueError(f"{name} must contain integer values")
    return value.astype(np.int64)
  return value.astype(np.float32)


def load_joint_limits(xml_path: Path = _GAIAPRO_XML) -> np.ndarray:
  """Load the current GaiaPro MJCF limits in the canonical 21-joint order."""
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  limits = []
  for name in GAIA_PRO_SIM_JOINT_NAMES_21:
    joint_id = model.joint(name).id
    if not bool(model.jnt_limited[joint_id]):
      raise ValueError(f"GaiaPro joint {name} is not limited in {xml_path}")
    limits.append(model.jnt_range[joint_id])
  return np.asarray(limits, dtype=np.float64)


def validate_joint_limits(
  q_rad: np.ndarray,
  joint_limits: np.ndarray,
  tolerance_rad: float = 1e-6,
) -> dict[str, Any]:
  limits = _finite_array(joint_limits, "joint_limits", (len(GAIA_PRO_SIM_JOINT_NAMES_21), 2))
  if not np.isfinite(tolerance_rad) or tolerance_rad < 0.0:
    raise ValueError("tolerance_rad must be finite and non-negative")
  below = np.maximum(limits[:, 0][None, :] - q_rad, 0.0)
  above = np.maximum(q_rad - limits[:, 1][None, :], 0.0)
  violations = np.maximum(below, above)
  max_violation = float(violations.max(initial=0.0))
  violating_rows = np.flatnonzero(np.any(violations > tolerance_rad, axis=1))
  return {
    "checked": True,
    "tolerance_rad": float(tolerance_rad),
    "max_violation_rad": max_violation,
    "violating_row_count": int(len(violating_rows)),
    "violating_rows": violating_rows.astype(int).tolist(),
  }


def _default_hand_transform() -> tuple[np.ndarray, str | None]:
  """The world-from-hand-base transform of the grasp-search scene.

  The reported ``hand_y_deg`` is checked against the scene's own root rotation
  rather than written down twice: the transform expresses every imported object
  pose, and the same number is what the paper gate stamps into the cache rows as
  the wrist the hand resets to. If the two ever disagreed, every row would reset
  the hand to a wrist the object pose was never expressed in -- and the grasp
  would be off by that rotation, silently, at every reset.
  """
  position = np.asarray(GAIA_PRO_GRASP_ROBOT_INIT_STATE.pos, dtype=np.float64)
  quaternion = np.asarray(GAIA_PRO_GRASP_ROBOT_INIT_STATE.rot, dtype=np.float64)
  # Compare rotation MATRICES, not Euler angles: the pose is a pure -90 deg Y
  # rotation, which is gimbal lock for an xyz decomposition -- ``as_euler``
  # warns and pins the third angle to zero, so an Euler round-trip would be
  # checking a convention rather than the rotation.
  actual = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
  expected = Rotation.from_euler("y", LIGHTNING_HAMMER_HAND_Y_DEG, degrees=True)
  if not np.allclose(actual.as_matrix(), expected.as_matrix(), atol=1e-9, rtol=0.0):
    raise ValueError(
      f"the grasp-search scene's root rotation is {actual.as_matrix().tolist()} but "
      f"the cache rows declare hand_y_deg = {LIGHTNING_HAMMER_HAND_Y_DEG} "
      f"({expected.as_matrix().tolist()}). These must agree: the transform below "
      "expresses every imported object pose in the hand frame, and the row's "
      "hand_y_deg is the wrist a reset puts the hand back at."
    )
  return _make_transform(position, quaternion), float(LIGHTNING_HAMMER_HAND_Y_DEG)


def _make_transform(position: np.ndarray, quaternion_wxyz: np.ndarray) -> np.ndarray:
  position = _finite_array(position, "hand_root_pos", (3,))
  quaternion = _finite_array(quaternion_wxyz, "hand_root_quat_wxyz", (4,))
  norm = float(np.linalg.norm(quaternion))
  if not np.isclose(norm, 1.0, atol=2e-5, rtol=0.0):
    raise ValueError(f"hand_root_quat_wxyz must be normalized, got norm {norm}")
  rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
  transform = np.eye(4, dtype=np.float64)
  transform[:3, :3] = rotation
  transform[:3, 3] = position
  return transform


def resolve_hand_transform(
  hand_root_pos: list[float] | tuple[float, ...] | np.ndarray | None = None,
  hand_root_quat_wxyz: list[float] | tuple[float, ...] | np.ndarray | None = None,
  hand_y_deg: float | None = None,
) -> tuple[np.ndarray, float | None]:
  """Resolve the explicit world-from-hand-base transform used by the import."""
  if hand_y_deg is not None and hand_root_quat_wxyz is not None:
    raise ValueError("use either hand_y_deg or hand_root_quat_wxyz, not both")
  if hand_root_pos is None and hand_root_quat_wxyz is None and hand_y_deg is None:
    return _default_hand_transform()
  if hand_root_pos is None:
    hand_root_pos = GAIA_PRO_GRASP_ROBOT_INIT_STATE.pos
  if hand_y_deg is not None:
    if not np.isfinite(hand_y_deg):
      raise ValueError("hand_y_deg must be finite")
    quaternion = Rotation.from_euler("y", hand_y_deg, degrees=True).as_quat()[[3, 0, 1, 2]]
    return _make_transform(np.asarray(hand_root_pos), quaternion), float(hand_y_deg)
  if hand_root_quat_wxyz is None:
    raise AssertionError("unreachable hand transform branch")
  return _make_transform(np.asarray(hand_root_pos), np.asarray(hand_root_quat_wxyz)), None


def load_lightning_grasps(
  input_path: Path,
  metadata_path: Path,
  world_from_hand_base: np.ndarray,
  joint_limits: np.ndarray | None = None,
  joint_limit_tolerance_rad: float = 1e-6,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
  """Load, validate and transform an upstream Lightning Grasp batch."""
  try:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as exc:
    raise ValueError(f"cannot read metadata {metadata_path}: {exc}") from exc
  joint_names = validate_metadata(metadata)

  transform = _finite_array(world_from_hand_base, "world_from_hand_base", (4, 4))
  if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=2e-5, rtol=0.0):
    raise ValueError("world_from_hand_base must be homogeneous")

  try:
    archive = np.load(input_path, allow_pickle=False)
  except (OSError, ValueError) as exc:
    raise ValueError(f"cannot load Lightning Grasp NPZ {input_path}: {exc}") from exc
  with archive:
    missing = {"q", "object_pose"}.difference(archive.files)
    if missing:
      raise ValueError(f"Lightning Grasp NPZ is missing required arrays: {sorted(missing)}")
    q = _finite_array(archive["q"], "q")
    poses = _finite_array(archive["object_pose"], "object_pose")

    if q.ndim != 2 or q.shape[1] != len(joint_names):
      raise ValueError(f"q must have shape (N, {len(joint_names)}), got {q.shape}")
    if poses.shape != (len(q), 4, 4):
      raise ValueError(f"object_pose must have shape ({len(q)}, 4, 4), got {poses.shape}")
    _validate_rotation_matrices(poses)

    command_keys = [name for name in _Q_COMMAND_KEYS if name in archive.files]
    if len(command_keys) > 1:
      raise ValueError(
        "Lightning Grasp NPZ must contain at most one executable command array: "
        f"found {command_keys}"
      )
    if command_keys:
      command_key = command_keys[0]
      q_cmd = _finite_array(archive[command_key], command_key)
      if q_cmd.shape != q.shape:
        raise ValueError(f"{command_key} must have shape {q.shape}, got {q_cmd.shape}")
      q_command_source = "imported_q_cmd"
    else:
      command_key = None
      q_cmd = q.copy()
      q_command_source = "identity_q_to_q_cmd"

    output: dict[str, np.ndarray] = {
      "q_rad": q.astype(np.float32),
      "q_cmd_rad": q_cmd.astype(np.float32),
      "q_command_source": np.full(len(q), q_command_source, dtype="<U24"),
      "source_object_pose": poses.astype(np.float32),
    }
    for name in _OPTIONAL_ARRAYS:
      if name in archive.files:
        output[name] = _validate_optional_array(name, archive[name], len(q))
    if "source_index" not in output:
      output["source_index"] = np.arange(len(q), dtype=np.int64)
    if "source_group" not in output:
      output["source_group"] = np.full(len(q), "unknown", dtype="<U7")

  transformed = np.einsum("ij,njk->nik", transform, poses)
  output["object_pos_m"] = transformed[:, :3, 3].astype(np.float32)
  output["object_quat_wxyz"] = np.asarray(
    [Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]] for pose in transformed],
    dtype=np.float32,
  )
  output["world_from_hand_base"] = transform.astype(np.float64)

  if joint_limits is None:
    joint_report = {
      "checked": False,
      "tolerance_rad": float(joint_limit_tolerance_rad),
      "max_violation_rad": None,
      "violating_row_count": None,
      "violating_rows": [],
    }
  else:
    joint_report = validate_joint_limits(
      q,
      joint_limits,
      tolerance_rad=joint_limit_tolerance_rad,
    )
    if joint_report["violating_row_count"]:
      raise ValueError(
        "Lightning Grasp q violates current GaiaPro joint limits: "
        f"rows={joint_report['violating_rows']}"
      )
    q_cmd_joint_report = validate_joint_limits(
      q_cmd,
      joint_limits,
      tolerance_rad=joint_limit_tolerance_rad,
    )
    if q_cmd_joint_report["violating_row_count"]:
      raise ValueError(
        "Lightning Grasp q_cmd violates current GaiaPro joint limits: "
        f"rows={q_cmd_joint_report['violating_rows']}"
      )

  if joint_limits is None:
    q_cmd_joint_report = {
      "checked": False,
      "tolerance_rad": float(joint_limit_tolerance_rad),
      "max_violation_rad": None,
      "violating_row_count": None,
      "violating_rows": [],
    }

  report = {
    "stage": "imported_only",
    "qualification_status": "not_qualified",
    "training_cache_exported": False,
    "candidate_count": int(len(q)),
    "source_npz_keys": sorted(archive.files),
    "source_metadata": metadata,
    "joint_names": list(joint_names),
    "joint_limit_check": joint_report,
    "q_command": {
      "source": q_command_source,
      "source_key": command_key,
      "independent_array_present": command_key is not None,
      "joint_limit_check": q_cmd_joint_report,
    },
    "frame_transform": {
      "source_convention": metadata["object_pose_convention"],
      "target_convention": "object_local_to_pose_reach_env_frame",
      "world_from_hand_base": transform.tolist(),
    },
  }
  return output, report


def write_import_artifacts(
  arrays: dict[str, np.ndarray],
  report: dict[str, Any],
  input_path: Path,
  metadata_path: Path,
  output_path: Path,
  report_path: Path,
  jsonl_path: Path,
) -> None:
  """Write NPZ, per-row JSONL diagnostics and a provenance sidecar."""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  report_path.parent.mkdir(parents=True, exist_ok=True)
  jsonl_path.parent.mkdir(parents=True, exist_ok=True)

  np.savez_compressed(output_path, **arrays)
  rows = []
  count = len(arrays["q_rad"])
  for index in range(count):
    row = {
      "stage": "imported_only",
      "qualification_status": "not_qualified",
      "source_row": int(index),
      "source_index": int(arrays["source_index"][index]),
      "source_group": str(arrays["source_group"][index]),
      "q_rad": arrays["q_rad"][index].astype(float).tolist(),
      "q_cmd_rad": arrays["q_cmd_rad"][index].astype(float).tolist(),
      "q_command_source": str(arrays["q_command_source"][index]),
      "object_pos_m": arrays["object_pos_m"][index].astype(float).tolist(),
      "object_quat_wxyz": arrays["object_quat_wxyz"][index].astype(float).tolist(),
      "source_object_pose_hand_base": arrays["source_object_pose"][index].astype(float).tolist(),
      "cache_eligible": False,
    }
    for name in ("candidate_pool_index", "ranking_score"):
      if name in arrays:
        row[name] = arrays[name][index].item()
    rows.append(row)
  with jsonl_path.open("w", encoding="utf-8") as stream:
    for row in rows:
      stream.write(json.dumps(row, allow_nan=False) + "\n")

  complete_report = dict(report)
  complete_report["source"] = {
    "npz_filename": input_path.name,
    "npz_sha256": _sha256(input_path),
    "metadata_filename": metadata_path.name,
    "metadata_sha256": _sha256(metadata_path),
  }
  complete_report["outputs"] = {
    "npz_filename": output_path.name,
    "jsonl_filename": jsonl_path.name,
    "report_filename": report_path.name,
  }
  report_path.write_text(
    json.dumps(complete_report, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
  )


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input", required=True, type=Path, help="upstream grasps.npz")
  parser.add_argument("--metadata", required=True, type=Path, help="upstream metadata JSON")
  parser.add_argument("--output", required=True, type=Path, help="intermediate output NPZ")
  parser.add_argument("--report", type=Path, help="JSON provenance sidecar")
  parser.add_argument("--jsonl", type=Path, help="per-candidate imported-only JSONL")
  parser.add_argument("--hand-root-pos", nargs=3, type=float, metavar=("X", "Y", "Z"))
  parser.add_argument(
    "--hand-root-quat-wxyz",
    nargs=4,
    type=float,
    metavar=("W", "X", "Y", "Z"),
  )
  parser.add_argument("--hand-y-deg", type=float, help="derive the root quaternion from Y rotation")
  parser.add_argument(
    "--joint-limit-tolerance-rad",
    type=float,
    default=1e-6,
  )
  return parser


def main(argv: list[str] | None = None) -> None:
  args = build_parser().parse_args(argv)
  input_path = _resolve_project_path(args.input).resolve(strict=True)
  metadata_path = _resolve_project_path(args.metadata).resolve(strict=True)
  output_path = _resolve_project_path(args.output)
  report_path = _resolve_project_path(args.report) if args.report else output_path.with_suffix(".json")
  jsonl_path = _resolve_project_path(args.jsonl) if args.jsonl else output_path.with_suffix(".jsonl")

  world_from_hand_base, hand_y_deg = resolve_hand_transform(
    hand_root_pos=args.hand_root_pos,
    hand_root_quat_wxyz=args.hand_root_quat_wxyz,
    hand_y_deg=args.hand_y_deg,
  )
  joint_limits = load_joint_limits()
  arrays, report = load_lightning_grasps(
    input_path,
    metadata_path,
    world_from_hand_base,
    joint_limits=joint_limits,
    joint_limit_tolerance_rad=args.joint_limit_tolerance_rad,
  )
  report["frame_transform"]["hand_y_deg"] = hand_y_deg
  write_import_artifacts(
    arrays,
    report,
    input_path,
    metadata_path,
    output_path,
    report_path,
    jsonl_path,
  )
  print(
    f"[lightning-import] imported={len(arrays['q_rad'])} "
    f"output={output_path} jsonl={jsonl_path} report={report_path} "
    "qualification=not_qualified"
  )


if __name__ == "__main__":
  main()
