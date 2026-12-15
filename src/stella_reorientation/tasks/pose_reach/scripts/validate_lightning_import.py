# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Validate imported Lightning Grasp candidates against the GaiaPro hammer scene.

This is a static geometry screening stage.  It consumes the intermediate NPZ
written by ``import_lightning_grasps.py`` and deliberately does not produce a
PoseReach training cache.  The strict and relaxed labels refer only to the
initial MuJoCo contact geometry; they do not prove force closure, dynamic
retention, or hardware executability.

Two things differ from the prism original, both because the hammer collides as
**three convex hulls** (``hammer`` / ``hammer_butt`` / ``hammer_head``) where the
prism is one mesh:

  * every object-side test ranges over all three, and a contact is hand-object
    when it touches any of them;
  * hull-to-hull contact is expected and is not a defect. The hulls are cut to
    cover the part's volume exactly, and the butt/head pair is double-covered at
    the cut plane by construction (see ``hammer_cfg``), so self-contacts are
    counted for diagnosis and excluded from classification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from mjlab.scene import Scene, SceneCfg
from stella_reorientation.assets.objects.inhand_object.hammer_cfg import (
  get_hammer_cfg,
)
from stella_reorientation.assets.robots import get_gaiapro_hand_cfg
from stella_reorientation.assets.robots.Gaiapro_Right.joint_names import (
  GAIA_PRO_SIM_JOINT_NAMES_21,
)
from stella_reorientation.tasks.pose_reach.scripts.gaiapro_grasp_scene import (
  GAIA_PRO_GRASP_ROBOT_INIT_STATE,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[5]
_FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
_FINGER_RE = re.compile(r"^right_(thumb|index|middle|ring|little)_link_\d+_col$")

#: The hammer's collision meshes, in ``hammer_cfg`` registration order. Named
#: explicitly rather than discovered by a ``_col`` suffix (the hammer's do not
#: have one): a renamed hull should fail here, loudly, instead of silently
#: dropping out of the contact test and making every candidate look contact-free.
_OBJECT_COLLISION_GEOMS = ("hammer", "hammer_butt", "hammer_head")


def build_model():
  """Build the same source-aligned GaiaPro/hammer MJCF scene used by PoseReach."""
  cfg = SceneCfg(num_envs=1, env_spacing=2.0)
  cfg.entities = {
    "robot": get_gaiapro_hand_cfg(),
    "object": get_hammer_cfg(),
  }
  cfg.entities["robot"].init_state = GAIA_PRO_GRASP_ROBOT_INIT_STATE
  return Scene(cfg, device="cpu").compile()


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def _finite_array(value: Any, name: str, shape: tuple[int, ...]) -> np.ndarray:
  array = np.asarray(value)
  if array.shape != shape or not np.issubdtype(array.dtype, np.number):
    raise ValueError(f"{name} must be numeric with shape {shape}, got {array.shape}")
  array = array.astype(np.float64, copy=False)
  if not np.isfinite(array).all():
    raise ValueError(f"{name} contains non-finite values")
  return array


def load_imported_arrays(path: Path) -> dict[str, np.ndarray]:
  """Read and validate the importer artifact without accepting cache files."""
  try:
    archive = np.load(path, allow_pickle=False)
  except (OSError, ValueError) as exc:
    raise ValueError(f"cannot load imported Lightning artifact {path}: {exc}") from exc
  with archive:
    required = {"q_rad", "object_pos_m", "object_quat_wxyz", "world_from_hand_base"}
    missing = required.difference(archive.files)
    if missing:
      raise ValueError(f"imported artifact is missing arrays: {sorted(missing)}")
    q = np.asarray(archive["q_rad"])
    if q.ndim != 2 or q.shape[1] != len(GAIA_PRO_SIM_JOINT_NAMES_21):
      raise ValueError(
        f"q_rad must have shape (N, {len(GAIA_PRO_SIM_JOINT_NAMES_21)}), got {q.shape}"
      )
    count = q.shape[0]
    arrays = {
      "q_rad": _finite_array(q, "q_rad", (count, len(GAIA_PRO_SIM_JOINT_NAMES_21))),
      "object_pos_m": _finite_array(archive["object_pos_m"], "object_pos_m", (count, 3)),
      "object_quat_wxyz": _finite_array(
        archive["object_quat_wxyz"], "object_quat_wxyz", (count, 4)
      ),
      # The frame the two pose arrays above are expressed in. Carried so a
      # consumer can recover the *base-frame* pose without re-deriving the
      # transform, which is what the handle-orientation screen reads.
      "world_from_hand_base": _finite_array(
        archive["world_from_hand_base"], "world_from_hand_base", (4, 4)
      ),
    }
    norms = np.linalg.norm(arrays["object_quat_wxyz"], axis=1)
    if not np.allclose(norms, 1.0, atol=2e-5, rtol=0.0):
      raise ValueError("object_quat_wxyz contains a non-normalized quaternion")
    for name in ("source_index", "candidate_pool_index", "ranking_score"):
      if name not in archive.files:
        continue
      optional = np.asarray(archive[name])
      if optional.shape != (count,):
        raise ValueError(f"{name} must have shape ({count},), got {optional.shape}")
      arrays[name] = optional.copy()
    if "source_group" in archive.files:
      source_group = np.asarray(archive["source_group"])
      if source_group.shape != (count,):
        raise ValueError(f"source_group must have shape ({count},), got {source_group.shape}")
      arrays["source_group"] = source_group.astype(str)
  return arrays


def _robot_collision_geoms(model) -> tuple[int, ...]:
  return tuple(
    geom_id
    for geom_id in range(model.ngeom)
    if (model.geom(geom_id).name or "").startswith("robot/")
    and (model.geom(geom_id).name or "").endswith("_col")
  )


def _object_collision_geoms(model) -> tuple[int, ...]:
  """The hammer's collision hulls, and a check that none was left out.

  The second half matters: a new collidable geom added to ``hammer_cfg`` without
  being listed above would make every candidate miss the contact it creates, and
  the screen would quietly pass grasps it never measured.
  """
  geoms = tuple(model.geom(f"object/{name}").id for name in _OBJECT_COLLISION_GEOMS)
  collidable = {
    geom_id
    for geom_id in range(model.ngeom)
    if (model.geom(geom_id).name or "").startswith("object/")
    and model.geom_contype[geom_id] != 0
  }
  if collidable != set(geoms):
    extra = sorted(
      (model.geom(geom_id).name or str(geom_id)) for geom_id in collidable - set(geoms)
    )
    raise ValueError(
      f"the hammer has collidable object geoms this screen does not measure: {extra}. "
      "Add them to _OBJECT_COLLISION_GEOMS."
    )
  return geoms


def _geom_name(model, geom_id: int) -> str:
  name = model.geom(geom_id).name
  if not name:
    raise ValueError(f"collision geom {geom_id} has no name")
  return name.removeprefix("robot/")


def _contact_group(geom_name: str) -> str:
  if geom_name == "right_base_link_col":
    return "palm"
  match = _FINGER_RE.fullmatch(geom_name)
  if match is None:
    raise ValueError(f"unexpected GaiaPro collision geom name: {geom_name}")
  return match.group(1)


def _joint_limit_report(model, q_rad: np.ndarray, tolerance_rad: float) -> dict[str, Any]:
  violations: list[dict[str, Any]] = []
  max_violation = 0.0
  for name, angle in zip(GAIA_PRO_SIM_JOINT_NAMES_21, q_rad, strict=True):
    joint_id = model.joint(f"robot/{name}").id
    if not bool(model.jnt_limited[joint_id]):
      raise ValueError(f"GaiaPro joint {name} is not limited")
    lower, upper = model.jnt_range[joint_id]
    violation = max(float(lower - angle), float(angle - upper), 0.0)
    max_violation = max(max_violation, violation)
    if violation > tolerance_rad:
      violations.append(
        {
          "joint_name": name,
          "angle_rad": float(angle),
          "lower_rad": float(lower),
          "upper_rad": float(upper),
          "violation_rad": violation,
        }
      )
  return {
    "valid": not violations,
    "tolerance_rad": float(tolerance_rad),
    "max_violation_rad": max_violation,
    "violations": violations,
  }


def _set_candidate_state(model, data, q_rad: np.ndarray, object_pos: np.ndarray, object_quat: np.ndarray) -> None:
  data.qpos[:] = model.key_qpos[0]
  data.qvel[:] = 0.0
  for name, angle in zip(GAIA_PRO_SIM_JOINT_NAMES_21, q_rad, strict=True):
    joint_id = model.joint(f"robot/{name}").id
    data.qpos[int(model.jnt_qposadr[joint_id])] = angle
  object_joint = model.joint("object/object_freejoint")
  qadr = int(object_joint.qposadr[0])
  data.qpos[qadr : qadr + 3] = object_pos
  data.qpos[qadr + 3 : qadr + 7] = object_quat
  mujoco.mj_forward(model, data)


def _surface_distance_report(
  model, data, object_geoms: tuple[int, ...], hand_geoms: tuple[int, ...]
) -> dict[str, Any]:
  """Nearest signed surface distance over every (hull, hand geom) pair.

  The minimum over pairs, not a per-hull report: which hull happens to be closest
  is a property of the grasp's location on the part, and the question this answers
  is only "how far is the closest piece of hammer from the hand".
  """
  distances: list[tuple[float, str]] = []
  for object_geom in object_geoms:
    for geom_id in hand_geoms:
      fromto = np.empty(6, dtype=np.float64)
      distance = float(mujoco.mj_geomDistance(model, data, object_geom, geom_id, 1.0, fromto))
      distances.append((distance, _geom_name(model, geom_id)))
  nearest_distance, nearest_geom = min(distances, key=lambda item: item[0])
  nearest_gap = max(nearest_distance, 0.0)
  nearest_overlap = max(-nearest_distance, 0.0)
  return {
    "nearest_surface_distance_m": nearest_distance,
    "nearest_surface_gap_m": nearest_gap,
    "nearest_surface_overlap_m": nearest_overlap,
    "nearest_surface_geom": nearest_geom,
    "per_geom_signed_distance_m": {
      name: distance for distance, name in sorted(distances, key=lambda item: item[1])
    },
  }


def measure_candidate(
  model,
  arrays: dict[str, np.ndarray],
  row: int,
  *,
  strict_penetration_m: float = 0.0002,
  relaxed_penetration_m: float = 0.001,
  joint_limit_tolerance_rad: float = 1e-6,
  min_contacting_fingers: int = 2,
) -> dict[str, Any]:
  """Measure one imported candidate in the compiled source-aligned scene."""
  if strict_penetration_m < 0.0 or relaxed_penetration_m < strict_penetration_m:
    raise ValueError("penetration thresholds must satisfy 0 <= strict <= relaxed")
  if joint_limit_tolerance_rad < 0.0 or min_contacting_fingers < 1:
    raise ValueError("joint tolerance must be nonnegative and finger count must be positive")

  q_rad = arrays["q_rad"][row]
  object_pos = arrays["object_pos_m"][row]
  object_quat = arrays["object_quat_wxyz"][row]
  joint_limits = _joint_limit_report(model, q_rad, joint_limit_tolerance_rad)
  data = mujoco.MjData(model)
  _set_candidate_state(model, data, q_rad, object_pos, object_quat)

  object_geoms = _object_collision_geoms(model)
  object_geom_set = set(object_geoms)
  hand_geoms = _robot_collision_geoms(model)
  hand_geom_set = set(hand_geoms)
  object_contacts: list[dict[str, Any]] = []
  hand_hand_contacts: list[dict[str, Any]] = []
  object_self_contacts: list[dict[str, Any]] = []
  finger_contact_counts = {name: 0 for name in (*_FINGER_NAMES, "palm")}
  for contact_index, contact in enumerate(data.contact[: data.ncon]):
    geom_pair = {int(contact.geom1), int(contact.geom2)}
    distance = float(contact.dist)
    on_object = geom_pair & object_geom_set
    on_hand = geom_pair & hand_geom_set
    if on_object and on_hand:
      hand_geom = next(iter(on_hand))
      hand_name = _geom_name(model, int(hand_geom))
      group = _contact_group(hand_name)
      finger_contact_counts[group] += 1
      object_contacts.append(
        {
          "contact_index": contact_index,
          "hand_geom": hand_name,
          "object_geom": model.geom(next(iter(on_object))).name.removeprefix("object/"),
          "distance_m": distance,
          "penetration_m": max(-distance, 0.0),
          "group": group,
        }
      )
    elif on_object == object_geom_set and len(object_geom_set) > 1 and not on_hand:
      # Hull-to-hull. Expected: the butt and head hulls are double-covered at the
      # cut plane by construction, so this is a property of the asset, not of the
      # candidate. Recorded so an unexpected pairing is visible, never classified.
      object_self_contacts.append(
        {
          "contact_index": contact_index,
          "geoms": sorted(
            model.geom(geom_id).name.removeprefix("object/") for geom_id in geom_pair
          ),
          "distance_m": distance,
        }
      )
    elif geom_pair <= hand_geom_set:
      hand_name_1 = _geom_name(model, int(contact.geom1))
      hand_name_2 = _geom_name(model, int(contact.geom2))
      hand_hand_contacts.append(
        {
          "contact_index": contact_index,
          "geom1": hand_name_1,
          "geom2": hand_name_2,
          "distance_m": distance,
          "penetration_m": max(-distance, 0.0),
        }
      )

  max_hand_object_penetration = max(
    (contact["penetration_m"] for contact in object_contacts),
    default=0.0,
  )
  max_hand_hand_penetration = max(
    (contact["penetration_m"] for contact in hand_hand_contacts),
    default=0.0,
  )
  contacting_fingers = [
    name for name in _FINGER_NAMES if finger_contact_counts[name] > 0
  ]
  surface = _surface_distance_report(model, data, object_geoms, hand_geoms)
  common_valid = bool(
    joint_limits["valid"]
    and object_contacts
    and len(contacting_fingers) >= min_contacting_fingers
  )
  strict_valid = bool(
    common_valid
    and max_hand_object_penetration <= strict_penetration_m
    and max_hand_hand_penetration <= strict_penetration_m
  )
  relaxed_valid = bool(
    common_valid
    and max_hand_object_penetration <= relaxed_penetration_m
    and max_hand_hand_penetration <= relaxed_penetration_m
  )
  if strict_valid:
    classification = "strict_geometry_valid"
  elif relaxed_valid:
    classification = "relaxed_geometry_valid"
  else:
    classification = "invalid"
  return {
    "stage": "geometry_checked_only",
    "qualification_status": classification,
    "cache_eligible": False,
    "strict_geometry_valid": strict_valid,
    "relaxed_geometry_valid": relaxed_valid,
    "joint_limits": joint_limits,
    "hand_object_contact_count": len(object_contacts),
    "contacting_fingers": contacting_fingers,
    "contacting_finger_count": len(contacting_fingers),
    "finger_contact_counts": finger_contact_counts,
    "hand_object_contacts": object_contacts,
    "hand_hand_contact_count": len(hand_hand_contacts),
    "max_hand_object_penetration_m": max_hand_object_penetration,
    "max_hand_hand_penetration_m": max_hand_hand_penetration,
    "hand_hand_contacts": hand_hand_contacts,
    "object_self_contact_count": len(object_self_contacts),
    "object_self_contacts": object_self_contacts,
    "strict_penetration_threshold_m": float(strict_penetration_m),
    "relaxed_penetration_threshold_m": float(relaxed_penetration_m),
    "surface_distance": surface,
    "surface_distance_is_diagnostic_only": True,
  }


def _validate_thresholds(args: argparse.Namespace) -> None:
  values = np.asarray(
    [args.strict_penetration_m, args.relaxed_penetration_m, args.joint_limit_tolerance_rad],
    dtype=np.float64,
  )
  if not np.isfinite(values).all() or np.any(values < 0.0):
    raise ValueError("thresholds must be finite and nonnegative")
  if args.relaxed_penetration_m < args.strict_penetration_m:
    raise ValueError("relaxed penetration must be >= strict penetration")
  if args.min_contacting_fingers < 1 or args.min_contacting_fingers > len(_FINGER_NAMES):
    raise ValueError("min-contacting-fingers must be between 1 and 5")


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input", required=True, type=Path, help="importer NPZ artifact")
  parser.add_argument("--output", required=True, type=Path, help="per-candidate diagnostic JSONL")
  parser.add_argument("--summary", type=Path, help="summary JSON; defaults to output with .json")
  parser.add_argument("--strict-penetration-mm", type=float, default=0.2)
  parser.add_argument("--relaxed-penetration-mm", type=float, default=1.0)
  parser.add_argument("--joint-limit-tolerance-rad", type=float, default=1e-6)
  parser.add_argument("--min-contacting-fingers", type=int, default=2)
  parser.add_argument(
    "--fail-on-invalid",
    action="store_true",
    help="return exit code 1 if any candidate is not relaxed-geometry-valid",
  )
  return parser


def main(argv: list[str] | None = None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)
  args.strict_penetration_m = args.strict_penetration_mm / 1000.0
  args.relaxed_penetration_m = args.relaxed_penetration_mm / 1000.0
  try:
    _validate_thresholds(args)
    input_path = args.input.expanduser()
    if not input_path.is_absolute():
      input_path = _PROJECT_ROOT / input_path
    input_path = input_path.resolve(strict=True)
    output_path = args.output.expanduser()
    if not output_path.is_absolute():
      output_path = _PROJECT_ROOT / output_path
    summary_path = args.summary.expanduser() if args.summary else output_path.with_suffix(".json")
    if not summary_path.is_absolute():
      summary_path = _PROJECT_ROOT / summary_path
    arrays = load_imported_arrays(input_path)
    model = build_model()
    results = [
      measure_candidate(
        model,
        arrays,
        row,
        strict_penetration_m=args.strict_penetration_m,
        relaxed_penetration_m=args.relaxed_penetration_m,
        joint_limit_tolerance_rad=args.joint_limit_tolerance_rad,
        min_contacting_fingers=args.min_contacting_fingers,
      )
      for row in range(len(arrays["q_rad"]))
    ]
  except (OSError, ValueError, KeyError) as exc:
    parser.error(str(exc))

  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open("w", encoding="utf-8") as stream:
    for row, result in enumerate(results):
      record = {
        "row": row,
        "source_index": int(arrays["source_index"][row])
        if "source_index" in arrays
        else row,
        **result,
      }
      stream.write(json.dumps(record, allow_nan=False) + "\n")

  counts = {
    status: sum(result["qualification_status"] == status for result in results)
    for status in ("strict_geometry_valid", "relaxed_geometry_valid", "invalid")
  }
  summary = {
    "stage": "geometry_checked_only",
    "qualification_status": "not_qualified",
    "training_cache_exported": False,
    "cache_eligible": False,
    "candidate_count": len(results),
    "classification_counts": counts,
    "thresholds": {
      "strict_penetration_m": args.strict_penetration_m,
      "relaxed_penetration_m": args.relaxed_penetration_m,
      "joint_limit_tolerance_rad": args.joint_limit_tolerance_rad,
      "min_contacting_fingers": args.min_contacting_fingers,
    },
    "source": {
      "imported_npz": input_path.name,
      "imported_npz_sha256": _sha256(input_path),
    },
    "notes": [
      "Strict and relaxed labels are static MuJoCo geometry diagnostics only.",
      "The relaxed 1 mm threshold is exploratory and is not a validated training-cache criterion.",
      "Surface-distance values are diagnostic and are not used to classify candidates because mesh signed-distance results can be unstable for deep intersections.",
      "Object self-contacts (hull-to-hull) are reported but never classified: the hammer's hulls are double-covered at the cut plane by construction.",
      "No q_cmd, dynamic hold, force-closure, wrist-pitch, perturbation, or hardware validation was performed.",
    ],
    "outputs": {"jsonl": output_path.name, "summary": summary_path.name},
  }
  summary_path.parent.mkdir(parents=True, exist_ok=True)
  summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  print(
    f"[lightning-geometry] strict={counts['strict_geometry_valid']} "
    f"relaxed={counts['relaxed_geometry_valid']} invalid={counts['invalid']} "
    f"total={len(results)} diagnostics={output_path} summary={summary_path}"
  )
  return int(args.fail_on_invalid and counts["invalid"] > 0)


if __name__ == "__main__":
  raise SystemExit(main())
