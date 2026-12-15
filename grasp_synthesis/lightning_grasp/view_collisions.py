"""Inspect Lightning Grasp collision penetrations in the GaiaPro MuJoCo scene.

This is a static collision diagnostic. None of the displayed candidates is a
validated grasp or a training-cache entry.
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
from validate_geometry import build_model

_DEFAULT_DIR = REPO_ROOT / ".tmp/lightning-alignment-16x16"
_DEFAULT_CANDIDATES = _DEFAULT_DIR / "run.contact-adjustment.jsonl"
_DEFAULT_COLLISIONS = _DEFAULT_DIR / "mujoco-contact-collisions.jsonl"
_PRESETS = (
  ("self-min", "Hand–hand minimum"),
  ("self-median", "Hand–hand median"),
  ("self-max", "Hand–hand maximum"),
  ("object-min", "Hand–object minimum"),
  ("object-median", "Hand–object median"),
  ("object-max", "Hand–object maximum"),
)
_CONTACT_COLORS = {
  "self": (0.98, 0.16, 0.20, 1.0),
  "object": (1.0, 0.60, 0.08, 1.0),
}


def _resolve_repo_path(path: Path) -> Path:
  return path if path.is_absolute() else REPO_ROOT / path


def _read_jsonl(path: Path) -> list[dict]:
  rows = []
  with path.open(encoding="utf-8") as stream:
    for line_number, line in enumerate(stream, start=1):
      if not line.strip():
        continue
      try:
        value = json.loads(line)
      except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
      if not isinstance(value, dict):
        raise ValueError(f"{path}:{line_number}: expected a JSON object")
      rows.append(value)
  if not rows:
    raise ValueError(f"{path} contains no rows")
  return rows


def _validate_inputs(candidates: list[dict], collisions: list[dict]) -> None:
  if len(candidates) != len(collisions):
    raise ValueError(
      f"Candidate/collision row count differs: {len(candidates)} vs {len(collisions)}"
    )
  for index, (candidate, collision) in enumerate(
    zip(candidates, collisions, strict=True)
  ):
    if candidate.get("stage") != "contact_adjustment_diagnostic_only":
      raise ValueError(f"candidate row {index} is not a contact-adjustment diagnostic")
    if collision.get("stage") != "collision_comparison_only":
      raise ValueError(f"collision row {index} has an unexpected stage")
    if collision.get("row") != index:
      raise ValueError(
        f"collision row {index} is misaligned (contains row={collision.get('row')!r})"
      )
    q = np.asarray(candidate.get("q_rad"), dtype=np.float64)
    pos = np.asarray(candidate.get("object_pos_m"), dtype=np.float64)
    quat = np.asarray(candidate.get("object_quat_wxyz"), dtype=np.float64)
    if q.shape != (len(JOINT_NAMES),) or pos.shape != (3,) or quat.shape != (4,):
      raise ValueError(f"candidate row {index} has invalid pose dimensions")
    if not all(np.isfinite(value).all() for value in (q, pos, quat)):
      raise ValueError(f"candidate row {index} contains non-finite pose values")
    if not math.isclose(float(np.linalg.norm(quat)), 1.0, abs_tol=1e-5):
      raise ValueError(f"candidate row {index} has a non-unit object quaternion")
    for metric in ("max_hand_penetration_m", "max_object_penetration_m"):
      value = collision.get(metric)
      if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"collision row {index} has invalid {metric}")


def _representative_rows(collisions: list[dict]) -> dict[str, int]:
  result = {}
  metrics = {
    "self": "max_hand_penetration_m",
    "object": "max_object_penetration_m",
  }
  for family, metric in metrics.items():
    values = np.asarray([row[metric] for row in collisions], dtype=np.float64)
    targets = {
      "min": float(values.min()),
      "median": float(np.median(values)),
      "max": float(values.max()),
    }
    for stat, target in targets.items():
      # argmin intentionally chooses the earliest row when an even-sized
      # sample has two equally close observations around its median.
      result[f"{family}-{stat}"] = int(np.abs(values - target).argmin())
  return result


def _set_pose(model, data, candidate: dict) -> None:
  data.qpos[:] = model.key_qpos[0]
  for name, angle in zip(JOINT_NAMES, candidate["q_rad"], strict=True):
    joint = model.joint(f"robot/{name}")
    if angle < joint.range[0] - 1e-6 or angle > joint.range[1] + 1e-6:
      raise ValueError(f"joint {name} is outside its MuJoCo range")
    data.qpos[int(joint.qposadr[0])] = angle
  object_joint = model.joint("object/object_freejoint")
  qpos_address = int(object_joint.qposadr[0])
  data.qpos[qpos_address : qpos_address + 3] = candidate["object_pos_m"]
  data.qpos[qpos_address + 3 : qpos_address + 7] = candidate["object_quat_wxyz"]
  mujoco.mj_forward(model, data)


def _penetrating_contacts(model, data) -> dict[str, list[dict]]:
  hand_geoms = {
    geom_id
    for geom_id in range(model.ngeom)
    if (model.geom(geom_id).name or "").startswith("robot/")
    and (model.geom(geom_id).name or "").endswith("_col")
  }
  object_geom = int(model.geom("object/hexagonal_prism").id)
  grouped = {"self": [], "object": []}
  for contact in data.contact[: data.ncon]:
    distance = float(contact.dist)
    if distance >= 0:
      continue
    first, second = int(contact.geom1), int(contact.geom2)
    pair = {first, second}
    if pair.issubset(hand_geoms):
      family = "self"
    elif object_geom in pair and pair.intersection(hand_geoms):
      family = "object"
    else:
      continue
    grouped[family].append(
      {
        "geom_ids": (first, second),
        "names": (model.geom(first).name, model.geom(second).name),
        "distance_m": distance,
        "position": np.asarray(contact.pos, dtype=np.float64).copy(),
        "normal": np.asarray(contact.frame[:3], dtype=np.float64).copy(),
      }
    )
  return grouped


def _verify_measurements(
  collision: dict, contacts: dict[str, list[dict]], row: int
) -> None:
  checks = (
    ("self", "max_hand_penetration_m"),
    ("object", "max_object_penetration_m"),
  )
  for family, field in checks:
    actual = max((-item["distance_m"] for item in contacts[family]), default=0.0)
    expected = float(collision[field])
    if not math.isclose(actual, expected, abs_tol=1e-6):
      raise ValueError(
        f"row {row} {field} does not match MuJoCo replay "
        f"({expected:.9g} vs {actual:.9g} m); input files/model may not match"
      )


def _add_sphere(scene, point: np.ndarray, rgba, radius: float) -> None:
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


def _add_line(scene, start: np.ndarray, end: np.ndarray, rgba, width: float) -> None:
  if scene.ngeom >= scene.maxgeom or np.linalg.norm(end - start) < 1e-8:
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


def _configure_display(model, viewer) -> np.ndarray:
  display_rgba = model.geom_rgba.copy()
  visible_groups = viewer.opt.geomgroup.copy()
  visible_groups[1:4] = True
  viewer.opt.geomgroup[:] = visible_groups
  groups = np.asarray(model.geom_group)
  viewer.opt.flags[int(mujoco.mjtVisFlag.mjVIS_TRANSPARENT)] = True
  for geom_id, group in enumerate(groups):
    name = model.geom(geom_id).name or ""
    if group in (1, 2):
      display_rgba[geom_id, 3] = min(float(display_rgba[geom_id, 3]), 0.20)
    elif group == 3 and name == "object/hexagonal_prism":
      display_rgba[geom_id] = (1.0, 0.46, 0.08, 0.36)
    elif group == 3:
      enabled = bool(model.geom_contype[geom_id] or model.geom_conaffinity[geom_id])
      display_rgba[geom_id] = (
        (0.08, 0.72, 0.92, 0.48) if enabled else (0.95, 0.67, 0.20, 0.30)
      )
  model.geom_rgba[:] = display_rgba
  return display_rgba


def _highlight_contact_geoms(
  model, base_rgba: np.ndarray, contacts: dict[str, list[dict]]
) -> None:
  model.geom_rgba[:] = base_rgba
  for family, entries in contacts.items():
    color = _CONTACT_COLORS[family]
    for entry in entries:
      for geom_id in entry["geom_ids"]:
        model.geom_rgba[geom_id] = (*color[:3], 0.92)


def _draw_contacts(viewer, contacts: dict[str, list[dict]], focus: str) -> None:
  scene = viewer.user_scn
  scene.ngeom = 0
  for family, entries in contacts.items():
    color = _CONTACT_COLORS[family]
    for entry in entries:
      depth = -entry["distance_m"]
      point = entry["position"]
      radius = float(np.clip(0.0015 + 0.08 * depth, 0.0015, 0.0045))
      _add_sphere(scene, point, color, radius)
      if focus == family:
        normal = entry["normal"]
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm > 1e-8:
          half_depth = 0.5 * depth * normal / normal_norm
          _add_line(
            scene,
            point - half_depth,
            point + half_depth,
            color,
            width=0.001,
          )
  focused = contacts[focus]
  if focused:
    worst = min(focused, key=lambda item: item["distance_m"])
    _add_sphere(scene, worst["position"], (1.0, 1.0, 0.92, 1.0), 0.0045)


def _format_contact(entries: list[dict]) -> str:
  if not entries:
    return "none"
  worst = min(entries, key=lambda item: item["distance_m"])
  return (
    f"{worst['names'][0]} <> {worst['names'][1]}: {-1000 * worst['distance_m']:.3f} mm"
  )


def _print_row(
  row_index: int, collision: dict, contacts: dict[str, list[dict]]
) -> None:
  self_mm = 1000 * float(collision["max_hand_penetration_m"])
  object_mm = 1000 * float(collision["max_object_penetration_m"])
  print(
    f"[lightning-view] row={row_index} | hand-hand={self_mm:.3f} mm "
    f"({len(contacts['self'])} pairs) | hand-object={object_mm:.3f} mm "
    f"({len(contacts['object'])} pairs)"
  )
  print(f"  worst self:   {_format_contact(contacts['self'])}")
  print(f"  worst object: {_format_contact(contacts['object'])}")


def _make_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--candidates", type=Path, default=_DEFAULT_CANDIDATES)
  parser.add_argument("--collisions", type=Path, default=_DEFAULT_COLLISIONS)
  parser.add_argument(
    "--preset",
    choices=[name for name, _ in _PRESETS],
    default="self-median",
    help="initial representative row; keys 1–6 switch among all six presets",
  )
  parser.add_argument(
    "--no-view",
    action="store_true",
    help="validate and print preset rows without a GUI",
  )
  return parser


def main() -> None:
  args = _make_parser().parse_args()
  candidate_path = _resolve_repo_path(args.candidates)
  collision_path = _resolve_repo_path(args.collisions)
  candidates = _read_jsonl(candidate_path)
  collisions = _read_jsonl(collision_path)
  _validate_inputs(candidates, collisions)
  representatives = _representative_rows(collisions)

  print(f"[lightning-view] candidates: {candidate_path}")
  print(f"[lightning-view] collision diagnostics: {collision_path}")
  print(f"[lightning-view] aligned static rows: {len(candidates)}")
  for name, label in _PRESETS:
    row = representatives[name]
    metric = (
      "max_hand_penetration_m"
      if name.startswith("self-")
      else "max_object_penetration_m"
    )
    value_mm = 1000 * float(collisions[row][metric])
    print(f"  {label}: row {row}, {value_mm:.3f} mm")

  model = build_model()
  data = mujoco.MjData(model)
  preset_names = [name for name, _ in _PRESETS]
  current_preset = preset_names.index(args.preset)
  current_row = representatives[args.preset]

  def load_row(row_index: int) -> dict[str, list[dict]]:
    _set_pose(model, data, candidates[row_index])
    contacts = _penetrating_contacts(model, data)
    _verify_measurements(collisions[row_index], contacts, row_index)
    return contacts

  if args.no_view:
    for name, _ in _PRESETS:
      row_index = representatives[name]
      contacts = load_row(row_index)
      _print_row(row_index, collisions[row_index], contacts)
    return

  contacts = load_row(current_row)
  _print_row(current_row, collisions[current_row], contacts)
  requested = {"preset": current_preset, "row": current_row}

  def key_callback(key: int) -> None:
    if ord("1") <= key <= ord("6"):
      requested["preset"] = key - ord("1")
      requested["row"] = representatives[preset_names[requested["preset"]]]
    elif key == ord("["):
      requested["row"] = max(0, requested["row"] - 1)
    elif key == ord("]"):
      requested["row"] = min(len(candidates) - 1, requested["row"] + 1)

  with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    object_joint = model.joint("object/object_freejoint")
    object_qpos = int(object_joint.qposadr[0])
    viewer.cam.lookat[:] = data.qpos[object_qpos : object_qpos + 3]
    viewer.cam.distance = 0.36
    viewer.cam.azimuth = 135.0
    viewer.cam.elevation = -20.0
    base_rgba = _configure_display(model, viewer)
    last_selection = (current_preset, current_row)
    while viewer.is_running():
      selection = (requested["preset"], requested["row"])
      if selection != last_selection:
        current_preset, current_row = selection
        contacts = load_row(current_row)
        _print_row(current_row, collisions[current_row], contacts)
        last_selection = selection

      focus = "self" if current_preset < 3 else "object"
      with viewer.lock():
        _highlight_contact_geoms(model, base_rgba, contacts)
        _draw_contacts(viewer, contacts, focus)
        self_mm = 1000 * float(collisions[current_row]["max_hand_penetration_m"])
        object_mm = 1000 * float(collisions[current_row]["max_object_penetration_m"])
        preset_label = _PRESETS[current_preset][1]
        viewer.set_texts(
          (
            int(mujoco.mjtFontScale.mjFONTSCALE_150),
            int(mujoco.mjtGridPos.mjGRID_TOPLEFT),
            (
              f"Lightning Grasp | static diagnostic\n"
              f"{preset_label} | row {current_row}/{len(candidates) - 1}\n"
              f"Hand–hand: {self_mm:.3f} mm ({len(contacts['self'])} pairs)\n"
              f"Hand–object: {object_mm:.3f} mm ({len(contacts['object'])} pairs)\n"
              f"Worst self: {_format_contact(contacts['self'])}\n"
              f"Worst object: {_format_contact(contacts['object'])}"
            ),
            "1–3: self min/median/max\n4–6: object min/median/max\n[ / ]: previous/next row",
          )
        )
      viewer.sync()
      time.sleep(1 / 30)


if __name__ == "__main__":
  main()
