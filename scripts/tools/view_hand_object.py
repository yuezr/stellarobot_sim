# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Visualize the Gaia20 hand together with a custom STL object in MuJoCo.

Purpose: eyeball the RELATIVE SCALE and the OBJECT'S COORDINATE FRAME of a raw
STL (e.g. self_objects/nailong.3mf.stl) next to the dexterous hand, so you can
decide the right physical size BEFORE baking it into a training task.

It reuses the real Gaia20 right-hand MJCF (with its meshes), adds the STL as a
free-floating body, and opens the native MuJoCo viewer.

Examples:
  # Inspect the STL's authored frame/units, print a scale table, then view.
  pixi run view-object src/stella_reorientation/assets/self_objects/nailong.3mf.stl

  # Force a physical longest-edge of 6 cm (the tool computes the scale for you).
  pixi run view-object <stl> --target-size 0.06

  # Apply an explicit scale factor (0.001 = interpret authored mm as metres).
  pixi run view-object <stl> --scale 0.001

  # Place the object floating above the palm instead of beside the hand.
  pixi run view-object <stl> --target-size 0.06 --place above

Notes on units: MuJoCo is metre-based. This STL is authored in millimetres
(~29 x 22 x 36), so the default --scale is 0.001 (mm -> m). Use --target-size
to pick a size directly and let the tool back out the factor.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from mujoco import viewer

from stella_reorientation.assets.robots.gaiahand20_right.gaiahand20_right_cfg import (
  _get_spec,
  _resolve_gaia20_hand_xml,
)

# MuJoCo's STL decoder rejects meshes above this; also keeps the viewer snappy.
# This cap is for VISUALIZATION ONLY -- it never touches your on-disk asset.
_VIEW_FACE_CAP = 60_000


def _load_stl(path: Path) -> trimesh.Trimesh:
  mesh = trimesh.load(path, force="mesh")
  if not isinstance(mesh, trimesh.Trimesh):
    raise TypeError(f"Not a single triangle mesh: {type(mesh)}")
  return mesh


def _describe_frame(mesh: trimesh.Trimesh, label: str) -> None:
  bmin, bmax = mesh.bounds
  center = (bmin + bmax) / 2.0
  print(f"[{label}]")
  print(f"  faces        : {len(mesh.faces):,}")
  print(f"  extents      : {np.round(mesh.extents, 4).tolist()}")
  print(f"  bounds min   : {np.round(bmin, 4).tolist()}")
  print(f"  bounds max   : {np.round(bmax, 4).tolist()}")
  print(f"  bbox center  : {np.round(center, 4).tolist()}")
  print(f"  centroid     : {np.round(mesh.centroid, 4).tolist()}")
  longest = int(np.argmax(mesh.extents))
  axis = "XYZ"[longest]
  print(f"  longest axis : {axis} ({mesh.extents[longest]:.4f})")


def _prep_view_mesh(
  mesh: trimesh.Trimesh, recenter: bool
) -> trimesh.Trimesh:
  m = mesh.copy()
  if recenter:
    m.apply_translation(-m.bounding_box.centroid)
  if len(m.faces) > _VIEW_FACE_CAP:
    # Imported lazily: decimation is the only path that needs it, and meshes
    # under the cap (most of them) never reach here, so an environment without
    # fast_simplification can still open them.
    import fast_simplification

    reduction = 1.0 - _VIEW_FACE_CAP / len(m.faces)
    v, f = fast_simplification.simplify(
      np.asarray(m.vertices, np.float32),
      np.asarray(m.faces, np.int32),
      reduction,
    )
    m = trimesh.Trimesh(v, f, process=False)
    print(f"  [view] decimated to {len(m.faces):,} faces for the viewer only")
  return m


def _add_frame_axes(spec: mujoco.MjSpec, body, length: float) -> None:
  """Add small RGB=XYZ axis cylinders to a body so its frame is visible."""
  r = length * 0.06
  specs = [
    ("x", [1, 0, 0, 1], [length, 0, 0]),
    ("y", [0, 1, 0, 1], [0, length, 0]),
    ("z", [0, 0, 1, 1], [0, 0, length]),
  ]
  for name, rgba, end in specs:
    g = body.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.fromto = [0, 0, 0, *end]
    g.size = [r, 0, 0]
    g.rgba = rgba
    g.group = 0  # visible in the native viewer (see the object geom note below)
    g.contype = 0
    g.conaffinity = 0


def build_spec(
  stl_path: Path,
  *,
  scale: float,
  recenter: bool,
  place: str,
  pos: list[float] | None,
  gravity: bool,
  show_axes: bool,
) -> mujoco.MjSpec:
  spec = _get_spec(_resolve_gaia20_hand_xml("right"))
  if not gravity:
    # Static inspection: freeze the free-floating object so it does not fall.
    spec.option.gravity = [0.0, 0.0, 0.0]

  raw = _load_stl(stl_path)
  view = _prep_view_mesh(raw, recenter)
  view.apply_scale(scale)

  scaled_extents = view.extents
  print(f"  [view] scaled extents (m): {np.round(scaled_extents, 4).tolist()}")

  tmp_dir = Path(tempfile.mkdtemp(prefix="view_obj_"))
  tmp_stl = tmp_dir / "object_view.stl"
  view.export(tmp_stl, file_type="stl")

  mesh = spec.add_mesh()
  mesh.name = "object_view"
  mesh.file = str(tmp_stl)  # absolute path sidesteps the hand's meshdir

  # The Gaia20 hand is fixed to the world at its MJCF pose: its geometry spans
  # roughly z=0.05..0.22 with the palm centred near (0.01, 0.0, 0.14). Place the
  # object at that real height so it shares the camera view with the hand.
  if pos is not None:
    obj_pos = list(pos)
  elif place == "above":
    obj_pos = [0.0, 0.0, 0.28]
  else:  # beside: same height as the palm, offset in +Y so it's clearly visible
    obj_pos = [0.0, 0.12, 0.14]

  body = spec.worldbody.add_body()
  body.name = "object"
  body.pos = obj_pos
  body.add_freejoint()

  g = body.add_geom()
  g.type = mujoco.mjtGeom.mjGEOM_MESH
  g.meshname = "object_view"
  g.rgba = [0.95, 0.75, 0.15, 1.0]
  # group 0 = visible in the native viewer's default view. Without this the
  # geom inherits group 3, which MuJoCo's viewer hides by default (that is why
  # only the hand showed up). contype/conaffinity 0 = visual only, no collision.
  g.group = 0
  g.contype = 0
  g.conaffinity = 0

  if show_axes:
    axis_len = float(max(scaled_extents)) * 0.9
    _add_frame_axes(spec, body, axis_len)

  return spec


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("stl", type=Path, help="Path to the STL to visualize.")
  g = p.add_mutually_exclusive_group()
  g.add_argument(
    "--scale", type=float, default=None,
    help="Explicit scale factor applied to the STL (mm->m is 0.001).",
  )
  g.add_argument(
    "--target-size", type=float, default=None,
    help="Desired LONGEST-edge size in metres; tool computes the scale.",
  )
  p.add_argument(
    "--place", choices=["beside", "above"], default="beside",
    help="Where to put the object relative to the hand (default: beside).",
  )
  p.add_argument(
    "--pos", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
    help="Explicit object body position in metres; overrides --place.",
  )
  p.add_argument(
    "--no-recenter", action="store_true",
    help="Keep the STL's authored origin instead of centering its bbox.",
  )
  p.add_argument(
    "--no-axes", action="store_true",
    help="Do not draw the object's RGB=XYZ coordinate axes.",
  )
  p.add_argument(
    "--gravity", action="store_true",
    help="Enable gravity (object falls; default OFF for static inspection). "
         "Note: there is no floor, so a falling object drops out of view.",
  )
  p.add_argument(
    "--info", action="store_true",
    help="Only print the STL frame report and the scale table, then exit.",
  )
  args = p.parse_args()

  if not args.stl.exists():
    p.error(f"STL not found: {args.stl}")

  raw = _load_stl(args.stl)
  print(f"Loaded {args.stl}")
  _describe_frame(raw, "authored STL frame")

  longest = float(max(raw.extents))
  print("\n[scale reference] longest authored edge =", round(longest, 4))
  print("  interpret-as-mm (x0.001)  -> longest = "
        f"{longest * 0.001:.4f} m")
  for tgt in (0.04, 0.05, 0.06, 0.07, 0.08):
    print(f"  target longest {tgt:.02f} m     -> scale = {tgt / longest:.6f}")

  if args.target_size is not None:
    scale = args.target_size / longest
  elif args.scale is not None:
    scale = args.scale
  else:
    scale = 0.001  # authored-mm -> m default
    print("\nNo --scale/--target-size given; defaulting to 0.001 (mm -> m).")
  print(f"\nUsing scale factor: {scale:.6f} "
        f"-> longest edge {longest * scale:.4f} m")

  if args.info:
    return 0

  spec = build_spec(
    args.stl,
    scale=scale,
    recenter=not args.no_recenter,
    place=args.place,
    pos=args.pos,
    gravity=args.gravity,
    show_axes=not args.no_axes,
  )
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  print("\n[viewer] hand + object loaded. "
        "Object axes: X=red Y=green Z=blue. Close the window to exit.")
  viewer.launch(model, data)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
