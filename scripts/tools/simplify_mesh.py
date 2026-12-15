# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Simplify (decimate) a triangle mesh with fast-simplification.

Reduce a high-poly STL/OBJ/PLY mesh to a target face count suitable for
physics collision geometry in in-hand reorientation tasks.

Examples:
  # Inspect only: print the original mesh statistics and exit.
  python scripts/tools/simplify_mesh.py INPUT.stl --info

  # Simplify to ~2000 faces (recommended for a MuJoCo collision mesh)
  # and open an interactive side-by-side viewer.
  python scripts/tools/simplify_mesh.py INPUT.stl --target-faces 2000 --show

  # Simplify by a reduction ratio (0.99 -> keep 1% of the faces).
  python scripts/tools/simplify_mesh.py INPUT.stl --ratio 0.99 -o OUT.stl

Reduction guidance for in-hand reorientation:
  ~1000-3000 faces  physics collision mesh (recommended: 2000)
  ~15000-40000      visual mesh (only if you need a pretty render)
  ~500              minimum to get the pipeline running (blocky)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh


def _print_stats(label: str, mesh: trimesh.Trimesh) -> None:
  print(f"[{label}]")
  print(f"  faces      : {len(mesh.faces):,}")
  print(f"  vertices   : {len(mesh.vertices):,}")
  print(f"  watertight : {mesh.is_watertight}")
  print(f"  extents    : {np.round(mesh.extents, 4).tolist()}")
  print(f"  bounds min : {np.round(mesh.bounds[0], 4).tolist()}")
  print(f"  bounds max : {np.round(mesh.bounds[1], 4).tolist()}")


def _load(path: Path) -> trimesh.Trimesh:
  mesh = trimesh.load(path, force="mesh")
  if not isinstance(mesh, trimesh.Trimesh):
    raise TypeError(f"Loaded geometry is not a single mesh: {type(mesh)}")
  return mesh


def simplify(
  mesh: trimesh.Trimesh,
  *,
  target_faces: int | None,
  ratio: float | None,
) -> trimesh.Trimesh:
  """Return a decimated copy of `mesh`.

  Exactly one of `target_faces` / `ratio` must be provided. `ratio` is the
  fraction of faces to REMOVE (0.9 -> keep 10%).
  """
  if (target_faces is None) == (ratio is None):
    raise ValueError("Provide exactly one of --target-faces or --ratio.")

  if target_faces is not None:
    if target_faces < 4:
      raise ValueError("--target-faces must be >= 4.")
    if target_faces >= len(mesh.faces):
      raise ValueError(
        f"--target-faces {target_faces} >= original {len(mesh.faces)}; "
        "nothing to simplify."
      )
    reduction = 1.0 - (target_faces / len(mesh.faces))
  else:
    assert ratio is not None
    if not (0.0 < ratio < 1.0):
      raise ValueError("--ratio must be in the open interval (0, 1).")
    reduction = ratio

  # fast_simplification works on raw arrays; keeps it fast on ~1.5M faces.
  verts = np.asarray(mesh.vertices, dtype=np.float32)
  faces = np.asarray(mesh.faces, dtype=np.int32)
  out_v, out_f = fast_simplification.simplify(verts, faces, reduction)
  return trimesh.Trimesh(vertices=out_v, faces=out_f, process=False)


def _show(original: trimesh.Trimesh, simplified: trimesh.Trimesh) -> None:
  """Open an interactive viewer: original (left) vs simplified (right)."""
  orig = original.copy()
  simp = simplified.copy()

  # Uniform-ish colors so the geometry, not the shading, is the story.
  orig.visual.face_colors = [160, 160, 160, 255]
  simp.visual.face_colors = [90, 170, 250, 255]

  # Offset the simplified copy to the right by 1.2x its width.
  shift = float(original.extents[0]) * 1.2
  simp.apply_translation([shift, 0.0, 0.0])

  print(
    f"[viewer] left grey = original ({len(orig.faces):,} f), "
    f"right blue = simplified ({len(simp.faces):,} f). Close window to exit."
  )
  trimesh.Scene([orig, simp]).show()


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("input", type=Path, help="Input mesh (STL/OBJ/PLY/...).")
  p.add_argument(
    "-o", "--output", type=Path, default=None,
    help="Output mesh path. Default: <input>_simplified<N>f.stl",
  )
  g = p.add_mutually_exclusive_group()
  g.add_argument(
    "--target-faces", type=int, default=None,
    help="Target face count (recommended ~2000 for a collision mesh).",
  )
  g.add_argument(
    "--ratio", type=float, default=None,
    help="Fraction of faces to REMOVE, in (0,1). 0.99 -> keep 1%%.",
  )
  p.add_argument(
    "--info", action="store_true",
    help="Only print original mesh stats, then exit.",
  )
  p.add_argument(
    "--show", action="store_true",
    help="Open an interactive side-by-side viewer after simplifying.",
  )
  p.add_argument(
    "--no-write", action="store_true",
    help="Do not write an output file (useful with --show).",
  )
  args = p.parse_args()

  if not args.input.exists():
    p.error(f"Input not found: {args.input}")

  print(f"Loading {args.input} ...")
  mesh = _load(args.input)
  _print_stats("original", mesh)

  if args.info:
    return 0

  if args.target_faces is None and args.ratio is None:
    args.target_faces = 2000
    print("\nNo --target-faces/--ratio given; defaulting to 2000 faces.")

  print("\nSimplifying ...")
  simplified = simplify(
    mesh, target_faces=args.target_faces, ratio=args.ratio
  )
  print()
  _print_stats("simplified", simplified)
  print(
    f"\n  reduction  : "
    f"{1.0 - len(simplified.faces) / len(mesh.faces):.4%} of faces removed"
  )

  if not args.no_write:
    out = args.output
    if out is None:
      out = args.input.with_name(
        f"{args.input.stem}_simplified{len(simplified.faces)}f.stl"
      )
    out.parent.mkdir(parents=True, exist_ok=True)
    simplified.export(out)
    print(f"\nWrote {out} ({out.stat().st_size / 1e6:.2f} MB)")

  if args.show:
    _show(mesh, simplified)

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
