#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Generate the frozen BPS descriptor table for the shape-size families.

Run this whenever a collision geometry changes, then commit the ``.npy`` next to
the assets -- the table is a property of the geometry in this repo, not of a
machine, so it belongs in version control (unlike ``cache/*.npy``, which is
gitignored because it is collected per-run on a GPU).

    ./.pixi/envs/deploy/bin/python scripts/gen_bps_table.py
    ./.pixi/envs/deploy/bin/python scripts/gen_bps_table.py --check   # verify only

Primitive families are computed from the compiled ``geom_size``; mesh families
from the compiled ``mesh_vert``/``mesh_face`` -- the very vertices GJK collides
(``mujoco_warp/_src/collision_gjk.py:136+``), so the descriptor cannot drift from
the simulated geometry the way a re-derived transform would.

Why a frozen table for meshes at all: the training path then needs no trimesh, the
values are bit-reproducible across machines, and it matches the repo's existing
"cache the heavy mesh work offline" pattern (``nailong_cfg`` decimates its STL at
import). The primitive families deliberately do NOT use the table -- their BPS is
computed analytically per env from the live ``geom_size`` so the descriptor stays
truthful under per-env size randomization.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

import torch  # noqa: E402
from stella_reorientation.assets.objects.inhand_object import bps  # noqa: E402
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (  # noqa: E402
  SHAPE_FAMILIES,
  SHAPE_NAMES,
)

TABLE_PATH = (
  _REPO
  / "src/stella_reorientation/assets/objects/inhand_object/bps_table_gaiapro.npy"
)


def _scalar(array, index: int) -> int:
  """MjModel views read back as length-1 arrays; slicing wants a scalar."""
  return int(np.asarray(array).ravel()[index])


def _collision_geom_id(model, name: str) -> int:
  for gid in range(model.ngeom):
    if model.geom(gid).name == name:
      return gid
  raise SystemExit(f"no geom named {name!r} in the compiled spec")


def bps_row_for_family(family) -> np.ndarray:
  """``(64,)`` descriptor for one family, in its collision geom's local frame."""
  model = family.build().spec_fn().compile()
  gid = _collision_geom_id(model, family.collision_geom_name)
  points = bps.fibonacci_sphere()

  if family.is_primitive_collision:
    size = torch.tensor(
      np.asarray(model.geom(gid).size).ravel(), dtype=torch.float64
    )
    row = bps.primitive_bps(
      size, family.collision_kind, torch.from_numpy(points).to(torch.float64)
    )
    return row.reshape(-1).numpy()

  mid = _scalar(model.geom(gid).dataid, 0)
  if mid < 0:
    raise SystemExit(f"{family.name}: collision geom is not a mesh")
  nvert = _scalar(model.mesh_vertnum, mid)
  vadr = _scalar(model.mesh_vertadr, mid)
  verts = np.asarray(
    model.mesh_vert[vadr : vadr + nvert], dtype=np.float64
  )

  # ``mesh_vert`` is treated as geom-local, which is exactly how mjwarp's GJK
  # reads its own vertex buffer (``collision_gjk.py:136+``: ``geom.vert[geom.
  # vertadr + i]``, with ``geom.rot @ point + geom.pos`` applied by the caller to
  # reach the world). The precondition is that the mesh frame *is* the geom
  # frame, i.e. the mesh carries no refpos/refquat of its own -- checked here
  # rather than assumed, because a mismatch would silently describe a shifted or
  # rotated object.
  #
  # NOT checked against ``geom_size``: for a mesh geom that is not the vertex
  # AABB. Measured on nailong, geom_size = [107, 143.6, 189.1] mm but the vertex
  # AABB is [105.0, 143.5, 180.4] mm -- up to 0.9 mm apart, and rotating the
  # vertices by geom.quat makes it worse, not better. So geom_size is not a
  # usable oracle here and the frame identity below is.
  geom_pos = np.asarray(model.geom(gid).pos, dtype=np.float64).ravel()
  geom_quat = np.asarray(model.geom(gid).quat, dtype=np.float64).ravel()
  mesh_pos = np.asarray(model.mesh_pos, dtype=np.float64).ravel()[3 * mid : 3 * mid + 3]
  mesh_quat = np.asarray(model.mesh_quat, dtype=np.float64).ravel()[4 * mid : 4 * mid + 4]
  if not (np.allclose(mesh_pos, geom_pos, atol=1e-9) and np.allclose(mesh_quat, geom_quat, atol=1e-9)):
    raise SystemExit(
      f"{family.name}: mesh frame (pos={mesh_pos}, quat={mesh_quat}) != geom frame "
      f"(pos={geom_pos}, quat={geom_quat}). mesh_vert is then NOT geom-local and "
      f"this table would describe a shifted/rotated object. Apply the mesh->geom "
      f"transform before trusting it."
    )

  nface = _scalar(model.mesh_facenum, mid)
  fadr = _scalar(model.mesh_faceadr, mid)
  faces = np.asarray(model.mesh_face[fadr : fadr + nface], dtype=np.int64)
  return bps.mesh_bps_from_vertices(verts, faces, points)


def build_table() -> np.ndarray:
  rows = [bps_row_for_family(f) for f in SHAPE_FAMILIES]
  return np.stack(rows, axis=0).astype(np.float32)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--check",
    action="store_true",
    help="recompute and compare against the committed table instead of writing",
  )
  parser.add_argument("--out", type=Path, default=TABLE_PATH)
  args = parser.parse_args()

  table = build_table()
  if table.shape != (len(SHAPE_FAMILIES), bps.BPS_DIM):
    raise SystemExit(f"bad table shape {table.shape}")
  if not np.isfinite(table).all():
    raise SystemExit("table contains non-finite entries")

  dead = bps.dead_channel_report(table)
  print(
    f"table {table.shape}  range [{table.min():.4f}, {table.max():.4f}]  "
    f"dead channels: {len(dead)}/{bps.BPS_DIM}"
  )
  if dead:
    print(
      f"  WARNING dead channels {dead} -- R_BPS={bps.R_BPS} is too large for "
      f"this family set, or two families are geometrically near-identical. "
      f"Both are design bugs; do not 'fix' by dropping channels."
    )
  for name, row in zip(SHAPE_NAMES, table, strict=True):
    print(f"  {name:14s} mean {row.mean():.4f}  std {row.std():.4f}")

  if args.check:
    if not args.out.exists():
      raise SystemExit(f"--check: {args.out} does not exist")
    shipped = np.load(args.out)
    if shipped.shape != table.shape:
      raise SystemExit(f"--check: shape {shipped.shape} != recomputed {table.shape}")
    if not np.allclose(shipped, table, atol=1e-6):
      worst = float(np.abs(shipped - table).max())
      raise SystemExit(
        f"--check: committed table differs from a fresh computation by up to "
        f"{worst:.3e}. A collision geometry changed -- regenerate and commit."
      )
    print(f"--check OK: {args.out.name} matches a fresh computation")
    return 0

  args.out.parent.mkdir(parents=True, exist_ok=True)
  np.save(args.out, table)
  print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
