# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Common in-hand object config helpers."""

from functools import partial
from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg

_ASSET_DIR = Path(__file__).resolve().parent

INHAND_OBJECT_XML: Path = _ASSET_DIR / "xmls" / "cube.xml"
assert INHAND_OBJECT_XML.exists(), f"Missing in-hand object XML: {INHAND_OBJECT_XML}"

# Baseline cube — reflects values inside cube.xml. If cube.xml changes, update here.
BASELINE_EDGE_M = 0.054
BASELINE_MASS_KG = 0.120
CUBE_DENSITY = BASELINE_MASS_KG / (BASELINE_EDGE_M**3)  # ≈ 762 kg/m^3

INHAND_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(-0.1404, 0.0042, 0.52),
  rot=(0.3894, -0.3796, -0.5980, -0.5888),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _get_spec(
  edge_m: float | None = None,
  mass_kg: float | None = None,
) -> mujoco.MjSpec:
  """Load the cube spec; optionally scale to a different edge length / mass.

  When ``edge_m`` is None, return the spec exactly as the XML defines it
  (54 mm baseline). When set, mutate the named ``cube`` geom's box size +
  mass and the ``cube_mesh`` mesh scale so that the cube becomes a uniform
  solid with the requested edge length. Mass defaults to same-density
  scaling unless ``mass_kg`` is explicitly provided.
  """
  spec = mujoco.MjSpec.from_file(str(INHAND_OBJECT_XML))
  if edge_m is None:
    return spec

  half = edge_m / 2.0
  mass = mass_kg if mass_kg is not None else CUBE_DENSITY * (edge_m**3)

  cube_geom = next((g for g in spec.geoms if g.name == "cube"), None)
  if cube_geom is None:
    raise ValueError(f"{INHAND_OBJECT_XML} must contain a geom named 'cube'")
  cube_geom.size = [half, half, half]
  cube_geom.mass = mass

  cube_mesh = next((m for m in spec.meshes if m.name == "cube_mesh"), None)
  if cube_mesh is None:
    raise ValueError(f"{INHAND_OBJECT_XML} must contain a mesh named 'cube_mesh'")
  cube_mesh.scale = [half, half, half]

  return spec


def get_inhand_object_cfg(
  edge_m: float | None = None,
  mass_kg: float | None = None,
) -> EntityCfg:
  return EntityCfg(
    init_state=INHAND_OBJECT_INIT_STATE,
    spec_fn=partial(_get_spec, edge_m, mass_kg),
  )
