# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Gaia16v2 Hand robot config helpers."""

from functools import partial
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from wuji_mjlab.assets.robots.wuji_hand.wuji_hand_cfg import update_assets

_ASSET_DIR = Path(__file__).resolve().parent


def _resolve_gaia16_hand_xml(hand_side: str, version: str = "v1") -> Path:
  if hand_side != "right":
    raise ValueError(
      f"Unsupported hand_side '{hand_side}'. Only 'right' is available for Gaia16."
    )
  suffix = {"v2": "_v2", "v3": "_v3"}.get(version, "")
  return _ASSET_DIR / "mjcf" / f"right_gaia16{suffix}.xml"


def _get_assets(xml_path: Path, meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  mesh_root = (xml_path.parent / meshdir).resolve()
  update_assets(assets, mesh_root, meshdir, glob="*.obj")
  update_assets(assets, mesh_root, meshdir, glob="*.mtl")
  return assets


def _get_spec(xml_path: Path) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.assets = _get_assets(xml_path, spec.meshdir)
  return spec


GAIA16_HAND_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    XmlActuatorCfg(
      target_names_expr=(".*_finger.*_joint.*",),
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)


GAIA16_HAND_HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.5),
  rot=(1.0, 0.0, 0.0, 0.0),
  joint_pos={
    # Thumb (finger1) — 4 independent joints
    ".*_finger1_joint1": 0.0,
    ".*_finger1_joint2": 0.35,
    ".*_finger1_joint3": 0.6,
    ".*_finger1_joint4": 0.6,
    # Index (finger2) — joint4 is mimic of joint3
    ".*_finger2_joint1": 0.0,
    ".*_finger2_joint2": 0.8,
    ".*_finger2_joint3": 0.8,
    ".*_finger2_joint4": 0.5,
    # Middle (finger3)
    ".*_finger3_joint1": 0.0,
    ".*_finger3_joint2": 0.8,
    ".*_finger3_joint3": 0.8,
    ".*_finger3_joint4": 0.5,
    # Ring (finger4)
    ".*_finger4_joint1": 0.0,
    ".*_finger4_joint2": 0.8,
    ".*_finger4_joint3": 0.8,
    ".*_finger4_joint4": 0.5,
    # Little (finger5)
    ".*_finger5_joint1": 0.3,
    ".*_finger5_joint2": 0.8,
    ".*_finger5_joint3": 0.8,
    ".*_finger5_joint4": 0.5,
  },
  joint_vel={".*": 0.0},
)


def get_gaia16_hand_cfg(hand_side: str = "right", version: str = "v1") -> EntityCfg:
  """Build the Gaia16v2 Hand EntityCfg."""
  xml_path = _resolve_gaia16_hand_xml(hand_side, version=version)
  return EntityCfg(
    init_state=GAIA16_HAND_HOME_KEYFRAME,
    spec_fn=partial(_get_spec, xml_path),
    articulation=GAIA16_HAND_ARTICULATION,
  )
