# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Pantheon15Q Hand robot config helpers."""

from functools import partial
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

_ASSET_DIR = Path(__file__).resolve().parent


def _resolve_pantheon15q_hand_xml(hand_side: str) -> Path:
  if hand_side != "right":
    raise ValueError(
      f"Unsupported hand_side '{hand_side}'. Only 'right' is available for Pantheon15Q."
    )
  return _ASSET_DIR / "mjcf" / "right_pantheon15q.xml"


def _get_assets(xml_path: Path, meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  mesh_root = (xml_path.parent / meshdir).resolve()
  for path in mesh_root.glob("*.STL"):
    if path.is_file():
      assets[f"{meshdir}/{path.name}"] = path.read_bytes()
  return assets


def _get_spec(xml_path: Path) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.assets = _get_assets(xml_path, spec.meshdir)
  return spec


PANTHEON15Q_HAND_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    XmlActuatorCfg(
      target_names_expr=(".*_finger.*_joint.*",),
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)

PANTHEON15Q_HAND_HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.5),
  rot=(1.0, 0.0, 0.0, 0.0),
  joint_pos={
    # Thumb (finger1) — 4 joints (joint4 mimic)
    ".*_finger1_joint1": 0.0,
    ".*_finger1_joint2": 0.35,
    ".*_finger1_joint3": 0.6,
    ".*_finger1_joint4": 0.6,
    # Index (finger2)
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


def get_pantheon15q_hand_cfg(hand_side: str = "right") -> EntityCfg:
  """Build the Pantheon15Q Hand EntityCfg."""
  xml_path = _resolve_pantheon15q_hand_xml(hand_side)
  return EntityCfg(
    init_state=PANTHEON15Q_HAND_HOME_KEYFRAME,
    spec_fn=partial(_get_spec, xml_path),
    articulation=PANTHEON15Q_HAND_ARTICULATION,
  )
