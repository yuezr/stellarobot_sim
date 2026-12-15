# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 robot asset resolution contracts."""

from __future__ import annotations

import pytest
from stella_reorientation.assets.robots.gaiahand20_right import (
  gaiahand20_right_cfg,
)
from stella_reorientation.tasks.reorient.config.gaia20_hand.env_cfgs import (
  gaia20_hand_reorient_env_cfg,
)


def test_gaia20_right_hand_xml_uses_gaiahand20_right_asset() -> None:
  expected = gaiahand20_right_cfg._ASSET_DIR / "mjcf" / "gaiahand20_right.xml"

  assert gaiahand20_right_cfg._resolve_gaia20_hand_xml("right") == expected


def test_gaia20_right_hand_xml_missing_fails_without_fallback(
  tmp_path, monkeypatch
) -> None:
  fake_asset_dir = tmp_path / "gaiahand20_right"
  expected = fake_asset_dir / "mjcf" / "gaiahand20_right.xml"
  monkeypatch.setattr(gaiahand20_right_cfg, "_ASSET_DIR", fake_asset_dir)

  with pytest.raises(FileNotFoundError) as exc_info:
    gaiahand20_right_cfg._resolve_gaia20_hand_xml("right")

  assert str(expected) in str(exc_info.value)


def test_gaia20_assets_include_stl_and_obj_meshes() -> None:
  xml_path = gaiahand20_right_cfg._resolve_gaia20_hand_xml("right")
  assets = gaiahand20_right_cfg._get_assets(xml_path, "../meshes")

  assert "../meshes/right_thumb_link_1.STL" in assets
  assert "../meshes/right_thumb_link_1_collision_cvx.obj" in assets


def test_tendon_coupling_resolves_to_its_own_xml() -> None:
  expected = (
    gaiahand20_right_cfg._ASSET_DIR / "mjcf" / "gaiahand20_right_tendon.xml"
  )

  assert (
    gaiahand20_right_cfg._resolve_gaia20_hand_xml("right", "tendon") == expected
  )


def test_unknown_coupling_rejected_with_valid_choices() -> None:
  """No fallback: a typo must not silently load the other linkage model.

  Loading the wrong coupling produces a working model whose fingers behave
  differently, so the mistake would surface as an unexplained policy result
  rather than as an asset error.
  """
  with pytest.raises(ValueError) as exc_info:
    gaiahand20_right_cfg._resolve_gaia20_hand_xml("right", "tendons")

  assert "equality" in str(exc_info.value)
  assert "tendon" in str(exc_info.value)


def test_both_couplings_differ_only_in_the_finger_linkage() -> None:
  """Same kinematics and actuation, different joint_3 -> joint_4 mechanism.

  The equality check on njnt/nu/nbody is what catches a mistyped joint name in
  the tendon block: MuJoCo compiles a tendon referencing a wrong joint without
  complaint, and the defect would present as one finger silently losing its
  coupling rather than as a build failure.
  """
  mujoco = pytest.importorskip("mujoco")

  models = {
    coupling: mujoco.MjModel.from_xml_path(
      str(gaiahand20_right_cfg._resolve_gaia20_hand_xml("right", coupling))
    )
    for coupling in ("equality", "tendon")
  }
  eq, tendon = models["equality"], models["tendon"]

  for field in ("njnt", "nu", "nbody", "nq", "nv"):
    assert getattr(eq, field) == getattr(tendon, field), field

  assert (eq.neq, eq.ntendon) == (4, 0)
  assert (tendon.neq, tendon.ntendon) == (0, 4)

  # Every tendon must reference a real, distinct joint_3/joint_4 pair.
  coupled = set()
  for t in range(tendon.ntendon):
    adr, num = tendon.tendon_adr[t], tendon.tendon_num[t]
    joints = {
      mujoco.mj_id2name(tendon, mujoco.mjtObj.mjOBJ_JOINT, int(j))
      for j in tendon.wrap_objid[adr : adr + num]
    }
    assert len(joints) == 2, joints
    coupled |= joints
  assert coupled == {
    f"right_{finger}_joint_{n}"
    for finger in ("index", "middle", "ring", "little")
    for n in (3, 4)
  }


def test_gaia20_reorient_cfg_uses_gaia20_robot_names() -> None:
  cfg = gaia20_hand_reorient_env_cfg(num_envs=1)

  assert cfg.scene.entities["robot"].init_state.joint_pos == {
    ".*_thumb_joint_1": 0.0,
    ".*_thumb_joint_2": 0.35,
    ".*_thumb_joint_3": 0.6,
    ".*_thumb_joint_4": 0.6,
    ".*_index_joint_1": 0.0,
    ".*_index_joint_2": 0.8,
    ".*_index_joint_3": 0.8,
    ".*_index_joint_4": 0.5,
    ".*_middle_joint_1": 0.0,
    ".*_middle_joint_2": 0.8,
    ".*_middle_joint_3": 0.8,
    ".*_middle_joint_4": 0.5,
    ".*_ring_joint_1": 0.0,
    ".*_ring_joint_2": 0.8,
    ".*_ring_joint_3": 0.8,
    ".*_ring_joint_4": 0.5,
    ".*_little_joint_1": 0.3,
    ".*_little_joint_2": 0.8,
    ".*_little_joint_3": 0.8,
    ".*_little_joint_4": 0.5,
  }
  assert cfg.events["reset_robot_joints"].params["position_range"] == {
    ".*_joint_1": (-0.3, -0.1),
    ".*_joint_2": (0.0, 0.0),
    ".*_joint_3": (-0.3, -0.1),
    ".*_joint_4": (-0.3, -0.1),
  }
  assert cfg.events["contact_params_palm_thumb"].params["robot_cfg"].geom_names == (
    "right_base_link_col",
    "right_thumb_link_1_col",
    "right_thumb_link_3_col",
    "right_thumb_link_4_col",
  )
