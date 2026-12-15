# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""GaiaPro robot asset + binding contracts.

这些测试针对的是**换手时不会报错、只会静默做错的**那几类问题：

  * 某个 pattern 一个都没匹配上（``SceneEntityCfg`` 拿到空列表 → 该传感器/DR 哑掉）；
  * 拇指第 5 节的 body/geom 被漏掉（GaiaPro 拇指 5 节，指尖在 ``link_5``）；
  * 写死的 ``contact_params_palm_thumb`` geom 元组漏掉 ``right_thumb_link_5_col``
    （拇指远端指腹 —— 捏合主力接触面，漏掉只会让那一块保持默认 solref/solimp）；
  * reset / home 的关节 pattern 漏掉某个关节（该关节静默保持 0.0）。
"""

from __future__ import annotations

import re

import pytest

from stella_reorientation.assets.robots.Gaiapro_Right import gaiapro_right_cfg
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand import env_cfgs
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)


def _model():
  """Compile the GaiaPro hand model (unprefixed names, as the asset defines them)."""
  return gaiapro_right_cfg._get_spec(
    gaiapro_right_cfg._resolve_gaiapro_hand_xml("right")
  ).compile()


def _names(model, kind: str) -> list[str]:
  import mujoco

  obj = {
    "geom": mujoco.mjtObj.mjOBJ_GEOM,
    "body": mujoco.mjtObj.mjOBJ_BODY,
    "joint": mujoco.mjtObj.mjOBJ_JOINT,
    "site": mujoco.mjtObj.mjOBJ_SITE,
  }[kind]
  count = {
    "geom": model.ngeom,
    "body": model.nbody,
    "joint": model.njnt,
    "site": model.nsite,
  }[kind]
  return [
    n
    for i in range(count)
    if (n := mujoco.mj_id2name(model, obj, i)) is not None
  ]


def _matches(model, patterns: tuple[str, ...], kind: str) -> list[str]:
  return [
    n for n in _names(model, kind) if any(re.fullmatch(p, n) for p in patterns)
  ]


# ---------------------------------------------------------------------------
# XML resolution
# ---------------------------------------------------------------------------


def test_gaiapro_right_hand_xml_lives_at_asset_root() -> None:
  """GaiaPro 的 MJCF 在资产目录根（不是 gaia20 的 mjcf/ 子目录）。"""
  expected = gaiapro_right_cfg._ASSET_DIR / "gaiapro_right.xml"

  assert gaiapro_right_cfg._resolve_gaiapro_hand_xml("right") == expected


def test_gaiapro_missing_xml_fails_without_fallback(tmp_path, monkeypatch) -> None:
  fake_asset_dir = tmp_path / "Gaiapro_Right"
  expected = fake_asset_dir / "gaiapro_right.xml"
  monkeypatch.setattr(gaiapro_right_cfg, "_ASSET_DIR", fake_asset_dir)

  with pytest.raises(FileNotFoundError) as exc_info:
    gaiapro_right_cfg._resolve_gaiapro_hand_xml("right")

  assert str(expected) in str(exc_info.value)


def test_gaiapro_left_hand_rejected_without_fallback() -> None:
  with pytest.raises(ValueError) as exc_info:
    gaiapro_right_cfg._resolve_gaiapro_hand_xml("left")

  assert "right" in str(exc_info.value)


def test_gaiapro_assets_include_stl_and_obj_meshes() -> None:
  xml_path = gaiapro_right_cfg._resolve_gaiapro_hand_xml("right")
  assets = gaiapro_right_cfg._get_assets(xml_path, "meshes")

  assert "meshes/right_thumb_link_5.STL" in assets
  assert "meshes/right_thumb_link_5_collision_cvx.obj" in assets


# ---------------------------------------------------------------------------
# Asset structure (the two things that break gaia20-shaped code)
# ---------------------------------------------------------------------------


def test_gaiapro_has_21_independently_actuated_joints() -> None:
  """21 关节 / 21 执行器，且一一对应 —— 没有 equality/mimic 从动关节。"""
  model = _model()

  assert model.njnt == 21
  assert model.nu == 21
  assert model.neq == 0
  assert model.ntendon == 0
  # 每个 actuator 必须驱动一个互不相同的关节
  driven = [int(model.actuator_trnid[i][0]) for i in range(model.nu)]
  assert sorted(driven) == list(range(21))


def test_gaiapro_thumb_is_five_links_with_tip_on_link_5() -> None:
  """拇指 5 节、指尖 site 挂在 link_5；其余四指指尖仍在 link_4。"""
  import mujoco

  model = _model()
  tip_bodies = {
    s: model.body(model.site_bodyid[mujoco.mj_name2id(
      model, mujoco.mjtObj.mjOBJ_SITE, s
    )]).name
    for s in (
      "right_thumb_tip",
      "right_index_tip",
      "right_middle_tip",
      "right_ring_tip",
      "right_little_tip",
    )
  }

  assert tip_bodies["right_thumb_tip"] == "right_thumb_link_5"
  assert tip_bodies["right_index_tip"] == "right_index_link_4"
  assert tip_bodies["right_middle_tip"] == "right_middle_link_4"
  assert tip_bodies["right_ring_tip"] == "right_ring_link_4"
  assert tip_bodies["right_little_tip"] == "right_little_link_4"


def test_gaiapro_thumb_link_2_has_no_collision_geom() -> None:
  """XML 里 ``right_thumb_link_2_col`` 被注释掉了 —— 绑定层的拇指 geom pattern
  必须能在没有 link_2 的情况下仍然覆盖到 link_5（这里把缺失这件事钉死，
  免得有人"修好" XML 之后绑定的区间写法被误解）。"""
  model = _model()
  geoms = _names(model, "geom")

  assert "right_thumb_link_2_col" not in geoms
  assert "right_thumb_link_5_col" in geoms


def test_gaiapro_proximal_non_thumb_geoms_cannot_contact_the_object() -> None:
  """非拇指 link_1 (contype=0) 与 link_2 (contype=2) 都与 contype=1 的物体不接触。"""
  import mujoco

  model = _model()
  for name, expected in (
    ("right_index_link_1_col", (0, 0)),
    ("right_index_link_2_col", (2, 2)),
    ("right_index_link_3_col", (1, 1)),
  ):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert (model.geom_contype[gid], model.geom_conaffinity[gid]) == expected, name


# ---------------------------------------------------------------------------
# Binding patterns must actually match the model
# ---------------------------------------------------------------------------


def test_tip_body_and_geom_patterns_cover_all_five_fingertips() -> None:
  model = _model()

  assert sorted(_matches(model, env_cfgs._GAIAPRO_TIP_BODY_NAMES, "body")) == [
    "right_index_link_4",
    "right_little_link_4",
    "right_middle_link_4",
    "right_ring_link_4",
    "right_thumb_link_5",
  ]
  assert sorted(_matches(model, env_cfgs._GAIAPRO_TIP_COLLISION_GEOMS, "geom")) == [
    "right_index_link_4_col",
    "right_little_link_4_col",
    "right_middle_link_4_col",
    "right_ring_link_4_col",
    "right_thumb_link_5_col",
  ]
  assert sorted(_matches(model, env_cfgs._GAIAPRO_TIP_SITE_NAMES, "site")) == [
    "right_index_tip",
    "right_little_tip",
    "right_middle_tip",
    "right_ring_tip",
    "right_thumb_tip",
  ]


def test_contact_param_geom_tuple_includes_the_distal_thumb_pad() -> None:
  """写死的元组必须逐个对应到真实 geom —— 漏掉 link_5 是这里最贵的错。"""
  model = _model()
  geoms = set(_names(model, "geom"))
  for name in env_cfgs._GAIAPRO_CONTACT_PARAMS_PALM_THUMB_GEOMS:
    assert name in geoms, name
  assert "right_thumb_link_5_col" in env_cfgs._GAIAPRO_CONTACT_PARAMS_PALM_THUMB_GEOMS


def test_robot_contact_and_cage_escape_patterns_match_every_phalanx() -> None:
  model = _model()
  thumb = len(_matches(model, (r".*_thumb_link_[1-5]_col",), "geom"))
  non_thumb = len(
    _matches(model, (r".*_(index|middle|ring|little)_link_[1-4]_col",), "geom")
  )
  # 拇指 4 个（无 link_2）+ 四指各 4 个 = 20 个指节碰撞体
  assert (thumb, non_thumb) == (4, 16)

  # cage_escape 要覆盖"掌 + 全部 21 个指节" = 模型里除 world 外的全部 22 个 body
  assert len(_matches(model, env_cfgs._GAIAPRO_CAGE_ESCAPE_BODIES, "body")) == 22
  # proximal = 掌 1 + 五指各 link_1/link_2 共 10 = 11
  assert (
    len(_matches(model, env_cfgs._GAIAPRO_PROXIMAL_OBJECT_CONTACT_BODIES, "body"))
    == 11
  )
  # distal = 拇指 link_3/4/5 + 四指各 link_3/link_4 = 3 + 8 = 11
  assert (
    len(_matches(model, env_cfgs._GAIAPRO_DISTAL_OBJECT_CONTACT_BODIES, "body")) == 11
  )


def test_every_joint_is_covered_by_exactly_one_reset_pattern() -> None:
  """21 个关节每个都要被 reset 的偏移 pattern 覆盖到 —— 漏掉的那个会静默保持
  默认位姿，而"某一个关节不参与 reset 随机化"极难从训练曲线上看出来。"""
  model = _model()
  joints = _names(model, "joint")
  counts = {
    j: sum(1 for p in env_cfgs._GAIAPRO_RESET_JOINT_POSITION_RANGE if re.fullmatch(p, j))
    for j in joints
  }

  assert len(joints) == 21
  assert {j: c for j, c in counts.items() if c != 1} == {}


def test_pose_reach_cfg_uses_gaiapro_names_and_joint_count() -> None:
  # ``use_grasp_cache=False`` is load-bearing, not decoration: a collected cache
  # pops ``reset_robot_joints`` (see ``build_pose_reach_events``), so the
  # assertion on its ``position_range`` below would KeyError on any machine that
  # has a ``cache/<trained family>_grasps_gaiapro_n*.npy`` -- green on CI, red locally, for
  # reasons that have nothing to do with the robot asset. The cache-active branch
  # is covered separately by ``test_grasp_cache_replaces_the_three_resets``.
  cfg = gaiapro_hand_pose_reach_env_cfg(num_envs=1, use_grasp_cache=False)

  joint_pos = cfg.scene.entities["robot"].init_state.joint_pos
  # home 覆盖全部 21 个关节（含拇指第 5 节）
  matched = {
    j: sum(1 for p in joint_pos if re.fullmatch(p, j)) for j in _names(_model(), "joint")
  }
  assert {j: c for j, c in matched.items() if c != 1} == {}
  assert ".*_thumb_joint_5" in joint_pos

  # reset 的偏移表有 5 条"关节号"pattern（.*_joint_1..5），比 gaia20 多一条 _5
  assert {
    k for k in cfg.events["reset_robot_joints"].params["position_range"]
  } >= {r".*_thumb_joint_5"}

  assert cfg.events["contact_params_palm_thumb"].params["robot_cfg"].geom_names == (
    "right_base_link_col",
    "right_thumb_link_1_col",
    "right_thumb_link_3_col",
    "right_thumb_link_4_col",
    "right_thumb_link_5_col",
  )
  assert cfg.viewer.body_name == "right_palm_link"


def test_grasp_cache_replaces_the_three_resets() -> None:
  """An active cache owns the whole initial state, so the three resets must go.

  Leaving any one of them registered would let it overwrite part of the sampled
  row -- ``reset_object_pose`` in particular re-randomises the cube's attitude,
  which is exactly the un-validated (joints, cube) pairing the cache exists to
  remove. The event name is passed explicitly rather than resolved from disk so
  the test says the same thing on a machine with a collected cache and on CI
  without one.
  """
  cached = gaiapro_hand_pose_reach_env_cfg(
    num_envs=1, grasp_cache_file="does-not-need-to-exist.npy"
  )
  assert "reset_grasp_from_cache" in cached.events
  for key in ("reset_robot_pose", "reset_robot_joints", "reset_object_pose"):
    assert key not in cached.events

  plain = gaiapro_hand_pose_reach_env_cfg(num_envs=1, use_grasp_cache=False)
  assert "reset_grasp_from_cache" not in plain.events
  for key in ("reset_robot_pose", "reset_robot_joints", "reset_object_pose"):
    assert key in plain.events
