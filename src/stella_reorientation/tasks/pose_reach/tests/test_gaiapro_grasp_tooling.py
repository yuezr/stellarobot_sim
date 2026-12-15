# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the grasp-tuning tooling's GaiaPro support.

``scripts/tools/{calibrate_grasp,pose_editor}.py`` are how a real GaiaPro grasp
gets produced, and they are not covered by the package test suite. These tests
pin the parts that fail SILENTLY -- a wrong fingertip link, a wrong pad axis or a
mis-sliced ``.npy`` all produce a plausible-looking number rather than an error.

The trap these exist for: GaiaPro's thumb has five links, and
``right_thumb_link_4_col`` still EXISTS in the model. A Gaia20-shaped
``.*_link_4`` fingertip regex therefore does not raise -- it binds the thumb's
*second-to-last* phalanx, and every pad/back verdict downstream describes a
surface nobody is gripping with.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

_TOOLS_DIR = Path(__file__).resolve().parents[5] / "scripts" / "tools"
if str(_TOOLS_DIR) not in sys.path:
  sys.path.insert(0, str(_TOOLS_DIR))

import calibrate_grasp as cg  # noqa: E402
import pose_editor as pe  # noqa: E402

FINGERS = ("thumb", "index", "middle", "ring", "little")


@pytest.fixture(scope="module")
def scene():
  """One GaiaPro + reorient-cube scene, shared by the assertions below.

  Built from the *registered* defaults rather than literals, so a re-tune of the
  pose_reach target moves this scene with it -- the point of
  ``test_reorient_cube_is_the_43mm_50g_pose_reach_target`` below.
  """
  return cg.build_calib_scene(
    math.radians(-60.0),
    cg._OBJECT_DEFAULT_MASS_KG["cube_reorient"],
    0.005,
    cg._OBJECT_DEFAULT_SIZE_SCALE["cube_reorient"],
    object_name="cube_reorient", hand_spec=cg.get_hand_spec("gaiapro"),
  )


def test_registry_exposes_both_hands_and_the_reorient_cube():
  assert sorted(cg._HAND_SPECS) == ["gaia20", "gaiapro"]
  assert "cube_reorient" in cg._OBJECT_FACTORIES
  # The reorient cube must not shadow the tip-spin cube's registration.
  assert cg._OBJECT_FACTORIES["cube_reorient"] is not cg._OBJECT_FACTORIES["cube"]


def test_gaiapro_drives_all_21_joints_with_no_passive_mimic():
  hs = cg.get_hand_spec("gaiapro")
  assert len(hs.sim_joint_names) == 21
  assert len(hs.action_joint_names) == 21
  assert hs.passive_joints == frozenset()
  # The Pro thumb is the one that carries a 5th joint.
  assert "right_thumb_joint_5" in hs.sim_joint_names
  assert "right_index_joint_5" not in hs.sim_joint_names
  # ...and it is NOT equality-driven, so it must never be tagged as such.
  assert not (hs.passive_joints & set(hs.sim_joint_names))


def test_gaia20_spec_is_unchanged_by_the_port():
  """The port must not have moved the Gaia20 goalposts."""
  hs = cg.get_hand_spec("gaia20")
  assert len(hs.sim_joint_names) == 20
  assert len(hs.action_joint_names) == 16
  assert hs.tip_link == {f: "link_4" for f in FINGERS}
  assert hs.pad_local_axis == cg._PAD_LOCAL_AXIS
  # 4 non-thumb joint_4s are the equality-driven set.
  assert hs.passive_joints == frozenset(
    f"right_{f}_joint_4" for f in ("index", "middle", "ring", "little")
  )


def test_gaiapro_thumb_tip_is_link_5_not_link_4(scene):
  """The silent-failure trap: link_4 exists on the Pro thumb, but is wrong."""
  model = scene.model
  thumb_geom = mujoco.mj_id2name(
    model, mujoco.mjtObj.mjOBJ_GEOM, scene.link4_geom_ids["thumb"]
  )
  assert thumb_geom == "robot/right_thumb_link_5_col"
  # Both geoms really are present, which is why a wrong regex would not error.
  assert mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM, "robot/right_thumb_link_4_col"
  ) >= 0
  # The four non-thumb fingers still end at link_4.
  for f in ("index", "middle", "ring", "little"):
    assert mujoco.mj_id2name(
      model, mujoco.mjtObj.mjOBJ_GEOM, scene.link4_geom_ids[f]
    ) == f"robot/right_{f}_link_4_col"


def test_gaiapro_pad_axes_are_the_derived_x_axis():
  """Pads lie on +X for all five Pro fingers (Gaia20 is +X thumb / +Y rest).

  Derived two independent ways -- see the comment on
  ``calibrate_grasp._GAIA_PRO_PAD_LOCAL_AXIS``. If this test fails because
  someone "fixed" the axes to match Gaia20, the 'P' pad/back verdict in
  pose_editor is what regressed.
  """
  pad = cg.get_hand_spec("gaiapro").pad_local_axis
  assert set(pad) == set(FINGERS)
  for f in FINGERS:
    assert pad[f] == pytest.approx((1.0, 0.0, 0.0)), f

  # And the whole point: they differ from Gaia20's for four of five fingers.
  gaia20 = cg.get_hand_spec("gaia20").pad_local_axis
  assert sum(pad[f] != gaia20[f] for f in FINGERS) == 4


def test_reorient_cube_is_the_43mm_50g_pose_reach_target(scene):
  """The tool's default object IS the object pose_reach trains on.

  ``CUBE_REORIENT_EDGE_M`` x the registered size scale must equal
  ``gaiapro_constants._FALLBACK_OBJECT_EDGE_M`` and the mass must equal
  ``_FALLBACK_OBJECT_MASS_KG``: the saved npy stores ``size_scale`` relative to
  the tool's edge, so a drift here means a re-tune records a grasp for a
  different cube than the one the task builds.
  """
  gid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, "object/cube")
  assert gid >= 0
  # 43 mm edge -> 21.5 mm half-extent.
  assert scene.model.geom_size[gid] == pytest.approx([0.0215] * 3, abs=1e-6)
  body = int(scene.model.geom_bodyid[gid])
  assert scene.model.body_mass[body] == pytest.approx(0.050, abs=1e-6)
  # The object body/freejoint are named ``cube``, unlike the tip-spin objects.
  assert scene.obj_body_id == scene.model.body("object/cube").id
  assert scene.model.joint("object/cube_freejoint") is not None


def test_gaiapro_scene_wiring_is_21_joint(scene):
  assert scene.model.nq == 28  # 21 hinges + 7 freejoint
  assert scene.model.nu == 21
  assert len(scene.joint_qpos_adr) == 21
  assert len(scene.act_ids) == 21
  assert scene.raw_lower.shape == (21,)
  assert np.all(scene.raw_lower <= scene.raw_upper)


def test_npy_round_trip_is_exact_for_21_joints(scene, tmp_path):
  path = tmp_path / "pro.npy"
  pe.save_initial_state_npy(str(path), scene, -60.0, "cube_reorient", 1.0, 0.100, 0)
  arr = np.load(path)
  assert arr.size == 32  # 21 joints + pos3 + quat4 + 4 scalars

  back = pe.load_initial_state_npy(str(path), cg.get_hand_spec("gaiapro"))
  q = scene.data.qpos[scene.joint_qpos_adr]
  for n, v in zip(cg.get_hand_spec("gaiapro").sim_joint_names, q, strict=True):
    assert back["joint_pos"][n] == pytest.approx(float(v), abs=1e-12)
  assert back["hand_y_deg"] == pytest.approx(-60.0)
  assert back["size_scale"] == pytest.approx(1.0)
  assert back["mass_kg"] == pytest.approx(0.100)


def test_legacy_gaia20_npy_still_reads_at_31_floats():
  """The pre-GaiaPro files must keep loading; the layout's N is implicit."""
  legacy = Path(__file__).resolve().parents[5] / "cache" / "cube_initial_state.npy"
  if not legacy.exists():
    pytest.skip(f"{legacy} not present")
  arr = np.load(legacy)
  assert arr.size == 31
  got = pe.load_initial_state_npy(str(legacy), cg.get_hand_spec("gaia20"))
  assert len(got["joint_pos"]) == 20
  assert all(np.isfinite(v) for v in got["joint_pos"].values())


def test_loading_a_file_with_the_wrong_hand_is_rejected_not_sliced(tmp_path):
  """The wrong-hand read must fail loudly.

  Without the size check this "succeeds": joints sit at the front of the layout,
  so a gaia20 spec reading a gaiapro file returns the first 20 of 21 joints and
  then builds object_pos out of the leftover 21st joint angle. Every number is
  finite and plausible -- only the length gives it away.
  """
  pro = tmp_path / "pro.npy"
  np.save(pro, np.arange(32, dtype=np.float64) * 0.01)
  with pytest.raises(ValueError, match="21-joint file"):
    pe.load_initial_state_npy(str(pro), cg.get_hand_spec("gaia20"))

  # ...and the matching hand still reads it.
  assert len(pe.load_initial_state_npy(str(pro), cg.get_hand_spec("gaiapro"))["joint_pos"]) == 21

  # The converse direction too: a 31-float gaia20 file read as gaiapro.
  twenty = tmp_path / "twenty.npy"
  np.save(twenty, np.arange(31, dtype=np.float64) * 0.01)
  with pytest.raises(ValueError, match="gaia20"):
    pe.load_initial_state_npy(str(twenty), cg.get_hand_spec("gaiapro"))


def test_every_hand_has_a_distinct_file_length():
  """The size check is only sound while no two hands share a joint count."""
  counts = [len(s.sim_joint_names) for s in cg._HAND_SPECS.values()]
  assert len(set(counts)) == len(counts)


def test_gaiapro_hand_is_not_tagged_as_equality_driven(scene):
  """A gaiapro file must never be written with a mimic polynomial applied."""
  q = np.zeros(21)
  q[-1] = 0.7
  assert cg.get_hand_spec("gaiapro").fill_passive(q) == pytest.approx(q)


def test_open_seed_is_21_joints_and_within_limits(scene):
  q = pe._open_seed_q(scene)
  assert q.shape == (21,)
  assert np.all(np.isfinite(q))
  assert np.all(q >= scene.raw_lower - 1e-9)
  assert np.all(q <= scene.raw_upper + 1e-9)
