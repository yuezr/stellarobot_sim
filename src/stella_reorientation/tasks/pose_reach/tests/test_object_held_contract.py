# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for pose_reach's ``object_held`` reward.

This term used to be reorient's ``palm_detach_reward``, which scored 1.0 only
when the cube was CLEAR of the palm and touching a fingertip. Two things were
wrong with it here:

1. **It described the wrong grasp.** pose_reach initialises from a packaged
   grasp whose cube rests on the palm -- measured in a real env at 99.5% palm
   contact over a 5 s hold. The old criterion was therefore pinned at 0 for the
   exact configuration the policy starts in, and its only gradient pushed the
   cube out of its own initial pose.

2. **It read one body out of eleven.** ``ContactSensorCfg`` documents ``found``
   as ``[B, n_primaries * num_slots]`` with ``num_slots`` counting slots *per
   primary*, and ``Entity.find_bodies`` resolves in the entity's model body
   order. So ``found[:, 0]`` is "the first matching body in the XML", not a
   reduction: for ``distal_finger_object_found`` that is ``right_thumb_link_3``.
   ``tip_spin`` documents this defect and routes around it; pose_reach inherited
   it. Every other ``.found`` read in this package correctly sums over the
   primary axis -- this one did not.

The tests below fail if either mistake comes back.
"""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import pytest
import torch

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.mdp.rewards import object_held_reward

# Primary counts resolved on GaiaPro (see test_sensor_primary_zero_*).
N_PALM_PRIMARIES = 11
N_DISTAL_PRIMARIES = 11


def _env(palm_found: torch.Tensor, distal_found: torch.Tensor) -> SimpleNamespace:
  """Minimal stand-in for the pieces ``object_held_reward`` touches."""
  n = palm_found.shape[0]
  assert distal_found.shape[0] == n
  return SimpleNamespace(
    scene={
      "palm_object_found": SimpleNamespace(
        data=SimpleNamespace(found=palm_found)
      ),
      "distal_finger_object_found": SimpleNamespace(
        data=SimpleNamespace(found=distal_found)
      ),
    },
    num_envs=n,
    device=palm_found.device,
  )


def _zeros(rows: int, cols: int) -> torch.Tensor:
  return torch.zeros((rows, cols), dtype=torch.float32)


def _touch(mat: torch.Tensor, row: int, col: int) -> None:
  mat[row, col] = 1.0


# ---------------------------------------------------------------------------
# The semantic change: palm support is a grasp.
# ---------------------------------------------------------------------------


def test_palm_only_contact_is_held():
  """THE case the user asked for: cube resting on the palm, no fingertip."""
  palm = _zeros(2, N_PALM_PRIMARIES)
  distal = _zeros(2, N_DISTAL_PRIMARIES)
  _touch(palm, 0, 0)  # right_palm_link
  _touch(palm, 1, 3)  # a proximal finger link, not the palm
  assert object_held_reward(_env(palm, distal)).tolist() == [1.0, 1.0]


def test_distal_only_contact_is_held():
  """The old criterion's case must still score 1.0 -- this is a widening."""
  palm = _zeros(1, N_PALM_PRIMARIES)
  distal = _zeros(1, N_DISTAL_PRIMARIES)
  _touch(distal, 0, 0)
  assert object_held_reward(_env(palm, distal)).tolist() == [1.0]


def test_no_contact_is_not_held():
  """The cube loose in the scene is the only zero."""
  palm = _zeros(1, N_PALM_PRIMARIES)
  distal = _zeros(1, N_DISTAL_PRIMARIES)
  assert object_held_reward(_env(palm, distal)).tolist() == [0.0]


def test_missing_sensor_data_is_zero_not_a_crash():
  env = _env(_zeros(1, N_PALM_PRIMARIES), _zeros(1, N_DISTAL_PRIMARIES))
  env.scene["palm_object_found"].data.found = None
  assert object_held_reward(env).tolist() == [0.0]


# ---------------------------------------------------------------------------
# The bug: every primary counts, not just the first column.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("col", [0, 1, 5, N_DISTAL_PRIMARIES - 1])
def test_any_single_distal_primary_counts(col: int):
  """Regression for found[:, 0].

  Only ``right_thumb_link_3`` occupies column 0 on GaiaPro, and the packaged
  grasp never touches the thumb -- so a [:, 0] read scores this term 0 for the
  whole episode regardless of what the other four fingers are doing. Each
  column must independently be able to satisfy the term.
  """
  palm = _zeros(1, N_PALM_PRIMARIES)
  distal = _zeros(1, N_DISTAL_PRIMARIES)
  _touch(distal, 0, col)
  assert object_held_reward(_env(palm, distal)).tolist() == [1.0]


@pytest.mark.parametrize("col", [0, 3, N_PALM_PRIMARIES - 1])
def test_any_single_proximal_primary_counts(col: int):
  palm = _zeros(1, N_PALM_PRIMARIES)
  distal = _zeros(1, N_DISTAL_PRIMARIES)
  _touch(palm, 0, col)
  assert object_held_reward(_env(palm, distal)).tolist() == [1.0]


def test_multiple_primaries_touching_one_env_still_scores_one():
  """The predicate is a hold flag, not a contact count -- it must not sum up."""
  palm = _zeros(2, N_PALM_PRIMARIES)
  distal = _zeros(2, N_DISTAL_PRIMARIES)
  palm[0, :] = 1.0
  _touch(distal, 1, 4)
  assert object_held_reward(_env(palm, distal)).tolist() == [1.0, 1.0]


# ---------------------------------------------------------------------------
# Why [:, 0] is the wrong read -- pinned against the real asset.
# ---------------------------------------------------------------------------


def _resolve(patterns: tuple[str, ...]) -> list[str]:
  from mjlab.utils.lab_api.string import resolve_matching_names

  xml = (
    "/home/cjc/stella-reorientation/src/stella_reorientation/assets/"
    "robots/Gaiapro_Right/gaiapro_right.xml"
  )
  model = mujoco.MjSpec.from_file(xml).compile()
  body_names = [
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    for i in range(model.nbody)
  ]
  # preserve_order=False is what Entity.find_bodies passes.
  _, names = resolve_matching_names(patterns, body_names, False)
  return names


def test_sensor_primary_zero_is_the_thumb_not_a_reduction():
  """The fact that makes found[:, 0] wrong, pinned so it cannot be re-forgotten.

  If a future refactor "simplifies" the reward back to column 0, this test
  documents that column 0 is ``right_thumb_link_3`` -- a body the packaged
  grasp never touches -- rather than "the distal phalanges of any finger".
  """
  F = r"(thumb|index|middle|ring|little)"
  NF = r"(index|middle|ring|little)"

  distal = _resolve((r".*_thumb_link_[345]", rf".*_{NF}_link_[34]"))
  assert distal == [
    "right_thumb_link_3", "right_thumb_link_4", "right_thumb_link_5",
    "right_index_link_3", "right_index_link_4",
    "right_middle_link_3", "right_middle_link_4",
    "right_ring_link_3", "right_ring_link_4",
    "right_little_link_3", "right_little_link_4",
  ]
  # Column 0 is a thumb phalanx the packaged grasp never touches, and none of
  # the four real fingertips is anywhere near it.
  assert distal[0] == "right_thumb_link_3"
  assert "right_middle_link_4" not in distal[:2]
  assert distal.index("right_middle_link_4") == 6

  palm = _resolve((".*_palm_link", rf".*_{F}_link_[12]"))
  assert len(palm) == N_PALM_PRIMARIES
  assert palm[0] == "right_palm_link"
  # Column 0 being the palm is why the OLD palm half happened to work -- but it
  # still ignored these ten proximal finger bodies.
  assert palm[1:] == [
    "right_thumb_link_1", "right_thumb_link_2",
    "right_index_link_1", "right_index_link_2",
    "right_middle_link_1", "right_middle_link_2",
    "right_ring_link_1", "right_ring_link_2",
    "right_little_link_1", "right_little_link_2",
  ]


def test_package_reads_all_primaries_consistently():
  """No other ``.found`` read in pose_reach may use the [:, 0] shorthand."""
  import pathlib

  root = pathlib.Path(__file__).resolve().parents[1]
  offenders = []
  for path in root.rglob("*.py"):
    if "tests" in path.parts:
      continue
    for i, line in enumerate(path.read_text().splitlines(), start=1):
      if ".found[" in line:
        offenders.append(f"{path.relative_to(root)}:{i}: {line.strip()}")
  assert offenders == [], (
    "found is [B, n_primaries * num_slots]; index it with sum/amax over the "
    "last axis, not with [:, 0]:\n" + "\n".join(offenders)
  )


# ---------------------------------------------------------------------------
# Wiring.
# ---------------------------------------------------------------------------


def test_the_object_held_reward_is_retired_from_the_registration():
  """Eq. (7)'s ``s_t`` took the job, so the weight-0.5 flat payment is gone.

  ``s_t`` asks the same question and pays for it as part of ``0.5 s_t + 45 c_t``
  rather than as a term of its own -- and, unlike this one, it also requires the
  pose tolerances, so "held while nowhere near the goal" no longer scores.
  """
  cfg = gaiapro_hand_pose_reach_env_cfg(play=True)

  assert "object_held" not in cfg.rewards
  # The old name described a criterion that no longer exists.
  assert "palm_detach" not in cfg.rewards


def test_the_predicate_survives_because_the_collector_gate_calls_it():
  """Retired as a *reward*, still load-bearing as a predicate.

  ``_grasp_gate`` in the grasp-collection env cfg calls ``mdp.object_held_reward``
  directly, and the cache that gate accepts is what the policy trains from. A
  cleanup that deleted the function along with its registration would break
  *collection* rather than training -- the failure that takes longest to notice,
  since the cache is regenerated rarely and looks fine until it does not.
  """
  import pathlib

  import stella_reorientation.tasks.pose_reach.mdp as mdp

  assert not hasattr(mdp, "palm_detach_reward")
  assert hasattr(mdp, "object_held_reward")

  collector = (
    pathlib.Path(__file__).resolve().parents[1]
    / "config"
    / "gaiapro_hand"
    / "grasp_gen_env_cfgs.py"
  )
  assert "object_held_reward" in collector.read_text(), (
    "the collector's acceptance gate is the only remaining caller -- if it "
    "stopped calling the predicate, the function is dead code and the "
    "retirement note in build_pose_reach_rewards is wrong"
  )
