# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for pose_reach's fingertip-contact **diagnostic**.

``fingertip_contact`` was a reward, and it is not one any more: the POISE rewrite
retired it along with the six other terms that were not Eq. (3)-(10) of the
paper. It existed to oppose ``object_held`` accepting *palm support* -- a cube
lolling on a static open palm scored the same as a caged one -- and the measured
consequence over the 1200-iteration run of 2026-09-21 was that ``palm_touching``
was true 99.5 % of steps while the fingertip count fell 0.887 -> 0.217. The
policy took the cheaper grasp and never moved its fingers again.

Two things outlive the reward, and both are why this file is still here:

  * **The metric.** ``fingertip_contact_count`` is the reading that found the
    loophole, and it is the reading that will show whether Eq. (8)'s ``Q_t``
    closes it. Deleting the measurement with the term would leave the next
    regression with no instrument.
  * **The sensor.** ``tip_object_contact.data.found`` is also the collector's
    acceptance gate (``config/gaiapro_hand/grasp_gen_env_cfgs.py``), so the
    sensor is load-bearing well beyond this task.

So the tests below pin the metric's reduction axis -- because this package has
been bitten by exactly that -- and pin that the *reward* is gone rather than
merely outweighed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.mdp.metrics import fingertip_contact_count

SENSOR = "tip_object_contact"
N_PRIMARIES = 5
"""GaiaPro resolves five fingertip primaries -- one per finger."""


def _sensor_cfg() -> SimpleNamespace:
  """Only ``.name`` is read, by the metric."""
  return SimpleNamespace(name=SENSOR)


def _env(found: torch.Tensor | None) -> SimpleNamespace:
  """Minimal stand-in for the pieces ``fingertip_contact_count`` touches."""
  return SimpleNamespace(
    scene={SENSOR: SimpleNamespace(data=SimpleNamespace(found=found))},
    num_envs=0 if found is None else found.shape[0],
    device=torch.device("cpu"),
  )


def _touching(*fingers: int) -> torch.Tensor:
  """One env, ``N_PRIMARIES`` fingers, with the named ones in contact."""
  found = torch.zeros((1, N_PRIMARIES), dtype=torch.float32)
  for finger in fingers:
    found[0, finger] = 1.0
  return found


# ---------------------------------------------------------------------------
# The count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fingers", [(0,), (0, 1, 2, 3, 4), (0, 2, 4)])
def test_the_count_is_the_number_of_fingers_in_contact(fingers) -> None:
  got = fingertip_contact_count(_env(_touching(*fingers)), sensor_cfg=_sensor_cfg())
  assert float(got[0]) == pytest.approx(float(len(fingers)))


@pytest.mark.parametrize("finger", [0, 4])
def test_the_count_sums_over_every_primary_not_just_the_first(finger: int) -> None:
  """``found`` is ``[B, n_primaries * num_slots]``, and ``found[:, 0]`` alone is
  "the first matching body in the XML" rather than a reduction.

  ``object_held`` carried that defect -- for ``distal_finger_object_found`` the
  first body is ``right_thumb_link_3`` -- and ``test_object_held_contract``
  guards it there. Guarded here too: a metric whose entire job is counting
  fingers is precisely where reading one column does the most damage, and it
  would do it silently, by pinning every env at the same reading.
  """
  got = fingertip_contact_count(_env(_touching(finger)), sensor_cfg=_sensor_cfg())
  assert float(got[0]) == pytest.approx(1.0), f"finger {finger}'s column must count"


def test_a_missing_sensor_reading_yields_zeros_not_a_crash() -> None:
  """Before the sensor has stepped -- and in the tooling's manager-free eval --
  ``found`` is ``None``. A reading of zero is the honest answer there; raising
  would take down a training run on its first step."""
  got = fingertip_contact_count(_env(None), sensor_cfg=_sensor_cfg())
  assert got.shape == (0,)


def test_the_count_is_per_env_not_a_batch_total() -> None:
  """The metrics manager averages over envs *and* steps, so a batch-wide sum
  would log five times the contact count at five envs and drift with
  ``num_envs`` -- a number that changes with the machine, not the policy."""
  found = torch.zeros((2, N_PRIMARIES), dtype=torch.float32)
  found[0, 0] = 1.0
  found[1, :] = 1.0

  got = fingertip_contact_count(_env(found), sensor_cfg=_sensor_cfg())

  assert got.shape == (2,)
  assert [float(v) for v in got] == [1.0, 5.0]


# ---------------------------------------------------------------------------
# Registration: the reward is gone, the measurement is not
# ---------------------------------------------------------------------------


def test_the_fingertip_contact_reward_is_retired() -> None:
  """No successor, deliberately.

  Eq. (8)'s ``Q_t`` closes the palm-support loophole *structurally* -- it scores
  whether the contact set can resist a wrench in both directions, which a cube
  resting on an open palm cannot do on the axis the palm alone pushes along --
  rather than by a counterweight that has to be tuned against ``object_held``.
  Until Eq. (9) is registered at weight 0.05 nothing opposes the loophole, which
  is the acknowledged cost of doing Eq. (8) properly instead of by proxy.
  """
  rewards = gaiapro_hand_pose_reach_env_cfg().rewards

  assert "fingertip_contact" not in rewards


def test_the_sensor_and_its_metric_both_survive_the_reward() -> None:
  """The instrument outlives the term it was built to police.

  ``tip_object_contact`` is also what the grasp collector's acceptance gate
  reads, so it is not this task's to remove; and ``fingertip_contact_count`` is
  the column that made the 0.887 -> 0.217 collapse visible in the first place.
  """
  cfg = gaiapro_hand_pose_reach_env_cfg()

  assert SENSOR in {sensor.name for sensor in cfg.scene.sensors}
  assert "fingertip_contact_count" in cfg.metrics


def test_the_metric_reads_the_sensor_by_name_rather_than_by_literal() -> None:
  """Same constant, not a second string literal that can drift from it."""
  cfg = gaiapro_hand_pose_reach_env_cfg()

  assert cfg.metrics["fingertip_contact_count"].params["sensor_cfg"].name == SENSOR
