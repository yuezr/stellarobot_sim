# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""End-to-end check that ``grasp_quality`` runs on the real env.

``test_grasp_quality_contract`` proves the mathematics on synthetic tensors and
``test_grasp_quality_wiring`` proves the patterns resolve. Neither runs the term
against a live ``ManagerBasedRlEnv``, and the gaps between the two are exactly
where a metric dies at the first step of a multi-hour run:

  * The sensor's ``num_slots`` is per *primary*, and the primary is a geom
    pattern, so the slot count is an emergent property of the asset (21 for
    GaiaPro). The metric indexes nothing positionally, but it does read
    ``data.force`` and ``data.normal`` and must not assume a slot count.
  * ``geom_friction`` is read through ``robot.indexing.geom_ids[cfg.geom_ids]``,
    which only exists after the entity is indexed.
  * ``active_collision_geom_id`` / ``active_collision_radius`` go through the
    shape registry, which only exists after the startup ``shape_sampler`` event.

The assertions are deliberately about *shape and finiteness*, not about
magnitude: the reset grasp is sampled from the diverse-grasp cache with friction
and contact-parameter DR applied, so the value varies per env and is not a
constant to pin. What must hold is that it is a real, bounded, non-degenerate
number -- and the range check is wide on purpose, since its only job is to catch
a unit or scale error, which would be orders of magnitude rather than percent.

``slow`` because it builds real CUDA-graph sims; skipped without a GPU.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.slow

if not torch.cuda.is_available():  # pragma: no cover - depends on the machine
  pytest.skip("requires CUDA", allow_module_level=True)

import mjlab  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

import stella_reorientation.tasks  # noqa: E402,F401
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (  # noqa: E402
  _GAIAPRO_ROBOT_CONTACT_GEOMS,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (  # noqa: E402
  GAIAPRO_POSE_REACH_GRASP_SOURCE,
)

TASK = "GaiaproHand_PoseReach"
SENSOR = "grasp_wrench_contact"
METRIC = "grasp_quality"
EXPECTED_PRIMARIES = 21


@pytest.fixture(scope="module")
def env():
  cfg = load_env_cfg(TASK, play=False)
  cfg.scene.num_envs = 4
  env = mjlab.envs.ManagerBasedRlEnv(cfg, device="cuda:0")
  env.reset()
  yield env
  env.close()


def test_the_sensor_builds_one_slot_per_contact_capable_hand_geom(env) -> None:
  """21 primaries x ``num_slots``=1. ``num_slots`` is per primary, not total."""
  data = env.scene[SENSOR].data

  assert data.force is not None
  assert data.force.shape == (env.num_envs, EXPECTED_PRIMARIES, 3)
  for field in ("found", "pos", "normal", "tangent"):
    assert getattr(data, field) is not None, field


def test_the_slot_count_matches_the_metric_s_geom_count(env) -> None:
  """Precondition for reading friction per slot instead of max-ing the hand.

  ``grasp_quality`` pairs slot *i* with hand geom *i* and only falls back to the
  hand-wide max when the two counts disagree. That fallback is silent, and a
  silent fallback would widen every cone to the widest geom on the hand -- so
  the exact branch has to be pinned here rather than assumed from the pattern
  identity, which the CPU wiring tests can only check as a string.
  """
  robot = env.scene["robot"]
  geom_ids, _ = robot.find_geoms(_GAIAPRO_ROBOT_CONTACT_GEOMS)
  slots = env.scene[SENSOR].data.force.shape[1]

  assert len(geom_ids) == slots == EXPECTED_PRIMARIES


def test_the_metric_produces_a_finite_bounded_value(env) -> None:
  """Runs where the two CPU-only files stop: inside the real manager loop."""
  names = env.metrics_manager.active_terms
  assert METRIC in names
  idx = names.index(METRIC)

  action = torch.zeros(
    env.num_envs, env.action_manager.total_action_dim, device=env.device
  )
  values = []
  for _ in range(4):
    env.step(action)
    values.append(env.metrics_manager._step_values[:, idx].clone())

  stacked = torch.stack(values)
  assert torch.isfinite(stacked).all()
  # Eq. (8) is a mean of margins in [0, 1] minus eps, so it cannot leave [0, 1].
  assert float(stacked.min()) >= 0.0
  assert float(stacked.max()) <= 1.0


@pytest.mark.skipif(
  GAIAPRO_POSE_REACH_GRASP_SOURCE == "fallback",
  reason=(
    "the fallback is documented as 'the hand does NOT grip the object' -- the "
    "workspace rule puts the object out past the fingertips -- so a reset with "
    "no contacts in some envs is the placeholder, not a dead sensor. Tune a "
    "grasp with pose_editor and this runs again"
  ),
)
def test_the_grasp_is_not_scored_as_empty(env) -> None:
  """A wired-up-but-dead term reads a constant zero.

  Contacts exist at reset in every env -- it is a calibrated grasp, not a free
  object -- so an all-zero reading means the sensor is not seeing them rather
  than that the grasp is bad. Checked on ``found`` rather than on ``Q`` because
  ``Q`` legitimately reaches 0 when one axis has no coverage at all.

  The premise is "the reset state is a calibrated grasp", which is a property of
  a *tuned* npy and not of the fallback: ``cache/*.npy`` is gitignored, so CI and
  every fresh clone build the fallback, and for a mesh family that placeholder
  floats ~31 mm clear of the hand by construction. Hence the skip rather than a
  weakened threshold -- the threshold is the whole point of the test, and a
  fallback run that reports "no contacts" is telling the truth.
  """
  found = env.scene[SENSOR].data.found

  assert float(found.sum()) > 0.0
  assert float((found > 0).any(dim=-1).float().mean()) == pytest.approx(1.0)
