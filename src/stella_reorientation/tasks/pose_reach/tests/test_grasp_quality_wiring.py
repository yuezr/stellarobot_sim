# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the ``grasp_wrench_contact`` sensor and its metric.

The mathematics of POISE Eq. (8) is pinned by ``test_grasp_quality_contract``,
which is pure tensors and needs no scene. What that file cannot see is the
*plumbing*, and the plumbing is where this term actually goes wrong, because
every one of its inputs is a regex that resolves to a set of geoms:

  * A primary pattern that matches 20 geoms instead of 21 silently drops the
    palm. The margins then come from a different contact set than the one the
    training sensor scores, and nothing errors -- this already happened once,
    writing the probe in ``scripts/probe_grasp_quality.py``.
  * The metric and the sensor read the friction of *different* geom sets, so
    ``mu`` is taken over a set the sensor never saw.
  * ``global_frame=True`` would be applied by mjlab's
    ``_transform_to_global_frame``, which builds its rotation as
    ``stack([tangent, cross(normal, tangent), normal])`` -- so it maps the
    contact frame's component 0, which is the **normal**, onto the tangent axis.
    Every force arrives axis-permuted. The sensor must stay in the contact frame
    and let ``grasp_quality`` do the rotation itself.

``gaiapro_hand_pose_reach_env_cfg`` builds the configuration without compiling a
model, so all of this is checked on the cfg and costs no GPU.
"""

from __future__ import annotations

import pytest

from stella_reorientation.assets.robots import get_gaiapro_hand_cfg
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  _GAIAPRO_ROBOT_CONTACT_GEOMS,
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.mdp.grasp_quality import (
  FORCE_SATURATION,
  REFERENCE_CLIP,
  REFERENCE_STEPS,
)

SENSOR = "grasp_wrench_contact"
METRIC = "grasp_quality"

# 1 palm + 4 thumb phalanges + 4 fingers x 4 phalanges. The thumb's link_2 has no
# collision geom in the asset, so the ``[1-5]`` range resolves to four.
EXPECTED_PRIMARIES = 21


def _cfg():
  return gaiapro_hand_pose_reach_env_cfg()


# ---------------------------------------------------------------------------
# The sensor
# ---------------------------------------------------------------------------


def test_the_sensor_exists_and_is_not_the_fingertip_sensor() -> None:
  """Separate sensor, not a re-parameterised ``tip_object_contact``.

  That one is pinned at five primaries by ``test_fingertip_contact_contract``,
  and its five slots must stay aligned with the five ``.*_finger[1-5]_tip``
  sites that the contact metrics read; widening it here would break those
  silently rather than loudly.
  """
  names = [s.name for s in _cfg().scene.sensors]

  assert SENSOR in names
  assert "tip_object_contact" in names


def test_the_primary_is_every_contact_capable_hand_geom() -> None:
  """The same tuple the friction DR randomizes, not a copy of it.

  Semantic identity matters: the friction randomization and the quality read
  have to cover the same geoms, or ``mu`` is read off a set the sensor never
  touched.
  """
  sensor = next(s for s in _cfg().scene.sensors if s.name == SENSOR)

  assert tuple(sensor.primary.pattern) == tuple(_GAIAPRO_ROBOT_CONTACT_GEOMS)
  assert sensor.primary.entity == "robot"
  assert sensor.primary.mode == "geom"


def test_the_reduction_keeps_one_slot_per_hand_geom() -> None:
  """``maxforce`` with ``num_slots=1``, and why not the alternatives.

  ``none`` leaves the contact order unspecified, so slot *k* means a different
  thing each step. ``netforce`` collapses to a single slot and discards the
  individual rays, which is the one thing Eq. (8) is built from. ``maxforce``
  with ``num_slots=1`` gives one slot per *primary*, and the primary is a
  ``mode="geom"`` pattern, so that is one slot per hand geom -- which is the
  full contact set, not a single strongest contact.
  """
  sensor = next(s for s in _cfg().scene.sensors if s.name == SENSOR)

  assert sensor.reduce == "maxforce"
  assert sensor.num_slots == 1


def test_the_sensor_stays_in_the_contact_frame() -> None:
  """``global_frame`` must be off -- see the module docstring.

  ``grasp_quality`` reconstructs the world-frame force itself from
  ``force[0]*n + force[1]*t + force[2]*(n x t)``, which is the only form that
  cannot be silently axis-permuted. Turning this on would hand it
  ``R @ force`` with R's columns ``(t, n x t, n)``.
  """
  sensor = next(s for s in _cfg().scene.sensors if s.name == SENSOR)

  assert sensor.global_frame is False


def test_the_sensor_carries_the_fields_the_math_needs() -> None:
  """Dropping ``normal`` or ``tangent`` leaves the cone rays undefined."""
  sensor = next(s for s in _cfg().scene.sensors if s.name == SENSOR)

  assert set(sensor.fields) >= {"found", "force", "pos", "normal", "tangent"}


def test_the_primary_resolves_to_every_contact_capable_hand_geom() -> None:
  """Resolve the pattern against the real asset: 21, not 20.

  A pattern that loses one geom produces a working reward over a quietly
  narrower grasp model, which is how the palm went missing in
  ``scripts/probe_grasp_quality.py`` -- it anchored the palm regex to the whole
  string while the composed scene prefixes every name with ``robot/``.
  Resolving with mjlab's own ``resolve_matching_names`` rather than a local
  ``re`` call keeps the matching semantics identical to the sensor's, which
  matters because it uses ``re.fullmatch`` and not ``search``.
  """
  from mjlab.utils.lab_api.string import resolve_matching_names

  spec = get_gaiapro_hand_cfg().spec_fn()
  names = [g.name for g in spec.geoms]
  _, matched = resolve_matching_names(_GAIAPRO_ROBOT_CONTACT_GEOMS, names)

  assert len(matched) == EXPECTED_PRIMARIES, sorted(matched)
  assert "right_base_link_col" in matched
  assert "right_thumb_link_5_col" in matched


# ---------------------------------------------------------------------------
# The metric
# ---------------------------------------------------------------------------


def test_the_metric_is_registered_and_reads_the_new_sensor() -> None:
  cfg = _cfg()

  assert METRIC in cfg.metrics
  assert cfg.metrics[METRIC].params["sensor_cfg"].name == SENSOR


def test_the_metric_reads_the_same_geoms_the_sensor_does() -> None:
  """The friction lookup must cover the sensor's own primaries.

  ``grasp_quality`` reads ``geom_friction`` over ``robot_cfg.geom_names`` and
  takes the max against the object's; if those names drift from the sensor's
  pattern, ``mu`` describes a different hand.
  """
  cfg = _cfg()

  assert tuple(cfg.metrics[METRIC].params["robot_cfg"].geom_names) == tuple(
    _GAIAPRO_ROBOT_CONTACT_GEOMS
  )


def test_the_calibrated_constants_survived_registration() -> None:
  """The defaults are the probe's output; re-deriving them silently is the risk.

  ``FORCE_SATURATION`` is not a taste knob -- it was calibrated so the reset
  grasp's minimum force margin matches Table III's 0.092. See
  ``scripts/probe_grasp_quality.py``.
  """
  cfg = _cfg()
  params = cfg.metrics[METRIC].params

  assert params.get("f_sat", FORCE_SATURATION) == FORCE_SATURATION
  assert FORCE_SATURATION == pytest.approx(6.0)
  assert REFERENCE_STEPS == 4
  assert REFERENCE_CLIP == (0.08, 0.35)
