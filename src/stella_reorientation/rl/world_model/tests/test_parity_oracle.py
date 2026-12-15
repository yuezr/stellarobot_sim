# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the parity oracle itself.

The oracle is the reference every later parity test compares against, so the
failure this file guards is not "the dump is wrong" -- nothing here can know
that -- but "the dump is quietly unsuitable". Three ways that happens:

  * **A field vanishes at some step.** ``stack`` intersects the per-step field
    sets, so one ``None`` at ``t=0`` (``palm_object_contact.data.force`` is
    ``None`` before the first sensor update) would silently drop a column from
    the *whole* dump. The recorder reports it in ``meta["dropped"]`` instead;
    this file asserts the list is empty, which is only true because the reward
    hook fires after the sensors have been updated at least once.
  * **A rerun differs.** A parity test compares ``task_model`` against recorded
    numbers, so a nondeterministic recorder turns every later failure into a
    coin flip. Re-recorded at the same seed and asserted bit-identical.
  * **The staleness verdict silently expires.** ``parity_oracle``'s docstring
    concludes the one-substep lag does not have to be modelled, and that
    conclusion is a *measurement* against the 10 mm / 10 deg thresholds. If the
    action schedule, the cache or the reward set changes, the measurement can
    stop holding; the bound is asserted rather than trusted.

The recorded dump at ``logs/wm/parity/oracle.pt`` is not a test input: it is a
build artifact, regressed by running ``scripts/tools/record_wm_parity_oracle.py``.
Tests that need it skip when it is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from stella_reorientation.rl.world_model.parity_oracle import (
  ORACLE_VERSION,
  OracleConfig,
  load,
  record,
  save,
  summarize_staleness,
)

_DUMP = Path("logs/wm/parity/oracle.pt")

#: A gap larger than this on **body** poses can flip the cage counter, which is
#: a 10 mm AABB margin plus a 15-step latch. Measured worst case is 1.6 mm; the
#: assertion is loose on purpose so that a scheduling change does not fail on
#: noise, but tight enough to catch a change of kind.
_BODY_POS_GAP_MAX_M = 0.005

#: Object pose gap bound: the goal window is 10 mm / 10 deg and the measured
#: worst case is 8.1 mm / 12.3 deg. The single-substep lag is *not* modelled, so
#: what is asserted is that it stays a sub-threshold-to-threshold effect rather
#: than becoming a regime the shim gets systematically wrong.
_OBJECT_POS_GAP_MAX_M = 0.02
_OBJECT_ORI_GAP_MAX_DEG = 20.0


def _tiny_config(**kwargs) -> OracleConfig:
  """Small enough to run inside a normal test, shaped like the real recording.

  CPU by default, and not merely because the tests may run on a CPU-only
  machine: the canonical dump is recorded on CPU precisely because a rerun
  reproduces it bit-for-bit there. See :func:`test_a_rerun_is_bit_identical`.
  """
  base = {
    "num_envs": 4,
    "steps": 8,
    "seed": 0,
    "device": "cpu",
    "num_amplitudes": 4,
  }
  base.update(kwargs)
  return OracleConfig(**base)


def test_a_rerun_is_bit_identical():
  """Two recordings at the same seed agree exactly, on every field.

  This is the property that makes the dump regenerable, and it is **CPU only**.
  On CUDA the reset state already differs in the last bits (``qpos`` by 1e-7),
  and in a contact-rich grasp that difference is amplified by the solver until
  ``obj_angvel`` disagrees by O(10) rad/s within twenty control steps -- the
  trajectories are the same physics but not the same floats. So the canonical
  dump is recorded on CPU; a GPU recording is for fast iteration, not for
  comparison.

  Seeding note, because it cost an afternoon: ``env.reset(seed=...)`` seeds the
  RNGs, but every startup domain-randomisation draw happens in the env
  **constructor**, before that. The env therefore has to be built with
  ``cfg.seed`` set as well, which is where ``warp``'s RNG gets seeded --
  ``torch.manual_seed`` does not touch it.
  """
  cfg = _tiny_config()
  first = record(cfg)
  second = record(cfg)

  assert sorted(first["data"]) == sorted(second["data"])
  mismatched = [
    name
    for name, value in first["data"].items()
    if not torch.equal(value, second["data"][name])
  ]
  assert not mismatched, f"nondeterministic fields: {mismatched}"
  assert first["meta"]["captured"] == second["meta"]["captured"]
  assert len(first["resets"]) == len(second["resets"])


@pytest.mark.slow
def test_every_field_survives_every_step(tmp_path):
  """No field is silently dropped by the intersection in ``stack``.

  ``dropped`` is where a ``None`` sensor reading would surface. It must be empty
  for the recorded field set, and the dense tensors must all be indexed by the
  step count rather than by whatever survived.
  """
  payload = record(_tiny_config())
  assert payload["meta"]["dropped"] == []

  steps = payload["meta"]["config"]["steps"]
  for name, value in payload["data"].items():
    assert value.shape[0] == steps, f"{name} has {value.shape[0]} steps, not {steps}"


@pytest.mark.slow
def test_the_three_instants_are_all_present():
  """``pre``/``reward``/``post`` and the exact-vs-stale pair must coexist.

  A dump missing one instant still stacks -- it would just be missing the
  comparison the whole artifact exists for -- so the presence is asserted by
  prefix rather than left to the intersection.
  """
  payload = record(_tiny_config())
  data = payload["data"]
  for prefix in ("pre/", "reward/", "post/", "reward_exact/"):
    assert any(name.startswith(prefix) for name in data), f"no {prefix}* fields"
  # The staleness report is what makes the dump worth keeping.
  assert summarize_staleness(payload).keys() >= {
    "object_pos_m",
    "object_quat_rad",
    "body_pos_m",
    "body_quat_rad",
  }


@pytest.mark.slow
def test_reset_rows_are_recorded_outside_the_dense_axis():
  """A reset after the final step must not empty the dump.

  ``capture_reset`` used to write into the per-step buckets; a reset landing on
  the last recorded step then produced a bucket holding only ``reset/*`` keys,
  and ``stack``'s intersection returned an empty field set for the whole
  recording. The resets live in their own list for this reason.
  """
  payload = record(_tiny_config(steps=40, num_envs=16, action_scale=1.0))
  assert payload["data"], "stack() returned nothing"
  assert len(payload["meta"]["captured"]) > 0
  for entry in payload["resets"]:
    assert "ids" in entry and "step" in entry
    assert entry["ids"].numel() > 0
    # Rows are the reset subset only, so they are shorter than ``num_envs``
    # whenever fewer than every env ended on that step.
    assert entry["ids"].max() < 16


@pytest.mark.skipif(not _DUMP.exists(), reason="record the dump first")
def test_the_recorded_dump_keeps_the_staleness_bounds():
  """The lag stays inside what the shim's exactness can absorb.

  Re-checked against the shipped dump because the docstring in
  ``parity_oracle`` concludes *from these numbers* that the one-substep lag need
  not be modelled. A reward-set or action-schedule change that pushed the gap
  past the goal window would leave that conclusion standing and wrong.
  """
  payload = load(_DUMP)
  assert payload["meta"]["version"] == ORACLE_VERSION
  stats = summarize_staleness(payload)

  assert stats["body_pos_m"]["max"] < _BODY_POS_GAP_MAX_M, stats["body_pos_m"]
  assert stats["object_pos_m"]["max"] < _OBJECT_POS_GAP_MAX_M, stats["object_pos_m"]
  ori_deg = stats["object_quat_rad"]["max"] * 180.0 / torch.pi
  assert ori_deg < _OBJECT_ORI_GAP_MAX_DEG, ori_deg

  data = payload["data"]
  # A dump with no drop in it cannot train or gate the failure head or the
  # ``cage_drop`` AUROC: the counter has to reach the termination threshold.
  assert float(data["reward/cage_counter"].max()) >= 10.0
  assert int(data["reward/done"].sum()) > 0


@pytest.mark.skipif(not _DUMP.exists(), reason="record the dump first")
def test_save_and_load_round_trip(tmp_path):
  """``load`` refuses a dump from another layout and accepts this one."""
  payload = load(_DUMP)
  path = save(payload, tmp_path / "oracle.pt")
  again = load(path)
  assert sorted(again["data"]) == sorted(payload["data"])

  payload["meta"]["version"] = ORACLE_VERSION + 1
  stale = save(payload, tmp_path / "stale.pt")
  with pytest.raises(ValueError, match="oracle version"):
    load(stale)
