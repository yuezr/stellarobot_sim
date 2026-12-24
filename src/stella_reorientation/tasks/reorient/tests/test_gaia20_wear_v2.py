# SPDX-License-Identifier: Apache-2.0
"""Gaia20 wear experiment. Pure tensor tests and configuration checks."""

import math
from types import SimpleNamespace as NS

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import quat_apply, quat_mul

from stella_reorientation.tasks.reorient.mdp import gaia20_exit as ex
from stella_reorientation.tasks.reorient.tooling.gaia20_backlash import (
  PASSIVE_DRAG,
  PLAY_JOINTS,
  randomize_wear,
  wear_limits,
)

TASK = "Gaia20Hand_Reorient_BacklashV2"


def test_wear_bounds_and_asymmetry():
  half = torch.tensor([3.0, 3.0, 2.25, 1.5, 0.75, 1.0]).repeat_interleave(2)
  default = torch.stack((-half, half), -1)
  data = torch.rand((256, 29), generator=torch.Generator().manual_seed(4))
  data[:2, 19:] = torch.tensor([[0.0], [1.0]])
  fixed = wear_limits(default, data, 0.0, fixed_width=True)
  torch.testing.assert_close(fixed.diff(dim=2).squeeze(-1), (2 * half).expand(256, -1))
  torch.testing.assert_close(fixed[0, 0], torch.tensor([-3.9, 2.1]))
  torch.testing.assert_close(fixed[1, 0], torch.tensor([-2.1, 3.9]))
  torch.testing.assert_close(fixed[:, -2:], default[-2:].expand(256, -1, -1))
  mixed = wear_limits(default, data, 0.15, fixed_width=False)
  assert (mixed[..., 0] <= 0).all() and (mixed[..., 1] >= 0).all()
  widths = mixed.diff(dim=2).squeeze(-1)
  assert (widths <= 2 * half + 1e-6).all()
  assert ((widths.sum(-1) == 0) == (data[:, 0] < 0.15)).all()
  assert (widths[:, 0] != widths[:, 1]).any()
  assert (widths[:, 0] != widths[:, 2]).any()
  assert (widths[:, -1] != widths[:, -2]).any()
  with pytest.raises(ValueError):
    wear_limits(default, data, -0.1, fixed_width=False)


def test_partial_reset_and_isolated_evaluation_rng():
  default = torch.tensor([[-1.0, 1.0]]).repeat(24, 1)
  limits = default.repeat(3, 1, 1)
  env = NS(
    device="cpu",
    num_envs=3,
    cfg=NS(seed=41),
    scene={"robot": NS(indexing=NS(joint_ids=torch.arange(24)))},
    sim=NS(model=NS(jnt_range=limits), get_default_field=lambda _: default),
  )
  selected = NS(name="robot", joint_ids=list(range(0, 24, 2)))
  ids = torch.tensor([2, 0])
  state = torch.random.get_rng_state()
  randomize_wear(env, ids, selected, 0.0, True)
  assert torch.equal(state, torch.random.get_rng_state())
  assert torch.equal(limits[1], default)
  assert torch.equal(limits[:, 1::2], default[1::2].expand(3, -1, -1))
  before = limits.clone()
  randomize_wear(env, ids[:1], selected, 1.0, False)
  assert torch.count_nonzero(limits[2, ::2]) == 0
  assert torch.equal(limits[:2], before[:2])
  randomize_wear(env, ids[:1], selected, 0.0, True)
  torch.testing.assert_close(limits, before)


@pytest.mark.parametrize("play", [True, False])
def test_registration_preserves_old_task(play):
  old = load_env_cfg("Gaia20Hand_Reorient_Backlash", play=play)
  new = load_env_cfg(TASK, play=play)
  assert load_rl_cfg(TASK).save_interval == 500
  assert set(old.rewards) == set(new.rewards)
  assert new.rewards["thumb_index_support_loss"].func is ex.support_loss
  assert old.rewards["thumb_index_support_loss"].func is not ex.support_loss
  assert new.events["backlash"].params["fixed_width"] == play
  if play:
    assert "backlash" not in old.events
  assert new.decimation == 50 and new.sim.mujoco.timestep == 0.001
  for group in ("policy", "critic"):
    assert tuple(new.observations[group].terms) == tuple(old.observations[group].terms)
  assert type(new.actions["joint_pos"]) is type(old.actions["joint_pos"])
  sensors = {s.name: s for s in new.scene.sensors}
  for name in ("palm_object_contact", "finger_cube_impulse"):
    assert sensors[name].history_length == 50 and sensors[name].reduce == "netforce"
  assert not any(s.name == "finger_cube_impulse" for s in old.scene.sensors)
  a, b = (cfg.scene.entities["robot"].spec_fn().compile() for cfg in (old, new))
  for j in PLAY_JOINTS:
    assert a.dof_damping[a.joint(j).dofadr[0]] == 0.0
    assert b.dof_damping[b.joint(j).dofadr[0]] == PASSIVE_DRAG
    assert b.jnt_stiffness[b.joint(j).id] == 0.0
    assert b.dof_frictionloss[b.joint(j).dofadr[0]] == 0.0
    assert tuple(a.joint(j).range) == tuple(b.joint(j).range)


def test_forces_on_cube_keep_opposing_impulses_and_ignore_sideways_push():
  # Identical outward motion. A 100 g cube moving at 0.2 m/s has 0.02 N s
  # of outward momentum. Two fingers squeezing outward are not support.
  forces = torch.zeros(6, 6, 50, 3)
  forces[1, 1:3, :, 1] = 1
  forces[2, 1, :10, 1] = -2
  forces[3, 1, :10, 1] = -1
  forces[4, 1, :10, 0] = 5
  forces[5, 1:3, :, 1] = 1
  forces[5, 0, :, 1] = -0.5
  speed = torch.full((6,), 0.2)
  n = torch.tensor([0.0, 1.0, 0.0]).expand(6, -1)
  fast, weak = ex.exit_penalties(
    speed, torch.ones(6), torch.full((6,), 0.1), n, forces, 0.001
  )
  torch.testing.assert_close(weak, torch.tensor([1.0, 1.0, 0.0, 0.5, 1.0, 0.75]))
  torch.testing.assert_close(fast, torch.full((6,), 1 / 9))
  for v in (-speed, speed * 0):
    assert all(
      torch.count_nonzero(x) == 0
      for x in ex.exit_penalties(
        v, torch.ones(6), torch.full((6,), 0.1), n, forces, 0.001
      )
    )


def test_cube_projection_lookahead_palm_invariance_and_finite_opening():
  identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  q = torch.tensor([[math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)]])
  half = torch.full((1, 3), 0.025)
  velocity = torch.tensor([[0.0, 0.15, 0.0]])
  thumb = torch.tensor([[0.0, 0.03, -0.04]])
  index = torch.tensor([[0.0, 0.03, 0.04]])
  base = (thumb + index) / 2

  def geometry(cube=identity, offset=0.0, lip=base, lookahead=0.1, palm=identity):
    return ex.exit_geometry(
      palm,
      velocity,
      thumb + offset,
      index + offset,
      lip,
      quat_mul(palm, cube),
      half,
      lookahead,
    )

  normal, speed, gate = geometry()
  assert 0 < gate < geometry(q)[2] <= 1
  assert geometry(lookahead=0)[2] == 0
  assert geometry(lip=base * 3)[2] == 0
  assert geometry(offset=torch.tensor([0.0, 0.0, 0.10]))[2] == 0
  assert geometry(offset=torch.tensor([0.0, -0.08, 0.0]))[2] == 0
  assert geometry(offset=torch.tensor([0.08, 0.0, 0.0]))[2] == 0
  tilted, v, g = geometry(palm=q)
  torch.testing.assert_close(tilted, quat_apply(q, normal))
  torch.testing.assert_close(v, speed)
  torch.testing.assert_close(g, gate)
  assert torch.isfinite(
    ex.exit_geometry(identity, velocity, thumb, thumb, base, q, half, 0.1)[2]
  ).all()


def test_score_floors_ignore_minor_events_without_changing_peak_cost():
  raw = tuple(
    torch.tensor([0.0, floor, (1.0 + floor) * 0.5, 1.0]) for floor in ex.SCORE_FLOORS
  )
  for scored in ex.shape_scores(raw):
    torch.testing.assert_close(scored, torch.tensor([0.0, 0.0, 0.5, 1.0]))


def test_shadow_audit_excludes_resets_and_only_counts_prior_seconds(tmp_path):
  import numpy as np

  from stella_reorientation.tasks.reorient.tooling.gaia20_exit_audit import ExitAudit

  audit = ExitAudit.__new__(ExitAudit)
  audit.tick = 80
  audit.scores = torch.zeros(80, 4, 4)
  audit.errors = torch.ones(80, 3)
  audit.scores[5, 0, :] = 1.0  # early drop
  audit.scores[40, 1, :] = 1.0  # well before late drop
  audit.scores[61, 1, 2:] = 1.0  # six tenths of a second before late drop
  audit.scores[76, 1, :2] = 1.0  # after drop
  audit.scores[44, 2, :2] = 1.0
  audit.scores[64, 3, :] = 1.0  # survivor
  report = audit.summary(np.array([10, 74, 50, 0]), 0.05, tmp_path / "test.json")
  assert report["late_drops"] == 2 and report["no_drop"] == 1
  assert report["old"]["late_flagged"] == 1
  assert report["old"]["late_flagged_055_to_1s"] == 0
  assert report["new"]["late_flagged_055_to_1s"] == 1
  assert report["old"]["no_drop_flagged"] == 1
