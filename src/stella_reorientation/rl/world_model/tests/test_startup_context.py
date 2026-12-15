# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the startup context.

The context is the world model's only view of *which* environment it is in, and
its failure mode is silent: a missing or misaimed column does not throw, it
makes the model slightly wrong everywhere, which no downstream metric
distinguishes from "the task is hard". So the properties asserted here are about
the layout being honest, not about the numbers looking reasonable.

The strongest check is :func:`test_every_draw_lands_inside_its_configured_range`:
it compares the context against the task's own DR constants, an independent
source of truth. A source aimed at the wrong field, at the wrong ids, or through
the wrong transform produces values that leave those ranges immediately --
whereas comparing against ``model.field / default`` would only re-derive what
the module already did and could never fail.
"""

from __future__ import annotations

import pytest
import torch

from stella_reorientation.rl.world_model.parity_oracle import OracleConfig, build_env
from stella_reorientation.rl.world_model.startup_context import (
  StartupContext,
  probe_context_spec,
)

#: Small enough to build inside a test. CPU because the dump-parity suite is CPU
#: and the env is deterministic there; the context itself does not care.
_NUM_ENVS = 8

#: ``source name -> bounds``, copied from ``config/pose_reach_config.py``. Bounds
#: are what the task *says* it draws, so they are independent of how this module
#: reads the result back out. A ``dict`` keys the bounds by component index (for
#: fields whose components are drawn independently).
_EXPECTED_RANGES: dict[str, tuple[float, float] | dict[int, tuple[float, float]]] = {
  "robot_friction/geom_friction": (0.7, 1.3),
  "robot_geom_size/geom_size": (0.97, 1.03),
  "contact_params_palm_thumb/geom_solref": {0: (1.0, 2.0), 1: (0.8, 1.2)},
  "contact_params_palm_thumb/geom_solimp": {0: (0.5, 1.0), 2: (2.0, 5.0)},
  "contact_params_fingers/geom_solref": {0: (1.0, 2.0), 1: (0.8, 1.2)},
  "contact_params_fingers/geom_solimp": {0: (0.5, 1.0), 2: (1.0, 2.0)},
  "object_mass/body_mass": (0.4, 1.6),
  "object_mass/body_inertia": (0.4, 1.6),
  "pd_gains/actuator_gainprm": (0.75, 1.5),
  "pd_gains/actuator_biasprm": (0.5, 2.0),
  "robot_dof_damping/dof_damping": (0.3, 3.0),
  "robot_dof_armature/dof_armature": (0.75, 1.3),
  "robot_dof_frictionloss/dof_frictionloss": (0.5, 2.0),
  "robot_link_inertia/body_inertia": (0.4, 1.5),
  "robot_link_mass/body_mass": (0.4, 1.5),
}

#: ``OBJECT_COM_RANGE`` is an additive draw, so its block is in metres around 0.
_OFFSET_BOUND = 3e-3

#: ``ENCODER_BIAS_RANGE``, likewise additive.
_BIAS_BOUND = 1e-2


def _env(seed: int = 0):
  return build_env(OracleConfig(num_envs=_NUM_ENVS, steps=1, seed=seed))


@pytest.fixture(scope="module")
def env():
  built = _env()
  # ``ManagerBasedRlEnv.__init__`` does not reset: ``qpos`` is still zero and
  # every body pose reads the authored one. The context's ``gravity_palm`` is
  # per-episode, so it only means anything after a reset -- which is exactly
  # where the collect loop reads the context. Reset once so the tests see the
  # state they are about.
  built.reset(seed=0)
  yield built


@pytest.fixture(scope="module")
def spec(env):
  return probe_context_spec(env)


def _component(name: str) -> int:
  """``"x/12:2"`` -> ``2``; the field component a context column names."""
  return int(name.rsplit(":", 1)[1])


@pytest.mark.slow
def test_every_startup_event_is_covered(env):
  """One block per startup event, plus the derived ones.

  This is the check that catches a *new* randomisation: ``_EVENT_SOURCES`` is
  the only place the two lists are reconciled, and an event missing from it
  would be a parameter the world model cannot see.
  """
  startup = set(env.event_manager.active_terms.get("startup", ()))
  context = probe_context_spec(env)

  covered = {source.name.split("/", 1)[0] for source in context.sources}
  covered |= {name.split("/", 1)[0] for name in context.inert}
  covered.discard("derived")
  # ``object_size`` and ``robot_geom_size`` are absent for this scene by config
  # (mesh collision family / an explicit pop), so their absence is expected
  # rather than a hole.
  assert covered == startup - {"object_size", "robot_geom_size"}

  # The two inert ones are a *finding*, not a hole: this hand has no passive
  # joint damping or friction loss (``dof_damping``/``dof_frictionloss`` are
  # identically zero), so scaling them changes nothing. All damping is the PD
  # ``kd``, which is randomised through ``pd_gains`` and *is* in the context.
  # Pinned so that it cannot quietly become true of a third source.
  assert set(context.inert) == {
    "robot_dof_damping/dof_damping",
    "robot_dof_frictionloss/dof_frictionloss",
  }
  assert len(context.names()) == context.width
  assert len(set(context.names())) == context.width, "duplicate column names"
  for source in context.sources:
    assert source.width > 0, source.name


@pytest.mark.slow
def test_the_sim_expanded_the_fields_the_context_reads(env):
  """Every per-env read must come from an expanded field.

  ``num_envs == 1`` makes mjlab skip expansion entirely, so a context built in a
  single-env probe silently reads shared values. Asserting the expansion here
  pins the precondition that makes :meth:`StartupContext.read` meaningful.
  """
  assert env.sim.expanded_fields
  assert "geom_friction" in env.sim.expanded_fields
  assert "body_mass" in env.sim.expanded_fields


@pytest.mark.slow
def test_every_draw_lands_inside_its_configured_range(env, spec):
  """Each ratio is a draw from the range the task config declares.

  Independent of the read-back: a source pointing at the wrong field, the wrong
  ids or the wrong component lands outside these bounds.
  """
  values = StartupContext(spec, env.num_envs).read(env)
  assert torch.isfinite(values).all()

  present = {source.name for source in spec.sources}
  checked = 0
  for name, expected in _EXPECTED_RANGES.items():
    if name not in present:  # a source this scene does not register
      continue
    block = values[:, spec.slice(name)]
    assert block.numel() > 0, f"{name} is empty"
    bounds = expected if isinstance(expected, dict) else {None: expected}
    for component, (low, high) in bounds.items():
      if component is None:
        column = block
      else:
        names = spec.names()[spec.slice(name)]
        keep = [i for i, column_name in enumerate(names) if _component(column_name) == component]
        assert keep, f"{name} has no component {component}"
        column = block[:, keep]
      assert (column >= low - 1e-5).all(), f"{name}[{component}] < {low}"
      assert (column <= high + 1e-5).all(), f"{name}[{component}] > {high}"
    checked += 1
  # Every ratio source this scene registers is covered by a bound; a new source
  # without one would otherwise slip through untested.
  ratio_sources = {
    source.name
    for source in spec.sources
    if source.kind == "model" and source.transform == "ratio"
  }
  assert checked == len(ratio_sources), (
    f"unbounded ratio sources: {sorted(ratio_sources - set(_EXPECTED_RANGES))}"
  )

  com = values[:, spec.slice("object_com/body_ipos")]
  assert com.abs().max() <= _OFFSET_BOUND + 1e-6

  bias = values[:, spec.slice("encoder_bias/encoder_bias")]
  assert bias.abs().max() <= _BIAS_BOUND + 1e-6


@pytest.mark.slow
def test_no_column_is_degenerate(env, spec):
  """Every kept column varies across envs.

  A constant column is a parameter the world model pays attention to that
  carries nothing -- usually a source aimed at a fixed default, or a scale event
  run on a zero, which ``_select_pairs`` should have dropped. Both are worth
  failing on.
  """
  values = StartupContext(spec, env.num_envs).read(env)
  spread = values.std(dim=0)
  # ``shape_sampler`` is one-hot over the family registry and this run holds a
  # single family, so its block is constant by construction. That is a property
  # of the training configuration, not a dead source; the block exists so that a
  # mixed-family run is not silently blind to which object each env holds.
  exempt = set(range(*spec.slice("shape_sampler/one_hot").indices(spec.width)))
  # ``gravity_palm/y`` is the other structural zero: the reset draws a *pure Y*
  # pitch on the hand root, and no rotation about Y can put a component of world
  # gravity along the palm's second axis. The block stays three wide because a
  # roll or yaw draw would make the column live.
  gravity = spec.slice("derived/gravity_palm")
  gravity_y = gravity.start + 1
  exempt.add(gravity_y)
  dead = [
    name
    for index, (name, std) in enumerate(
      zip(spec.names(), spread.tolist(), strict=True)
    )
    if std == 0.0 and index not in exempt
  ]
  assert not dead, f"constant context columns: {dead}"
  if spread[gravity_y] == 0.0:
    assert values[:, gravity_y].abs().max() < 1e-6

  # The drops are reported rather than silent, and they are exactly the
  # components a ratio cannot express (a capsule's third size is 0).
  assert spec.dropped, "expected some zero-default components to be dropped"


@pytest.mark.slow
def test_the_context_is_constant_within_an_episode(env, spec):
  """Stepping physics does not move the context.

  Startup DR is drawn once in the constructor, so an episode-long dependence on
  it is exactly the assumption the world model makes. If this failed, the
  context would have to be an input at every step instead of once per episode.
  """
  context = StartupContext(spec, env.num_envs)
  before = context.read(env)
  dim = env.action_manager.total_action_dim
  for _ in range(3):
    env.step(torch.zeros(env.num_envs, dim, device=env.device))
  after = context.read(env)
  assert torch.equal(before, after)


@pytest.mark.slow
def test_a_new_env_draws_a_different_context(env, spec):
  """A different seed re-samples the startup draws.

  This is what makes the context a *draw* rather than a re-derivation of
  constants. Every startup source must move. Two blocks are excluded: the
  derived one, which depends on the reset pose rather than on the seed, and the
  shape family, which is a property of the task config (this run registers one
  family, so both seeds hold the same object).
  """
  other_env = _env(seed=1)
  other_env.reset(seed=1)
  other_spec = probe_context_spec(other_env)
  assert spec.names() == other_spec.names(), "layout depends on the seed"

  a = StartupContext(spec, env.num_envs).read(env)
  b = StartupContext(other_spec, other_env.num_envs).read(other_env)
  for source in spec.sources:
    if source.name.startswith(("derived/", "shape_sampler/")):
      continue
    block = spec.slice(source.name)
    assert not torch.allclose(a[:, block], b[:, block]), (
      f"{source.name} did not change with the seed"
    )


@pytest.mark.slow
def test_a_new_episode_redraws_the_palm_pitch(env, spec):
  """Only the derived block depends on the episode, not on startup.

  ``RESET_PITCH_RANGE`` is a *reset* event, so the palm frame moves between
  episodes while the startup context must not. Both halves matter: the first is
  why ``gravity_palm`` is in the context at all, the second is why everything
  else can be read once per episode.
  """
  context = StartupContext(spec, env.num_envs)
  before = context.read(env)
  env.reset(env_ids=torch.arange(env.num_envs, device=env.device))
  after = context.read(env)

  gravity = spec.slice("derived/gravity_palm")
  startup = torch.ones(spec.width, dtype=torch.bool)
  startup[gravity] = False
  assert torch.equal(before[:, startup], after[:, startup])
  # With a grasp cache the pitch comes from the cached rows instead of the
  # range; still a per-episode draw, and still a different one.
  assert not torch.allclose(before[:, gravity], after[:, gravity])


@pytest.mark.slow
def test_gravity_is_down_in_the_palm_frame(env, spec):
  """``gravity_palm`` is world gravity rotated into the palm body frame.

  Checked against the palm quaternion directly rather than by re-running the
  module's own einsum, so a transposed rotation fails here.
  """
  from stella_reorientation.rl.world_model.rotations import quat_apply_inverse

  context = StartupContext(spec, env.num_envs).read(env)
  gravity = context[:, spec.slice("derived/gravity_palm")]
  palm_id = int(spec.sources[-1].ids.reshape(-1)[0])
  quat = env.scene["robot"].data.body_link_pose_w[:, palm_id, 3:7]
  expected = quat_apply_inverse(
    quat,
    torch.tensor([0.0, 0.0, -9.81], device=quat.device).expand_as(gravity),
  )
  assert torch.allclose(gravity, expected, atol=1e-4)
  norm = gravity.norm(dim=-1)
  assert torch.allclose(norm, torch.full_like(norm, 9.81), atol=1e-3)
