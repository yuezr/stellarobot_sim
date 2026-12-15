# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for :class:`~...sim_reader.SimReader`.

Everything here is about *which instant* a quantity is read at, because that is
the only thing a reader can get wrong without crashing: the state vector itself
is checked against mjlab's quaternion helpers in ``test_state.py``, and the
context in ``test_startup_context.py``. What is left is the ordering inside
``ManagerBasedRlEnv.step``, which no type and no shape catches.

The interesting ordering is the contact channel. ``found``/``force`` are views
into ``sensordata``, which only the forward pass inside ``mj_step`` refreshes --
``sim.sense()`` runs cameras and raycasting, not the physics sensors. So contact
trails ``qpos`` by one 2.5 ms substep, exactly like ``xpos``, and its value is
identical at the reward instant and after ``step`` returns. The tests below pin
that (it is what makes the label the same quantity ``palm_contact_penalty``
charges) and the fact that it *does* advance across the decimation.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from stella_reorientation.rl.world_model.parity_oracle import OracleConfig, build_env
from stella_reorientation.rl.world_model.rotations import (
  matrix_from_quat,
  quat_apply_inverse,
  so3_log,
)
from stella_reorientation.rl.world_model.sim_reader import (
  CONTACT_NAMES,
  SimReader,
  probe_contact_layout,
  probe_reader_spec,
)
from stella_reorientation.rl.world_model.startup_context import probe_context_spec
from stella_reorientation.rl.world_model.state import StateLayout
from stella_reorientation.rl.world_model.task_spec import probe_task_spec

_NUM_ENVS = 8

#: Short: every assertion below is per-step and independent of the run length.
_STEPS = 4

#: The reward term whose value is the palm-force channel, and whose parameter is
#: the normaliser. Same name the reader uses.
_PALM_TERM = "palm_contact"


@dataclass
class _Step:
  """One control step, with every instant the assertions compare."""

  pre_state: torch.Tensor
  pre_contact: torch.Tensor
  snapshot: object
  reward: torch.Tensor
  cage_term: torch.Tensor
  state_after_step: torch.Tensor
  contact_after_step: torch.Tensor
  ctrl: torch.Tensor


@dataclass
class _Rig:
  env: object
  reader: SimReader
  task: object
  spec: object
  steps: list[_Step]


def _reader_spec(env):
  task = probe_task_spec(env)
  spec = probe_reader_spec(
    env,
    state_layout=StateLayout(num_joints=task.num_joints),
    context=probe_context_spec(env),
    palm_body_id=task.cage.palm_body_id,
    reward_term=_PALM_TERM,
  )
  return task, spec


@pytest.fixture(scope="module")
def rig():
  """A real env, reset once, stepped with seeded actions, reader installed."""
  env = build_env(OracleConfig(num_envs=_NUM_ENVS, steps=1, seed=0))
  env.reset(seed=0)
  task, spec = _reader_spec(env)
  reader = SimReader(spec, env)
  reader.install(env)

  gen = torch.Generator().manual_seed(0)
  steps: list[_Step] = []
  try:
    for _ in range(_STEPS):
      pre_state = reader.state(env)
      pre_contact = reader.contact(env)
      action = 0.4 * torch.randn(
        env.num_envs, task.action_dim, generator=gen
      ).to(env.device)
      _, reward, terminated, truncated, _ = env.step(action)
      snapshot = reader.take()
      # Read the post-step instants *before* the manual reset: with
      # ``auto_reset=False`` nothing between the reward instant and ``step``'s
      # return integrates or writes state, so this is the same ``qpos`` the
      # snapshot claims -- which is what makes the equality below a real check.
      state_after = reader.state(env)
      contact_after = reader.contact(env)
      cage_term = env.termination_manager.get_term(_cage_term(env)).detach().clone()
      ctrl = env.sim.data.ctrl[
        :, env.scene["robot"].indexing.ctrl_ids.long()
      ].detach().clone()
      done = terminated | truncated
      steps.append(
        _Step(
          pre_state=pre_state,
          pre_contact=pre_contact,
          snapshot=snapshot,
          reward=reward.detach().clone(),
          cage_term=cage_term,
          state_after_step=state_after,
          contact_after_step=contact_after,
          ctrl=ctrl,
        )
      )
      ids = done.nonzero(as_tuple=False).squeeze(-1)
      if ids.numel():
        env.reset(env_ids=ids)
  finally:
    reader.remove(env)
  try:
    yield _Rig(env=env, reader=reader, task=task, spec=spec, steps=steps)
  finally:
    env.close()


def _cage_term(env) -> str:
  """The termination term that ends an episode on a drop."""
  for name in env.termination_manager.active_terms:
    if "cage" in name:
      return name
  raise AssertionError(f"no cage termination among {env.termination_manager.active_terms}")


@pytest.mark.slow
def test_the_state_has_the_layout_the_networks_are_built_on(rig):
  state = rig.steps[0].snapshot.state
  assert rig.spec.state.dim == 60
  assert state.shape == (_NUM_ENVS, 60)
  assert state.dtype == torch.float32
  assert torch.isfinite(state).all()


@pytest.mark.slow
def test_the_state_is_the_post_decimation_qpos(rig):
  """``x_{t+1}`` is the state the reward was paid on, taken after the step.

  Not the pre-step one (that would be ``x_t``), and not one integration later:
  ``step`` does no physics between the reward and its return, so the two
  readings must agree even though they were taken at different call sites.
  """
  moved = 0
  for step in rig.steps:
    assert torch.equal(step.snapshot.state, step.state_after_step)
    moved += int((step.snapshot.state - step.pre_state).abs().max() > 1e-4)
  assert moved, "the scripted actions moved nothing; the equality above is vacuous"


@pytest.mark.slow
def test_the_state_is_the_palm_frame_object_pose(rig):
  """The object's block is the palm-frame reading, checked against mjlab.

  A world-frame assembly would still be 60 numbers of the right shape, and every
  other assertion in this file would still pass.
  """
  from stella_reorientation.tasks.pose_reach import mdp

  env = rig.env
  pose = env.scene["robot"].data.body_link_pose_w[:, rig.spec.palm_body_id]
  qpos = env.sim.data.qpos.gather(1, mdp.active_q_adr(env).long())
  state = rig.reader.state(env)
  obj_pos = state[:, rig.spec.state.obj_pos]
  obj_rot = state[:, rig.spec.state.obj_rot].reshape(-1, 3, 3)

  expected_pos = quat_apply_inverse(pose[:, 3:7], qpos[:, :3] - pose[:, :3])
  assert torch.allclose(obj_pos, expected_pos, atol=1e-5)
  # In the palm frame the object's rotation is ``R_palm^T R_obj``; compare the
  # matrices so the quaternion's sign convention does not matter.
  palm_rot = matrix_from_quat(pose[:, 3:7])
  expected_rot = palm_rot.transpose(-1, -2) @ matrix_from_quat(qpos[:, 3:7])
  assert torch.allclose(obj_rot, expected_rot, atol=1e-5)


@pytest.mark.slow
def test_the_object_angular_velocity_is_a_world_rate_not_mujocos_body_rate():
  """``w`` is the palm-frame world angular velocity, checked against the rotation.

  The rotation block integrates in the object's own frame, so the check is
  ``log(R_t^T R_{t+1}) == (R^T w) dt``: un-rotating ``w`` by the object's
  orientation must recover the finite difference. MuJoCo's raw ``qvel[3:6]`` is
  the **body-frame** rate while ``qvel[0:3]`` is world; feeding it to ``to_palm``
  unchanged leaves ``R_palm^T R_obj`` -- a per-env rotation of ~90 degrees that
  is constant over an episode and absent from ``x`` -- and drops this median
  cosine from 0.98 to 0.21. Magnitudes survive either way (they agree to three
  digits), which is what makes this the only assertion that can see it.
  """
  env = build_env(OracleConfig(num_envs=_NUM_ENVS, steps=1, seed=0))
  try:
    env.reset(seed=0)
    task, spec = _reader_spec(env)
    reader = SimReader(spec, env)
    gen = torch.Generator().manual_seed(0)
    dt = float(env.step_dt)
    cosines: list[torch.Tensor] = []
    previous = reader.state(env)
    for _ in range(24):
      action = 0.8 * torch.randn(
        env.num_envs, task.action_dim, generator=gen
      ).to(env.device)
      _, _, terminated, truncated, _ = env.step(action)
      current = reader.state(env)
      if not bool((terminated | truncated).any()):
        rot = previous[:, spec.state.obj_rot].reshape(-1, 3, 3)
        rot1 = current[:, spec.state.obj_rot].reshape(-1, 3, 3)
        delta = so3_log(rot.transpose(-1, -2) @ rot1)
        # ``R^T w`` for both endpoints: the interval's rotation is bracketed by
        # them, and their mean is a second-order estimate of the rate.
        omega = 0.5 * dt * (
          torch.einsum("...ji,...j->...i", rot, previous[:, spec.state.obj_ang_vel])
          + torch.einsum("...ji,...j->...i", rot1, current[:, spec.state.obj_ang_vel])
        )
        # Only transitions that actually turned carry a direction; on a still
        # object the cosine would be noise and the median would be meaningless.
        turning = delta.norm(dim=-1) > 0.005
        cosines.append(
          (
            (delta * omega).sum(-1)
            / (
              delta.norm(dim=-1).clamp_min(1e-9)
              * omega.norm(dim=-1).clamp_min(1e-9)
            )
          )[turning]
        )
      previous = current
    cosine = torch.cat(cosines)
    assert cosine.numel() >= 20, f"only {cosine.numel()} turning transitions"
    assert float(cosine.median()) > 0.8, f"median cosine {float(cosine.median()):.3f}"
  finally:
    env.close()


@pytest.mark.slow
def test_the_contact_channels_are_eight_and_bounded(rig):
  contact = rig.steps[0].snapshot.contact
  assert len(CONTACT_NAMES) == 8
  assert contact.shape == (_NUM_ENVS, 8)
  assert torch.isfinite(contact).all()
  assert ((contact >= 0.0) & (contact <= 1.0)).all()
  # The seven ``found`` channels are contact counts reduced to a flag.
  assert torch.equal(contact[:, :7], contact[:, :7].round())
  assert len(rig.spec.contact.tip_names) == 5


@pytest.mark.slow
def test_the_force_channel_is_the_reward_terms_own_value(rig):
  """The palm-force channel equals ``palm_contact_penalty`` at the same instant.

  The strongest check available, because it compares against the *real* task
  code rather than against a re-derivation: ``RewardManager._step_reward`` is
  ``raw_value * weight`` with no dt scaling, so dividing the weight back out
  recovers the function's return value -- and the reader must have predicted
  exactly the quantity the reward charges.
  """
  weight = float(rig.env.reward_manager.get_term_cfg(_PALM_TERM).weight)
  assert weight != 0.0
  for step in rig.steps:
    raw = step.snapshot.terms[_PALM_TERM] / weight
    assert torch.allclose(step.snapshot.contact[:, -1], raw, atol=1e-6)


@pytest.mark.slow
def test_the_contact_reading_does_not_change_between_the_reward_and_the_return(rig):
  """The label is stable across ``step``'s tail, so there is no instant to pick.

  ``sim.sense()`` (``mjlab/sim/sim.py:383``) only runs cameras and raycasting;
  ``sensordata`` is filled by the forward pass inside ``mj_step`` and is
  therefore one substep behind ``qpos`` at the reward instant -- and unchanged by
  everything ``step`` does afterwards. Two consequences, both checked: the label
  equals what a reader takes after ``step``, and it *did* advance across the
  decimation (otherwise the equality would hold trivially for a frozen array).
  """
  for step in rig.steps:
    assert torch.equal(step.snapshot.contact, step.contact_after_step)
  advanced = sum(
    not torch.equal(step.snapshot.contact, step.pre_contact) for step in rig.steps
  )
  assert advanced, "contact never moved across a step; the equality is vacuous"


@pytest.mark.slow
def test_the_drop_label_is_the_termination(rig):
  """``cage_drop`` and the terminating term fire together, step for step.

  A predicate re-derived from the cage counter would be one step early or late
  depending on whether it read the counter before or after the reward term
  incremented it; reading the term itself is what makes the label the event the
  episode actually ended on.
  """
  for step in rig.steps:
    assert torch.equal(step.snapshot.cage_drop, step.cage_term.bool())
    assert step.snapshot.nan.dtype == torch.bool


@pytest.mark.slow
def test_the_recorded_action_is_the_control_the_actuator_consumed(rig):
  """``u_t`` is ``processed_action``: ``ctrl == u - encoder_bias``, exactly.

  The identity the oracle exists for (``parity_oracle`` pitfall 16). A reader
  that recorded the policy's raw output, or ``prev_action``, would pass every
  shape check and still be off by ``gain * encoder_bias`` -- a per-
  ``(env, joint)`` constant that no per-step average can see.
  """
  from stella_reorientation.rl.world_model.task_spec import probe_encoder_bias

  env = rig.env
  bias = probe_encoder_bias(env).to(env.device)
  for step in rig.steps:
    assert torch.allclose(step.snapshot.action - bias, step.ctrl, atol=1e-6)
  # And the action is not the zero buffer a ``prev_action`` read would give.
  assert any(float(step.snapshot.action.abs().max()) > 1e-3 for step in rig.steps)


@pytest.mark.slow
def test_the_snapshot_reward_is_the_paid_reward(rig):
  for step in rig.steps:
    assert torch.equal(step.snapshot.reward, step.reward)


@pytest.mark.slow
def test_the_force_reference_comes_from_the_reward_term(rig):
  params = rig.env.reward_manager.get_term_cfg(_PALM_TERM).params
  assert params["force_ref_n"] == pytest.approx(rig.spec.contact.force_ref_n)


@pytest.mark.slow
def test_a_term_without_force_reference_falls_back_to_the_function_default():
  """``F_ref`` is a term parameter, so a term that lacks one must still work."""
  # Imported here, not at module scope: the task package closes an import cycle
  # that only resolves once ``pose_reach`` is imported *first* (see
  # ``parity_oracle.build_env``).
  from stella_reorientation.tasks.pose_reach.mdp.rewards import (
    DEFAULT_PALM_FORCE_REF_N,
  )

  env = build_env(OracleConfig(num_envs=1, steps=1, seed=0))
  try:
    env.reset(seed=0)
    bare = next(
      name
      for name in env.reward_manager.active_terms
      if env.reward_manager.get_term_cfg(name).params.get("force_ref_n") is None
      and name != _PALM_TERM
    )
    layout = probe_contact_layout(env, reward_term=bare)
    assert layout.force_ref_n == pytest.approx(float(DEFAULT_PALM_FORCE_REF_N))
  finally:
    env.close()


@pytest.mark.slow
def test_the_context_is_constant_within_an_episode():
  """A step does not redraw the context; a reset redraws only that env's row.

  Read on a fresh two-env env so the reset is unambiguous: resetting only env 0
  must move env 0's row and leave env 1's bit-identical, which no column-wise
  bug in ``read`` survives.
  """
  env = build_env(OracleConfig(num_envs=2, steps=1, seed=0))
  try:
    env.reset(seed=0)
    task, spec = _reader_spec(env)
    reader = SimReader(spec, env)
    before = reader.context(env)
    env.step(torch.zeros(env.num_envs, task.action_dim, device=env.device))
    assert torch.equal(reader.context(env), before)
    env.reset(env_ids=torch.tensor([0], device=env.device))
    after = reader.context(env)
    assert not torch.equal(after[0], before[0])
    assert torch.equal(after[1], before[1])
  finally:
    env.close()


@pytest.mark.slow
def test_install_is_idempotent_and_remove_restores_the_manager():
  env = build_env(OracleConfig(num_envs=1, steps=1, seed=0))
  try:
    env.reset(seed=0)
    _, spec = _reader_spec(env)
    reader = SimReader(spec, env)
    original = env.reward_manager.compute
    reader.install(env)
    installed = env.reward_manager.compute
    reader.install(env)
    assert env.reward_manager.compute is installed
    reader.remove(env)
    assert env.reward_manager.compute == original
    reader.remove(env)  # idempotent
    with pytest.raises(RuntimeError, match="no reward snapshot"):
      reader.take()
  finally:
    env.close()
