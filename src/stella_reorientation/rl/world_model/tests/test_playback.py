# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Playback: the open-loop tracker and the ghost ``qpos`` it draws.

The world model itself is not under test here -- a randomly initialised one is
enough, because every assertion is about *plumbing*: which instant the tracker
reads, which frame it converts into, and which entries of the ghost ``qpos`` it
overwrites. Those are exactly the things that go wrong silently in a viewer:
nothing crashes, the picture is just of the wrong thing.

The two pose tests are the ones worth having. They re-anchor the prediction on
the truth and then ask whether ``hand_poses``/``object_pose`` reproduce the
simulator's own world poses. A sign error in the palm-frame rotation, or an
object pose left in the palm frame, passes every shape check and fails these.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from stella_reorientation.rl.world_model.networks import WorldModel
from stella_reorientation.rl.world_model.observations import DynamicsLayout
from stella_reorientation.rl.world_model.overlay import WorldModelOverlay
from stella_reorientation.rl.world_model.parity_oracle import OracleConfig, build_env
from stella_reorientation.rl.world_model.playback import WorldModelTracker
from stella_reorientation.rl.world_model.rotations import matrix_from_quat, so3_log
from stella_reorientation.rl.world_model.state import StateLayout, unpack

_NUM_ENVS = 4

#: Small: the network's width is irrelevant to what is checked, and a 2048-wide
#: MLP would dominate the test's runtime.
_HIDDEN = (32, 32)


class _FakeScene:
  """The two attributes :class:`WorldModelOverlay` uses, and a ghost log."""

  def __init__(self, env_idx: int = 0):
    self.env_idx = env_idx
    self.ghosts: list[tuple[np.ndarray, object, float]] = []

  def add_ghost_mesh(self, qpos, model, alpha: float = 0.5, label=None) -> None:
    self.ghosts.append((np.array(qpos, copy=True), model, alpha))


class _Rig:
  def __init__(self, env, tracker, world):
    self.env = env
    self.tracker = tracker
    self.world = world


@pytest.fixture(scope="module")
def rig():
  """One real env, one tracker over a randomly initialised world model."""
  env = build_env(OracleConfig(num_envs=_NUM_ENVS, steps=1, seed=0))
  env.reset(seed=0)
  try:
    tracker = WorldModelTracker(env, _random_model(env))
    yield _Rig(env=env, tracker=tracker, world=tracker.world)
  finally:
    env.close()


def _random_model(env) -> WorldModel:
  """A WM with the layout the tracker will probe, so the two agree by shape."""
  from stella_reorientation.rl.world_model.sim_reader import probe_reader_spec
  from stella_reorientation.rl.world_model.startup_context import probe_context_spec
  from stella_reorientation.rl.world_model.task_spec import probe_task_spec

  task = probe_task_spec(env)
  context = probe_context_spec(env)
  layout = DynamicsLayout(
    state=StateLayout(num_joints=task.num_joints), context_dim=context.width
  )
  spec = probe_reader_spec(
    env,
    state_layout=layout.state,
    context=context,
    palm_body_id=task.cage.palm_body_id,
  )
  model = WorldModel(
    layout,
    control_dim=task.action_dim,
    contact_dim=spec.contact.width,
    hidden=_HIDDEN,
    amp=False,
  )
  return model.to(env.device)


def _step(env, tracker, action_scale: float = 0.2) -> None:
  """One viewer-shaped step: observe, step the sim, predict."""
  tracker.observe()
  generator = torch.Generator().manual_seed(int(action_scale * 1000))
  action = action_scale * torch.randn(
    env.num_envs, env.action_manager.total_action_dim, generator=generator
  ).to(env.device)
  env.step(action)
  tracker.predict()


@pytest.mark.slow
def test_the_tracker_builds_the_layout_the_world_model_was_built_on(rig):
  """The constructor probes the task; it must not invent a second layout."""
  tracker = rig.tracker
  assert tracker.layout == rig.world.dynamics_layout
  assert tracker.prediction.shape == (rig.env.num_envs, tracker.layout.state.dim)


@pytest.mark.slow
def test_the_prediction_is_finite_and_the_contact_head_has_eight_channels(rig):
  _step(rig.env, rig.tracker)
  assert torch.isfinite(rig.tracker.prediction).all()
  assert rig.tracker.prediction.shape == (rig.env.num_envs, rig.tracker.layout.state.dim)
  assert rig.tracker.contact.shape == (
    rig.env.num_envs,
    rig.tracker.reader.spec.contact.width,
  )


@pytest.mark.slow
def test_resync_replaces_the_prediction_with_the_truth(rig):
  tracker = rig.tracker
  for _ in range(3):
    _step(rig.env, tracker)
  assert not torch.equal(tracker.prediction, tracker.reader.state(rig.env))

  tracker.resync()
  assert torch.equal(tracker.prediction, tracker.reader.state(rig.env))
  assert (tracker.age == 0).all()


@pytest.mark.slow
def test_resync_touches_only_the_named_environments(rig):
  tracker = rig.tracker
  for _ in range(2):
    _step(rig.env, tracker)
  before = tracker.prediction.clone()
  age_before = tracker.age.clone()

  tracker.resync(torch.tensor([1], device=tracker.device))
  truth = tracker.reader.state(rig.env)
  assert torch.equal(tracker.prediction[1], truth[1])
  assert torch.equal(tracker.prediction[0], before[0])
  assert torch.equal(tracker.prediction[2], before[2])
  assert tracker.age[1] == 0
  assert torch.equal(tracker.age[[0, 2]], age_before[[0, 2]])


@pytest.mark.slow
def test_a_fresh_prediction_starts_from_the_truth(rig):
  """At ``age == 0`` the model is fed the real state, not its own last guess.

  The prediction does *not* move afterwards, and that is the world model's own
  doing rather than the tracker's: ``WorldModel`` zero-initialises its output
  head, so an untrained model predicts a delta of exactly zero and its contact
  head sits at ``sigmoid(initial_contact_bias)``. Until the trace is fitted, the
  re-anchor is the only reason the ghost stays on the scene at all -- which is
  also why this test asserts equality rather than inequality.
  """
  tracker = rig.tracker
  tracker.age[:] = 0
  truth = tracker.reader.state(rig.env)
  tracker.observe()
  assert torch.equal(tracker.prediction, truth)

  tracker.predict()
  assert torch.equal(tracker.prediction, truth)
  assert (tracker.age == 1).all()


@pytest.mark.slow
def test_the_horizon_wraps_back_to_the_truth(rig):
  tracker = rig.tracker
  tracker.age[:] = tracker.horizon - 1
  _step(rig.env, tracker)
  assert (tracker.age == 0).all()


@pytest.mark.slow
def test_a_true_state_draws_the_real_hand_poses(rig):
  """Kinematics + palm frame: the predicted hand at the truth is the real hand."""
  env, tracker = rig.env, rig.tracker
  tracker.resync()
  # ``body_link_pose_w`` is derived data: it trails ``qpos`` by one substep until
  # a forward pass refreshes it. The env does exactly this at the end of ``step``.
  env.sim.forward()

  predicted = tracker.hand_poses()
  real_pos = env.scene["robot"].data.body_link_pose_w[:, :, :3]
  real_rot = matrix_from_quat(env.scene["robot"].data.body_link_pose_w[:, :, 3:7])

  assert predicted.pos.shape == real_pos.shape
  assert (predicted.pos - real_pos).norm(dim=-1).max() < 1e-5
  assert so3_log(predicted.rot.transpose(-1, -2) @ real_rot).norm(dim=-1).max() < 1e-5


@pytest.mark.slow
def test_a_true_state_draws_the_real_object_pose(rig):
  """The state stores the object in the palm frame; the ghost needs the world."""
  from stella_reorientation.tasks.pose_reach import mdp

  env, tracker = rig.env, rig.tracker
  tracker.resync()
  env.sim.forward()

  pos, quat = tracker.object_pose()
  real = mdp.active_object.read_active_root_pose_w(env)
  assert (pos - real[:, :3]).norm(dim=-1).max() < 1e-5
  real_rot = matrix_from_quat(real[:, 3:7])
  assert so3_log(
    matrix_from_quat(quat).transpose(-1, -2) @ real_rot
  ).norm(dim=-1).max() < 1e-5


@pytest.mark.slow
def test_the_ghost_qpos_carries_the_prediction_and_keeps_the_parked_families(rig):
  from stella_reorientation.tasks.pose_reach import mdp

  env, tracker = rig.env, rig.tracker
  scene = _FakeScene(env_idx=1)
  overlay = WorldModelOverlay(scene, tracker)

  live = env.sim.data.qpos[int(scene.env_idx)].cpu().numpy()
  overlay.update()

  assert len(scene.ghosts) == 1
  qpos, model, alpha = scene.ghosts[0]
  assert model is overlay.model
  assert qpos.shape == (env.sim.mj_model.nq,)

  predicted = unpack(tracker.layout.state, tracker.prediction)
  index = int(scene.env_idx)
  assert np.allclose(qpos[overlay.joint_q_adr], predicted.joint_pos[index].cpu().numpy())

  adr = mdp.active_object.active_q_adr(env)[index].cpu().numpy()
  pos, quat = tracker.object_pose()
  assert np.allclose(qpos[adr[0:3]], pos[index].cpu().numpy())
  assert np.allclose(qpos[adr[3:7]], quat[index].cpu().numpy())

  # Everything else is the live scene: the eight parked object families sit where
  # the environment put them, not at the origin.
  written = np.zeros(qpos.shape, dtype=bool)
  written[overlay.joint_q_adr] = True
  written[adr] = True
  assert np.allclose(qpos[~written], live[~written])
  assert alpha == overlay.alpha
