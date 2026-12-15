# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Open-loop world-model prediction alongside a live rollout, for playback.

This is a *viewer* of the world model, not a part of training. The environment
is stepped by the simulator exactly as it normally is; the tracker only takes
copies of the state and the action it consumed, pushes them through the world
model, and hands the result to the viser overlay. Nothing here writes to the
environment, so a broken prediction cannot break the rollout it is drawing.

The prediction is re-anchored on the truth every ``horizon`` steps. That is the
honest way to look at it: the model's error under its own feedback is what
matters (``IMAGINATION_HORIZON`` is where the measured one-step win rate still
holds, see ``training.IMAGINATION_HORIZON``), and an overlay drawn from a
prediction that has been rolling for minutes would be a picture of compounding
error rather than of the model.

Why the action comes from the action *term*: ``processed_action`` is what the
action manager actually consumed -- after the EMA, the soft limits and the
warmup hold -- and it is the input the world model was trained on. The policy's
raw output is not, and neither is ``ctrl`` (that is ``processed_action`` minus
the encoder bias, which the startup context carries).
"""

from __future__ import annotations

import torch

from stella_reorientation.rl.world_model.kinematics import (
  HandKinematics,
  KinematicState,
)
from stella_reorientation.rl.world_model.observations import (
  DynamicsLayout,
  auxiliary,
)
from stella_reorientation.rl.world_model.sim_reader import (
  SimReader,
  probe_reader_spec,
)
from stella_reorientation.rl.world_model.startup_context import probe_context_spec
from stella_reorientation.rl.world_model.state import (
  PalmFrame,
  StateLayout,
  to_world,
  unpack,
)
from stella_reorientation.rl.world_model.task_spec import probe_task_spec
from stella_reorientation.rl.world_model.training import IMAGINATION_HORIZON

__all__ = ["WorldModelTracker"]


class WorldModelTracker:
  """Holds one predicted state per env, advanced one control step at a time.

  ``env`` must already have been reset: the constructor reads ``x`` from it, and
  before the first reset ``qpos`` is all zeros.

  The hand is a fixed-base entity, so the palm frame does not move during an
  episode and re-reading it every step is both cheap and exact. That is also why
  the tracker can turn a predicted palm-frame state back into world poses
  without predicting the root: there is nothing about the root to predict.
  """

  def __init__(
    self,
    env,
    world,
    horizon: int | None = None,
    *,
    task=None,
    context=None,
    kinematics: HandKinematics | None = None,
  ):
    self.env = env
    self.world = world.eval()
    task = probe_task_spec(env) if task is None else task
    context_spec = probe_context_spec(env) if context is None else context
    self.layout = DynamicsLayout(
      state=StateLayout(num_joints=task.num_joints),
      context_dim=context_spec.width,
    )
    self.reader = SimReader(
      probe_reader_spec(
        env,
        state_layout=self.layout.state,
        context=context_spec,
        palm_body_id=task.cage.palm_body_id,
      ),
      env,
    )
    if kinematics is None:
      sites = tuple(n for n in env.scene["robot"].site_names if n.endswith("_tip"))
      if not sites:  # pragma: no cover -- the same probe the fake does
        raise ValueError(
          "no '*_tip' sites on the robot; pass kinematics= explicitly, since "
          f"its sites are {list(env.scene['robot'].site_names)}"
        )
      kinematics = HandKinematics.from_env(env, sites)
    self.kinematics = kinematics
    self.palm_id = kinematics.body_position(self.reader.spec.palm_body_id)

    self.horizon = IMAGINATION_HORIZON if horizon is None else int(horizon)
    if self.horizon < 1:
      raise ValueError(f"horizon must be at least 1, got {self.horizon}")

    self.prediction = self.reader.state(env)
    self.age = torch.zeros(
      env.num_envs, dtype=torch.long, device=self.prediction.device
    )
    self.context = self.reader.context(env)
    self.disturbance = auxiliary(env).to(self.prediction.device)
    self.contact: torch.Tensor | None = None

  @property
  def device(self) -> torch.device:
    return self.prediction.device

  # -- one control step ------------------------------------------------------

  @torch.no_grad()
  def observe(self) -> None:
    """Take the step's input, before the environment is stepped.

    The state read here is the one the step starts from, which is what the world
    model was trained to map forward. Reading it after the step and reconstructing
    the input would be a different (and silently wrong) transition.
    """
    fresh = self.age == 0
    truth = self.reader.state(self.env)
    # ``torch.where`` rather than an index assignment: a full-tensor copy is one
    # kernel, and ``prediction`` may be the tensor the model's last graph read.
    self.prediction = torch.where(fresh[:, None], truth, self.prediction)
    self.disturbance = auxiliary(self.env).to(self.device)

  @torch.no_grad()
  def predict(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the prediction one control step; returns ``(x1, contact logits)``.

    Call after the environment has stepped, and before :meth:`resync`: the action
    term only publishes ``processed_action`` once the action has been processed.
    """
    term = self.env.action_manager.get_term(self.reader.spec.action_term)
    control = term.processed_action.to(self.device)
    self.prediction, self.contact = self.world.step(
      self.prediction, control, self.context, self.disturbance
    )
    if not torch.isfinite(self.prediction).all():
      raise RuntimeError(
        "the world model produced a non-finite prediction; the overlay would "
        "draw garbage, so playback is paused"
      )
    self.age = (self.age + 1) % self.horizon
    return self.prediction, self.contact

  @torch.no_grad()
  def resync(self, env_ids=None) -> None:
    """Re-anchor on the truth, for all envs or the ones that just reset.

    The startup context is re-read here and only here: it is per-episode
    (``SimReader.context``), and re-reading it every step would be both wasteful
    and, across a reset, wrong for the envs that did not reset.
    """
    ids = slice(None) if env_ids is None else env_ids
    truth = self.reader.state(self.env)
    self.prediction[ids] = truth[ids]
    self.age[ids] = 0
    self.context[ids] = self.reader.context(self.env)[ids]
    self.disturbance[ids] = auxiliary(self.env).to(self.device)[ids]

  # -- poses for the overlay -------------------------------------------------

  @torch.no_grad()
  def hand_poses(self) -> KinematicState:
    """Every robot body at the *predicted* pose, in world coordinates."""
    state = unpack(self.layout.state, self.prediction)
    kin = self.kinematics.forward(state.joint_pos, state.joint_vel)
    in_palm = HandKinematics.in_frame(kin, self.palm_id)
    frame = self.palm_frame()
    return HandKinematics.place(in_palm, frame.pos, frame.rot)

  @torch.no_grad()
  def object_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
    """The object's predicted world position and ``wxyz`` quaternion."""
    state = unpack(self.layout.state, self.prediction)
    pos, quat, _, _ = to_world(
      self.palm_frame(),
      state.obj_pos,
      state.obj_rot,
      state.obj_lin_vel,
      state.obj_ang_vel,
    )
    return pos, quat

  def palm_frame(self) -> PalmFrame:
    """The live palm world pose. Constant within an episode; see the class doc."""
    return self.reader.palm(self.env)
