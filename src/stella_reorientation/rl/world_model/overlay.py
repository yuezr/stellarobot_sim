# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Draw the world model's prediction as a translucent ghost, in viser.

The predicted state is a *whole* physical state -- every joint plus the object --
so the honest rendering is a second copy of the scene, not a handful of extra
frames. mjlab 1.3 has no API for adding loose meshes to the viewer, but it does
have ``add_ghost_mesh``: it forward-kinematics an arbitrary ``qpos`` against a
model you hand it, on a scratch ``MjData``, and batches the result into one
handle per body. ``mjlab.tasks.tracking`` uses it for exactly this purpose, so
this follows that path -- a visual-only copy of the model, and one ``qpos`` per
prediction.

The ``qpos`` is started from the environment's own rather than zeros: the scene
holds nine object families at once and parks the eight an env is not using, so
zeroing every free joint would drag the parked families to the origin and draw
them on top of the prediction.

Why a copy of the model with collision geoms made transparent: a ghost is meant
to be seen, and every env in this task carries the cage and the collision
shapes, which would otherwise double up as opaque clutter. Alpha is per
``(model, body)`` in the viewer, so the colour has to be baked into the copy.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from stella_reorientation.rl.world_model.playback import WorldModelTracker
from stella_reorientation.rl.world_model.state import unpack

__all__ = ["WorldModelOverlay"]

#: Light blue, well away from the task's own palette (cage grey, target green).
GHOST_COLOR = (0.42, 0.72, 1.0, 1.0)


class WorldModelOverlay:
  """One translucent copy of the scene per drawn environment, at the prediction."""

  def __init__(self, scene, tracker: WorldModelTracker, alpha: float = 0.45):
    self.scene = scene
    self.tracker = tracker
    self.alpha = float(alpha)
    self.env = tracker.env

    model = copy.deepcopy(self.env.sim.mj_model)
    for index in range(model.ngeom):
      if model.geom_contype[index] != 0 or model.geom_conaffinity[index] != 0:
        model.geom_rgba[index, 3] = 0.0
      else:
        model.geom_rgba[index] = GHOST_COLOR
    self.model = model

    robot = self.env.scene["robot"]
    self.joint_q_adr = robot.indexing.joint_q_adr.cpu().numpy()
    self.qpos = np.zeros(model.nq, dtype=np.float64)

  @torch.no_grad()
  def update(self) -> None:
    index = int(self.scene.env_idx)
    self.qpos[:] = self.env.sim.data.qpos[index].cpu().numpy()

    state = unpack(self.tracker.layout.state, self.tracker.prediction)
    self.qpos[self.joint_q_adr] = state.joint_pos[index].cpu().numpy()

    pos, quat = self.tracker.object_pose()
    adr = self._active_q_adr(index)
    self.qpos[adr[0:3]] = pos[index].cpu().numpy()
    self.qpos[adr[3:7]] = quat[index].cpu().numpy()

    self.scene.add_ghost_mesh(
      self.qpos, model=self.model, alpha=self.alpha, label="world_model"
    )

  def _active_q_adr(self, index: int) -> np.ndarray:
    """The active object's seven ``qpos`` addresses for one env.

    Resolved every frame rather than cached: the family an env holds is drawn
    from the grasp cache at reset, so a cached address would start writing the
    prediction into the previous episode's object after the first reset.
    """
    from stella_reorientation.tasks.pose_reach import mdp

    return mdp.active_object.active_q_adr(self.env)[index].cpu().numpy()
