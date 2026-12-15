# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The physical state vector ``x``, and its deltas on SO(3).

At 21 joints ``x`` is 60 numbers::

    x = [ q (21) | qd (21) | p (3) | R (9) | v (3) | w (3) ]

``q``/``qd`` are the hand's joint positions and velocities, absolute. Everything
about the object is expressed **in the palm frame**, because that is the frame
the task's own geometry lives in -- the cage is an AABB in the palm frame
(``mdp/cage.py``), and the goal is re-expressed there too -- and because the hand
root is the frame the policy's actions rotate with. A world-frame object pose
would make the same nominal dynamics look different in every env.

The palm frame is not decoration either: the task re-draws the wrist pitch every
episode (``RESET_PITCH_RANGE``), so ``p``/``R``/``v``/``w`` genuinely differ
between two rollouts with identical actions. Carrying the frame explicitly is
what lets one world model serve all of them; :func:`to_world` puts a predicted
state back where the real reward functions expect it.

The delta is 54 numbers and is **not** the plain difference of ``x``: the
rotation block collapses to a 3-vector through ``log`` of the relative rotation
(``R0^T R1``), which is the only parametrisation with no gimbal lock and no
9-to-3 redundancy for the model to waste capacity on. :func:`difference` and
:func:`integrate` are exact inverses up to float32, which is what
``tests/test_state.py`` checks.

Two conventions worth naming, because both are easy to get backwards:

``row-vector-free``
    Every rotation is a ``(..., 3, 3)`` matrix acting on column vectors, so
    "express in the palm frame" is ``R_palm^T v`` and composition is
    ``R_palm^T R_obj``. ``palm_frame`` returns the palm's *world* rotation;
    :func:`to_palm` and :func:`to_world` are the only places its transpose
    appears.

``palm velocity is zero``
    The hand is a fixed-base entity: the reset writes the root pose into the
    model, not into ``qpos``. So the frame does not move during an episode and
    the object's palm-frame velocity is just its world velocity rotated --
    subtracting a palm velocity would be subtracting a term that does not exist.

``MuJoCo's free joint speaks two frames``
    ``qvel[0:3]`` is the world-frame linear velocity, but ``qvel[3:6]`` is the
    **body-frame** angular velocity. :func:`free_joint_angvel_world` is the one
    conversion; a reader that feeds ``qvel[3:6]`` to :func:`to_palm` as though it
    were world leaves ``R_palm^T R_obj`` in ``w`` -- a rotation that is constant
    within an episode and absent from ``x``, so no delta can ever explain it and
    the model is fitting a hidden per-environment frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stella_reorientation.rl.world_model.rotations import (
  matrix_from_quat,
  quat_from_matrix,
  so3_exp,
  so3_log,
)

__all__ = [
  "PalmFrame",
  "PhysicalState",
  "StateLayout",
  "difference",
  "free_joint_angvel_world",
  "integrate",
  "pack",
  "palm_frame",
  "to_palm",
  "to_world",
  "unpack",
]


@dataclass(frozen=True)
class StateLayout:
  """Slices into ``x`` and its delta. The joint count is the only parameter.

  Kept as a dataclass rather than module constants so that ``NUM_J`` is never a
  literal: the layout is built from ``task_spec``'s ``num_joints``, and a hand
  with a different joint count then produces a different-width state instead of
  silently slicing the wrong block.
  """

  num_joints: int

  # -- x ---------------------------------------------------------------------

  @property
  def joint_pos(self) -> slice:
    return slice(0, self.num_joints)

  @property
  def joint_vel(self) -> slice:
    return slice(self.num_joints, 2 * self.num_joints)

  @property
  def obj_pos(self) -> slice:
    start = 2 * self.num_joints
    return slice(start, start + 3)

  @property
  def obj_rot(self) -> slice:
    start = 2 * self.num_joints + 3
    return slice(start, start + 9)

  @property
  def obj_lin_vel(self) -> slice:
    start = 2 * self.num_joints + 12
    return slice(start, start + 3)

  @property
  def obj_ang_vel(self) -> slice:
    start = 2 * self.num_joints + 15
    return slice(start, start + 3)

  @property
  def dim(self) -> int:
    return 2 * self.num_joints + 18

  # -- delta -----------------------------------------------------------------

  @property
  def delta_obj_rot(self) -> slice:
    start = 2 * self.num_joints + 3
    return slice(start, start + 3)

  @property
  def delta_obj_lin_vel(self) -> slice:
    start = 2 * self.num_joints + 6
    return slice(start, start + 3)

  @property
  def delta_obj_ang_vel(self) -> slice:
    start = 2 * self.num_joints + 9
    return slice(start, start + 3)

  @property
  def delta_dim(self) -> int:
    return 2 * self.num_joints + 12


@dataclass(frozen=True)
class PalmFrame:
  """The palm body's world pose: ``(..., 3)`` position and ``(..., 3, 3)`` rotation."""

  pos: torch.Tensor
  rot: torch.Tensor


@dataclass(frozen=True)
class PhysicalState:
  """``x`` split into its blocks. Rotations stay matrices; nothing is normalised."""

  joint_pos: torch.Tensor
  joint_vel: torch.Tensor
  obj_pos: torch.Tensor
  obj_rot: torch.Tensor
  obj_lin_vel: torch.Tensor
  obj_ang_vel: torch.Tensor


def pack(layout: StateLayout, state: PhysicalState) -> torch.Tensor:
  """``(..., 60)`` from the six blocks. ``obj_rot`` must be ``(..., 3, 3)``."""
  return torch.cat(
    (
      state.joint_pos,
      state.joint_vel,
      state.obj_pos,
      state.obj_rot.reshape(*state.obj_rot.shape[:-2], 9),
      state.obj_lin_vel,
      state.obj_ang_vel,
    ),
    -1,
  )


def unpack(layout: StateLayout, x: torch.Tensor) -> PhysicalState:
  """The inverse of :func:`pack`."""
  rot = x[..., layout.obj_rot].reshape(*x.shape[:-1], 3, 3)
  return PhysicalState(
    joint_pos=x[..., layout.joint_pos],
    joint_vel=x[..., layout.joint_vel],
    obj_pos=x[..., layout.obj_pos],
    obj_rot=rot,
    obj_lin_vel=x[..., layout.obj_lin_vel],
    obj_ang_vel=x[..., layout.obj_ang_vel],
  )


def difference(layout: StateLayout, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  """``delta`` taking ``x`` to ``target``: ``integrate(x, difference(x, t)) == t``.

  The rotation delta is ``log(R^T R_target)`` -- the rotation *in the palm frame*
  that takes the current object orientation to the target one, which is the same
  convention as the position delta ``p_target - p``. Using ``log(R_target R^T)``
  instead would express it in the object frame, and the two differ whenever the
  object is not axis-aligned.
  """
  a = unpack(layout, x)
  b = unpack(layout, target)
  rel = a.obj_rot.transpose(-1, -2) @ b.obj_rot
  return torch.cat(
    (
      b.joint_pos - a.joint_pos,
      b.joint_vel - a.joint_vel,
      b.obj_pos - a.obj_pos,
      so3_log(rel),
      b.obj_lin_vel - a.obj_lin_vel,
      b.obj_ang_vel - a.obj_ang_vel,
    ),
    -1,
  )


def integrate(layout: StateLayout, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
  """Apply a ``delta`` to ``x``; the differentiable half of the pair.

  The world model predicts ``delta`` and this turns it into a state, so it must
  stay differentiable end to end -- including at ``delta_rot == 0``, where the
  Rodrigues coefficients are 0/0 in closed form (see ``rotations.so3_exp``).
  """
  state = unpack(layout, x)
  rot = state.obj_rot @ so3_exp(delta[..., layout.delta_obj_rot])
  return pack(
    layout,
    PhysicalState(
      joint_pos=state.joint_pos + delta[..., layout.joint_pos],
      joint_vel=state.joint_vel + delta[..., layout.joint_vel],
      obj_pos=state.obj_pos + delta[..., layout.obj_pos],
      obj_rot=rot,
      obj_lin_vel=state.obj_lin_vel + delta[..., layout.delta_obj_lin_vel],
      obj_ang_vel=state.obj_ang_vel + delta[..., layout.delta_obj_ang_vel],
    ),
  )


def palm_frame(pos_w: torch.Tensor, quat_w: torch.Tensor) -> PalmFrame:
  """Build the frame from the palm body's world pose (quaternion ``wxyz``)."""
  return PalmFrame(pos=pos_w, rot=matrix_from_quat(quat_w))


def free_joint_angvel_world(
  obj_quat_w: torch.Tensor, angvel_body: torch.Tensor
) -> torch.Tensor:
  """``qvel[3:6]`` of a free joint, which is body-local, in the world frame.

  MuJoCo stores a free joint's linear velocity in world coordinates and its
  angular velocity in the body's own frame (``mjObjectVelocity`` does the same
  rotation). Rotating by the object's own orientation is the whole conversion;
  the point of naming it is that forgetting it is invisible -- an error of the
  size of a palm-to-object rotation, which is ~90 degrees and constant over an
  episode, shows up only as a world model that cannot fit one of its own inputs.
  """
  return _apply(matrix_from_quat(obj_quat_w), angvel_body)


def to_palm(
  frame: PalmFrame,
  obj_pos_w: torch.Tensor,
  obj_quat_w: torch.Tensor,
  obj_linvel_w: torch.Tensor,
  obj_angvel_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """World object state -> ``(p, R, v, w)`` in the palm frame.

  ``obj_linvel_w`` and ``obj_angvel_w`` are **world-frame** vectors. For a
  MuJoCo free joint the linear velocity already is one but the angular velocity
  is not; see :func:`free_joint_angvel_world`.
  """
  inv = frame.rot.transpose(-1, -2)
  rot = inv @ matrix_from_quat(obj_quat_w)
  return (
    _apply(inv, obj_pos_w - frame.pos),
    rot,
    _apply(inv, obj_linvel_w),
    _apply(inv, obj_angvel_w),
  )


def to_world(
  frame: PalmFrame,
  obj_pos: torch.Tensor,
  obj_rot: torch.Tensor,
  obj_lin_vel: torch.Tensor,
  obj_ang_vel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """The inverse of :func:`to_palm`, back to world poses and quaternions.

  The rotation comes back as a **quaternion**, not a matrix: every consumer on
  this side is the task's own code (``read_active_root_quat_w``,
  ``quat_apply_inverse`` in the cage/command geometry), which speaks ``wxyz``.
  """
  rot = frame.rot @ obj_rot
  return (
    _apply(frame.rot, obj_pos) + frame.pos,
    quat_from_matrix(rot),
    _apply(frame.rot, obj_lin_vel),
    _apply(frame.rot, obj_ang_vel),
  )


def _apply(rot: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
  """``rot @ vec`` for ``(..., 3, 3)`` and ``(..., 3)``, without an einsum string."""
  return torch.einsum("...ij,...j->...i", rot, vec)
