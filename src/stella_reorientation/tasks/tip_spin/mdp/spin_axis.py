# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Spin-axis geometry and the rigid hand->object carry transform.

Two responsibilities, deliberately kept in one small module because they are two
views of the same frame relationship:

1. **Spin axis.** The axis the object should rotate about, expressed in the hand
   root frame and derived at runtime from the two entities' default poses (never
   hardcoded). The ``axis_frame`` task parameter picks where that axis lives:
   ``"object"`` commands one of the object's OWN body axes (``AXIS_CHOICES``,
   historical default +Z); ``"palm"`` commands the palm frame's own axis
   directly -- e.g. palm +Z for the ball, whose body axes are meaningless for a
   sphere and whose default pose is arbitrary. Under ``"palm"`` the object-body
   marker used by the reward and the reset event is derived with
   :func:`target_axis_in_object_frame`, which reduces to the object's own axis
   under ``"object"``.

   For the shipped v4 nailong grasp with the +Z default this evaluates to
   ``(+0.95589, +0.17415, +0.23651)``. (The older v1/v2 grasps put the object at
   identity, where the same computation gives ``(0.86603, 0, 0.5)`` =
   ``R_y(+60deg) @ z_hat``, i.e. world +Z under the nominal ``R_y(-60deg)`` root
   rotation. That value is quoted in a lot of older notes and is NOT what the
   shipped task uses.)

   The axis is **palm-fixed, not world-fixed**. Under the wrist domain
   randomization (hand pitch -60deg +/- 10deg) a world-fixed axis would be
   unobservable to a blind proprioceptive policy, turning the task into a POMDP
   for no benefit. A palm-fixed axis makes the task exactly invariant to that
   randomization, which also matches deployment on an arm whose wrist pose moves.

2. **Carry transform.** Where the object sits when rigidly carried by the hand.
   The training reset event and the standalone grasp-sweep validation script
   share :func:`carried_object_pose` so they cannot drift apart; the script is in
   effect an integration test of the reset math.

All functions are pure and batched — no environment access — so they are cheap to
unit-test and reusable from plain-MuJoCo tooling that has no mjlab env.
"""

from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)

# The object-body-frame axes a task may be asked to spin about, keyed by the same
# labels ``scripts/tools/pose_editor.py`` cycles with the ``X`` key -- that tool
# imports this dict, so an axis eyeballed in the editor and an axis passed to
# ``make_tip_spin_env_cfg`` cannot drift apart.
#
# Sign is meaningful HERE (it selects the reward's positive direction) even though
# it is irrelevant to geometric clearance, where a full turn about -X sweeps the
# same set of orientations as one about +X.
AXIS_CHOICES: dict[str, tuple[float, float, float]] = {
  "+Z": (0.0, 0.0, 1.0),
  "+Y": (0.0, 1.0, 0.0),
  "+X": (1.0, 0.0, 0.0),
  "-Z": (0.0, 0.0, -1.0),
  "-Y": (0.0, -1.0, 0.0),
  "-X": (-1.0, 0.0, 0.0),
}

# The task's historical default. Kept as a named constant so the several places
# that need "+Z unless told otherwise" agree by construction.
DEFAULT_LOCAL_AXIS: tuple[float, float, float] = (0.0, 0.0, 1.0)


def resolve_local_axis(
  axis: str | tuple[float, float, float] | None,
) -> tuple[float, float, float]:
  """Normalize an axis given as a label, a vector, or ``None`` into a vector.

  Accepting both forms is deliberate: configs and CLI overrides read better as
  ``"+X"``, while a hand-tuned grasp may want an off-cardinal axis that only a
  vector can express.
  """
  if axis is None:
    return DEFAULT_LOCAL_AXIS
  if isinstance(axis, str):
    try:
      return AXIS_CHOICES[axis]
    except KeyError:
      raise ValueError(
        f"unknown spin axis {axis!r}; expected one of {sorted(AXIS_CHOICES)} "
        "or an explicit (x, y, z) tuple"
      ) from None
  vec = tuple(float(v) for v in axis)
  if len(vec) != 3:
    raise ValueError(f"spin axis must have 3 components, got {len(vec)}")
  norm = math.sqrt(sum(v * v for v in vec))
  if norm < 1e-9:
    raise ValueError("spin axis must not be the zero vector")
  return (vec[0] / norm, vec[1] / norm, vec[2] / norm)


def object_axis_in_hand_root(
  hand_quat: torch.Tensor,
  object_quat: torch.Tensor,
  local_axis: torch.Tensor | None = None,
  direction: float = 1.0,
) -> torch.Tensor:
  """Express an object-local axis in the hand root frame.

  Args:
    hand_quat: (..., 4) hand root orientation (wxyz), typically the *default*
      pose so the result is a fixed constant of the task.
    object_quat: (..., 4) object orientation (wxyz), likewise the default pose.
    local_axis: (..., 3) axis in the object's own body frame. Defaults to +Z.
    direction: ``+1.0`` spins right-handed about the axis, ``-1.0`` reverses it.

  Returns:
    (..., 3) unit axis in the hand root frame.
  """
  if local_axis is None:
    local_axis = torch.zeros_like(hand_quat[..., :3])
    local_axis[..., 2] = 1.0
  axis_w = quat_apply(object_quat, local_axis)
  axis_root = quat_apply_inverse(hand_quat, axis_w)
  axis_root = axis_root * float(direction)
  return axis_root / axis_root.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def target_axis_in_object_frame(
  hand_quat: torch.Tensor,
  object_quat: torch.Tensor,
  axis_in_hand_root: torch.Tensor,
) -> torch.Tensor:
  """The object-body unit vector aligned with a hand-root axis at the carrying pose.

  The inverse of :func:`object_axis_in_hand_root`: given an axis fixed in the
  hand root (palm) frame, return the object-body vector that points along it when
  the object is carried at its default pose.

  Why this is the right object to keep (rather than re-deriving per env): the
  marker is a frame-invariant of the carried pose -- ``R(q_in_hand)^-1 z`` -- so
  it is unchanged by the wrist-pitch randomization AND by a rotation of the
  object about itself. Two consequences, both load-bearing:

  * under ``axis_frame="object"`` the marker is (up to the direction sign already
    folded into ``axis_in_hand_root``) exactly the object's own axis, so
    substituting it changes nothing;
  * under ``axis_frame="palm"`` the marker stays parallel to the palm z axis
    through a full object spin, so ``cos_tilt`` reads 0 for a correct spin and
    only grows on tumbles -- the tilt measurement stays orthogonal to the spin
    reward exactly as it was in object mode.

  Args:
    hand_quat: (..., 4) hand root orientation (wxyz), the *default* pose so the
      result is a fixed constant of the task.
    object_quat: (..., 4) object orientation (wxyz), likewise the default pose.
    axis_in_hand_root: (..., 3) unit axis in the hand root frame, e.g.
      ``SpinRateReward.axis_in_root``.

  Returns:
    (..., 3) unit axis in the object's own body frame.
  """
  axis_w = quat_apply(hand_quat, axis_in_hand_root)
  marker = quat_apply_inverse(object_quat, axis_w)
  return marker / marker.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def spin_axis_w(palm_quat_w: torch.Tensor, axis_in_root: torch.Tensor) -> torch.Tensor:
  """Rotate the palm-fixed spin axis into the world frame.

  Args:
    palm_quat_w: (N, 4) current palm orientation in world (wxyz).
    axis_in_root: (3,) or (N, 3) palm-frame axis from
      :func:`object_axis_in_hand_root`.

  Returns:
    (N, 3) unit spin axis in world coordinates. Because it is recomputed from the
    live palm quaternion, it tracks the wrist randomization automatically.
  """
  if axis_in_root.dim() == 1:
    axis_in_root = axis_in_root.unsqueeze(0).expand(palm_quat_w.shape[0], 3)
  return quat_apply(palm_quat_w, axis_in_root)


def hand_to_object_offsets(
  hand_pos: torch.Tensor,
  hand_quat: torch.Tensor,
  object_pos: torch.Tensor,
  object_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Decompose a hand/object pose pair into the hand-frame carry offsets.

  Args:
    hand_pos / hand_quat: (..., 3) / (..., 4) hand root pose.
    object_pos / object_quat: (..., 3) / (..., 4) object pose, same frame.

  Returns:
    ``(r_in_hand, q_in_hand)`` — the object's position and orientation in the
    hand root frame. For the calibrated nailong grasp these are
    ``(0.09284, 0.02470, 0.11099)`` and ``R_y(+60deg)``.
  """
  r_in_hand = quat_apply_inverse(hand_quat, object_pos - hand_pos)
  q_in_hand = quat_mul(quat_inv(hand_quat), object_quat)
  return r_in_hand, q_in_hand


def carried_object_pose(
  hand_pos: torch.Tensor,
  hand_quat: torch.Tensor,
  r_in_hand: torch.Tensor,
  q_in_hand: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Place the object rigidly relative to a (possibly randomized) hand pose.

  This is the inverse of :func:`hand_to_object_offsets` and the reason the
  object's grasp is preserved when the wrist is randomized: rotate the stored
  hand-frame offset by the new hand quaternion instead of leaving the object at
  a stale world pose.

  Args:
    hand_pos / hand_quat: (N, 3) / (N, 4) the *new* hand root pose.
    r_in_hand / q_in_hand: (N, 3) / (N, 4) offsets from
      :func:`hand_to_object_offsets`.

  Returns:
    ``(object_pos, object_quat)`` in the same frame as ``hand_pos``.
  """
  return hand_pos + quat_apply(hand_quat, r_in_hand), quat_mul(hand_quat, q_in_hand)


def spin_about_local_axis(
  quat: torch.Tensor,
  angle: torch.Tensor,
  local_axis: torch.Tensor | None = None,
) -> torch.Tensor:
  """Rotate ``quat`` by ``angle`` about one of its own body-frame axes.

  Right-multiplication, because ``quat_mul(a, b)`` applies ``b`` in ``a``'s local
  frame (this is exactly how mjlab's ``reset_root_state_uniform`` implements a
  "body-frame delta"). Left-multiplying instead would rotate about a *world* axis
  — the single easiest sign error to make here, hence the explicit note.

  Args:
    quat: (N, 4) orientation (wxyz).
    angle: (N,) rotation angle in radians.
    local_axis: (N, 3) body-frame axis. Defaults to +Z.

  Returns:
    (N, 4) rotated orientation.
  """
  from mjlab.utils.lab_api.math import quat_from_angle_axis

  if local_axis is None:
    local_axis = torch.zeros_like(quat[..., :3])
    local_axis[..., 2] = 1.0
  return quat_mul(quat, quat_from_angle_axis(angle, local_axis))
