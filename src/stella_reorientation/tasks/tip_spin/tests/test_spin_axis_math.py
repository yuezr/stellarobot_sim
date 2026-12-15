# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Pure-math contracts for the spin-axis / carry transform.

No mjlab env required -- these run in milliseconds and lock down the sign
conventions that are the easiest thing to get wrong in the coupled reset.
"""

from __future__ import annotations

import math

import pytest
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_mul

from stella_reorientation.tasks.tip_spin.mdp.spin_axis import (
  carried_object_pose,
  hand_to_object_offsets,
  object_axis_in_hand_root,
  resolve_local_axis,
  spin_about_local_axis,
  spin_axis_w,
)

# The saved calibration constants (nailong_grasp_constants), inlined so this test
# fails loudly if the asset values drift rather than silently tracking them.
_HAND_Y_DEG = -60.0
_HAND_POS = (0.0, 0.0, 0.5)
_OBJ_POS = (-0.0497, 0.0247, 0.6359)
_OBJ_QUAT = (1.0, 0.0, 0.0, 0.0)
_EXPECT_R_IN_HAND = (0.09284285, 0.0247, 0.11099146)
_EXPECT_AXIS_IN_ROOT = (0.8660254, 0.0, 0.5)


def _rot_y_quat(deg: float) -> torch.Tensor:
  t = math.radians(deg) / 2.0
  return torch.tensor([[math.cos(t), 0.0, math.sin(t), 0.0]], dtype=torch.float64)


def _hand_object_defaults():
  return (
    torch.tensor([_HAND_POS], dtype=torch.float64),
    _rot_y_quat(_HAND_Y_DEG),
    torch.tensor([_OBJ_POS], dtype=torch.float64),
    torch.tensor([_OBJ_QUAT], dtype=torch.float64),
  )


def test_carry_offsets_match_calibration_constants():
  p_h, q_h, p_o, q_o = _hand_object_defaults()
  r, q = hand_to_object_offsets(p_h, q_h, p_o, q_o)
  assert torch.allclose(
    r[0], torch.tensor(_EXPECT_R_IN_HAND, dtype=torch.float64), atol=1e-6
  )
  # q_in_hand should be R_y(+60 deg).
  assert torch.allclose(q[0], _rot_y_quat(60.0)[0], atol=1e-6)


def test_carry_roundtrip_is_identity_at_nominal():
  p_h, q_h, p_o, q_o = _hand_object_defaults()
  r, q = hand_to_object_offsets(p_h, q_h, p_o, q_o)
  p2, q2 = carried_object_pose(p_h, q_h, r, q)
  assert torch.allclose(p2, p_o, atol=1e-12)
  assert torch.allclose(q2, q_o, atol=1e-12)


@pytest.mark.parametrize("delta_deg", [-10.0, -5.0, 0.0, 5.0, 10.0])
def test_carry_preserves_relative_pose_under_wrist_randomization(delta_deg):
  """The whole point of the coupled reset: the grasp must survive wrist DR."""
  p_h, q_h, p_o, q_o = _hand_object_defaults()
  r, q = hand_to_object_offsets(p_h, q_h, p_o, q_o)

  q_new = _rot_y_quat(_HAND_Y_DEG + delta_deg)
  p_obj, q_obj = carried_object_pose(p_h, q_new, r, q)

  r_back, q_back = hand_to_object_offsets(p_h, q_new, p_obj, q_obj)
  assert torch.allclose(r_back, r, atol=1e-12)
  assert torch.allclose(q_back, q, atol=1e-12)


def test_pitch_delta_right_multiply_equals_absolute_angle():
  """Y-rotations commute, so a body-frame pitch delta is an absolute rotation.

  This is what lets the reset event apply mjlab's body-frame convention and still
  get exactly ``R_y(nominal + delta)``.
  """
  from mjlab.utils.lab_api.math import quat_from_euler_xyz

  zero = torch.zeros(1, dtype=torch.float64)
  for delta_deg in (-10.0, -3.0, 7.0):
    delta = torch.tensor([math.radians(delta_deg)], dtype=torch.float64)
    composed = quat_mul(
      _rot_y_quat(_HAND_Y_DEG), quat_from_euler_xyz(zero, delta, zero)
    )
    direct = _rot_y_quat(_HAND_Y_DEG + delta_deg)
    # Quaternion double cover: compare up to sign.
    assert torch.allclose(composed, direct, atol=1e-9) or torch.allclose(
      composed, -direct, atol=1e-9
    )


def test_spin_axis_maps_to_world_z_at_nominal():
  _, q_h, _, q_o = _hand_object_defaults()
  axis = object_axis_in_hand_root(q_h, q_o)
  assert torch.allclose(
    axis[0], torch.tensor(_EXPECT_AXIS_IN_ROOT, dtype=torch.float64), atol=1e-6
  )
  # Rotated by the nominal hand pose it must come back to world +Z.
  world = spin_axis_w(q_h, axis[0])
  assert torch.allclose(
    world[0], torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), atol=1e-6
  )


def test_spin_axis_direction_flips_sign():
  _, q_h, _, q_o = _hand_object_defaults()
  pos = object_axis_in_hand_root(q_h, q_o, direction=1.0)
  neg = object_axis_in_hand_root(q_h, q_o, direction=-1.0)
  assert torch.allclose(pos, -neg, atol=1e-12)


def test_spin_about_local_axis_is_body_frame_not_world():
  """Right-multiplication => the object's OWN z, regardless of its orientation.

  Guards the single most likely sign error in the reset: a left-multiply here
  would rotate about a world axis and destroy the grasp for tilted objects.
  """
  # An object tilted 90 deg about x: its local +Z points along world -Y.
  q = torch.tensor([[math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0]])
  q = q.to(torch.float64)
  angle = torch.tensor([math.radians(30.0)], dtype=torch.float64)
  rotated = spin_about_local_axis(q, angle)

  z_local = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
  # The object's own +Z axis must be unchanged by a rotation about that same axis.
  assert torch.allclose(quat_apply(q, z_local), quat_apply(rotated, z_local), atol=1e-9)
  # And a world-frame x-axis vector must NOT be preserved (proving it is not a
  # world-frame rotation about z).
  x_local = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
  assert not torch.allclose(
    quat_apply(q, x_local), quat_apply(rotated, x_local), atol=1e-3
  )


def test_spin_about_local_axis_accumulates():
  q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
  a = torch.tensor([math.radians(45.0)], dtype=torch.float64)
  once = spin_about_local_axis(q, a)
  twice = spin_about_local_axis(once, a)
  direct = spin_about_local_axis(q, 2 * a)
  assert torch.allclose(twice, direct, atol=1e-9)


# --------------------------------------------------------------------------- #
# Axis parameterization (spin about the object's own +X / +Y, not just +Z)
# --------------------------------------------------------------------------- #
# The v4 grasp, whose palm-frame axis is the one the shipped policy trained on.
# Inlined for the same reason as the v1 constants above: drift should fail loudly.
_V4_OBJ_QUAT = (0.9864, -0.0899, 0.1374, -0.0116)
_V4_EXPECT_AXIS_Z = (0.95590, 0.17417, 0.23648)


def _v4_defaults():
  q_h = _rot_y_quat(_HAND_Y_DEG)
  # Normalized: the saved constant is rounded to 4 decimals, so it is not exactly
  # unit, and a non-unit quaternion is a rotation-plus-scale -- enough to break an
  # exact orthogonality check at 1e-6.
  q_o = torch.tensor([_V4_OBJ_QUAT], dtype=torch.float64)
  return q_h, q_o / q_o.norm()


def test_resolve_local_axis_accepts_labels_and_vectors():
  assert resolve_local_axis(None) == (0.0, 0.0, 1.0)
  assert resolve_local_axis("+Z") == (0.0, 0.0, 1.0)
  assert resolve_local_axis("+X") == (1.0, 0.0, 0.0)
  assert resolve_local_axis("-Y") == (0.0, -1.0, 0.0)
  # Vectors are normalized, so magnitude cannot silently scale the axis.
  x, y, z = resolve_local_axis((0.0, 0.0, 5.0))
  assert (x, y, z) == pytest.approx((0.0, 0.0, 1.0))


def test_resolve_local_axis_rejects_bad_input():
  with pytest.raises(ValueError, match="unknown spin axis"):
    resolve_local_axis("+W")
  with pytest.raises(ValueError, match="must not be the zero vector"):
    resolve_local_axis((0.0, 0.0, 0.0))
  with pytest.raises(ValueError, match="3 components"):
    resolve_local_axis((1.0, 0.0))


def test_v4_plus_z_axis_is_unchanged_by_parameterization():
  """The shipped +Z task's palm-frame axis must not move.

  This is the regression guard for making the axis configurable: everything the
  released checkpoint was trained against depends on this exact vector.
  """
  q_h, q_o = _v4_defaults()
  explicit = object_axis_in_hand_root(
    q_h, q_o, local_axis=torch.tensor([resolve_local_axis("+Z")], dtype=torch.float64)
  )
  implicit = object_axis_in_hand_root(q_h, q_o)
  assert torch.allclose(explicit, implicit, atol=1e-12)
  assert torch.allclose(
    implicit[0], torch.tensor(_V4_EXPECT_AXIS_Z, dtype=torch.float64), atol=1e-4
  )


def test_distinct_axes_give_distinct_and_orthogonal_palm_axes():
  """+X/+Y/+Z of the object map to a rigidly rotated orthonormal palm triad."""
  q_h, q_o = _v4_defaults()
  vecs = [
    object_axis_in_hand_root(
      q_h, q_o, local_axis=torch.tensor([resolve_local_axis(a)], dtype=torch.float64)
    )[0]
    for a in ("+X", "+Y", "+Z")
  ]
  for v in vecs:
    assert v.norm().item() == pytest.approx(1.0, abs=1e-9)
  for i in range(3):
    for j in range(i + 1, 3):
      assert torch.dot(vecs[i], vecs[j]).item() == pytest.approx(0.0, abs=1e-6)


def test_spin_about_a_local_axis_leaves_that_axis_invariant():
  """The property axis_align depends on, for EVERY axis -- not just +Z.

  ``spin_axis_alignment`` is only orthogonal to ``spin_rate`` because rotating
  about an axis leaves that axis fixed, so a perfect spin scores 1.0 on both at
  once. If tilt were measured on the object's +Z while it spun about +X, the
  commanded motion itself would drive cos_tilt away from 1 and the two terms
  would fight.
  """
  q = torch.tensor([[0.9864, -0.0899, 0.1374, -0.0116]], dtype=torch.float64)
  q = q / q.norm()
  angle = torch.tensor([math.radians(137.0)], dtype=torch.float64)
  for label in ("+X", "+Y", "+Z", "-X"):
    a = torch.tensor([resolve_local_axis(label)], dtype=torch.float64)
    rotated = spin_about_local_axis(q, angle, a)
    before, after = quat_apply(q, a), quat_apply(rotated, a)
    assert torch.allclose(before, after, atol=1e-9), label
    # ...and it is a real rotation: some OTHER direction must have moved.
    other = torch.tensor([[0.3, 0.5, 0.81]], dtype=torch.float64)
    assert not torch.allclose(
      quat_apply(q, other), quat_apply(rotated, other), atol=1e-3
    ), label
