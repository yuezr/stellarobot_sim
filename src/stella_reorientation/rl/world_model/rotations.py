# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Quaternion helpers, in ``(w, x, y, z)`` like everything else in this repo.

Local rather than imported from ``mjlab.utils.lab_api.math`` so that the world
model package can be imported -- and eventually exported -- without a simulator,
and so that the ONNX graphs contain these operations explicitly instead of
calling into a library whose trace may not survive.

They are transcribed from mjlab, not re-derived: the whole point is that the
task model computes the *same numbers* the simulator's task code computes, and
``tests/test_rotations.py`` asserts bit-equality against the mjlab originals.
If the two ever disagree, the transcription is wrong, not the reference.

"Transcribed" has to mean *the same arithmetic in the same order*, and two of
these are traps. ``quat_mul`` is not the naive Hamilton product: mjlab uses the
factored (Shepperd) form, which reassociates every term and so differs from the
textbook formula in the last bits. ``matrix_from_quat`` scales by
``2 / |q|^2`` rather than a literal ``2.0``, so on a unit quaternion -- where
the two are mathematically equal -- it still returns a slightly different
float32. An algebraically equivalent rewrite therefore fails the parity tests,
which is the intended behaviour: a rewrite would leave the world model
predicting against a task whose rewards are computed with different rounding.
"""

from __future__ import annotations

import torch


def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
  """Rotate ``vec`` by the inverse of ``quat``. Shapes ``(..., 4)``, ``(..., 3)``."""
  shape = vec.shape
  quat = quat.reshape(-1, 4)
  vec = vec.reshape(-1, 3)
  xyz = quat[:, 1:]
  t = xyz.cross(vec, dim=-1) * 2
  return (vec - quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
  """Rotate ``vec`` by ``quat``. Shapes ``(..., 4)``, ``(..., 3)``."""
  shape = vec.shape
  quat = quat.reshape(-1, 4)
  vec = vec.reshape(-1, 3)
  xyz = quat[:, 1:]
  t = xyz.cross(vec, dim=-1) * 2
  return (vec + quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


def quat_conjugate(quat: torch.Tensor) -> torch.Tensor:
  shape = quat.shape
  quat = quat.reshape(-1, 4)
  return torch.cat((quat[..., 0:1], -quat[..., 1:]), dim=-1).view(shape)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
  """Hamilton product ``q1 * q2``, both ``(..., 4)``.

  The factored form is mjlab's (and MuJoCo's); see the module docstring for why
  it is not rewritten into the textbook one.
  """
  shape = q1.shape
  q1 = q1.reshape(-1, 4)
  q2 = q2.reshape(-1, 4)
  w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
  w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
  ww = (z1 + x1) * (x2 + y2)
  yy = (w1 - y1) * (w2 + z2)
  zz = (w1 + y1) * (w2 - z2)
  xx = ww + yy + zz
  qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
  w = qq - ww + (z1 - y1) * (y2 - z2)
  x = qq - xx + (x1 + w1) * (x2 + w2)
  y = qq - yy + (w1 - x1) * (y2 + z2)
  z = qq - zz + (z1 + y1) * (w2 - x2)
  return torch.stack([w, x, y, z], dim=-1).view(shape)


def axis_angle_from_quat(quat: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
  """``(..., 4)`` quaternion to ``(..., 3)`` axis-angle, magnitude in radians."""
  quat = quat * (1.0 - 2.0 * (quat[..., 0:1] < 0.0))
  mag = torch.linalg.norm(quat[..., 1:], dim=-1)
  half_angle = torch.atan2(mag, quat[..., 0])
  angle = 2.0 * half_angle
  sin_half_angles_over_angles = torch.where(
    angle.abs() > eps, torch.sin(half_angle) / angle, 0.5 - angle * angle / 48
  )
  return quat[..., 1:4] / sin_half_angles_over_angles.unsqueeze(-1)


def quat_error_magnitude(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
  """Geodesic angle between two orientations, ``(..., 4)`` -> ``(...)``."""
  diff = quat_mul(q1, quat_conjugate(q2))
  return torch.norm(axis_angle_from_quat(diff), dim=-1)


def matrix_from_quat(quat: torch.Tensor) -> torch.Tensor:
  """``(..., 4)`` -> ``(..., 3, 3)`` rotation matrix."""
  w, x, y, z = torch.unbind(quat, -1)
  # ``2 / |q|^2``, not 2.0 -- see the module docstring.
  two_s = 2.0 / (quat * quat).sum(-1)
  entries = torch.stack(
    (
      1 - two_s * (y * y + z * z),
      two_s * (x * y - z * w),
      two_s * (x * z + y * w),
      two_s * (x * y + z * w),
      1 - two_s * (x * x + z * z),
      two_s * (y * z - x * w),
      two_s * (x * z - y * w),
      two_s * (y * z + x * w),
      1 - two_s * (x * x + y * y),
    ),
    -1,
  )
  return entries.reshape(quat.shape[:-1] + (3, 3))


def normalize_quat(quat: torch.Tensor, eps: float = 1.0e-9) -> torch.Tensor:
  return quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(eps)


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
  """``sqrt(max(0, x))`` with a zero sub-gradient where ``x == 0``."""
  ret = torch.zeros_like(x)
  positive = x > 0
  ret[positive] = torch.sqrt(x[positive])
  return ret


def quat_from_matrix(matrix: torch.Tensor) -> torch.Tensor:
  """``(..., 3, 3)`` -> ``(..., 4)``, ``(w, x, y, z)``; transcribed from mjlab.

  The four candidates are the quaternion scaled by ``w``, ``x``, ``y`` and ``z``;
  only the best-conditioned one is accurate near the others' zeros, so mjlab
  computes all four and picks the largest denominator. The state's rotation
  block is a matrix (it has to be, to be linear in a delta), while everything
  the task code reads is a quaternion -- so this conversion is on the path from
  a predicted state back into the real reward functions, and it is transcribed
  for the same reason as the rest of this file.
  """
  if matrix.size(-1) != 3 or matrix.size(-2) != 3:
    raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")
  batch_dim = matrix.shape[:-2]
  m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
    matrix.reshape(batch_dim + (9,)), dim=-1
  )
  q_abs = _sqrt_positive_part(
    torch.stack(
      (
        1.0 + m00 + m11 + m22,
        1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22,
        1.0 - m00 - m11 + m22,
      ),
      dim=-1,
    )
  )
  quat_by_rijk = torch.stack(
    (
      torch.stack((q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01), dim=-1),
      torch.stack((m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20), dim=-1),
      torch.stack((m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21), dim=-1),
      torch.stack((m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2), dim=-1),
    ),
    dim=-2,
  )
  flr = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
  candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
  chosen = torch.nn.functional.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5
  return candidates[chosen, :].reshape(batch_dim + (4,))


def _skew(vec: torch.Tensor) -> torch.Tensor:
  """``(..., 3)`` -> ``(..., 3, 3)`` cross-product matrix."""
  zero = torch.zeros_like(vec[..., 0])
  x, y, z = torch.unbind(vec, -1)
  return torch.stack(
    (zero, -z, y, z, zero, -x, -y, x, zero), -1
  ).reshape(vec.shape[:-1] + (3, 3))


def so3_exp(rotvec: torch.Tensor) -> torch.Tensor:
  """Rodrigues: ``(..., 3)`` rotation vector -> ``(..., 3, 3)``.

  Not transcribed from mjlab -- there is no counterpart to match -- so the
  numerical care is the whole specification. The coefficients are the *series*
  for ``theta < 1e-3`` rather than ``sin(theta)/theta``, because the closed form
  is 0/0 at the origin and both branches have to stay differentiable: this
  function sits on the imagination path, where a NaN gradient at the identity
  (a perfectly ordinary pose) would poison the whole update.
  """
  theta2 = (rotvec * rotvec).sum(-1)
  small = theta2 < 1.0e-6
  theta2_safe = torch.where(small, torch.ones_like(theta2), theta2)
  theta = torch.sqrt(theta2_safe)
  # sin(t)/t = 1 - t^2/6 + t^4/120, (1-cos t)/t^2 = 1/2 - t^2/24 + t^4/720.
  a = torch.where(
    small, 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0, torch.sin(theta) / theta
  )
  b = torch.where(
    small,
    0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
    (1.0 - torch.cos(theta)) / theta2_safe,
  )
  k = _skew(rotvec)
  eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand_as(k)
  return eye + a[..., None, None] * k + b[..., None, None] * (k @ k)


def so3_log(rot: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
  """``(..., 3, 3)`` -> ``(..., 3)`` rotation vector, inverse of :func:`so3_exp`.

  Two regimes, both real rather than defensive noise. Near the identity
  ``theta / (2 sin theta)`` is 0/0, so the coefficient falls back to ``1/2``
  (the series limit). Near a half turn ``sin theta -> 0`` again while the
  rotation itself is perfectly well defined; there the axis is taken from the
  symmetric part ``(R + R^T)/2 = I + (1 - cos theta) aa^T`` instead, which is
  the standard robust construction and is what keeps a flipped object from
  producing an infinite delta.
  """
  trace = rot[..., 0, 0] + rot[..., 1, 1] + rot[..., 2, 2]
  cos = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
  # ``acos`` is infinitely steep at +/-1, and ``torch.where`` does *not* shield
  # the gradient: the branch that is not taken still contributes ``0 * inf``,
  # which is ``nan``. That is not a corner case -- it fires precisely where the
  # model is doing well, because a good prediction makes the relative rotation
  # the identity. Clamping bounds the slope; the exact angle is put back on the
  # forward pass alone, so the value is unchanged (a half turn still reads as
  # pi to the last bit) while the derivative stays finite everywhere.
  bounded = torch.acos(cos.clamp(-1.0 + eps, 1.0 - eps))
  theta = bounded + (torch.acos(cos) - bounded).detach()
  sin = torch.sin(theta)
  vee = torch.stack(
    (
      rot[..., 2, 1] - rot[..., 1, 2],
      rot[..., 0, 2] - rot[..., 2, 0],
      rot[..., 1, 0] - rot[..., 0, 1],
    ),
    -1,
  )

  near_zero = theta < eps
  near_pi = theta > (torch.pi - eps)
  general = theta / (2.0 * sin.clamp_min(eps))
  axis_term = vee * general[..., None]
  # Series: theta / (2 sin theta) = 1/2 + theta^2/12 + ..., so vee/2 is the limit.
  small_term = 0.5 * vee

  # Half turn: ``vee`` has lost its magnitude *and* its direction, but
  # ``R + I = 2 aa^T`` still holds (`R = 2aa^T - I` at theta = pi). The largest
  # diagonal picks the best conditioned column -- ``2 a_i a``, i.e. the axis up
  # to the sign that theta = pi makes irrelevant -- and normalising it is what
  # recovers a unit axis.
  m = rot + torch.eye(3, device=rot.device, dtype=rot.dtype)
  diag_m = torch.diagonal(m, dim1=-2, dim2=-1)
  picks = diag_m.argmax(dim=-1, keepdim=True)
  # One column of ``m`` per rotation: the gather index is ``(..., 3, 1)`` -- a
  # 3-row, 1-column selection that broadcasts the chosen column across the rows.
  column = m.gather(
    -1, picks[..., None, :].expand(*picks.shape[:-1], 3, 1)
  ).squeeze(-1)
  axis = column / column.norm(dim=-1, keepdim=True).clamp_min(eps)
  big_term = theta[..., None] * axis

  out = torch.where(near_zero[..., None], small_term, axis_term)
  return torch.where(near_pi[..., None], big_term, out)
