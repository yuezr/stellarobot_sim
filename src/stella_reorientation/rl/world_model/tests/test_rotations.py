# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""``rotations`` must be a transcription of mjlab, not a re-derivation.

The world model's cage and command recursions are checked bit-exactly against a
dump produced by the simulator. Those checks can only conclude "the port is
right" if the quaternion maths underneath them is the same arithmetic in the
same order -- a different-but-equivalent formulation would show up as a parity
failure somewhere far from its cause. So the local helpers are compared here
directly, against the mjlab originals.
"""

from __future__ import annotations

import pytest
import torch
from mjlab.utils.lab_api import math as mjlab_math

from stella_reorientation.rl.world_model import rotations


def _random_quats(n: int, seed: int = 0) -> torch.Tensor:
  generator = torch.Generator().manual_seed(seed)
  quat = torch.randn(n, 4, generator=generator)
  # Include a few pathological cases the math has branches for: the identity,
  # a negated identity (``w < 0`` flips the axis-angle branch) and a 180 deg
  # turn (``w == 0``, where ``atan2`` is on the branch cut). Guarded so that
  # the ``n == 1`` parametrisation still works -- it did not, at first, and the
  # resulting ``IndexError`` looked like a maths failure.
  pathological = (
    [1.0, 0.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
  )
  for index, row in enumerate(pathological[:n]):
    quat[index] = torch.tensor(row)
  return quat / torch.linalg.norm(quat, dim=-1, keepdim=True)


@pytest.mark.parametrize("n", [1, 7, 64])
def test_quat_apply_inverse_matches_mjlab(n):
  quat = _random_quats(n)
  vec = torch.randn(n, 3, generator=torch.Generator().manual_seed(n))
  assert torch.equal(
    rotations.quat_apply_inverse(quat, vec), mjlab_math.quat_apply_inverse(quat, vec)
  )


def test_quat_apply_matches_mjlab():
  quat = _random_quats(32)
  vec = torch.randn(32, 3, generator=torch.Generator().manual_seed(1))
  assert torch.equal(rotations.quat_apply(quat, vec), mjlab_math.quat_apply(quat, vec))


def test_quat_error_magnitude_matches_mjlab():
  q1 = _random_quats(32, seed=2)
  q2 = _random_quats(32, seed=3)
  assert torch.equal(
    rotations.quat_error_magnitude(q1, q2), mjlab_math.quat_error_magnitude(q1, q2)
  )
  # The branchy part on its own.
  assert torch.equal(
    rotations.axis_angle_from_quat(q1), mjlab_math.axis_angle_from_quat(q1)
  )


def test_matrix_from_quat_matches_mjlab():
  quat = _random_quats(32, seed=4)
  assert torch.equal(rotations.matrix_from_quat(quat), mjlab_math.matrix_from_quat(quat))


def test_the_helpers_compose_consistently():
  """A rotation and its inverse cancel; the error of a quat with itself is 0."""
  quat = _random_quats(16, seed=5)
  vec = torch.randn(16, 3, generator=torch.Generator().manual_seed(6))
  round_trip = rotations.quat_apply_inverse(quat, rotations.quat_apply(quat, vec))
  torch.testing.assert_close(round_trip, vec, rtol=1e-6, atol=1e-6)
  zeros = rotations.quat_error_magnitude(quat, quat)
  assert torch.allclose(zeros, torch.zeros_like(zeros), atol=1e-6)
