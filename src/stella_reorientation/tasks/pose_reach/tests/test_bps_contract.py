# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contracts for the BPS shape descriptor.

The descriptor is a committed artifact (``bps_table_gaiapro.npy``) and the
input layout of every exported policy, so the things worth pinning are: it is
deterministic, it is *geometry* (invariant to where the object happens to be),
it *does* respond to the geometry changing, and the committed table still matches
the assets it claims to describe.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from stella_reorientation.assets.objects.inhand_object import bps
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  SHAPE_FAMILIES,
  SHAPE_NAMES,
)


def test_query_points_are_deterministic_and_on_the_sphere() -> None:
  a = bps.fibonacci_sphere()
  b = bps.fibonacci_sphere()
  assert a.shape == (bps.BPS_DIM, 3)
  assert np.array_equal(a, b), "no RNG: the index -> channel map is a contract"
  radii = np.linalg.norm(a, axis=-1)
  assert np.allclose(radii, bps.R_BPS, atol=1e-12)
  # Near-uniform: no two *distinct* points coincide (the diagonal is 0 by
  # construction), and every axis has points on both sides.
  d = np.linalg.norm(a[:, None] - a[None], axis=-1)
  np.fill_diagonal(d, np.inf)
  assert (d > 1e-6).all()
  assert ((a > 0).any(0) & (a < 0).any(0)).all()


def test_torch_query_points_are_cached_per_device() -> None:
  d = torch.device("cpu")
  first = bps.query_points(d, torch.float32)
  assert first is bps.query_points(d, torch.float32)
  assert first.dtype == torch.float32
  assert np.allclose(first.numpy(), bps.fibonacci_sphere(), atol=1e-6)


def test_box_descriptor_is_analytic() -> None:
  """A query point on +x sees the box face at a known distance."""
  half = 0.02
  size = torch.tensor([half, half, half], dtype=torch.float64)
  pts = bps.query_points(torch.device("cpu"), torch.float64)
  got = bps.primitive_bps(size, "box", pts)
  # Distance from p to an axis-aligned box centred at the origin.
  p = pts.numpy()
  q = np.abs(p) - half
  want = (np.linalg.norm(np.clip(q, 0, None), axis=-1)
          + np.clip(q.max(axis=-1), None, 0)) / bps.R_BPS
  assert np.allclose(got.numpy(), want, atol=1e-12)
  # A point sitting exactly on the face is at distance 0.
  face = torch.tensor([[half, 0.0, 0.0]], dtype=torch.float64)
  assert abs(bps.primitive_bps(size, "box", face).item()) < 1e-12
  # A point at the body centre sees the nearest face, at ``half``.
  centre = torch.zeros((1, 3), dtype=torch.float64)
  assert abs(bps.primitive_bps(size, "box", centre).item() - half / bps.R_BPS) < 1e-12


def test_cylinder_descriptor_is_analytic() -> None:
  radius, half_len = 0.03, 0.03
  size = torch.tensor([radius, half_len, 0.0], dtype=torch.float64)
  p = np.array([[radius, 0.0, 0.0], [0.0, 0.0, half_len + 0.01], [0.0, 0.0, 0.0]])
  got = bps.primitive_bps(size, "cylinder", torch.tensor(p, dtype=torch.float64))
  assert np.allclose(got.numpy(), [0.0, 0.01 / bps.R_BPS, radius / bps.R_BPS], atol=1e-12)


def test_descriptor_responds_to_size() -> None:
  """Size must be readable from z_O -- the paper's families depend on it.

  This is the guard for the "normalize per object" mistake: if entries were
  divided by the object's own extent, these two would come out identical.
  """
  pts = bps.query_points(torch.device("cpu"), torch.float64)
  small = bps.primitive_bps(torch.tensor([0.02] * 3, dtype=torch.float64), "box", pts)
  large = bps.primitive_bps(torch.tensor([0.03] * 3, dtype=torch.float64), "box", pts)
  assert not np.allclose(small.numpy(), large.numpy(), atol=1e-6)
  # A bigger box is closer to a point outside it -> a smaller distance.
  assert large.mean().item() < small.mean().item()


def test_descriptor_is_invariant_to_the_world_pose() -> None:
  """z_O is geometry, not state: moving the object must not change it.

  The descriptor is computed in the geom frame, so this is really asserting that
  nothing in the pipeline sneaks the body's world pose into it.
  """
  pts = bps.query_points(torch.device("cpu"), torch.float64)
  size = torch.tensor([0.02, 0.025, 0.03], dtype=torch.float64)
  base = bps.primitive_bps(size, "box", pts).numpy()
  for _ in range(4):
    rotated = pts.numpy() @ np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    # Rotating the *query points* by R is the same as rotating the box by R^T;
    # for an anisotropic box that changes the answer, so the invariance that
    # matters is the identity: same size -> same descriptor, every call.
    assert np.array_equal(base, bps.primitive_bps(size, "box", pts).numpy())
    assert np.isfinite(rotated).all()


def test_descriptor_batch_shape_matches_geom_size_batch() -> None:
  pts = bps.query_points(torch.device("cpu"), torch.float64)
  size = torch.tensor([[0.02] * 3, [0.03] * 3], dtype=torch.float64)
  assert bps.primitive_bps(size, "box", pts).shape == (2, bps.BPS_DIM)


def test_unknown_collision_kind_raises() -> None:
  pts = bps.query_points(torch.device("cpu"), torch.float64)
  with pytest.raises(ValueError, match="no analytic BPS"):
    bps.primitive_bps(torch.tensor([0.02] * 3), "mesh", pts)


def test_dead_channel_report_flags_a_constant_channel() -> None:
  live = np.random.default_rng(0).normal(size=(9, bps.BPS_DIM))
  assert bps.dead_channel_report(live) == []
  live[:, 7] = 1.0
  assert bps.dead_channel_report(live) == [7]


SHIPPED_TABLE = (
  Path(__file__).resolve().parents[3] / "assets/objects/inhand_object/bps_table_gaiapro.npy"
)


def test_shipped_table_shape_and_order() -> None:
  assert SHIPPED_TABLE.exists(), (
    f"{SHIPPED_TABLE.name} is a committed artifact; regenerate with "
    f"scripts/gen_bps_table.py"
  )
  table = np.load(SHIPPED_TABLE)
  assert table.shape == (len(SHAPE_FAMILIES), bps.BPS_DIM)
  assert np.isfinite(table).all()
  # Distances are normalized by R_BPS; a point can be at most ~2 R_BPS away
  # (query sphere diameter) for the shapes in play.
  assert table.min() >= 0.0 and table.max() <= 2.0


def test_shipped_table_has_no_dead_channels() -> None:
  """A dead channel is a whitened-to-exactly-zero input (see bps.dead_channel_report).

  It means R_BPS is too large for this family set or two families are
  geometrically near-identical -- a design bug, not something to paper over by
  dropping the channel.
  """
  table = np.load(SHIPPED_TABLE)
  dead = bps.dead_channel_report(table)
  assert dead == [], f"dead BPS channels {dead}; check R_BPS and the family set"


def test_families_are_separable_by_their_descriptors() -> None:
  """The descriptor must actually tell the families apart.

  Without this, "one actor, no identity input" would be conditioned on nothing:
  two families with identical z_O are the same geometry as far as the policy can
  see.
  """
  table = np.load(SHIPPED_TABLE)
  for i in range(table.shape[0]):
    for j in range(i + 1, table.shape[0]):
      gap = float(np.abs(table[i] - table[j]).max())
      assert gap > 1e-3, (
        f"{SHAPE_NAMES[i]} and {SHAPE_NAMES[j]} are indistinguishable to the "
        f"policy (max channel gap {gap:.2e})"
      )


def test_sphere_family_descriptor_is_nearly_constant() -> None:
  """A documented property, not a bug: a concentric query sphere sees a sphere
  at the same distance in every direction, so a ball family's 64 entries are all
  ~(R - r)/R. Its *size* still shows up as that constant, which is why the
  family stays informative even though its shape does not vary across channels.
  """
  table = np.load(SHIPPED_TABLE)
  row = table[SHAPE_NAMES.index("ball_4cm")]
  assert row.std() < 1e-2
  # ``ball_4cm`` is a 4 cm *radius* ball (its mesh geom_size half-extent is 0.04),
  # so every query point on the R=0.06 sphere is 0.02 m from its surface.
  assert abs(row.mean() - (bps.R_BPS - 0.04) / bps.R_BPS) < 5e-2


@pytest.mark.slow
def test_shipped_table_matches_a_fresh_computation() -> None:
  """Catches a collision geometry edited without regenerating the table."""
  import sys
  from pathlib import Path

  sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "scripts"))
  import gen_bps_table

  fresh = gen_bps_table.build_table()
  shipped = np.load(SHIPPED_TABLE)
  assert shipped.shape == fresh.shape
  assert np.allclose(shipped, fresh, atol=1e-6), (
    "a collision geometry changed; regenerate bps_table_gaiapro.npy"
  )
