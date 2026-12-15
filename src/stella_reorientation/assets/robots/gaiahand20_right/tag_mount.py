# SPDX-License-Identifier: Apache-2.0
"""Optional 12.14 tag stand and passive wrist mounting for the Gaia20 right hand."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco

BASE_NAME = "right_tag_base"
MOUNT_JOINTS = ("mount_tilt_x", "mount_tilt_y")
MESH_FILE = Path(__file__).with_name("mount") / "visual_tag_base_1214.stl"
# Fit the four hole centres on the 20 x 60 mm pattern. The flange normal in
# CAD is (cos(15 deg), 0, -sin(15 deg)), 85 mm from the CAD origin.
BOLT_CENTER = (-0.0025549, 0.0004286, 0.0)
MESH_POS = (*BOLT_CENTER[:2], -0.085)
MESH_QUAT = (0.0, math.cos(math.radians(37.5)), 0.0, math.sin(math.radians(37.5)))


@dataclass(frozen=True)
class Mount:
  """Trial compliance, not measured values. Gap is full travel per axis."""

  gap_deg: float
  stiffness: float = 90.0  # N m / rad
  damping: float = 0.25  # N m s / rad

  def __post_init__(self):
    if any(
      not math.isfinite(v) or v < 0
      for v in (self.gap_deg, self.stiffness, self.damping)
    ):
      raise ValueError(
        "Mount gap, stiffness and damping must be finite and nonnegative"
      )

  def wrap(self, make_spec: Callable[[], mujoco.MjSpec], dt: float) -> mujoco.MjSpec:
    """Use the fixed stand as mjlab's mocap root. Only the palm can tip."""
    hand = make_spec()
    palm = hand.body("right_palm_link")
    if self.gap_deg > 0:
      limit = math.radians(self.gap_deg) / 2
      for name, axis in zip(MOUNT_JOINTS, ((1, 0, 0), (0, 1, 0)), strict=True):
        palm.add_joint(
          name=name,
          type=mujoco.mjtJoint.mjJNT_HINGE,
          pos=BOLT_CENTER,
          axis=axis,
          armature=0.0,
          damping=self.damping,
          stiffness=self.stiffness,
          frictionloss=0.0,
          limited=True,
          range=(-limit, limit),
          solref_limit=(2 * dt, 1.0),
          solimp_limit=(0.99, 0.99, 0.001, 0.5, 2.0),
        )
    spec = mujoco.MjSpec()
    base = spec.worldbody.add_body(name=BASE_NAME, mocap=True)
    spec.attach(child=hand, prefix="", frame=base.add_frame())
    spec.assets = {**spec.assets, MESH_FILE.name: MESH_FILE.read_bytes()}
    spec.add_mesh(name=BASE_NAME, file=MESH_FILE.name, scale=(0.001,) * 3)
    # A single convex hull of this concave stand would block the hand.
    # The anchored stand is visual only. The original hand contacts are intact.
    base.add_geom(
      name="stand_visual",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=BASE_NAME,
      pos=MESH_POS,
      quat=MESH_QUAT,
      rgba=(0.32, 0.47, 0.61, 1.0),
      group=1,
      contype=0,
      conaffinity=0,
      mass=0.0,
    )
    return spec
