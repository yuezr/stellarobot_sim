# SPDX-License-Identifier: Apache-2.0
"""Gaia20 V2. Bounded penalties for outward passage through the thumb-index gap."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from .rewards import _thumb_index_section

# Selected on seed 41 shadow rollouts for comparable simultaneous activity
# on held cubes. Dimensionless score floors, not measured physical limits.
SCORE_FLOORS = (0.10, 0.60)


def shape_scores(values):
  """Ignore weak indications during normal transfers. Preserve the peak cost."""
  return tuple(
    (value - floor).clamp_min(0) / (1 - floor)
    for value, floor in zip(values, SCORE_FLOORS, strict=True)
  )


def projected_radius(axis_w, cube_quat_w, half_extents):
  """Support function for the simulated oriented box, in metres."""
  return (quat_apply_inverse(cube_quat_w, axis_w).abs() * half_extents).sum(-1)


def exit_geometry(
  palm_q, velocity, thumb, index, base, cube_q, half_extents, lookahead
):
  """Signed centre clearance and finite opening at the cube's current depth.

  The outward normal lies in the palm YZ plane. Near coincident fingers,
  blend toward +Y to avoid unstable normals when fingertips swap order.
  """
  span = index - thumb
  dy, dz = span[:, 1], span[:, 2]
  slope = (dy * dz / (dz.square() + 0.015**2)).clamp(-1.0, 1.0)
  ny = torch.rsqrt(1.0 + slope.square())
  normal = torch.stack((torch.zeros_like(ny), ny, -slope * ny), dim=-1)
  normal_w = quat_apply(palm_q, normal)
  speed = (velocity * normal).sum(-1)

  # Closest point on the finite opening after removing normal displacement.
  def planar(x):
    return x - normal * (x * normal).sum(-1, keepdim=True)

  tangent = planar(span)
  t = -(planar(thumb) * tangent).sum(-1) / tangent.square().sum(-1).clamp_min(1e-9)
  nearest = torch.lerp(thumb, index, t.clamp(0, 1)[:, None])
  distance = (nearest * normal).sum(-1)
  # A curled finger can reach across the palm. Require approach to the
  # proximal edge as well, so a complete grasp does not become an exit.
  lip = (base * normal).sum(-1)
  offset = planar(nearest)
  miss = torch.linalg.vector_norm(offset, dim=1)
  lateral_w = quat_apply(palm_q, offset / miss.clamp_min(1e-7)[:, None])
  reach = projected_radius(lateral_w, cube_q, half_extents)
  radius = projected_radius(normal_w, cube_q, half_extents)
  overlap = ((reach - miss + 0.004) / 0.012).clamp(0, 1)
  overlap = torch.where(miss < 1e-6, 1.0, overlap)
  # Cap velocity extrapolation at 35 mm and fade after the trailing face exits.
  lead = (speed.relu() * lookahead).clamp_max(0.035)
  approaching = ((radius + lead - torch.maximum(distance, lip)) / 0.020).clamp(0, 1)
  passing = ((distance + radius) / 0.015).clamp(0, 1)
  return normal_w, speed, overlap * approaching * passing


def exit_penalties(speed, exposure, mass, normal_w, forces, physics_dt):
  """Resolve impulses on the cube before summing across fingers or time.

  forces is [world, palm/finger, physics substep, world XYZ] in newtons.
  Outward squeezing cannot substitute for a balancing inward impulse.
  """
  impulse = (forces * normal_w[:, None, None, :]).sum(-1) * physics_dt
  inward = (-impulse).relu().sum((1, 2))
  outward = impulse.relu().sum((1, 2))
  required = torch.maximum(mass * speed.relu(), outward)
  deficit = (1.0 - inward / required.clamp_min(1e-6)).clamp(0, 1)
  fast = ((speed - 0.10) / 0.30).clamp(0, 1).square()
  leaving = ((speed - 0.04) / 0.14).clamp(0, 1)
  return exposure * fast, exposure * leaving * deficit


def _scores(env, robot_cfg, object_cfg, lookahead):
  # Both reward terms refer to the same pre-reset state and force samples.
  tick = (env.common_step_counter, lookahead)
  cache = getattr(env, "_gaia20_exit_scores", None)
  if cache is not None and cache[0] == tick:
    return cache[1]
  obj = env.scene[object_cfg.name]
  geom = obj.indexing.geom_ids[object_cfg.geom_ids].long()
  body = obj.indexing.body_ids[object_cfg.body_ids].long()
  half = env.sim.model.geom_size[:, geom].reshape(-1, 3)
  mass = env.sim.model.body_mass[:, body].reshape(-1)
  normal, speed, exposure = exit_geometry(
    *_thumb_index_section(env, robot_cfg, object_cfg),
    obj.data.root_link_quat_w,
    half,
    lookahead,
  )
  # MuJoCo netforce for primary=hand and secondary=cube is the world-frame
  # force applied to the cube. Retain every physics substep since the action.
  palm = env.scene["palm_object_contact"].data.force_history
  hand = env.scene["finger_cube_impulse"].data.force_history
  if palm is None or hand is None or hand.shape[1:3] != (5, env.cfg.decimation):
    raise RuntimeError("Expected five finger forces over one complete control period")
  forces = torch.cat((palm, hand), dim=1)
  values = shape_scores(
    exit_penalties(speed, exposure, mass, normal, forces, env.physics_dt)
  )
  env._gaia20_exit_scores = (tick, values)
  if hasattr(env, "_gaia20_exit_audit"):
    env._gaia20_exit_audit.capture(env, robot_cfg, forces, values)
  return values


def outward_speed(env, robot_cfg, object_cfg, lookahead):
  return _scores(env, robot_cfg, object_cfg, lookahead)[0]


def support_loss(env, robot_cfg, object_cfg, lookahead):
  return _scores(env, robot_cfg, object_cfg, lookahead)[1]
