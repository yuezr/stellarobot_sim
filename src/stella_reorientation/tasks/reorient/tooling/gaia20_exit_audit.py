# SPDX-License-Identifier: Apache-2.0
"""Compare V1/V2 penalties on identical pre-reset states, without training."""

import numpy as np
import torch

from ..mdp import rewards


class ExitAudit:
  def __init__(self, env):
    self.scores = torch.empty(
      (env.max_episode_length, env.num_envs, 4), device=env.device
    )
    self.errors = torch.zeros((env.max_episode_length, 3), device=env.device)
    self.adr = env.scene["object"].indexing.free_joint_v_adr[:3].long()
    self.prev = env.sim.data.qvel[:, self.adr].clone()
    self.tick = 0

  def capture(self, env, robot_cfg, forces, values):
    # Called by the reward term before automatic resets clear force history.
    old = (
      rewards.thumb_index_outward_speed(env, robot_cfg),
      rewards.thumb_index_support_loss(env, robot_cfg),
    )
    self.scores[self.tick] = torch.stack((*old, *values), dim=1)
    self.contact = forces.sum((1, 2)) * env.physics_dt

  def finish_step(self, env, live):
    # Level play: 100 g free cube, no external disturbance. Compare the net
    # hand impulse with the momentum increment after subtracting gravity.
    vel = env.sim.data.qvel[:, self.adr]
    expected = (vel - self.prev) * 0.1
    expected[:, 2] += 0.1 * 9.81 * env.step_dt
    residual = torch.stack(
      (expected - self.contact, expected + self.contact, expected), dim=1
    )
    self.errors[self.tick] = (
      residual.masked_fill(~live[:, None, None], 0).square().sum((0, 2))
    )
    self.prev.copy_(vel)
    self.tick += 1

  def summary(self, drops, dt, path):
    scores = self.scores.cpu().numpy()
    errors = self.errors.sum(0).cpu().numpy()
    steady = self.errors[10:].sum(0).cpu().numpy()
    if (
      self.tick != scores.shape[0]
      or not np.isfinite(scores).all()
      or not np.isfinite(errors).all()
    ):
      raise RuntimeError("Invalid V2 diagnostics")
    if (scores < 0).any() or (scores > 1.00001).any():
      raise RuntimeError("Unbounded escape penalty")
    t = np.arange(1, len(scores) + 1)[:, None]
    live = (drops == 0) | (t <= drops)
    late = drops > round(2 / dt)
    recent = live & ((drops - t) * dt <= 1) & (drops > 0)
    before = recent & ((drops - t) * dt >= 0.55)
    result = dict(
      impulse_relative_rms=float(np.sqrt(errors[0] / max(errors[2], 1e-12))),
      steady_relative_rms=float(np.sqrt(steady[0] / max(steady[2], 1e-12))),
      reversed_relative_rms=float(np.sqrt(errors[1] / max(errors[2], 1e-12))),
      late_drops=int(late.sum()),
      no_drop=int((drops == 0).sum()),
    )
    for label, pair in (("old", scores[:, :, :2]), ("new", scores[:, :, 2:])):
      both = (pair > 0).all(-1) & live
      cost = pair[..., 0] * 3 + pair[..., 1] * 6
      result[label] = dict(
        mean_cost_per_s=float(cost[live].mean()),
        joint_active_step_fraction=float(both.sum() / live.sum()),
        late_flagged=int(((recent & both).any(0) & late).sum()),
        late_flagged_055_to_1s=int(((before & both).any(0) & late).sum()),
        no_drop_flagged=int((both.any(0) & (drops == 0)).sum()),
        no_drop_active_step_fraction=float(both[:, drops == 0].mean())
        if (drops == 0).any()
        else None,
      )
    np.savez_compressed(
      path.with_suffix(".scores.npz"), scores=scores, drop_step=drops, dt=dt
    )
    return result
