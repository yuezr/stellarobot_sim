# SPDX-License-Identifier: Apache-2.0
"""Frozen-policy actor observation study for the level-mounted Gaia20 task.

No training hooks, hardware interfaces, state writes, or changes to critic data.
Only first episodes are scored. Dead worlds are ignored after their first reset.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from .gaia20_backlash import ORIGINAL_JOINTS

TIMING = Path("logs/gaia20_real_review_20261218/timing_segments.npz")
SAMPLES = TIMING.parent / "Gaia20_5580/policy_samples.npz"


def configure_study(cfg, case, metadata):
  if cfg.agent.clip_actions is not None:
    raise ValueError("Study assumes unmodified actor outputs in the manager")
  for term in ("cube_pos_in_tag", "cube_ori_error"):
    cfg.env.observations["policy"].terms[term].params["injection_prob"] = 0.0
  action = cfg.env.actions["joint_pos"]
  deploy = case.startswith("deploy") or case in ("simnorm65", "raw65")
  if deploy:
    action.ema_alpha = int(case[-2:]) / 100
    action.warmup_time_s = 0.30
  metadata.update(
    feedback_case=case,
    echo=deploy or case in ("echo", "both"),
    vision=deploy or case in ("vision", "both"),
    clipped_history=deploy and case != "raw65",
    deployment_normalization=deploy and case != "simnorm65",
    action_scale=float(action.action_scale),
    ema=float(action.ema_alpha),
    warmup_s=action.warmup_time_s,
    injection=0.0,
  )


def digest(*tensors):
  h = hashlib.sha256()
  for tensor in tensors:
    h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
  return h.hexdigest()


def pair_goals(command, steps, seed):
  """Keep the reset goal. Assign later independent SO(3) goals by world and success number."""
  dev = command.goal_quat_w.device
  n = command.goal_quat_w.shape[0]
  delay = max(1, int(command.cfg.goal_switch_delay))
  generator = torch.Generator(device=dev).manual_seed(int(seed) + 19001)
  # A normalized isotropic Gaussian gives a uniform unit quaternion.
  bank = torch.randn(n, steps // delay + 2, 4, generator=generator, device=dev)
  bank = torch.nn.functional.normalize(bank, dim=-1)
  counter = torch.zeros(n, device=dev, dtype=torch.long)

  def advance(ids):
    # A dead world can restart arbitrarily often. Live worlds cannot wrap.
    command.goal_quat_w[ids] = bank[ids, counter[ids] % bank.shape[1]]
    counter[ids] += 1

  # This command belongs only to this evaluation. Reset worlds are never scored.
  command._sample_goal_in_world = advance
  return digest(command.goal_quat_w, bank)


def echo_angles(cmd, lo, hi):
  """Reconstruct the normalized 20-angle vector from 16 processed targets."""
  if cmd.shape[-1] != 16:
    raise ValueError("Expected 16 active joint targets")
  pieces = [cmd[..., :4]]
  for j in range(4, 16, 3):
    x = cmd[..., j + 2 : j + 3]
    # Same passive-joint polynomial as the deployment hand driver.
    y = (
      ((0.04765188 * x - 0.10241536) * x + 0.34859814) * x + 0.16688277
    ) * x + 0.00056309
    pieces.extend((cmd[..., j : j + 3], y))
  angles = torch.cat(pieces, dim=-1)
  return ((angles - (lo + hi) / 2) / ((hi - lo) / 2 + 1e-6)).clamp(-1.0, 1.0)


def recorded_limits(path, home, lo, hi, scale):
  """Use recorded active soft limits for actor normalization only.

  Only eight channels differ. Check that the target ranges attainable with
  either clamp are identical, so no changes to the physics are necessary.
  """
  with np.load(path, allow_pickle=False) as data:
    active = data["ids"].tolist()
    if active != [i for i in range(20) if i not in (7, 11, 15, 19)]:
      raise ValueError("Unexpected order in the deployment sample file")
    base = home.new_tensor(data["home"])
    torch.testing.assert_close(home, base.expand_as(home), rtol=0, atol=1e-6)
    lower, upper = lo.clone(), hi.clone()
    lower[:, active] = home.new_tensor(data["low"])
    upper[:, active] = home.new_tensor(data["high"])
    for end in [home - scale, home + scale]:
      original = end.clamp(lo[:, active], hi[:, active])
      recorded = end.clamp(lower[:, active], upper[:, active])
      torch.testing.assert_close(original, recorded, rtol=0, atol=1e-6)
    return lower, upper


def push_three(previous, value):
  if previous is None:
    return value.repeat(1, 3)
  return torch.cat((previous[:, value.shape[1] :], value), dim=-1)


def timing_windows(path, *, steps, n, seed):
  """Sample entire contiguous visible windows. Never join different sessions."""
  with np.load(path, allow_pickle=False) as data:
    seg, run = data["segment"], data["run"]
    valid = (data["phase"] == "visible") & (data["split"] == "dev")
    offsets = []
    for k in np.unique(seg[valid]):
      ii = np.flatnonzero((seg == k) & valid)
      if ii.size < steps:
        continue
      if not (
        np.all(np.diff(ii) == 1)
        and np.all(np.diff(data["step"][ii]) == 1)
        and np.all(run[ii] == run[ii[0]])
      ):
        raise ValueError("Non-contiguous timing segment")
      offsets.append(ii[: ii.size - steps + 1])
    if not offsets:
      raise ValueError("No complete visible timing window")
    starts = np.concatenate(offsets)
    pick = np.random.default_rng(seed + 19002).choice(starts, n)
    index = np.arange(steps)[:, None] + pick[None, :]
    channels = ("position", "orientation")
    ages = np.stack([data[c + "_age_ms"] for c in channels], axis=1)[index].astype(
      np.float32
    )
    frames = np.stack([data[c + "_frame"] for c in channels], axis=1)[index]
    repeat = np.zeros_like(ages, dtype=bool)
    repeat[1:] = frames[1:] == frames[:-1]
    if not np.isfinite(ages).all() or ages.min() < 0 or ages.max() > 200:
      raise ValueError("Unexpected frame age")
    runs, counts = np.unique(run[pick], return_counts=True)
    info = dict(
      source=str(path),
      source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
      source_runs=dict(zip(runs.tolist(), counts.tolist(), strict=True)),
      unique_starts=int(np.unique(pick).size),
      available_starts=len(starts),
      age_ms_p50_p95=np.percentile(ages, [50, 95], axis=(0, 1)).tolist(),
      repeated_fraction=repeat.mean(axis=(0, 1)).tolist(),
      trace_sha256=digest(torch.from_numpy(ages), torch.from_numpy(repeat)),
    )
    return ages, repeat, info


def delayed_pose(history, age_ticks, repeated, previous):
  """Interpolate position and quaternion separately at the sampled frame ages."""
  ids = torch.arange(history.shape[0], device=history.device)
  k = age_ticks.long().clamp(0, history.shape[1] - 1)
  next_k = (k + 1).clamp_max(history.shape[1] - 1)
  fraction = (age_ticks - k).clamp(0.0, 1.0)
  pos = torch.lerp(
    history[ids, k[:, 0], :3], history[ids, next_k[:, 0], :3], fraction[:, :1]
  )
  a, b = history[ids, k[:, 1], 3:], history[ids, next_k[:, 1], 3:]
  b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
  q = torch.nn.functional.normalize(torch.lerp(a, b, fraction[:, 1:]), dim=-1)
  if previous is not None:
    pos = torch.where(repeated[:, :1], previous[0], pos)
    q = torch.where(repeated[:, 1:], previous[1], q)
  return pos, q


class VisionReplay:
  def __init__(self, raw, meta, path):
    self.command = raw.command_manager.get_term("reorient_command")
    self.obj = raw.scene["object"]
    ages, repeat, meta["timing"] = timing_windows(
      path, steps=raw.max_episode_length, n=raw.num_envs, seed=meta["seed"]
    )
    dev = self.command.goal_quat_w.device
    self.ages = torch.as_tensor(ages, device=dev) / (1000 * raw.step_dt)
    self.repeat = torch.as_tensor(repeat, device=dev)
    self.buffer = self.previous = self.pos = self.ori = None

  def apply(self, x, step):
    from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul

    from ..mdp.observations import _palm_pose_to_tag_pose

    cmd = self.command
    pose = cmd.robot.data.body_link_pose_w[:, cmd.palm_body_id]
    _, tag = _palm_pose_to_tag_pose(pose[:, :3], pose[:, 3:7])
    inv = quat_inv(tag)
    cube = quat_mul(inv, self.obj.data.root_link_quat_w)
    # Delay the measured cube, never the controller's current goal.
    goal = quat_mul(inv, cmd.goal_quat_w)
    current = torch.cat((x[:, 114:117], cube), dim=-1).unsqueeze(1)
    if self.buffer is None:
      self.buffer = current.repeat(1, 5, 1)
    else:
      self.buffer = torch.cat((current, self.buffer[:, :-1]), dim=1)
    self.previous = delayed_pose(
      self.buffer, self.ages[step], self.repeat[step], self.previous
    )
    pos, q = self.previous
    err = matrix_from_quat(quat_mul(q, quat_inv(goal))).flatten(1)[:, 3:]
    self.pos = push_three(self.pos, pos)
    self.ori = push_three(self.ori, err)
    if step == 0:
      torch.testing.assert_close(err, x[:, 129:135], atol=2e-5, rtol=0)
    x[:, 108:117] = self.pos
    x[:, 117:135] = self.ori


class FeedbackStudy:
  def __init__(self, raw, meta):
    self.raw, self.meta = raw, meta
    self.action = raw.action_manager.get_term("joint_pos")
    self.command = raw.command_manager.get_term("reorient_command")
    self.robot = raw.scene["robot"]
    self.home = self.action._default_joint_pos
    self.dev = self.home.device
    self.n, self.steps = raw.num_envs, raw.max_episode_length
    if raw.step_dt != 0.05 or self.home.shape != (self.n, 16):
      raise ValueError("Expected Gaia20 at 20 Hz")
    ids = [self.robot.joint_names.index(j) for j in ORIGINAL_JOINTS]
    active = [idx for i, idx in enumerate(ids) if i not in (7, 11, 15, 19)]
    if self.action.target_ids.tolist() != active:
      raise ValueError("Unexpected active joint order")
    limits = self.robot.data.soft_joint_pos_limits[:, ids]
    self.lo, self.hi = limits.unbind(dim=-1)
    if meta["deployment_normalization"]:
      self.lo, self.hi = recorded_limits(
        SAMPLES, self.home, self.lo, self.hi, meta["action_scale"]
      )
      meta["samples_sha256"] = hashlib.sha256(SAMPLES.read_bytes()).hexdigest()
    meta["normalization_low"] = self.lo[0].tolist()
    meta["normalization_high"] = self.hi[0].tolist()
    data = raw.sim.data
    meta["initial_state_sha256"] = digest(
      data.qpos,
      data.qvel,
      data.mocap_pos,
      data.mocap_quat,
      self.command.goal_quat_w,
      raw.sim.model.geom_solref,
      raw.sim.model.geom_solimp,
    )
    meta["paired_goal_sha256"] = pair_goals(self.command, self.steps, meta["seed"])
    self.previous = self.home.clone()
    self.deltas = torch.zeros((self.steps, self.n), device=self.dev)
    self.qerr = torch.zeros_like(self.deltas)
    self.use_echo = meta["echo"]
    self.clip_history = meta["clipped_history"]
    self.vision = VisionReplay(raw, meta, TIMING) if meta["vision"] else None

  def prepare(self, obs, step):
    # Clone the actor tensor only. The critic and simulation always use truth.
    x = obs["policy"].clone()
    if self.use_echo:
      cmd = self.action.processed_action if step else self.home
      joint = echo_angles(cmd, self.lo, self.hi)
      self.echo_buffer = push_three(getattr(self, "echo_buffer", None), joint)
      x[:, :60] = self.echo_buffer
      x[:, 60:108] = 0
    if self.clip_history:
      x[:, 135:183].clamp_(-1.0, 1.0)
    if self.vision is not None:
      self.vision.apply(x, step)
    self.current_error = x[:, 92:108].abs().mean(-1)
    obs["policy"] = x

  def measure(self, live, done, step):
    # Exclude post-reset states and the startup hold in all conditions.
    target = self.action.processed_action
    ok = live & ~done.bool() & (step > 10)
    delta = torch.rad2deg((target[:, :7] - self.previous[:, :7]).abs().amax(-1))
    self.deltas[step - 1] = torch.where(ok, delta, float("nan"))
    self.qerr[step - 1] = torch.where(ok, self.current_error, float("nan"))
    self.previous.copy_(target)

  def summary(self):
    a = self.deltas.cpu().numpy()
    v = a[np.isfinite(a)]
    return dict(
      ticks=len(v),
      target_max7_deg_p50_p95_p99_max=np.percentile(v, [50, 95, 99, 100]).tolist(),
      fraction_over20deg=float((v > 20).mean()),
      input_mean_abs_qerr=float(np.nanmean(self.qerr.cpu().numpy())),
    )
