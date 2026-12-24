# SPDX-License-Identifier: Apache-2.0
"""First-episode metrics shared by checkpoint validation and Gaia20 play."""

import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from mjlab.scripts.play import PlayConfig

from stella_reorientation.assets.robots.gaiahand20_right.tag_mount import MOUNT_JOINTS
from stella_reorientation.tasks.reorient.tooling.gaia20_backlash import (
  ROOT_AXES,
  gap_widths_deg,
)
from stella_reorientation.utils.play_runner import run_play_with_cfg


class MountMonitor:
  """Sample live episodes at policy ticks. Separate static tilt from motion."""

  def __init__(self, robot, device, gap):
    self.robot = robot
    self.ids = torch.tensor(
      [robot.joint_names.index(name) for name in MOUNT_JOINTS], device=device
    )
    self.half = gap / 2
    self.peak = torch.zeros(2, device=device)
    self.total = torch.zeros_like(self.peak)
    self.speed_sq = torch.zeros_like(self.peak)
    self.at_limit = torch.zeros_like(self.peak)
    self.samples = torch.zeros((), device=device, dtype=torch.int64)

  def update(self, live, time_s):
    pos = torch.rad2deg(self.robot.data.joint_pos[:, self.ids])
    vel = torch.rad2deg(self.robot.data.joint_vel[:, self.ids])
    valid = live[:, None]
    self.peak = torch.maximum(self.peak, pos.abs().masked_fill(~valid, 0).amax(dim=0))
    if time_s > 1.0:
      self.samples += live.sum()
      self.total += pos.masked_fill(~valid, 0).sum(dim=0)
      self.speed_sq += vel.square().masked_fill(~valid, 0).sum(dim=0)
      self.at_limit += ((pos.abs() >= 0.95 * self.half) & valid).sum(dim=0)
    return torch.isfinite(pos).all() & torch.isfinite(vel).all()

  def result(self):
    n = self.samples.clamp_min(1)
    return {
      "samples_after_1s": self.samples.item(),
      **{
        name: {
          "peak_abs_deg": self.peak[i].item(),
          "mean_deg_after_1s": (self.total[i] / n).item(),
          "rms_deg_s_after_1s": (self.speed_sq[i] / n).sqrt().item(),
          "fraction_at_95pct_limit_after_1s": (self.at_limit[i] / n).item(),
        }
        for i, name in enumerate(MOUNT_JOINTS)
      },
    }


class EpisodeMonitor:
  """Replace only the GUI. A reset must never give a failed trial another chance."""

  def __init__(self, env, policy, device, result_path, metadata):
    self.env = env
    self.policy = policy
    self.device = device
    self.result_path = result_path
    self.metadata = metadata
    gap = metadata.get("backlash_deg")
    self.label = (
      "baseline" if gap is None else f"{metadata['backlash_model']} gap={gap:g}deg"
    )
    if "mount_gap_deg" in metadata:
      self.label += f" mount={mount_label(metadata['mount_gap_deg'])}"
    if "feedback_case" in metadata:
      self.label = metadata["feedback_case"]

  def sync(self):
    if self.device.type == "cuda":
      torch.cuda.synchronize(self.device)

  @torch.inference_mode()
  def run(self):
    raw = self.env.unwrapped
    command = raw.command_manager.get_term("reorient_command")
    n = raw.num_envs
    obs = self.env.get_observations()
    if (
      obs["policy"].shape != (n, 183)
      or obs["critic"].shape != (n, 389)
      or self.env.num_actions != 16
    ):
      raise RuntimeError("Expected Gaia20 policy/critic/action dimensions 183/389/16")
    dt = raw.step_dt
    steps = raw.max_episode_length
    actor_input = None
    if "feedback_case" in self.metadata:
      from .gaia20_feedback_eval import FeedbackStudy

      actor_input = FeedbackStudy(raw, self.metadata)
      actor_input.prepare(obs, 0)
    initial_hash = hashlib.sha256(obs["policy"].cpu().numpy().tobytes()).hexdigest()
    if (
      obs["policy"].device != self.device
      or next(self.policy.parameters()).device != self.device
    ):
      raise RuntimeError("Policy and simulation must run on the requested device")
    if set(raw.termination_manager.active_terms) != {"time_out", "cage_drop"}:
      raise RuntimeError("Unexpected termination terms")
    cutoff = {round(t / dt) for t in (12, 14, 30, 50) if t < steps * dt}
    cutoff.add(steps)
    live = torch.ones(n, dtype=torch.bool, device=self.device)
    goals = torch.zeros(n, dtype=torch.long, device=self.device)
    first = torch.zeros_like(goals)
    dropped = torch.zeros_like(goals)
    risk_terms = ("thumb_index_outward_speed", "thumb_index_support_loss")
    terms = raw.reward_manager.active_terms
    monitor_risk = all(key in terms for key in risk_terms)
    if monitor_risk:
      fast, weak = (terms.index(key) for key in risk_terms)
      last_risk = torch.zeros_like(goals)
      risk_ticks = torch.zeros_like(goals)
      live_ticks = torch.zeros_like(goals)
    finite = torch.ones((), dtype=torch.bool, device=self.device)
    widths = self.metadata.get("finger_gap_deg")
    mount_gap = self.metadata.get("mount_gap_deg")
    mount_monitor = (
      MountMonitor(raw.scene["robot"], self.device, mount_gap) if mount_gap else None
    )
    measure_play = bool(widths and self.metadata["backlash_deg"] > 0)
    audit = None
    center = 0.0
    if measure_play:
      robot = raw.scene["robot"]
      names = [f"play_{finger}_{axis}" for finger in widths for axis in ROOT_AXES]
      ids = [robot.joint_names.index(name) for name in names]
      play_ids = torch.tensor(ids, device=self.device)
      half = (
        torch.tensor(list(widths.values()), device=self.device).repeat_interleave(
          len(ROOT_AXES)
        )
        * 0.5
      )
      peak = torch.zeros_like(half)
      above = torch.zeros_like(half)
      if self.metadata["backlash_model"] == "passive_v2":
        from ..mdp.gaia20_exit import SCORE_FLOORS
        from .gaia20_backlash import PASSIVE_DRAG
        from .gaia20_exit_audit import ExitAudit

        audit = raw._gaia20_exit_audit = ExitAudit(raw)
        joints = robot.indexing.joint_ids[play_ids].long()
        stops = torch.rad2deg(raw.sim.model.jnt_range[:, joints])
        torch.testing.assert_close(
          stops.diff(dim=2).squeeze(-1), (2 * half).expand(n, -1)
        )
        center = stops.mean(-1)
        self.metadata.update(
          passive_damping=PASSIVE_DRAG,
          score_floors=SCORE_FLOORS,
          stop_bias_max_deg=center.abs().amax(0).tolist(),
          stop_sha256=hashlib.sha256(stops.cpu().numpy().tobytes()).hexdigest(),
        )
      samples = torch.zeros((), dtype=torch.long, device=self.device)
    windows = []
    frames = []
    if self.metadata.get("record_first_world"):
      # Capture the first world, without selecting a favourable episode.
      sim = raw.sim.data

      def record():
        frames.append(
          torch.cat(
            (
              sim.qpos[0],
              sim.mocap_pos[0].flatten(),
              sim.mocap_quat[0].flatten(),
              command.goal_quat_w[0],
              goals[:1].float(),
            )
          )
        )

      record()
    warmup = min(20, steps // 2)
    self.sync()
    start = steady_start = time.perf_counter()
    for step in range(1, steps + 1):
      action = self.policy(obs)
      obs, _, done, _ = self.env.step(action)
      if actor_input is not None:
        actor_input.measure(live, done, step)
        if step < steps:
          actor_input.prepare(obs, step)
      finite &= torch.isfinite(obs["policy"]).all() & torch.isfinite(action).all()
      drop = raw.termination_manager.get_term("cage_drop")
      if monitor_risk:
        # RewardManager computes these before auto-reset. Require both risks
        # on the same tick. This is a proxy, not a trajectory classification.
        rates = raw.reward_manager._step_reward
        risk = live & (rates[:, fast] < 0) & (rates[:, weak] < 0)
        last_risk.masked_fill_(risk, step)
        risk_ticks += risk.long()
        live_ticks += live.long()
      dropped.masked_fill_(live & drop, step)
      # mjlab returns observations and command events after any automatic reset.
      live &= ~done.bool()
      if audit is not None:
        audit.finish_step(raw, live)
      if mount_monitor:
        finite &= mount_monitor.update(live, step * dt)
      if measure_play:
        # Audit the soft stops at control ticks, excluding reset states.
        signed = torch.rad2deg(robot.data.joint_pos[:, play_ids])
        angles = signed.abs()
        valid = live[:, None]
        peak = torch.maximum(peak, angles.masked_fill(~valid, 0).amax(dim=0))
        above += (((signed - center).abs() > half + 0.1) & valid).sum(dim=0)
        samples += live.sum()
        finite &= torch.isfinite(angles).all()
      reached = live & command.success_achieved
      first.masked_fill_(reached & (goals == 0), step)
      goals += reached.long()
      if self.metadata.get("record_first_world"):
        record()
      if step == warmup:
        self.sync()
        steady_start = time.perf_counter()
      if step in cutoff:
        hits = first > 0
        lost = dropped > 0
        counts = torch.stack(
          [
            hits.sum(),
            lost.sum(),
            (lost & ~hits).sum(),
            (hits & ~lost).sum(),
            goals.sum(),
            (goals >= 3).sum(),
            (goals >= 5).sum(),
          ]
        ).tolist()
        row = dict(
          zip(
            (
              "success",
              "drops",
              "drops_before_success",
              "success_without_drop",
              "total_goals",
              "at_least_3",
              "at_least_5",
            ),
            counts,
            strict=True,
          )
        )
        row.update(seconds=round(dt * step, 6), success_rate=counts[0] / n)
        windows.append(row)
        print(
          f"[{self.label}] {row['seconds']:g}s  success {counts[0]}/{n} "
          f"({counts[0] / n:.2%})  drops {counts[1]}  goals {counts[4]}",
          flush=True,
        )
    self.sync()
    end = time.perf_counter()
    if not finite.item() or live.any().item():
      raise RuntimeError("Non-finite simulation or incomplete episodes")
    if frames:
      # The terminal observation contains the next reset, so exclude it.
      stop = int(dropped[0]) or steps
      trajectory = torch.stack(frames[:stop]).cpu().numpy()
      np.savez_compressed(
        self.result_path.with_suffix(".npz"), frames=trajectory, dt=dt
      )
    result = dict(
      **self.metadata,
      num_envs=n,
      initial_policy_obs_sha256=initial_hash,
      steps=steps,
      step_dt=dt,
      physics_dt=raw.physics_dt,
      threshold_rad=command.cfg.success_threshold,
      hold_steps=command.cfg.success_hold_steps,
      windows=windows,
      elapsed_s=end - start,
      warmup_steps=warmup,
      env_steps_per_s=n * (steps - warmup) / (end - steady_start),
      first_success_step=first.tolist(),
      drop_step=dropped.tolist(),
      goals=goals.tolist(),
    )
    if monitor_risk:
      flagged = (dropped > 0) & (last_risk > 0) & ((dropped - last_risk) * dt <= 1.0)
      result["thumb_index_risk"] = dict(
        drops_with_both_penalties_in_prior_second=int(flagged.sum()),
        episodes_with_both_penalties=int((risk_ticks > 0).sum()),
        risk_ticks=int(risk_ticks.sum()),
        live_ticks=int(live_ticks.sum()),
        last_risk_step=last_risk.tolist(),
      )
      print(
        f"[risk] drops after simultaneous penalties within 1s: {int(flagged.sum())}",
        flush=True,
      )
    if measure_play:
      result["control_tick_play"] = dict(
        live_samples_per_axis=samples.item(),
        peak_abs_deg=dict(zip(names, peak.tolist(), strict=True)),
        fraction_over_limit_by_0p1deg=dict(
          zip(names, (above / samples.clamp_min(1)).tolist(), strict=True)
        ),
      )
    if actor_input is not None:
      result["policy_diagnostics"] = actor_input.summary()
    if audit is not None:
      result["exit_audit"] = audit.summary(dropped.cpu().numpy(), dt, self.result_path)
      print(f"[exit audit] {result['exit_audit']}", flush=True)
    if mount_monitor:
      result["control_tick_mount"] = mount_monitor.result()
      print(f"[mount] {result['control_tick_mount']}", flush=True)
    self.result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(
      f"[{self.label}] {result['env_steps_per_s']:.1f} env-steps/s, "
      f"{result['elapsed_s']:.2f}s rollout, {self.result_path}",
      flush=True,
    )


def mount_label(gap):
  return "off" if gap is None else f"{gap:g}deg"


def validate_checkpoint(
  task_id, cfg, checkpoint, *, level_mount=False, record=False, feedback_case=None
):
  """Evaluate a local Gaia20 checkpoint on the task's play configuration."""
  from stella_reorientation.tasks.reorient.tooling.gaia20_backlash import _level_mount

  device = torch.device("cuda:0")
  torch.set_num_threads(1)
  cfg.env.seed = cfg.agent.seed
  n = cfg.env.scene.num_envs
  metadata = dict(
    task=task_id,
    play=True,
    seed=cfg.env.seed,
    device=str(device),
    record_first_world=record,
    hardware=torch.cuda.get_device_name(device),
    checkpoint=str(checkpoint),
    sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
  )
  v2 = task_id == "Gaia20Hand_Reorient_BacklashV2"
  if v2 or task_id == "Gaia20Hand_Reorient_Backlash":
    if level_mount:
      _level_mount(cfg.env)
    spec = cfg.env.scene.entities["robot"].spec_fn()

    def travel(name):
      lo, hi = spec.joint(name).range
      return round(math.degrees(hi - lo), 6)

    gap = travel("play_thumb_1")
    metadata.update(
      backlash_model="passive_v2" if v2 else "passive",
      backlash_deg=gap,
      finger_gap_deg=gap_widths_deg(gap),
      root_axes=ROOT_AXES,
      mount_gap_deg=travel(MOUNT_JOINTS[0]),
      mount_pose="level" if level_mount else "play",
    )
  directory = Path("logs/gaia20_validation") / checkpoint.parent.name
  if feedback_case:
    from .gaia20_feedback_eval import configure_study

    configure_study(cfg, feedback_case, metadata)
    directory = Path("logs/gaia20_feedback") / checkpoint.parent.name / feedback_case
  if v2:
    directory = (
      Path("logs/gaia20_wear_v2") / checkpoint.parent.name / (feedback_case or "play")
    )
  directory.mkdir(parents=True, exist_ok=True)
  out = (
    directory
    / f"{checkpoint.stem}_{task_id}_seed{cfg.env.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
  )
  print(f"[validation] {checkpoint} -> {out}", flush=True)
  play = PlayConfig(checkpoint_file=str(checkpoint), device=str(device), num_envs=n)
  run_play_with_cfg(
    task_id,
    play,
    cfg.env,
    cfg.agent,
    viewer_factory=lambda env, policy, _: EpisodeMonitor(
      env, policy, device, out, metadata
    ),
  )
