# SPDX-License-Identifier: Apache-2.0
"""Measure first-episode success and throughput with the original Gaia20 play loop.

From the project root run
  .pixi/envs/deploy/bin/python scripts/play/eval_gaia20_reorient.py
Use --device cpu --num-envs 16 for a CPU speed comparison.
Use --num-envs 2048 --backlash-deg 0 1 2 3 4 6 for a simulated backlash sweep.
Add --backlash-model passive for load-driven play in the two proximal joints
of each finger. Include 0 for a matched control at the same physics timestep.
Use --mount-gap-deg off 0 2 to compare the bare hand, rigid stand and tilting
stand in the same pose. Use --viewer native --mount-gap-deg 2 for live play.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import time
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path

import stella_reorientation.tasks  # noqa: F401
import torch
from mjlab.scripts.play import PlayConfig
from stella_reorientation.assets.robots.gaiahand20_right.tag_mount import (
  MOUNT_JOINTS,
  Mount,
)
from stella_reorientation.tasks.reorient.mdp.actions import (
  JointPositionOffsetEMAAction,
  JointPositionOffsetEMAActionCfg,
)
from stella_reorientation.tasks.reorient.tooling.gaia20_backlash import (
  ROOT_AXES,
  configure_passive_play,
  gap_widths_deg,
)
from stella_reorientation.utils.play_runner import run_play_with_cfg
from stella_reorientation.utils.task_cfg_utils import prepare_task_cfgs

DEFAULT_TASK = "Gaia20Hand_Reorient"
DEFAULT_CKPT = Path(
  "logs/rsl_rl/gaia20_reorient/2026-07-25_21-25-07_Reorient/model_4999.pt"
)


class BacklashAction(JointPositionOffsetEMAAction):
  """Evaluation-only target hysteresis. External loads cannot move the gap."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.half_gap = math.radians(cfg.backlash_deg) / 2
    self.effective = self._default_joint_pos.clone()

  def process_actions(self, actions):
    super().process_actions(actions)
    # Keep the observed command and EMA state intact. Only the PD target lags.
    cmd = self.processed_action
    self.effective.clamp_(min=cmd - self.half_gap, max=cmd + self.half_gap)

  def apply_actions(self):
    bias = self._entity.data.encoder_bias[:, self.target_ids]
    self._entity.set_joint_position_target(
      self.effective - bias, joint_ids=self.target_ids
    )

  def reset(self, env_ids):
    super().reset(env_ids)
    self.effective[env_ids] = self._default_joint_pos[env_ids]


@dataclass(kw_only=True)
class BacklashActionCfg(JointPositionOffsetEMAActionCfg):
  backlash_deg: float

  def build(self, env):
    return BacklashAction(self, env)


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
    finite = torch.ones((), dtype=torch.bool, device=self.device)
    widths = self.metadata.get("finger_gap_deg")
    mount_gap = self.metadata.get("mount_gap_deg")
    mount_monitor = (
      MountMonitor(raw.scene["robot"], self.device, mount_gap) if mount_gap else None
    )
    measure_play = bool(widths and self.metadata["backlash_deg"] > 0)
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
      samples = torch.zeros((), dtype=torch.long, device=self.device)
    windows = []
    warmup = min(20, steps // 2)
    self.sync()
    start = steady_start = time.perf_counter()
    for step in range(1, steps + 1):
      action = self.policy(obs)
      obs, _, done, _ = self.env.step(action)
      finite &= torch.isfinite(obs["policy"]).all() & torch.isfinite(action).all()
      drop = raw.termination_manager.get_term("cage_drop")
      dropped.masked_fill_(live & drop, step)
      # mjlab returns observations and command events after any automatic reset.
      live &= ~done.bool()
      if mount_monitor:
        finite &= mount_monitor.update(live, step * dt)
      if measure_play:
        # Audit the soft stops at control ticks, excluding reset states.
        angles = torch.rad2deg(robot.data.joint_pos[:, play_ids]).abs()
        valid = live[:, None]
        peak = torch.maximum(peak, angles.masked_fill(~valid, 0).amax(dim=0))
        above += ((angles > half + 0.1) & valid).sum(dim=0)
        samples += live.sum()
        finite &= torch.isfinite(angles).all()
      reached = live & command.success_achieved
      first.masked_fill_(reached & (goals == 0), step)
      goals += reached.long()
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
    result = dict(
      **self.metadata,
      num_envs=n,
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
    if measure_play:
      result["control_tick_play"] = dict(
        live_samples_per_axis=samples.item(),
        peak_abs_deg=dict(zip(names, peak.tolist(), strict=True)),
        fraction_over_limit_by_0p1deg=dict(
          zip(names, (above / samples.clamp_min(1)).tolist(), strict=True)
        ),
      )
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


def run_batch(args, metadata, n, gap, directory, mount_gap):
  env_cfg, agent_cfg = prepare_task_cfgs(args.task, [], play=True)
  env_cfg.seed = args.seed
  mount = None
  level = False
  if args.mount_gap_deg is not None:
    if mount_gap is not None:
      mount = Mount(mount_gap, args.mount_stiffness, args.mount_damping)
    level = args.mount_pose == "level"
    metadata = {
      **metadata,
      "mount_gap_deg": mount_gap,
      "mount_pose": args.mount_pose,
      "mount_stiffness": args.mount_stiffness if mount_gap else None,
      "mount_damping": args.mount_damping if mount_gap else None,
    }
    print(
      f"[mount] {mount_label(mount_gap)} pose={args.mount_pose} {mount}", flush=True
    )
  if args.backlash_model == "passive":
    configure_passive_play(env_cfg, gap, mount=mount, level=level)
    metadata = {
      **metadata,
      "finger_gap_deg": gap_widths_deg(gap),
      "root_axes": ROOT_AXES,
    }
  elif gap is not None and gap > 0:
    original = env_cfg.actions["joint_pos"]
    params = {f.name: getattr(original, f.name) for f in fields(original) if f.init}
    env_cfg.actions["joint_pos"] = BacklashActionCfg(**params, backlash_deg=gap)
  cfg = PlayConfig(
    checkpoint_file=str(args.checkpoint_file),
    device=metadata["device"],
    num_envs=n,
    viewer=args.viewer or "auto",
  )
  if args.viewer:
    run_play_with_cfg(args.task, cfg, env_cfg, agent_cfg)
    return
  device = torch.device(metadata["device"])
  stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
  prefix = f"{device.type}_n{n}_seed{args.seed}"
  if "mount_gap_deg" in metadata:
    prefix += f"_mount_{mount_label(mount_gap)}"
  if gap is not None:
    prefix += f"_gap{gap:g}deg"
    metadata = {**metadata, "backlash_model": args.backlash_model, "backlash_deg": gap}
    print(
      f"[sweep] {args.backlash_model} {gap:g} deg, {n} environments, "
      f"physics dt={env_cfg.sim.mujoco.timestep}s",
      flush=True,
    )
    if "finger_gap_deg" in metadata:
      print(f"[sweep] full gap (deg) {metadata['finger_gap_deg']}", flush=True)
  out = directory / f"{prefix}_{stamp}.json"
  run_play_with_cfg(
    args.task,
    cfg,
    env_cfg,
    agent_cfg,
    viewer_factory=lambda env, policy, _: EpisodeMonitor(
      env, policy, device, out, metadata
    ),
  )
  if gap is not None:
    result = json.loads(out.read_text())
    row = result["windows"][-1]
    summary = dict(
      backlash_model=args.backlash_model,
      physics_dt=result["physics_dt"],
      backlash_deg=gap,
      num_envs=n,
      seed=args.seed,
      seconds=row["seconds"],
      success_pct=round(100 * row["success_rate"], 3),
      drop_pct=round(100 * row["drops"] / n, 3),
      success_without_drop_pct=round(100 * row["success_without_drop"] / n, 3),
      mean_goals=round(row["total_goals"] / n, 4),
      success=row["success"],
      drops=row["drops"],
      drops_before_success=row["drops_before_success"],
      total_goals=row["total_goals"],
      raw_file=out.name,
    )
    if "finger_gap_deg" in result:
      summary.update(
        {f"{finger}_deg": width for finger, width in result["finger_gap_deg"].items()}
      )
    if "mount_gap_deg" in result:
      summary.update(
        mount_gap_deg="off" if mount_gap is None else mount_gap,
        mount_pose=result["mount_pose"],
        mount_stiffness=result["mount_stiffness"],
        mount_damping=result["mount_damping"],
      )
      for name in MOUNT_JOINTS:
        axis = result.get("control_tick_mount", {}).get(name, {})
        for metric in (
          "peak_abs_deg",
          "mean_deg_after_1s",
          "rms_deg_s_after_1s",
          "fraction_at_95pct_limit_after_1s",
        ):
          summary[f"{name}_{metric}"] = axis.get(metric)
    summary_path = directory / "summary.csv"
    with summary_path.open("a", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=summary.keys())
      if stream.tell() == 0:
        writer.writeheader()
      writer.writerow(summary)
    print(
      f"[sweep] {prefix}  success {summary['success_pct']:.2f}%  "
      f"drops {summary['drop_pct']:.2f}%  mean goals {summary['mean_goals']:.2f}",
      flush=True,
    )


def parse_mount_gap(value):
  return None if value == "off" else float(value)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--task",
    choices=(DEFAULT_TASK, "Gaia20Hand_Reorient_ThumbIndex"),
    default=DEFAULT_TASK,
  )
  parser.add_argument("--checkpoint-file", type=Path, default=DEFAULT_CKPT)
  parser.add_argument("--seed", type=int, default=41)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", nargs="+", type=int)
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument(
    "--viewer", choices=("native", "viser"), help="Live play instead of evaluation"
  )
  parser.add_argument(
    "--mount-gap-deg",
    nargs="+",
    type=parse_mount_gap,
    metavar="DEG",
    help="Full travel per tilt axis. off = bare hand, 0 = rigid stand, 2 = +/-1 deg.",
  )
  parser.add_argument(
    "--mount-stiffness", type=float, default=Mount.stiffness, help="N m/rad"
  )
  parser.add_argument(
    "--mount-damping", type=float, default=Mount.damping, help="N m s/rad"
  )
  parser.add_argument(
    "--mount-pose",
    choices=("level", "play"),
    default="level",
    help="Use a level stand or preserve the original play pitch distribution for every arm of a mount comparison.",
  )
  parser.add_argument(
    "--backlash-model",
    choices=("target", "passive"),
    help="target: command hysteresis. passive: proximal free play under physical loads.",
  )
  parser.add_argument(
    "--backlash-deg",
    nargs="+",
    type=float,
    help="Full reversal width(s) in degrees. Passive mode uses the thumb/index width.",
  )
  args = parser.parse_args()
  gaps = args.backlash_deg
  mounts = args.mount_gap_deg or [None]
  if args.mount_gap_deg is not None:
    if args.backlash_model == "target":
      parser.error("Mount comparisons use passive play. Omit --backlash-model target.")
    args.backlash_model = "passive"
    gaps = gaps or [0.0]
    for value in (*mounts, args.mount_stiffness, args.mount_damping):
      if value is not None and (not math.isfinite(value) or value < 0):
        parser.error("Mount parameters must be finite and nonnegative")
  else:
    args.backlash_model = args.backlash_model or "target"
  if args.viewer and (
    len(mounts) > 1 or len(gaps or []) > 1 or len(args.num_envs or []) > 1
  ):
    parser.error(
      "Choose one mount, one finger gap and one environment count for live play"
    )
  if args.backlash_model == "passive" and gaps is None:
    parser.error("Use --backlash-deg 0 2 4 6 with --backlash-model passive")
  if gaps is not None and any(not math.isfinite(x) or x < 0 for x in gaps):
    parser.error("Each reversal gap must be finite and nonnegative")
  device = torch.device(args.device)
  if device.type == "cuda":
    if not torch.cuda.is_available():
      raise RuntimeError(
        "CUDA is unavailable to this Python process. GPU test aborted."
      )
    if device.index is None:
      device = torch.device("cuda:0")
    hardware = torch.cuda.get_device_name(device)
  elif device.type == "cpu":
    hardware = "CPU"
  else:
    parser.error("Choose cpu or cuda:<index>")
  torch.set_num_threads(1)
  print(f"[baseline] {device} {hardware}", flush=True)
  if args.viewer:
    directory = None
  elif gaps is None:
    directory = args.output_dir or Path("logs/gaia20_baseline")
  else:
    default_root = (
      "gaia20_passive_backlash"
      if args.backlash_model == "passive"
      else "gaia20_backlash"
    )
    if args.mount_gap_deg is not None:
      default_root = "gaia20_mount"
    root = args.output_dir or Path("logs") / default_root
    directory = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    print(f"[sweep] summary: {directory / 'summary.csv'}", flush=True)
  if directory is not None:
    directory.mkdir(parents=True, exist_ok=True)
  metadata = dict(
    task=args.task,
    play=True,
    seed=args.seed,
    device=str(device),
    hardware=hardware,
    checkpoint=str(args.checkpoint_file),
    sha256=hashlib.sha256(args.checkpoint_file.read_bytes()).hexdigest(),
  )
  batches = args.num_envs
  if not batches:
    if args.viewer:
      batches = [1]
    elif args.mount_gap_deg is not None:
      batches = [2048] if device.type == "cuda" else [16]
    else:
      batches = [16, 2048] if device.type == "cuda" else [16]
  for n in batches:
    if n < 1:
      parser.error("Environment count must be positive")
    for gap in gaps or [None]:
      for mount_gap in mounts:
        run_batch(args, metadata, n, gap, directory, mount_gap)
        gc.collect()
  if gaps is not None and not args.viewer:
    print(f"[sweep] {directory / 'summary.csv'}", flush=True)


if __name__ == "__main__":
  main()
