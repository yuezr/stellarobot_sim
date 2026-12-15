#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Record one clip per wrist angle and tile them into a single grid video.

``record_video.py`` runs in play mode, which pins ``num_envs`` to 1 and leaves the
wrist angle RANDOM, so a single clip shows one arbitrary mounting angle and says
nothing about robustness across angles. This records a separate clip at each
angle with the wrist PINNED, then tiles them, so every angle is visible side by
side in one file.

Pinning matters: with the training-time randomization the angle differs from
episode to episode within a clip, and you cannot tell which angle you are
looking at. Here each tile is one fixed angle for its whole duration.

Angles are labelled by burning the value into each tile, so the grid is
self-describing.

Reads a checkpoint; writes clips and one tiled mp4. Requires ffmpeg.

Usage:
  pixi run python src/.../record_angle_grid.py <checkpoint.pt>
  pixi run python src/.../record_angle_grid.py <ckpt> --angles -90 -60 -30 0
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch


def _build_env(
  num_envs, device, wrist_deg, scale, episode_length_s, width, height, task
):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg
  from stella_reorientation.assets.objects.inhand_object.nailong_cfg import (
    NAILONG_DEFAULT_MASS_KG,
    get_nailong_object_cfg,
  )
  from stella_reorientation.tasks.tip_spin.tip_spin_env_cfg import (
    _PLAY_DISABLED_EVENTS,
  )

  cfg = load_env_cfg(task)
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = float(episode_length_s)
  # Pin the wrist: the delta is relative to the -60 deg nominal in init_state.
  d = math.radians(wrist_deg + 60.0)
  cfg.events["reset_hand_and_object_coupled"].params["pitch_range"] = (d, d)
  # Nominal physics for viewing, as play mode would use -- but keep the wrist
  # event, which play does not touch.
  for key in _PLAY_DISABLED_EVENTS:
    cfg.events.pop(key, None)
  cfg.observations["policy"].enable_corruption = False
  if scale is not None:
    obj = get_nailong_object_cfg(mass_kg=NAILONG_DEFAULT_MASS_KG, size_scale=scale)
    obj.init_state = cfg.scene.entities["object"].init_state
    cfg.scene.entities["object"] = obj
  cfg.viewer.width = width
  cfg.viewer.height = height
  return ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")


def _load_policy(checkpoint, env, device, agent_cfg, task):
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_runner_cls

  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True,
              map_location=device)
  return runner.get_inference_policy(device=device), wrapped


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("checkpoint", type=Path)
  p.add_argument("--angles", type=float, nargs="+",
                 default=[-90, -75, -60, -45, -30, 0])
  p.add_argument("--scale", type=float, default=None)
  p.add_argument("--seconds", type=float, default=20.0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--width", type=int, default=640)
  p.add_argument("--height", type=int, default=480)
  p.add_argument("--out", type=Path, default=None)
  p.add_argument("--cols", type=int, default=3)
  p.add_argument(
    "--task",
    default=None,
    help="task id; default: inferred from the checkpoint path. Sets which axis "
    "the policy is asked to spin about.",
  )
  args = p.parse_args()

  from mjlab.utils.wrappers import VideoRecorder
  from stella_reorientation.tasks.tip_spin.tooling.task_resolution import (
    axis_label,
    axis_slug,
    infer_task,
  )

  task = args.task or infer_task(args.checkpoint)
  axis = axis_label(task)
  print(f"[grid] task {task}  (spin axis {axis})")

  from mjlab.tasks.registry import load_rl_cfg

  agent_cfg = load_rl_cfg(task)
  steps = int(args.seconds * 20)  # 20 Hz control
  tmp = Path("/tmp/angle_grid_clips")
  if tmp.exists():
    shutil.rmtree(tmp)
  tmp.mkdir(parents=True)

  clips = []
  for ang in args.angles:
    print(f"[grid] recording wrist {ang:+.0f} deg ...")
    outdir = tmp / f"a{int(ang):+04d}"
    env = _build_env(1, args.device, ang, args.scale, args.seconds + 5,
                     args.width, args.height, task)
    env = VideoRecorder(env, video_folder=str(outdir),
                        step_trigger=lambda s: s == 0, video_length=steps,
                        disable_logger=True)
    policy, wrapped = _load_policy(args.checkpoint, env, args.device,
                                   agent_cfg, task)
    obs = wrapped.get_observations()
    for _ in range(steps + 10):
      with torch.no_grad():
        obs, _, _, _ = wrapped.step(policy(obs))
    wrapped.close()
    mp4 = next(outdir.glob("*.mp4"), None)
    if mp4 is None:
      print(f"[grid] WARNING: no clip produced for {ang}")
    else:
      clips.append((ang, mp4))
    del env, wrapped
    torch.cuda.empty_cache()

  if not clips:
    print("no clips recorded")
    return 1

  out = args.out or (
    args.checkpoint.parent / "videos" / f"wrist_angle_grid_{axis_slug(task)}.mp4"
  )
  out.parent.mkdir(parents=True, exist_ok=True)

  # Burn the angle into each tile so the grid is self-describing, then stack
  # row by row and finally column-wise. hstack/vstack avoids xstack's layout
  # expression, which is easy to get subtly wrong for non-square grids.
  cols = min(args.cols, len(clips))
  rows = math.ceil(len(clips) / cols)
  inputs, filters = [], []
  for i, (ang, mp4) in enumerate(clips):
    inputs += ["-i", str(mp4)]
    filters.append(
      f"[{i}:v]drawtext=text='spin {axis}   wrist {ang:+.0f} deg':"
      f"x=12:y=12:fontsize=28:"
      f"fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=8[v{i}]"
    )
  n_pad = rows * cols - len(clips)
  for k in range(n_pad):
    i = len(clips) + k
    filters.append(
      f"color=c=black:s={args.width}x{args.height}:d=1,format=yuv420p[v{i}]"
    )

  row_labels = []
  for r_i in range(rows):
    ins = "".join(f"[v{r_i * cols + c}]" for c in range(cols))
    if cols == 1:
      row_labels.append(f"[v{r_i * cols}]")
      continue
    filters.append(f"{ins}hstack=inputs={cols}[r{r_i}]")
    row_labels.append(f"[r{r_i}]")
  if rows == 1:
    final = row_labels[0]
  else:
    filters.append("".join(row_labels) + f"vstack=inputs={rows}[out]")
    final = "[out]"

  fc = ";".join(filters)
  cmd = ["ffmpeg", "-y", *inputs, "-filter_complex", fc, "-map", final,
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)]
  print("[grid] tiling ...")
  r = subprocess.run(cmd, capture_output=True, text=True)
  if r.returncode != 0:
    print(r.stderr[-2000:])
    print(f"\n[grid] tiling failed; individual clips are in {tmp}")
    return 1
  print(f"\n[grid] wrote {out}")
  print(f"[grid] {len(clips)} angles: {', '.join(f'{a:+.0f}' for a, _ in clips)}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
