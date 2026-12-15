#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Collect the diverse stable-grasp cache G for the GaiaPro pose_reach task.

Each env samples a grasp candidate -- joints jittered around the tuned grasp's
pose, cube nudged a few degrees and millimetres off its tuned pose -- and commands
that pose for ``settle`` + ``hold`` control steps. A candidate that holds the cube
(``object_held``, palm support counts) at every step after settling, with at least
``--min-tip-contacts`` fingertips on it for ``--tip-contact-frac`` of the window
and its centre at least ``--min-palm-frame-x`` metres out along the palm normal
throughout, is written to

    cache/<trained family>_grasps_gaiapro_n<target-count>.npy

in the shared n+11 grasp-row layout (``npy_grasp_io``), which
``gaiapro_hand_pose_reach_env_cfg`` picks up automatically on the next training
run (``resolve_grasp_cache``). Rows are the state at the moment settling ended,
not the pose that was commanded: the row records what the hand and cube actually
settled into under load.

Unlike ``scripts/gen_grasp.py`` this sends a **constant action** derived from the
sampled pose rather than zero actions -- see the collector's module docstring for
why that is the difference between a joint-diverse cache and 20 000 copies of one
pose.

Usage:
    # 小规模量接受率 (256 env, 200 grasps)
    ./.pixi/envs/deploy/bin/python scripts/gen_grasp_pose_reach.py \\
        --num-envs 256 --target-count 200 --device cuda:0

    # 全规模收集
    ./.pixi/envs/deploy/bin/python scripts/gen_grasp_pose_reach.py \\
        --num-envs 8192 --target-count 20000 --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from mjlab.envs import ManagerBasedRlEnv

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (
  TUNED_GRASP_NPY,
  grasp_cache_filename,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.grasp_gen_env_cfgs import (
  _get_buffers,
  _set_buffers,
  get_commanded_joint_targets,
  pose_reach_grasp_gen_env_cfg,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  TRAINED_FAMILY,
  family_of,
)


def parse_args():
  p = argparse.ArgumentParser(
    description="Generate the diverse stable-grasp cache for pose_reach (GaiaPro)."
  )
  p.add_argument("--num-envs", type=int, default=4096)
  p.add_argument("--device", type=str, default="cuda:0")
  p.add_argument("--target-count", type=int, default=20000,
                 help="Total grasps to collect; also the N in the output filename")
  p.add_argument("--output-dir", type=str, default="cache")
  p.add_argument("--settle-steps", type=int, default=5,
                 help="Control steps a candidate gets to seat under its command")
  p.add_argument("--hold-steps", type=int, default=100,
                 help="Control steps it must then survive (5 s at 0.05 s/step)")
  p.add_argument("--joint-perturb", type=float, default=0.15,
                 help="Joint jitter as a fraction of each joint's soft half-range")
  p.add_argument("--rot-perturb-deg", type=float, default=10.0,
                 help="Cube attitude perturbation, +/- degrees about a random axis")
  p.add_argument("--pos-perturb", type=float, default=0.005,
                 help="Cube position perturbation, +/- metres per axis")
  p.add_argument("--min-tip-contacts", type=int, default=2,
                 help="Fingertips that must be on the cube. 2 now that the "
                      "reference grasp is a fingertip hold; it was 1 only while "
                      "the reference was a palm cradle with one wandering fingertip")
  p.add_argument("--tip-contact-frac", type=float, default=0.5,
                 help="Fraction of the hold window those fingertips must be there for")
  p.add_argument("--min-palm-frame-x", type=float, default=0.04,
                 help="Metres along the palm normal the cube's centre must reach, "
                      "every step after settling (0.04 sits between the hammer "
                      "lying on the palm face, ~0.012-0.020, and the ~0.071 tuned "
                      "grasp). Lower it if the acceptance rate comes back near zero")
  return p.parse_args()


def main():
  args = parse_args()

  # The stem follows the trained family, so the file this writes is the file the
  # next training run's ``resolve_grasp_cache`` looks for -- and a hammer cache can
  # never be picked up by a cube run, or the reverse.
  family = family_of(TRAINED_FAMILY)
  output_name = (
    f"{args.output_dir}/{grasp_cache_filename(TRAINED_FAMILY, args.target_count)}"
  )
  os.makedirs(args.output_dir, exist_ok=True)

  print("=" * 62)
  print("  Grasp Generation (pose_reach / GaiaPro, hold + fingertip acceptance)")
  print(f"  object:  {TRAINED_FAMILY} ({family.collision_kind} collision)")
  print(f"  center:  {TUNED_GRASP_NPY.name}")
  print(f"  target:  {args.target_count} grasps -> {output_name}")
  print(f"  envs:    {args.num_envs}, device: {args.device}")
  print(f"  window:  settle {args.settle_steps} + hold {args.hold_steps} "
        f"(= {args.hold_steps * 0.05:.1f} s forward sim)")
  print(f"  gates:   object_held always + >= {args.min_tip_contacts} fingertip(s) for "
        f">= {args.tip_contact_frac:.0%} of the window + palm-frame "
        f"x >= {args.min_palm_frame_x * 1000:.0f} mm always, "
        f"joint jitter {args.joint_perturb:.0%} of range, "
        f"cube +-{args.rot_perturb_deg:.0f} deg / +-{args.pos_perturb * 1000:.0f} mm")
  print("=" * 62)

  # Must precede env construction: the reset events write into these buffers.
  _set_buffers(args.device, args.num_envs, args.target_count, output_name)

  cfg = pose_reach_grasp_gen_env_cfg(
    num_envs=args.num_envs,
    settle_steps=args.settle_steps,
    hold_steps=args.hold_steps,
    joint_perturb=args.joint_perturb,
    rot_perturb_deg=args.rot_perturb_deg,
    pos_perturb=args.pos_perturb,
    min_tip_contacts=args.min_tip_contacts,
    tip_contact_frac=args.tip_contact_frac,
    min_palm_frame_x=args.min_palm_frame_x,
  )
  env = ManagerBasedRlEnv(cfg, device=args.device)
  action_term = env.action_manager.get_term("joint_pos")

  env.reset()

  start_time = time.time()
  last_print = start_time
  step = 0

  try:
    while True:
      # Command the pose this env sampled. Environments reset at the end of the
      # previous step, so the buffer already holds their new candidates.
      q_cmd = get_commanded_joint_targets()
      env.step(action_term.command_to_action(q_cmd))
      step += 1

      collected, target, _, done, episodes, settled = _get_buffers()
      count = collected.shape[0] if collected is not None else 0
      if done or count >= target:
        break

      now = time.time()
      if now - last_print >= 5.0:
        elapsed = now - start_time
        rate = count / elapsed if elapsed > 0 else 0
        pct = 100.0 * count / target if target > 0 else 0
        yield_ = 100.0 * count / episodes if episodes > 0 else 0.0
        print(
          f"  [{time.strftime('%H:%M:%S')}] step={step:6d}  "
          f"collected={count:6d}/{target} ({pct:4.0f}%)  "
          f"yield={yield_:4.1f}% of {episodes} episodes "
          f"({settled} settled)  rate={rate:.1f}/s"
        )
        last_print = now

  except KeyboardInterrupt:
    print("\n  Interrupted. Saving current buffer...")
    collected, _, _, _, _, _ = _get_buffers()
    if collected is not None and collected.shape[0] > 0:
      np.save(output_name, collected.cpu().numpy())
      print(f"  Saved {collected.shape[0]} grasps to {output_name}")
    env.close()
    return

  env.close()

  collected, target, _, _, episodes, settled = _get_buffers()
  final = collected.shape[0] if collected is not None else 0
  elapsed = time.time() - start_time
  print(f"  Done: {final} grasps in {elapsed:.1f}s ({final / elapsed:.1f} grasps/s)")
  if episodes > 0:
    print(f"  Acceptance: {final}/{episodes} episodes ({100.0 * final / episodes:.1f}%), "
          f"{final}/{settled} settled candidates "
          f"({100.0 * final / settled if settled else 0.0:.1f}%)")
  if final < target:
    print(f"  WARNING: only collected {final}/{target}")

  print("\n  All done!")


if __name__ == "__main__":
  main()
