#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Collect a distribution of stable in-hand grasps for ANY tip-spin object.

This is the standardized grasp collector: one script for every object registered
in ``spin_object.SPIN_OBJECTS`` (agility_ball, cube, dodecahedron, strawberry,
nailong, cylinder, ball_4cm).

Each env samples a joint perturbation around the tuned center grasp
(``cache/<object>_initial_state.npy`` — the ``pose_editor`` C key) and a uniform
SO(3) object orientation, then must ride out the ``settle`` + ``hold`` window
(3 s forward sim) without tripping any of the 5 gates: fingertip proximity to
the object centre, >= min contact fingers via the ``tip_object_contact`` wiring,
object world-z, palm-frame x, and the hold window itself.

There is NO size bucketing — one fixed ``size_scale`` read from the npy, matching
the single tuned size. Rows are 31 floats in the same layout ``pose_editor``'s
C key writes (``npy_grasp_io.load_npy_grasp_file``), so every row is directly
loadable as a tip-spin initial grasp for that object.

Usage:
    # 小规模调试 (4 env, 100 grasps, 可见)
    python scripts/gen_grasp.py --object cylinder \\
        --num-envs 4 --target-count 100 --device cpu

    # 全规模收集 (8192 envs, 50000 grasps)
    pixi run python scripts/gen_grasp.py --object cylinder \\
        --num-envs 8192 --target-count 50000 --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from mjlab.envs import ManagerBasedRlEnv

from stella_reorientation.assets.objects.inhand_object.spin_object import (
    SPIN_OBJECTS,
)
from stella_reorientation.tasks.tip_spin.config.gaia20_hand.grasp_gen_env_cfgs import (
    gaia20_grasp_gen_env_cfg,
    _set_buffers,
    _get_buffers,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate a stable grasp cache for a tip-spin object."
    )
    p.add_argument("--object", required=True, choices=sorted(SPIN_OBJECTS),
                   help="Object name (spin_object registry key)")
    p.add_argument("--num-envs", type=int, default=8192)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--target-count", type=int, default=20000,
                   help="Total grasps to collect")
    p.add_argument("--output-dir", type=str, default="cache")
    # The 5-condition gate thresholds. These are the shared defaults; override
    # them per object if its geometry needs a different acceptance.
    p.add_argument("--settle-steps", type=int, default=5,
                   help="Control steps allowed for the object to seat")
    p.add_argument("--hold-steps", type=int, default=60,
                   help="Control steps of forward sim that must not drop "
                        "(3 s at the tip_spin control timestep)")
    p.add_argument("--joint-perturb", type=float, default=0.15,
                   help="Uniform joint perturbation as fraction of soft range")
    p.add_argument("--proximity-threshold", type=float, default=0.13,
                   help="Max distance, all 5 fingertips to object centre (m)")
    p.add_argument("--min-contact-fingers", type=int, default=2,
                   help="Min fingertips in contact (tip_object_contact wiring)")
    p.add_argument("--fall-height", type=float, default=0.10,
                   help="Object centre must stay above this world z (m)")
    p.add_argument("--palm-clear-z", type=float, default=0.075,
                   help="Object centre must stay above this palm-frame x (m)")
    p.add_argument("--hand-coupling", type=str, default="equality",
                   choices=("equality", "tendon"),
                   help="The hand's joint_4 model (matches the trained hand)")
    return p.parse_args()


def main():
    args = parse_args()

    output_name = (
        f"{args.output_dir}/{args.object}_grasps_n{args.target_count}.npy"
    )
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 62)
    print(f"  Grasp Generation ({args.object}, 5-condition acceptance)")
    print(f"  center:  cache/{args.object}_initial_state.npy")
    print(f"  target:  {args.target_count} grasps")
    print(f"  envs:    {args.num_envs}, device: {args.device}")
    print(f"  window:  settle {args.settle_steps} + hold {args.hold_steps} "
          f"(= {args.hold_steps*0.05:.1f} s forward sim)")
    print(f"  gates:   prox<={args.proximity_threshold} "
          f"contact>={args.min_contact_fingers} "
          f"world_z>{args.fall_height} palm_x>{args.palm_clear_z}")
    print(f"  jitter:  joints {args.joint_perturb:.0%}+-of-range, "
          f"orientation uniform SO(3), coupling={args.hand_coupling}")
    print("=" * 62)

    _set_buffers(args.device, args.target_count, output_name)

    cfg = gaia20_grasp_gen_env_cfg(
        object_name=args.object,
        num_envs=args.num_envs,
        settle_steps=args.settle_steps,
        hold_steps=args.hold_steps,
        joint_perturbation_scale=args.joint_perturb,
        proximity_threshold=args.proximity_threshold,
        min_contact_fingers=args.min_contact_fingers,
        fall_height=args.fall_height,
        palm_clear_z=args.palm_clear_z,
        hand_coupling=args.hand_coupling,
    )

    env = ManagerBasedRlEnv(cfg, device=args.device)
    action_dim = env.single_action_space.shape[0]

    env.reset()
    zero_actions = torch.zeros(args.num_envs, action_dim, device=args.device)

    start_time = time.time()
    last_print = start_time
    step = 0

    try:
        while True:
            env.step(zero_actions)
            step += 1

            collected, target, _, done = _get_buffers()
            count = collected.shape[0] if collected is not None else 0

            if done or count >= target:
                break

            now = time.time()
            if now - last_print >= 5.0:
                elapsed = now - start_time
                rate = count / elapsed if elapsed > 0 else 0
                pct = 100.0 * count / target if target > 0 else 0
                print(
                    f"  [{time.strftime('%H:%M:%S')}] "
                    f"step={step:6d}  collected={count:6d}/{target} "
                    f"({pct:4.0f}%)  rate={rate:.1f} grasps/s"
                )
                last_print = now

    except KeyboardInterrupt:
        print("\n  Interrupted. Saving current buffer...")
        collected, _, _, _ = _get_buffers()
        if collected is not None and collected.shape[0] > 0:
            np.save(output_name, collected.cpu().numpy())
            print(f"  Saved {collected.shape[0]} grasps to {output_name}")
        env.close()
        return

    env.close()

    collected, target, _, _ = _get_buffers()
    final = collected.shape[0] if collected is not None else 0
    elapsed = time.time() - start_time
    print(f"  Done: {final} grasps in {elapsed:.1f}s ({final/elapsed:.1f} grasps/s)")

    if final < target:
        print(f"  WARNING: only collected {final}/{target}")

    print("\n  All done!")


if __name__ == "__main__":
    main()