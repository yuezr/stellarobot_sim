#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Home the Gaia20 hand to a tip-spin grasp pose.

This is the tip_spin equivalent of ``deploy/reorient/scripts/hand_utils.py home``.
It smoothly moves the hand from its current pose to the object's grasp pose.

The ``--object`` choices are the spin-object registry keys
(``spin_object.SPIN_OBJECTS``): ``nailong`` homes to the v4 constants grasp; every
other object homes to its ``cache/<name>_initial_state.npy`` -- the same
``pose_editor`` C-key file its training env reads, so the pose the hand is homed
to is exactly the one the policy was trained from.

Usage:
    pixi run -e deploy python deploy/tip_spin/scripts/home_tip_spin.py \\
        [--port /dev/ttyACM0] [--duration 3.0] [--object nailong|agility_ball|cube]
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))
# Same rationale as play_real_tip_spin.py: the deploy env's editable package
# install can point at a stale checkout, so resolve stella_reorientation from
# this repo's src/ explicitly.
sys.path.insert(0, str(_REPO_ROOT / "src"))


# ────────────────── grasp pose builder ──────────────────


def _build_v4_grasp_qpos20() -> np.ndarray:
    """Build a (20,) joint-position array for the nailong v4 grasp pose.

    Maps ``NAILONG_V4_GRASP_JOINT_POS`` (regex-keyed dict of 16 active joints)
    into the Gaia20 MJCF 20-joint order, then fills the passive distal joints
    (index/middle/ring/little joint_4) via the MJCF tendon coupling.
    """
    import re

    from deploy.reorient.lib.hand_driver import (
        GAIA20_SIM_JOINT_NAMES_20,
        _gaia20_fill_passive_joints,
    )
    from stella_reorientation.assets.objects.inhand_object.nailong_grasp_constants import (
        NAILONG_V4_GRASP_JOINT_POS,
    )

    qpos = np.zeros(20, dtype=np.float64)
    for i, name in enumerate(GAIA20_SIM_JOINT_NAMES_20):
        for pattern, val in NAILONG_V4_GRASP_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                qpos[i] = val
                break
        # joints not in the grasp dict stay 0 (opened)
    return _gaia20_fill_passive_joints(qpos)


def _build_npy_grasp_qpos20(name: str) -> np.ndarray:
    """Build a (20,) joint-position array for an npy-saved object grasp.

    Reads ``cache/<name>_initial_state.npy`` (via the registry's
    ``default_grasp_npy``), the ``pose_editor`` C-key file the object's training
    env also reads. Its layout is q20 in ``GAIA20_SIM_JOINT_NAMES_20`` order
    (mimic j4s already filled in), then object pos/quat, hand y-angle, size
    scale, mass, axis — so the first 20 floats are a complete target with no
    regex mapping needed.
    """
    from stella_reorientation.assets.objects.inhand_object.spin_object import (
      default_grasp_npy,
    )

    path = default_grasp_npy(name)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; save {name}'s start grasp from pose_editor with C "
            "(the deploy path reads the same npy the training env reads)"
        )
    arr = np.load(path)
    if arr.size < 20:
        raise ValueError(f"{path}: expected >= 20 floats, got {arr.size}")
    return np.asarray(arr[:20], dtype=np.float64)


# ────────────────── main ──────────────────


def main():
    # Derive the home-able grasp poses from the spin-object registry. Imported
    # inside main() (mjlab first) for the same reason the mjlab-dependent imports
    # are deferred elsewhere: importing the asset layer at module load triggers
    # mjlab's eager task-scanner, which hits a circular import and logs a WARN.
    import mjlab  # noqa: F401
    from stella_reorientation.assets.objects.inhand_object.spin_object import (
      SPIN_OBJECTS,
    )

    grasp_builders = {
        name: partial(_build_npy_grasp_qpos20, name)
        for name in SPIN_OBJECTS
        if name != "nailong"
    }
    grasp_builders["nailong"] = _build_v4_grasp_qpos20

    parser = argparse.ArgumentParser(
        description="Home Gaia20 to a tip-spin grasp pose (registry-derived)"
    )
    parser.add_argument("--port", default="/dev/ttyACM0",
                        help="Gaia20 serial port (default: /dev/ttyACM0)")
    parser.add_argument("--duration", type=float, default=3.0,
                        help="Seconds to spend smoothing to the grasp pose (default: 3.0)")
    parser.add_argument("--use-slcan", action=argparse.BooleanOptionalAction,
                        default=True, help="Use slcan CAN interface (default: True)")
    parser.add_argument(
        "--object",
        choices=sorted(grasp_builders),
        default="nailong",
        help="Which object's grasp to home to: nailong v4 constants (default), or "
             "any npy-saved object (agility_ball, cube, ...) read from "
             "cache/<name>_initial_state.npy",
    )
    args = parser.parse_args()

    from deploy.reorient.lib.hand_driver import Gaia20HandDriver

    target = grasp_builders[args.object]()
    print(f"[home_tip_spin] Target {args.object} grasp qpos:\n  {target}")

    with Gaia20HandDriver(
        port=args.port,
        use_slcan=args.use_slcan,
        smooth_level=0,
    ) as drv:
        current = drv.read_encoders()
        print(f"[home_tip_spin] Current encoders:\n  {current}")

        steps = max(1, int(args.duration * 50))
        dt = args.duration / steps
        for i in range(steps):
            t = (i + 1) / steps
            t_smooth = t * t * (3 - 2 * t)  # smoothstep
            q = current + t_smooth * (target - current)
            drv.write_target(q)
            time.sleep(dt)

        final = drv.read_encoders()
        err = float(np.max(np.abs(final - target)))
        print(f"[home_tip_spin] Done. Max joint error vs target: {err:.6f} rad")
        print(f"[home_tip_spin] Hand is at the {args.object} grasp pose. Insert the object.")


if __name__ == "__main__":
    main()