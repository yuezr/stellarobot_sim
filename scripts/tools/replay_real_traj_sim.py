#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Replay a real-hand joint trajectory in MuJoCo.

Loads a ``--record-traj`` .npz from
``deploy/tip_spin/scripts/play_real_tip_spin.py`` and plays the recorded hand
joint angles back onto the **hand-only** Gaia20 MJCF (same model as
``dump_hand_tracking_sim.py``), pinning ``qpos`` directly each frame — no
actuator / EMA path — so the viewer shows exactly what the real hand did.

The recorded ``qpos`` is already in ``GAIA20_SIM_JOINT_NAMES_20`` order
(thumb j1..j4, index j1..j4, middle, ring, little — the passive non-thumb j4s
already polynomial-filled), which lines up 1:1 with the MJCF qpos order. Only
the 16 active joints are written; ``mj_forward`` resolves the passive j4s via
the model's coupling.

The ball is deliberately absent: the tip_spin deploy is a blind spin loop with
no object pose, so there is nothing faithfully replayable for the object. This
script is for watching the fingers.

Usage:
  ./.pixi/envs/deploy/bin/python scripts/tools/replay_real_traj_sim.py \
      --traj /tmp/real_traj.npz [--loop] [--speed 1.0] [--coupling equality]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "src"))

from stella_reorientation.assets.robots.gaiahand20_right.gaiahand20_right_cfg import (  # noqa: E402
    _get_spec,
    _resolve_gaia20_hand_xml,
)

# qpos indices of the 16 ACTIVE joints (thumb j1..j4, then index/middle/ring/
# little j1..j3). The MJCF has 20 hinge joints; the non-thumb ``*_joint_4`` are
# passive (equality/tendon-coupled to joint_3) and skipped. Same table as
# ``dump_hand_tracking_sim.py``.
_ACTIVE_QPOS = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18])


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traj", type=str, required=True,
                   help=".npz written by play_real_tip_spin.py --record-traj.")
    p.add_argument("--loop", action="store_true",
                   help="Loop the trajectory until the window is closed.")
    p.add_argument("--speed", type=float, default=1.0,
                   help="Playback speed multiplier (default 1.0 = real time).")
    p.add_argument("--coupling", choices=["equality", "tendon"],
                   default="equality",
                   help="joint_3 -> joint_4 coupling variant of the MJCF "
                        "(default: equality).")
    p.add_argument("--physics-dt", type=float, default=0.0025,
                   help="MuJoCo physics timestep (default 0.0025).")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    z = np.load(args.traj)
    t = np.asarray(z["t"], dtype=np.float64)
    qpos = np.asarray(z["qpos"], dtype=np.float64)
    ctrl_dt = float(z["ctrl_dt"]) if "ctrl_dt" in z.files else None
    encoder_mode = str(z["encoder_mode"]) if "encoder_mode" in z.files else None
    z.close()
    if qpos.ndim != 2 or qpos.shape[1] != 20:
        raise SystemExit(
            f"--traj {args.traj}: expected qpos with 20 columns (GAIA20_SIM_JOINT_"
            f"NAMES_20 order), got shape {qpos.shape}"
        )
    n = qpos.shape[0]
    if t.shape[0] != n:
        raise SystemExit(
            f"--traj {args.traj}: t has {t.shape[0]} rows but qpos has {n}"
        )
    meta = []
    if ctrl_dt is not None:
        meta.append(f"ctrl_dt={ctrl_dt:.3f}s")
    if encoder_mode is not None:
        meta.append(f"encoder_mode={encoder_mode}")
    print(f"[replay_real_traj_sim] {n} frames over {t[-1]:.3f}s"
          + (f" ({', '.join(meta)})" if meta else ""))

    spec = _get_spec(_resolve_gaia20_hand_xml("right", args.coupling))
    model = spec.compile()
    model.opt.timestep = args.physics_dt
    data = mujoco.MjData(model)

    data.qpos[_ACTIVE_QPOS] = qpos[0][_ACTIVE_QPOS]
    mujoco.mj_forward(model, data)

    viewer = mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False,
    )
    print("[replay_real_traj_sim] viewer launched; close the window to stop.")

    play_start = time.monotonic()
    try:
        while viewer.is_running():
            elapsed = (time.monotonic() - play_start) * args.speed
            if args.loop and t[-1] > 0:
                elapsed %= t[-1]
            elif not args.loop and elapsed > t[-1]:
                break

            idx = int(np.searchsorted(t, elapsed, side="right")) - 1
            idx = max(0, min(idx, n - 1))
            data.qpos[_ACTIVE_QPOS] = qpos[idx][_ACTIVE_QPOS]
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.005)
    finally:
        viewer.close()
        print("[replay_real_traj_sim] viewer closed.")


if __name__ == "__main__":
    main()