# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 hardware utilities."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deploy.reorient.lib.hand_driver import Gaia20HandDriver


def _make_driver(args: argparse.Namespace) -> Gaia20HandDriver:
    return Gaia20HandDriver(
        port=args.port,
        baudrate=args.baudrate,
        use_slcan=args.use_slcan,
        has_main_board=args.has_main_board,
        smooth_level=args.smooth_level,
        home_duration_s=args.home_duration,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Gaia20 hardware utilities.")
    parser.add_argument("command", choices=("home", "check"))
    parser.add_argument("--port", default=None)
    parser.add_argument("--baudrate", type=int, default=230400)
    parser.add_argument(
        "--use-slcan", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--has-main-board", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--smooth-level", type=int, default=-1)
    parser.add_argument("--home-duration", type=float, default=3.0)
    args = parser.parse_args()

    with _make_driver(args) as driver:
        if args.command == "home":
            driver.home()
            print("[gaia20] home pose reached")
            return 0

        qpos = driver.read_encoders()
        if qpos.shape != (20,) or not np.isfinite(qpos).all():
            raise RuntimeError(f"Invalid Gaia20 encoder state: shape={qpos.shape}")
        print("[gaia20] encoder check passed")
        print(np.array2string(qpos, precision=5, suppress_small=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
