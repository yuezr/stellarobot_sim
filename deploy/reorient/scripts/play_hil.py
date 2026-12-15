# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
# ruff: noqa: E402, I001
"""Run one Gaia20 simulation environment mirrored to the physical hand."""
from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import mjlab
import stella_reorientation.tasks  # noqa: F401
import tyro
from mjlab.scripts.play import PlayConfig
from mjlab.tasks.registry import list_tasks

from deploy.reorient.lib.gaia_hil import GaiaHilMirrorEnv, GaiaHilNativeViewer
from deploy.reorient.lib.hand_driver import Gaia20HandDriver
from stella_reorientation.utils.cli_override_utils import (
    DEFAULT_TASK_ALIASES,
    resolve_task,
    split_special_args,
)
from stella_reorientation.utils.play_runner import run_play_with_cfg
from stella_reorientation.utils.task_cfg_utils import prepare_task_cfgs


def _default_log_file() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("logs") / "hil" / f"gaia20_hil_{stamp}.npz"


def _build_hil_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        add_help=False,
        description="Additional Gaia20 hardware-in-the-loop options",
    )
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument(
        "--arm",
        action="store_true",
        help="Connect and move the physical Gaia20 hand. Without this flag, dry-run only.",
    )
    parser.add_argument("--gaia-port", type=str, default=None)
    parser.add_argument("--gaia-baudrate", type=int, default=230400)
    parser.add_argument(
        "--gaia-use-slcan",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--gaia-has-main-board",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--gaia-smooth-level", type=int, default=-1)
    parser.add_argument("--gaia-command-speed", type=float, default=1.0)
    parser.add_argument("--gaia-home-duration", type=float, default=3.0)
    parser.add_argument("--gaia-read-timeout", type=float, default=0.035)
    parser.add_argument("--log-file", type=Path, default=None)
    return parser


def _parse_hil_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = _build_hil_parser()
    if "--help" in argv or "-h" in argv:
        print(parser.format_help())
    return parser.parse_known_args(argv)


def main() -> None:
    hil_args, remaining = _parse_hil_args(sys.argv[1:])
    task_from_equals, tyro_args, overrides = split_special_args(remaining)
    chosen_task = hil_args.task or task_from_equals or "Gaia20Hand_Reorient"
    task_id = resolve_task(
        chosen_task,
        task_aliases=DEFAULT_TASK_ALIASES,
        all_tasks=list_tasks(),
    )
    if task_id != "Gaia20Hand_Reorient":
        raise ValueError(
            "play-hil supports only task 'Gaia20Hand_Reorient', "
            f"got {task_id!r}"
        )

    cfg = tyro.cli(
        PlayConfig,
        args=tyro_args,
        default=PlayConfig(),
        prog=sys.argv[0] + f" --task {chosen_task}",
        config=mjlab.TYRO_FLAGS,
    )
    if cfg.num_envs not in (None, 1):
        print(f"[hil] forcing --num-envs 1 (requested {cfg.num_envs})")
    if cfg.viewer not in ("auto", "native"):
        raise ValueError(
            f"play-hil requires the native viewer, got --viewer {cfg.viewer!r}"
        )
    if cfg.video:
        raise ValueError("play-hil does not support --video; use the live native viewer")
    cfg = replace(cfg, num_envs=1, viewer="native")

    env_cfg, agent_cfg = prepare_task_cfgs(task_id, overrides, play=True)
    log_file = hil_args.log_file or _default_log_file()
    driver_context = (
        Gaia20HandDriver(
            port=hil_args.gaia_port,
            baudrate=hil_args.gaia_baudrate,
            use_slcan=hil_args.gaia_use_slcan,
            has_main_board=hil_args.gaia_has_main_board,
            smooth_level=hil_args.gaia_smooth_level,
            home_duration_s=hil_args.gaia_home_duration,
            read_timeout_s=hil_args.gaia_read_timeout,
            command_speed=hil_args.gaia_command_speed,
            encoder_mode="background",
        )
        if hil_args.arm
        else nullcontext(None)
    )

    if not hil_args.arm:
        print("[hil] DRY-RUN: pass --arm to connect and move the physical hand")

    with driver_context as driver:
        run_play_with_cfg(
            task_id,
            cfg,
            env_cfg,
            agent_cfg,
            env_wrapper_factory=lambda env: GaiaHilMirrorEnv(
                env,
                driver=driver,
                log_file=log_file,
            ),
            viewer_factory=lambda env, policy, _backend: GaiaHilNativeViewer(
                env, policy
            ),
        )


if __name__ == "__main__":
    main()
