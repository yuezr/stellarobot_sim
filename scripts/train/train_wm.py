# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Train ``GaiaproHand_PoseReach_WM``: the world model *is* the simulator.

Why this is not a flag on ``train_rsl_rl.py``. That script wraps the env in
``RslRlVecEnvWrapper`` -- which auto-resets a done environment before returning
from ``step``, and hands the runner an interface whose observation is the *last*
step's, not the environment's own. Both are wrong here:

* the world model trains on the terminal transition (the drop is the label the
  failure head exists for), and with auto-reset the state read back from ``step``
  is already the next episode's. ``auto_reset=False`` is set below and the
  collector resets the finished environments itself, after writing the row;
* the imagination path drives ``env.reward_manager`` and
  ``env.observation_manager`` directly -- the whole design of this port is that
  there is no second implementation of the reward -- and those managers are
  attributes of the bare environment, not of the wrapper.

So: build the env, flip the one flag, hand it to ``WorldModelRunner``.

The log directory is ``logs/wm/...``, never ``logs/rsl_rl/...``. Both trees hold
``model_<iter>.pt`` files, and ``mjlab.utils.os.get_checkpoint_path`` resolves a
resume with a prefix ``re.match`` that takes the last name in sort order -- two
learners writing that pattern into one tree would have each other's checkpoints
picked up as their own.

Examples:
  env -u PYTHONPATH ./.pixi/envs/deploy/bin/python scripts/train/train_wm.py \\
      --task GaiaproHand_PoseReach_WM --num-envs 64 --iterations 3
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

import stella_reorientation.tasks  # noqa: F401 -- registers the tasks
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends
from stella_reorientation.rl.world_model.runner import (
  WorldModelRunner,
  WorldModelRunnerCfg,
)

DEFAULT_TASK = "GaiaproHand_PoseReach_WM"
DEFAULT_LOG_ROOT = "logs/wm/gaiapro_pose_reach"


def main() -> int:
  args = _parse()
  if not args.task.endswith("_WM"):
    print(
      f"[WARN] {args.task} is not a world-model task id. The runner will run, "
      "but the PPO tasks share their env builder with it and only differ in "
      "which learner drives it."
    )

  os.environ.setdefault("MUJOCO_GL", "egl")
  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(args.task, play=False)
  if args.num_envs is not None:
    env_cfg.scene.num_envs = int(args.num_envs)
  # The one flag this whole script exists to set. See the module docstring.
  env_cfg.auto_reset = False
  env_cfg.seed = args.seed

  runner_cfg = load_rl_cfg(args.task)
  if not isinstance(runner_cfg, WorldModelRunnerCfg):
    raise TypeError(
      f"{args.task} is registered with {type(runner_cfg).__name__}, not a "
      "WorldModelRunnerCfg; this script cannot drive a PPO task."
    )
  for name, value in _overrides(args).items():
    setattr(runner_cfg, name, value)
  if args.iterations is not None:
    runner_cfg.iterations = int(args.iterations)

  log_dir = _log_dir(args)
  log_dir.mkdir(parents=True, exist_ok=True)
  dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
  dump_yaml(log_dir / "params" / "runner.yaml", asdict(runner_cfg))
  print(
    f"[INFO] device={device} task={args.task} envs={env_cfg.scene.num_envs} "
    f"iterations={runner_cfg.iterations}\n[INFO] logging to {log_dir}"
  )

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  try:
    runner = WorldModelRunner(env, runner_cfg, log_dir, device)
    if args.resume:
      runner.load(args.resume)
    runner.learn()
  finally:
    env.close()
  return 0


#: ``WorldModelRunnerCfg`` fields the command line is allowed to touch. Not every
#: field: the network widths and the horizon are coupled to the checkpoint and to
#: a measured constant (``training.IMAGINATION_HORIZON``), and a typo there would
#: be found hours later by a shape error rather than here.
_OVERRIDABLE = (
  "collect_steps",
  "buffer_steps",
  "action_noise",
  "wm_fit_steps",
  "wm_batch",
  "wm_only_iterations",
  "failure_fit_steps",
  "failure_batch",
  "failure_warmup_iterations",
  "gamma",
  "lam",
  "policy_lr",
  "critic_lr",
  "save_interval",
)


def _overrides(args: argparse.Namespace) -> dict[str, object]:
  """Whatever the user passed, as ``{field: value}``; unset stays unset."""
  known = {field.name for field in fields(WorldModelRunnerCfg)}
  overrides: dict[str, object] = {}
  for name in _OVERRIDABLE:
    if name not in known:  # pragma: no cover -- a rename in the dataclass
      raise KeyError(f"{name!r} is not a WorldModelRunnerCfg field")
    value = getattr(args, name)
    if value is not None:
      overrides[name] = value
  return overrides


def _log_dir(args: argparse.Namespace) -> Path:
  if args.log_dir:
    return Path(args.log_dir)
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.run_name:
    stamp += f"_{args.run_name}"
  return Path(args.log_root) / stamp


def _field_types() -> dict[str, type]:
  """``argv`` conversion for the overridable fields, read off the dataclass.

  Hand-written ``type=int`` next to each ``add_argument`` is a second copy of
  the field's type, and a later change of one would silently leave a string on
  the config where the runner expects a number.
  """
  types: dict[str, type] = {}
  for field in fields(WorldModelRunnerCfg):
    if isinstance(field.default, (int, float)) and not isinstance(
      field.default, bool
    ):
      types[field.name] = type(field.default)
  return types


def _parse() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--task", default=DEFAULT_TASK)
  parser.add_argument("--device", default=None, help="default: cuda:0 when present")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument(
    "--num-envs",
    type=int,
    default=None,
    help="override the registered count; a smoke run wants 64, not 8192",
  )
  parser.add_argument("--iterations", type=int, default=None)
  parser.add_argument("--log-root", default=DEFAULT_LOG_ROOT)
  parser.add_argument("--log-dir", default=None, help="an exact directory")
  parser.add_argument("--run-name", default=None)
  parser.add_argument(
    "--resume", default=None, help="a checkpoint written by WorldModelRunner"
  )
  types = _field_types()
  for name in _OVERRIDABLE:
    parser.add_argument(
      f"--{name.replace('_', '-')}", dest=name, default=None, type=types[name]
    )
  return parser.parse_args()


if __name__ == "__main__":
  raise SystemExit(main())
