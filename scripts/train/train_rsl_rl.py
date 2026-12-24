# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Training wrapper with IsaacLab-style env/agent overrides."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import mjlab
import stella_reorientation.tasks  # noqa: F401
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scripts.train import TrainConfig
from mjlab.tasks.registry import list_tasks, load_runner_cls
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml, get_checkpoint_path, get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wandb import add_wandb_tags
from mjlab.utils.wrappers import VideoRecorder
from stella_reorientation.utils.cli_override_utils import (
  DEFAULT_TASK_ALIASES,
  resolve_task,
  split_special_args,
)
from stella_reorientation.utils.task_cfg_utils import prepare_task_cfgs


def _cuda_device_count() -> int:
  import torch

  try:
    return int(torch.cuda.device_count())
  except Exception:
    return 0


def _maybe_force_cpu_when_cuda_unavailable(
  cfg: TrainConfig,
) -> tuple[bool, TrainConfig, str | None]:
  if cfg.gpu_ids is None:
    return False, cfg, None

  if _cuda_device_count() > 0:
    return False, cfg, None

  updated_cfg = replace(cfg, gpu_ids=None)
  return (
    True,
    updated_cfg,
    "[WARN] CUDA requested but no CUDA devices are available; falling back to CPU.",
  )


def _run_train(
  task_id: str,
  cfg: TrainConfig,
  log_dir: Path,
  fresh_optimizer: bool = False,
  resume_next: bool = False,
) -> None:
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    seed = cfg.agent.seed + local_rank

  configure_torch_backends()

  cfg.agent.seed = seed
  cfg.env.seed = seed

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  env = ManagerBasedRlEnv(
    cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
  )

  log_root_path = log_dir.parent

  resume_path: Path | None = None
  if cfg.agent.resume:
    if cfg.wandb_run_path is not None:
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path), cfg.wandb_checkpoint_name
      )
      if rank == 0:
        run_id = resume_path.parent.name
        checkpoint_name = resume_path.name
        cached_str = "cached" if was_cached else "downloaded"
        print(
          f"[INFO]: Loading checkpoint from W&B: {checkpoint_name} "
          f"(run: {run_id}, {cached_str})"
        )
    else:
      resume_path = get_checkpoint_path(
        log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
      )

  if cfg.video and rank == 0:
    env = VideoRecorder(
      env,
      video_folder=Path(log_dir) / "videos" / "train",
      step_trigger=lambda step: step % cfg.video_interval == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print("[INFO] Recording videos during training.")

  env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)

  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner

  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  runner = runner_cls(env, agent_cfg, str(log_dir), device)

  add_wandb_tags(cfg.agent.wandb_tags)
  runner.add_git_repo_to_log(__file__)
  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    if fresh_optimizer:
      runner.load(
        str(resume_path),
        load_cfg={"actor": True, "critic": True, "iteration": True, "rnd": True},
        map_location=device,
      )
      print(f"[INFO] Fresh optimizer, lr={runner.alg.optimizer.param_groups[0]['lr']}")
    else:
      runner.load(str(resume_path))
      if resume_next:
        # The checkpoint is saved after the optimizer update for that iteration.
        runner.current_learning_iteration += 1
        print(
          f"[INFO] Resuming at iteration {runner.current_learning_iteration}, "
          f"save interval={cfg.agent.save_interval}, "
          f"optimizer lr={runner.alg.optimizer.param_groups[0]['lr']}"
        )

  runner.learn(
    num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
  )

  env.close()


def _launch_training(
  task_id: str,
  cfg: TrainConfig,
  fresh_optimizer: bool = False,
  resume_next: bool = False,
) -> None:
  log_root_path = Path("logs") / "rsl_rl" / cfg.agent.experiment_name
  log_root_path.resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if cfg.agent.run_name:
    log_dir_name += f"_{cfg.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  selected_gpus, num_gpus = select_gpus(cfg.gpu_ids)

  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  os.environ["MUJOCO_GL"] = "egl"

  if num_gpus <= 1:
    _run_train(task_id, cfg, log_dir, fresh_optimizer, resume_next)
  else:
    import torchrunx

    logging.basicConfig(level=logging.INFO)

    if "TORCHRUNX_LOG_DIR" not in os.environ:
      if cfg.torchrunx_log_dir is not None:
        os.environ["TORCHRUNX_LOG_DIR"] = cfg.torchrunx_log_dir
      else:
        os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
    ).run(_run_train, task_id, cfg, log_dir, fresh_optimizer, resume_next)


def _restart_background_run(log: Path, task_id: str, cfg: TrainConfig) -> None:
  """Release the GPU only for the matching local run being resumed (Linux)."""
  import psutil
  import torch

  root = Path("logs/rsl_rl") / cfg.agent.experiment_name
  checkpoint = get_checkpoint_path(root, cfg.agent.load_run, cfg.agent.load_checkpoint)
  if (
    log.resolve().parent != Path("logs/train").resolve()
    or not log.name.endswith(f"_{task_id}.log")
    or f"[INFO] Logging experiment in directory: {checkpoint.parent}"
    not in log.read_text().splitlines()
  ):
    raise ValueError("The checkpoint and background log must belong to the same run")
  state = torch.load(checkpoint, map_location="cpu", weights_only=True)
  if not all(
    k in state
    for k in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter")
  ):
    raise ValueError("Incomplete PPO checkpoint")
  pid = int(log.with_suffix(".pid").read_text())
  # psutil also checks process creation time before sending a signal.
  job = psutil.Process(pid)
  if (
    job.uids().real != os.getuid()
    or os.getsid(pid) != pid
    or not Path(f"/proc/{pid}/fd/1").samefile(log)
    or not Path(job.cwd()).samefile(Path.cwd())
    or job.cmdline()[1:5] != ["-u", str(Path(__file__).resolve()), "--task", task_id]
  ):
    raise RuntimeError("The saved PID does not match this background training job")
  print(f"[INFO] Restarting PID {pid} from {checkpoint}", flush=True)
  job.send_signal(signal.SIGINT)
  job.wait(timeout=60)


def main() -> None:
  parser = argparse.ArgumentParser(add_help=False)
  parser.add_argument("--task", type=str, default=None)
  parser.add_argument("--require-gpu", action="store_true")
  parser.add_argument("--validate-only", action="store_true")
  parser.add_argument("--level-mount", action="store_true")
  parser.add_argument("--record-validation", action="store_true")
  parser.add_argument(
    "--feedback-case",
    choices=(
      "clean",
      "echo",
      "vision",
      "both",
      "deploy50",
      "deploy55",
      "deploy65",
      "simnorm65",
      "raw65",
    ),
    help="Frozen Gaia20 backlash validation with paired goals and deployment observations",
  )
  parser.add_argument("--fresh-optimizer", action="store_true")
  parser.add_argument("--resume-next", action="store_true")
  parser.add_argument("--background", action="store_true")
  parser.add_argument("--restart-log", type=Path)
  known, remaining = parser.parse_known_args()

  task_from_equals, tyro_args, overrides = split_special_args(remaining)
  chosen_task = known.task or task_from_equals or "reorient"
  task_id = resolve_task(
    chosen_task,
    task_aliases=DEFAULT_TASK_ALIASES,
    all_tasks=list_tasks(),
  )
  prepared_env_cfg, prepared_agent_cfg = prepare_task_cfgs(
    task_id, overrides, play=known.validate_only
  )

  cfg = tyro.cli(
    TrainConfig,
    args=tyro_args,
    default=replace(
      TrainConfig.from_task(task_id),
      env=prepared_env_cfg,
      agent=prepared_agent_cfg,
    ),
    prog=sys.argv[0] + f" --task {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )

  if known.record_validation and not known.validate_only:
    parser.error("--record-validation requires --validate-only")
  if known.feedback_case and not (known.validate_only and known.level_mount):
    parser.error("--feedback-case requires --validate-only --level-mount")
  backlash_tasks = ("Gaia20Hand_Reorient_Backlash", "Gaia20Hand_Reorient_BacklashV2")
  if known.level_mount and (not known.validate_only or task_id not in backlash_tasks):
    parser.error("--level-mount is only supported for Gaia20 backlash validation")
  if known.validate_only:
    if task_id not in ("Gaia20Hand_Reorient", *backlash_tasks):
      parser.error("Validation supports Gaia20 cube reorientation tasks only")
    if (
      known.restart_log
      or known.resume_next
      or known.fresh_optimizer
      or known.background
    ):
      parser.error("Validation cannot restart or modify a training run")
    if not cfg.agent.resume or cfg.wandb_run_path:
      parser.error("Use agent.resume=true and a local checkpoint for validation")
    if not cfg.gpu_ids or not _cuda_device_count():
      parser.error("GPU validation requires CUDA")
    gpus, count = select_gpus(cfg.gpu_ids)
    if not gpus or count != 1:
      parser.error("Select one GPU for validation")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
    root = Path("logs/rsl_rl") / cfg.agent.experiment_name
    checkpoint = get_checkpoint_path(
      root, cfg.agent.load_run, cfg.agent.load_checkpoint
    )
    from stella_reorientation.tasks.reorient.tooling.gaia20_eval import (
      validate_checkpoint,
    )

    validate_checkpoint(
      task_id,
      cfg,
      checkpoint,
      level_mount=known.level_mount,
      record=known.record_validation,
      feedback_case=known.feedback_case,
    )
    return
  if known.fresh_optimizer and not cfg.agent.resume:
    parser.error("--fresh-optimizer requires agent.resume=true")
  if known.resume_next and (not cfg.agent.resume or known.fresh_optimizer):
    parser.error("--resume-next requires a full optimizer resume")
  if known.restart_log and (
    not known.background or not known.resume_next or cfg.wandb_run_path is not None
  ):
    parser.error("--restart-log requires --background --resume-next and a local run")
  if known.require_gpu and (
    not cfg.gpu_ids or not _cuda_device_count() or not select_gpus(cfg.gpu_ids)[1]
  ):
    parser.error("No selected CUDA device. CPU fallback is disabled.")
  if known.background:
    log = Path("logs/train") / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{task_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    args = [arg for arg in sys.argv[1:] if arg != "--background"]
    if known.restart_log:
      if "--restart-log" in args:
        idx = args.index("--restart-log")
        del args[idx : idx + 2]
      else:
        args = [arg for arg in args if not arg.startswith("--restart-log=")]
      _restart_background_run(known.restart_log, task_id, cfg)
    with log.open("x") as output:
      job = subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).resolve()), *args],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=output,
        stderr=subprocess.STDOUT,
      )
    log.with_suffix(".pid").write_text(f"{job.pid}\n")
    print(f"[INFO] Training PID={job.pid}, log={log.resolve()}")
    return
  changed, cfg, message = _maybe_force_cpu_when_cuda_unavailable(cfg)
  if changed and message is not None:
    print(message)
  _launch_training(
    task_id=task_id,
    cfg=cfg,
    fresh_optimizer=known.fresh_optimizer,
    resume_next=known.resume_next,
  )


if __name__ == "__main__":
  main()
