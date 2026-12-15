#!/usr/bin/env python3
"""Render the training-initial state of the tip-spin HORA ball task.

Approach mirrors the turnball ``scripts/test/render_init.py`` (multi-seed,
side+top views, self-contained samples.html) but the pose comes from the
REAL training env: we build the registered HORA env cfg and call
``env.reset(seed=...)``, so what you see is the actual first frame the
policy sees (wrist randomization + domain random and all).

Usage:
    pixi run python scripts/test/render_init.py --task gaia20_agility_ball_tip_z_slow_hora
    pixi run python scripts/test/render_init.py --num-samples 8 --seed 0

Output:
    <out>/sample_<seed>_side.png / sample_<seed>_top.png
    <out>/samples.html
"""

from __future__ import annotations

import argparse
import base64
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image

import stella_reorientation.tasks  # noqa: F401  (register tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks
from mjlab.utils.torch import configure_torch_backends
from stella_reorientation.utils.cli_override_utils import (
  DEFAULT_TASK_ALIASES,
  resolve_task,
)
from stella_reorientation.utils.task_cfg_utils import (
  prepare_task_cfgs,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# (label, elevation) — same two-eye convention as the turnball renderer.
_VIEWS = (("side", -18.0), ("top", -80.0))
_AZIMUTH = 90.0


def _parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--task", type=str, default="gaia20_agility_ball_tip_z_slow_hora",
                 help="Registered task id (default: the ball HORA stage-1 task).")
  p.add_argument("--num-samples", type=int, default=3,
                 help="Number of base-seeds to reset+render (wrist randomisation).")
  p.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
  p.add_argument("--output-dir", type=str, default=None,
                 help="Output dir; default <repo>/cache/<task>_render_init")
  p.add_argument("--width", type=int, default=640)
  p.add_argument("--height", type=int, default=480)
  p.add_argument("--no-html", action="store_true", help="Skip samples.html")
  p.add_argument(
    "--grasp-file",
    type=str,
    default=None,
    help="pose_editor .npy initial state to load instead of the task's built-in "
    "start grasp (robot joint angles + object pose override; size/mass scale "
    "only if the task cfg supports it).",
  )
  p.add_argument("--device", type=str, default=None)
  return p.parse_args()


def _copy_view(model: mujoco.MjModel, base: mujoco.MjvCamera,
               elevation: float) -> mujoco.MjvCamera:
  """The env's tracking camera, re-aimed to another elevation."""
  cam = mujoco.MjvCamera()
  mujoco.mjv_defaultFreeCamera(model, cam)
  cam.type = base.type
  cam.fixedcamid = base.fixedcamid
  cam.trackbodyid = base.trackbodyid
  cam.lookat[:] = np.asarray(base.lookat)
  cam.distance = float(base.distance)
  cam.elevation = elevation
  cam.azimuth = _AZIMUTH
  return cam


def _render(env: ManagerBasedRlEnv, elevation: float) -> np.ndarray:
  renderer = env._offline_renderer  # reuse cfg's tracking camera
  cam = _copy_view(env.sim.mj_model, renderer._cam, elevation)
  renderer.update(env.sim.data, camera=cam)
  return renderer.render()


def _write_html(rows: list[tuple[int, str, str]], out_dir: Path, task_id: str) -> None:
  cards = []
  for sid, side_p, top_p in rows:
    side_b64 = base64.b64encode(Path(side_p).read_bytes()).decode()
    top_b64 = base64.b64encode(Path(top_p).read_bytes()).decode()
    cards.append(f"""
    <div class="card">
      <div class="idx">seed {sid}</div>
      <div class="row">
        <figure><img src="data:image/png;base64,{side_b64}"><figcaption>side</figcaption></figure>
        <figure><img src="data:image/png;base64,{top_b64}"><figcaption>top</figcaption></figure>
      </div>
    </div>""")

  html = f"""<title>{task_id} training init</title>
<style>
  body {{ font-family: system-ui; background: #1a1a2e; color: #eee; padding: 20px; max-width: 1100px; margin: 0 auto; }}
  h1 {{ font-size: 22px; }} p {{ color: #aaa; }}
  .card {{ margin-bottom: 24px; border: 1px solid #333; border-radius: 8px; padding: 12px; }}
  .idx {{ font-weight: bold; color: #4fc3f7; margin-bottom: 8px; }}
  .row {{ display: flex; gap: 12px; }}
  figure {{ flex: 1; margin: 0; text-align: center; }}
  figure img {{ width: 100%; border-radius: 6px; border: 2px solid #444; }}
  figcaption {{ font-size: 12px; color: #aaa; margin-top: 4px; }}
</style>
<h1>{task_id} training initial state</h1>
<p>one frame per env.reset(seed=...) — wrist randomization included. task: {task_id}</p>
{''.join(cards)}
"""
  (out_dir / "samples.html").write_text(html)


def main() -> None:
  args = _parse_args()
  configure_torch_backends()
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  all_tasks = list_tasks()
  if args.task not in all_tasks:
    raise ValueError(
      f"{args.task} not in registry; candidates: "
      + ", ".join(t for t in all_tasks if "agility" in t or "nailong" in t)
    )

  env_cfg, _ = prepare_task_cfgs(args.task, [], play=True)
  if args.grasp_file is not None:
    from stella_reorientation.assets.objects.inhand_object.agility_ball_grasp_io import (
      load_ball_grasp_file,
    )

    grasp = load_ball_grasp_file(args.grasp_file)
    env_cfg.scene.entities["robot"].init_state = grasp["robot_init_state"]
    env_cfg.scene.entities["object"].init_state = grasp["object_init_state"]
    print(f"  loaded grasp from {args.grasp_file}")
  env_cfg.viewer.width = args.width
  env_cfg.viewer.height = args.height

  out_dir = Path(args.output_dir) if args.output_dir else (
    _PROJECT_ROOT / "cache" / f"{args.task}_render_init")
  out_dir.mkdir(parents=True, exist_ok=True)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  rows: list[tuple[int, str, str]] = []
  try:
    for i in range(args.num_samples):
      seed = args.seed + i
      env.reset(seed=seed)
      side_p = str(out_dir / f"sample_{seed}_side.png")
      top_p = str(out_dir / f"sample_{seed}_top.png")
      img_side = Image.fromarray(_render(env, _VIEWS[0][1]).astype(np.uint8))
      img_top = Image.fromarray(_render(env, _VIEWS[1][1]).astype(np.uint8))
      img_side.save(side_p)
      img_top.save(top_p)
      rows.append((seed, side_p, top_p))
      print(f"  seed {seed}: {Path(side_p).name}, {Path(top_p).name}")
  finally:
    env.close()

  if not args.no_html:
    _write_html(rows, out_dir, args.task)
    print(f"  {out_dir / 'samples.html'}")
  print(f"Done. {args.num_samples} samples -> {out_dir}")


if __name__ == "__main__":
  main()