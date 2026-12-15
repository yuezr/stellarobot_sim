"""Label a lightning pool with the gate's own repairability screen (read-only).

`view_lightning_pool.py` can filter the candidates it pages, and the filter that
matters is not raw goal-box membership: nothing in the training path demands the
reset pose already be legal.  The command term draws each goal as an *offset from
where the object already is* and repairs an illegal anchor rather than discarding
it, so a pose outside the box is perfectly usable -- unless the repair cannot fix
it, in which case every goal drawn from it inherits the violation.

That is exactly what `validate_lightning_paper_gate._start_is_repairable` tests,
and it is not a cheap predicate: it rebuilds the goal workspace (the base triangle
soup moves with the candidate's thumb) and runs the task's own
`project_into_workspace`.  Costing ~25 ms per candidate, it is far too slow to run
inside a viewer's startup, so this script pays it once and writes the verdict to a
sidecar next to the pool:

    <pool>.repairable.json

`view_lightning_pool.py` reads that file; without it, the viewer falls back to the
raw-box filter and says so.

The screen is run exactly the way the gate runs it -- same env construction, same
`state.rows -> env.reset() -> _start_is_repairable` sequence, and the same default
`wrist_pitch_range` of `(0.0, 0.0)`, which is what keeps the verdict deterministic
(the palm's frame moves with the wrist, and the pool's object poses are world-frame,
so a randomized pitch would move every candidate in and out of the box at random).

Both verdicts are recorded, because they are cheap to take together and the pair is
useful: `in_box` is measured on the *live* sim after the reset, so it
cross-checks the analytic palm-frame shortcut the viewer uses to draw its overlay.

Usage:
    ./.pixi/envs/deploy/bin/python scripts/tools/label_pool_repairable.py \\
        [pool.jsonl] [--out pool.jsonl.repairable.json]
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  GOAL_BOX_MAX_M,
  GOAL_BOX_MIN_M,
)
from stella_reorientation.tasks.pose_reach.scripts.validate_lightning_paper_gate import (
  _cache_row,
  _start_is_repairable,
)

_REPO = Path(__file__).resolve().parents[2]
_DEFAULT_POOL = _REPO / ".tmp" / "lh-v2-pool.jsonl"
_BOX_MIN = np.asarray(GOAL_BOX_MIN_M, dtype=np.float64)
_BOX_MAX = np.asarray(GOAL_BOX_MAX_M, dtype=np.float64)


def load_pool(path: Path) -> list[dict]:
  """Every candidate in the pool, in file order."""
  with path.open() as handle:
    return [json.loads(line) for line in handle if line.strip()]


def build_screening_env(first: dict):
  """The gate's env, built the gate's way, with a one-row screening cache.

  Mirrors `validate_lightning_paper_gate.run` deliberately -- if that setup ever
  changes, this script's verdicts stop meaning what they claim to mean.
  """
  tmp = tempfile.TemporaryDirectory(prefix="label-repairable-")
  cache_path = Path(tmp.name) / "screening_rows.npy"
  np.save(
    cache_path,
    _cache_row(
      np.asarray(first["q_rad"], dtype=np.float64),
      np.asarray(first["object_pos_m"], dtype=np.float64),
      np.asarray(first["object_quat_wxyz"], dtype=np.float64),
    )[None],
    allow_pickle=False,
  )
  cfg = gaiapro_hand_pose_reach_env_cfg(
    play=True,
    num_envs=1,
    grasp_cache_file=str(cache_path),
    cache_validation="paper_screened",
    # Everywhere else this is derived from the manifest's presence; the screening
    # payload has no manifest, so the gate names it too.
    action_reset_reference=True,
  )
  cfg.scene.num_envs = 1
  cfg.auto_reset = False
  cfg.seed = 0
  # The gate's own default. Kept explicit because the whole screen's outcome
  # depends on it: with the wrist free to move, the palm's frame rotates and every
  # candidate's palm-frame position -- and so its verdict -- is redrawn.
  cfg.events["reset_grasp_from_cache"].params["wrist_pitch_range"] = (0.0, 0.0)
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env.reset()
  return tmp, env


def label(env, cand: dict) -> tuple[bool, bool]:
  """``(repairable, in_box)`` for one candidate, on the live sim.

  The sequence is the gate's, verbatim: stage the row, reset onto it, ask.
  """
  state = env._grasp_cache_state  # noqa: SLF001
  state.rows = torch.as_tensor(
    _cache_row(
      np.asarray(cand["q_rad"], dtype=np.float64),
      np.asarray(cand["object_pos_m"], dtype=np.float64),
      np.asarray(cand["object_quat_wxyz"], dtype=np.float64),
    )[None],
    device=env.device,
    dtype=torch.float32,
  )
  env.reset()
  repairable = _start_is_repairable(env)

  # The box test, read off the live sim rather than the pool's world columns.
  body = env.sim.mj_model.body("robot/right_palm_link").id
  xmat = np.asarray(env.sim.mj_data.xmat[body], dtype=np.float64).reshape(3, 3)
  xpos = np.asarray(env.sim.mj_data.xpos[body], dtype=np.float64)
  p_world = np.asarray(
    env.scene["object_hammer"].data.root_link_pose_w[0, :3].cpu(), dtype=np.float64
  )
  p_palm = xmat.T @ (p_world - xpos)
  overshoot = np.maximum(np.maximum(_BOX_MIN - p_palm, p_palm - _BOX_MAX), 0.0)
  return repairable, bool(overshoot.max() <= 0.0)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("pool", nargs="?", default=str(_DEFAULT_POOL))
  parser.add_argument("--out", default=None, help="sidecar path (default <pool>.repairable.json)")
  parser.add_argument("--count", type=int, default=None, help="label only the first N (for a smoke test)")
  args = parser.parse_args()

  pool_path = Path(args.pool)
  out_path = Path(args.out) if args.out else pool_path.with_suffix(pool_path.suffix + ".repairable.json")

  cands = load_pool(pool_path)
  if args.count is not None:
    cands = cands[: args.count]
  print(f"[label] {len(cands)} candidates from {pool_path}")

  tmp, env = build_screening_env(cands[0])
  try:
    started = time.perf_counter()
    repairable_idx: list[int] = []
    in_box_idx: list[int] = []
    for i, cand in enumerate(cands):
      repairable, in_box = label(env, cand)
      if repairable:
        repairable_idx.append(i)
      if in_box:
        in_box_idx.append(i)
      if (i + 1) % 100 == 0:
        rate = (time.perf_counter() - started) / (i + 1)
        left = rate * (len(cands) - i - 1)
        print(
          f"  {i + 1}/{len(cands)}  repairable {len(repairable_idx)}  "
          f"in-box {len(in_box_idx)}  ({rate * 1000:.0f} ms each, ~{left / 60:.1f} min left)",
          flush=True,
        )
  finally:
    tmp.cleanup()

  payload = {
    "pool": str(pool_path),
    "pool_rows": len(cands),
    "screen": "validate_lightning_paper_gate._start_is_repairable",
    "wrist_pitch_range_deg": [0.0, 0.0],
    "repairable": repairable_idx,
    "in_box": in_box_idx,
  }
  out_path.write_text(json.dumps(payload))
  print(
    f"\n[label] repairable {len(repairable_idx)}/{len(cands)} "
    f"({100.0 * len(repairable_idx) / len(cands):.1f} %), "
    f"in-box {len(in_box_idx)}/{len(cands)} "
    f"({100.0 * len(in_box_idx) / len(cands):.1f} %)\n"
    f"[label] wrote {out_path}"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
