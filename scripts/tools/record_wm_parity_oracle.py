# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Record the world-model parity oracle from the real pose_reach environment.

Run this before touching anything in ``rl/world_model`` that reimplements task
semantics, and again whenever the task config changes: the dump is what makes
"the port agrees with the simulator" a test instead of a judgement call.

Examples:
  ./.pixi/envs/deploy/bin/python scripts/tools/record_wm_parity_oracle.py
  ./.pixi/envs/deploy/bin/python scripts/tools/record_wm_parity_oracle.py \\
      --num-envs 256 --steps 400 --device cuda:0 --out logs/wm/parity/oracle.pt
"""

from __future__ import annotations

import argparse

from stella_reorientation.rl.world_model.parity_oracle import (
  OracleConfig,
  record,
  save,
  summarize_staleness,
)

_DEFAULT_OUT = "logs/wm/parity/oracle.pt"


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--num-envs", type=int, default=64)
  parser.add_argument("--steps", type=int, default=200)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default="cpu")
  parser.add_argument(
    "--no-grasp-cache",
    action="store_true",
    help="Resets skip the stable-grasp cache; the object opens in a uniform "
    "attitude and most episodes are spent recovering, not reaching.",
  )
  parser.add_argument(
    "--zero-action",
    action="store_true",
    help="Hold still instead of driving the stratified action schedule. Useful "
    "for isolating contact/palm-force labels from motion.",
  )
  parser.add_argument("--out", default=_DEFAULT_OUT)
  args = parser.parse_args()

  payload = record(
    OracleConfig(
      num_envs=args.num_envs,
      steps=args.steps,
      seed=args.seed,
      device=args.device,
      use_grasp_cache=not args.no_grasp_cache,
      action_mode="zero" if args.zero_action else "smooth",
    )
  )
  path = save(payload, args.out)

  data = payload["data"]
  print(f"[INFO] wrote {path}")
  print(f"[INFO] steps={data['pre/joint_pos'].shape[0]} "
        f"envs={data['pre/joint_pos'].shape[1]} fields={len(data)}")
  print(f"[INFO] reward terms: {payload['meta']['env']['reward_terms']}")
  print("[INFO] reward-instant staleness (derived vs exact):")
  for name, stats in summarize_staleness(payload).items():
    print(
      f"  {name:16s} mean={stats['mean']:.3e} p50={stats['p50']:.3e} "
      f"p99={stats['p99']:.3e} max={stats['max']:.3e}"
    )
  drops = float(data["reward/cage_counter"].max())
  print(f"[INFO] cage counter max={drops:.1f} (drop threshold is 10)")
  done = data["reward/done"].float()
  print(f"[INFO] done events: {int(done.sum())} over {done.numel()} env-steps")
  print(f"[INFO] resets recorded: {len(payload['resets'])}")
  dropped = payload["meta"]["dropped"]
  if dropped:
    print(f"[WARN] fields dropped from the dense dump ({len(dropped)}): {dropped}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
