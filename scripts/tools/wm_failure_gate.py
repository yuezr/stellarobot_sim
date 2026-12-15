# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Does the failure head know an episode is about to end?

Stage 5's last acceptance item. Imagination has no termination: a rollout that
keeps paying reward for a hand that has already dropped the object teaches the
actor that dropping is free, so the return has to be cut where the real episode
would have ended (``failure.py``). The question here is whether the head that
does the cutting ranks a transition that ends the episode above one that does
not -- AUROC, on the held-out environments, because a cage drop is rare enough
that an accuracy figure would only report the majority class.

**Two numbers, and the second is the one that matters.** ``realised`` scores the
head on the state the environment actually reached; ``imagined`` scores it on
the world model's own rollout. Deployment is the imagined path, so a head that
looks good on the recorded state and poor on the rollout was fitted on a
distribution imagination never produces -- the same exposure-bias mistake as
teacher-forcing the world model. Both paths are in the fit for that reason
(``fit_failure_head(world_model=...)``); ``--no-train-imagined`` drops the
second one, which is only useful for showing that it mattered.

**The floor is chance, and there is a measured one.** The *contact* head scores
0.57 on the same ``cage_drop`` labels in the stage-4 gate, which is
indistinguishable from chance: it is asked whether a finger is touching, not
whether the object is leaving. That is the number a head which models nothing
about failure produces here, and it is printed beside the result.

**The criterion is 0.5, not a coefficient invented at the keyboard.** Same
argument as the two gates before this one: any other threshold would be a
statement about the author. What is required is that the head orders the two
classes better than a coin, and the positive count is printed beside it so a
pass on two hundred positives is not read as a pass on two.

Examples:
  env -u PYTHONPATH ./.pixi/envs/deploy/bin/python \\
      scripts/tools/wm_failure_gate.py \\
      --reuse logs/wm/gate5 --model logs/wm/gate5_long/world_model.pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from stella_reorientation.rl.world_model.buffer import ReplayBuffer
from stella_reorientation.rl.world_model.failure import (
  failure_auroc,
  fit_failure_head,
)
from stella_reorientation.rl.world_model.networks import FailureHead, WorldModel
from stella_reorientation.rl.world_model.training import IMAGINATION_HORIZON

#: The horizon the head is asked about. Imported, never written here: it is the
#: horizon imagination runs, and a head scored at a different one would be
#: answering a question stage 6 never asks.
HORIZON = IMAGINATION_HORIZON

#: What the contact head scored on the same ``cage_drop`` labels, measured twice
#: in the stage-4 gate (0.568 on one fit, 0.565 on the longer one). Printed as
#: the floor a head that actually models failure has to clear; not a criterion,
#: because it comes from a different label set.
CONTACT_HEAD_FLOOR = 0.565


def _auroc_error(a: float, n_pos: float, n_neg: float) -> float:
  """Hanley-McNeil's standard error of an AUROC; ``nan`` when undefined.

  Printed because the held-out draw has a few hundred positives at most, and on
  that many the difference between 0.62 and 0.68 is inside the noise. Without a
  scale beside it, a number from this gate invites the reading that it is exact.
  """
  if n_pos <= 0 or n_neg <= 0 or not math.isfinite(a):
    return float("nan")
  a = min(max(a, 1e-9), 1.0 - 1e-9)
  q1 = a / (2.0 - a)
  q2 = 2.0 * a * a / (1.0 + a)
  variance = (
    a * (1.0 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)
  )
  return math.sqrt(max(variance, 0.0) / (n_pos * n_neg))


def main() -> int:
  args = _parse()
  torch.manual_seed(args.seed)
  device = torch.device(args.device)

  source = Path(args.reuse)
  payload = torch.load(source / "buffer.pt", map_location="cpu", weights_only=False)
  buffer = ReplayBuffer.from_state_dict(payload["buffer"], device)
  context = payload["context"].to(device)
  meta = payload["meta"]
  print(
    f"reusing {source / 'buffer.pt'}: {len(buffer)} steps x {buffer.num_envs} "
    f"envs; train envs {buffer.train_end}, holdout {buffer.num_envs - buffer.train_end}"
  )

  world = WorldModel(
    meta["dynamics"],
    control_dim=int(meta["control_dim"]),
    contact_dim=int(meta["contact_dim"]),
    hidden=tuple(args.hidden),
  ).to(device)
  checkpoint = torch.load(args.model, map_location=device, weights_only=False)
  world.load_state_dict(checkpoint["model"])
  world.eval()
  # Only the head is being fitted. Gradients that reach the world model through
  # the imagined path are real but have nowhere to go, and accumulating them
  # across the whole fit costs memory and time for nothing. The head's own
  # gradient w.r.t. its input still flows -- it is the model's parameters that
  # are frozen, not the graph.
  world.requires_grad_(False)

  head = FailureHead(
    meta["dynamics"].state.dim,
    context.shape[-1],
    hidden=tuple(args.head_hidden),
  ).to(device)
  # One generator for the whole run, so a re-run with the same --seed sees the
  # same batches. It lives on the buffer's device because the buffer draws with
  # it directly.
  generator = torch.Generator(device=device).manual_seed(args.seed)

  report = fit_failure_head(
    head,
    buffer,
    context,
    world_model=None if args.no_train_imagined else world,
    steps=args.fit_steps,
    batch_size=args.batch_size,
    window=HORIZON,
    lr=args.lr,
    generator=generator,
  )
  print(
    f"\nfitted {report.steps} steps; the fit saw {report.positives} episode-ending "
    f"labels out of {report.total} transitions "
    "(over-sampled on purpose -- drops are rare)"
  )
  print(f"settled loss {report.settled():.4f}")

  head.eval()
  scores = failure_auroc(
    head,
    buffer,
    context,
    world_model=world,
    batch_size=args.eval_windows,
    horizon=HORIZON,
    generator=generator,
  )
  count = scores["failure/holdout/count"]
  positives = scores["failure/holdout/positives"]
  realised = scores["failure/holdout/auroc/realised"]
  imagined = scores["failure/holdout/auroc/imagined"]
  error = _auroc_error(imagined, positives, count - positives)
  print(
    f"\nheld out, {int(count)} windows of {HORIZON} steps, "
    f"{int(positives)} of them end the episode"
  )
  print(f"  realised   {realised:>7.3f}   (the head on the recorded next state)")
  print(
    f"  imagined   {imagined:>7.3f} +-{error:.3f}   "
    "(the state imagination produces -- the one deployment asks about)"
  )
  print(
    f"  a head that knows nothing about failure scored {CONTACT_HEAD_FLOOR:.3f} "
    "on the same labels in stage 4"
  )

  passed = math.isfinite(imagined) and imagined > 0.5
  print()
  print(f"  [{'ok' if passed else 'XX'}] imagined beats chance: {imagined:.3f} > 0.500")
  if math.isfinite(imagined) and math.isfinite(realised) and realised - imagined > 0.1:
    print(
      "  !! well below the realised score: the head was fitted on a state "
      "distribution the rollout does not produce"
    )

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  result = {
    **scores,
    "failure/auroc/error": error,
    "failure/fit/steps": float(report.steps),
    "failure/fit/positives": float(report.positives),
    "failure/fit/transitions": float(report.total),
    "failure/fit/loss": report.settled(),
    "contact_head_floor": CONTACT_HEAD_FLOOR,
    "horizon": HORIZON,
    "passed": passed,
  }
  (out / "failure_gate.json").write_text(json.dumps(result, indent=2, sort_keys=True))
  print(f"\n{'gate PASSED' if passed else 'gate FAILED'}; wrote {out / 'failure_gate.json'}")
  return 0 if passed else 1


def _parse() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--reuse",
    default="logs/wm/gate5",
    help="a directory an accuracy-gate run wrote: buffer.pt and its context",
  )
  parser.add_argument("--model", default=None, help="the world model checkpoint")
  parser.add_argument("--fit-steps", type=int, default=2000)
  parser.add_argument("--batch-size", type=int, default=256)
  parser.add_argument(
    "--eval-windows",
    type=int,
    default=16384,
    help="held-out windows; a cage drop is about one in a hundred, so the "
    "positive count -- printed -- is what the AUROC rests on",
  )
  parser.add_argument("--hidden", type=int, nargs="+", default=[2048, 2048, 2048])
  parser.add_argument("--head-hidden", type=int, nargs="+", default=[256, 128])
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  parser.add_argument(
    "--no-train-imagined",
    action="store_true",
    help="fit on the recorded next state only; the head then never sees the "
    "world model's own error, which is the mistake this flag exists to show",
  )
  parser.add_argument("--out", default="logs/wm/failure_gate")
  args = parser.parse_args()
  if not args.model:
    parser.error("--model is required: the imagined score path needs a checkpoint")
  return args


if __name__ == "__main__":
  raise SystemExit(main())
