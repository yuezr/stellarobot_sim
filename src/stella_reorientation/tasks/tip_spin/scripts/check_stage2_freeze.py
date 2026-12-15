#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Verify a HORA stage-2 run froze its teacher and trained its student.

Stage 2 fits an extrinsics estimator against a FIXED stage-1 teacher. If any of
the teacher drifts, the regression target moves and the validated stage-1 policy
is quietly gone -- and the symptom is a *faster*-falling loss, i.e. it looks like
stage 2 working unusually well.

MEASURED, this is not hypothetical. The first stage-2 implementation froze the
normalizers with ``.eval()``. That holds for exactly one iteration:
``PPO.train_mode()`` calls ``actor.train()`` at the top of every iteration and
``nn.Module.train`` recurses into every submodule. A 20-iteration smoke run left
all 8 weight tensors bit-identical and drifted all 12 normalizer buffers. Only a
comparison at this granularity caught it -- a check on weights alone passed, and
so did the unit test that only inspected ``requires_grad``.

Tensors are classified by role rather than compared wholesale, because two of
them are SUPPOSED to move: ``adapt_tconv`` is what stage 2 learns, and
``hist_normalizer`` normalizes its input.

Usage:
  pixi run python src/.../check_stage2_freeze.py TEACHER.pt STUDENT.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# The stage-1 policy and the teacher's own encoder, plus the normalizers feeding
# them. Every one of these must be bit-identical after stage 2.
FROZEN_PREFIXES = (
  "mlp.",
  "env_mlp.",
  "distribution.",
  "obs_normalizer.",
  "priv_normalizer.",
)
# What stage 2 exists to fit, and the normalizer for its input.
LEARNED_PREFIXES = ("adapt_tconv.", "hist_normalizer.")


def _actor_state(path: Path) -> dict[str, torch.Tensor]:
  loaded = torch.load(path, map_location="cpu", weights_only=False)
  if "actor_state_dict" not in loaded:
    raise SystemExit(f"{path} has no 'actor_state_dict'; not a tip-spin checkpoint")
  return loaded["actor_state_dict"]


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("teacher", type=Path, help="the stage-1 checkpoint distilled from")
  p.add_argument("student", type=Path, help="a stage-2 checkpoint")
  args = p.parse_args()

  teacher = _actor_state(args.teacher)
  student = _actor_state(args.student)

  frozen = [k for k in teacher if k.startswith(FROZEN_PREFIXES)]
  missing = [k for k in frozen if k not in student]
  drifted = [
    k for k in frozen if k in student and not torch.equal(teacher[k], student[k])
  ]

  learned = [k for k in student if k.startswith(LEARNED_PREFIXES)]
  stalled = [
    k
    for k in learned
    if k in teacher and torch.equal(teacher[k], student[k])
  ]

  print("=" * 66)
  print("HORA STAGE-2 FREEZE CHECK")
  print("=" * 66)
  print(f"  teacher : {args.teacher}")
  print(f"  student : {args.student}")
  print()
  print(f"  must be frozen  : {len(frozen):3d} tensors, {len(drifted)} drifted")
  for k in drifted:
    delta = (teacher[k].float() - student[k].float()).abs().max().item()
    print(f"      DRIFT {k}  max|delta| = {delta:.3e}")
  for k in missing:
    print(f"      MISSING from student: {k}")
  print(f"  must be learning: {len(learned):3d} tensors, {len(stalled)} unchanged")
  for k in stalled:
    print(f"      STALLED {k}")
  print()

  ok = not drifted and not missing and not stalled and frozen and learned
  if ok:
    print("  VERDICT: PASS -- the stage-1 policy is bit-identical and the")
    print("           adaptation module has moved.")
  else:
    print("  VERDICT: FAIL")
    if drifted:
      print("           The teacher moved, so the regression target was not")
      print("           stationary and the stage-1 policy is no longer the one")
      print("           that was validated. Check HoraActor.freeze_stage1().")
    if stalled:
      print("           The adaptation module did not train. Check that the")
      print("           optimizer was built over adaptation_parameters().")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
