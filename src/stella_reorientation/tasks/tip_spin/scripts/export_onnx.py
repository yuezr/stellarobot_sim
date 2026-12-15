#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Export a trained tip-spin policy checkpoint to ONNX.

Thin CLI wrapper; the importable core lives in
``stella_reorientation.tasks.tip_spin.tooling.onnx_export_core``.

Usage:
    pixi run python src/stella_reorientation/tasks/tip_spin/scripts/export_onnx.py \
        logs/rsl_rl/gaia20_nailong_tip_z/<run>/model_1000.pt
"""

from __future__ import annotations

from stella_reorientation.tasks.tip_spin.tooling.onnx_export_core import main

if __name__ == "__main__":
  main()
