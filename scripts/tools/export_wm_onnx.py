# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Export a ``WorldModelRunner`` checkpoint to ONNX; see the tooling module."""

from stella_reorientation.rl.world_model.export import main

if __name__ == "__main__":
  raise SystemExit(main())
