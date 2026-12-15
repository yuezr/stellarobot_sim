# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""HORA two-stage training for the tip-spin task.

See :mod:`~stella_reorientation.rl.hora.models` for the architecture. This
package holds the pieces that wire it into mjlab/rsl-rl:

  * :class:`HoraModelCfg` -- the actor cfg, selected by ``class_name``;
  * :class:`HoraStage2` -- PPO with the surrogate update replaced by latent
    regression;
  * :class:`HoraStage2Runner` -- loads the frozen teacher and refuses to run
    without one.
"""

from .cfg import HoraModelCfg
from .models import HoraActor, ProprioAdaptTConv, temporal_out_len, unflatten_history

__all__ = [
  "HoraActor",
  "HoraModelCfg",
  "ProprioAdaptTConv",
  "temporal_out_len",
  "unflatten_history",
]
