# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""GaiaHand20 right-hand robot configuration."""


def get_gaia20_hand_cfg(
  hand_side: str = "right",
  coupling: str = "equality",
  stiffness_scale: float = 1.0,
  force_scale: float = 1.0,
):
  from .gaiahand20_right_cfg import get_gaia20_hand_cfg as _get_gaia20_hand_cfg

  return _get_gaia20_hand_cfg(
    hand_side=hand_side,
    coupling=coupling,
    stiffness_scale=stiffness_scale,
    force_scale=force_scale,
  )
