# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""GaiaPro right-hand robot configuration."""


def get_gaiapro_hand_cfg(
  hand_side: str = "right",
  stiffness_scale: float = 1.0,
  force_scale: float = 1.0,
):
  from .gaiapro_right_cfg import get_gaiapro_hand_cfg as _get_gaiapro_hand_cfg

  return _get_gaiapro_hand_cfg(
    hand_side=hand_side,
    stiffness_scale=stiffness_scale,
    force_scale=force_scale,
  )
