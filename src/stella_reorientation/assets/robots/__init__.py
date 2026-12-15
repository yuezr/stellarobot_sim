# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
def get_gaia20_hand_cfg(hand_side: str = "right"):
  from .gaiahand20_right import get_gaia20_hand_cfg as _get_gaia20_hand_cfg

  return _get_gaia20_hand_cfg(hand_side=hand_side)


def get_gaiapro_hand_cfg(
  hand_side: str = "right", stiffness_scale: float = 1.0, force_scale: float = 1.0
):
  from .Gaiapro_Right import get_gaiapro_hand_cfg as _get_gaiapro_hand_cfg

  return _get_gaiapro_hand_cfg(
    hand_side=hand_side,
    stiffness_scale=stiffness_scale,
    force_scale=force_scale,
  )


def get_pantheon15q_hand_cfg(hand_side: str = "right"):
  from .pantheon15q_hand import get_pantheon15q_hand_cfg as _get_pantheon15q_hand_cfg

  return _get_pantheon15q_hand_cfg(hand_side=hand_side)
