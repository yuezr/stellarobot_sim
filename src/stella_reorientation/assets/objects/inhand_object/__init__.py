# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from .cube_cfg import get_cube_cfg as get_cube_cfg
from .dodecahedron_cfg import get_dodecahedron_cfg as get_dodecahedron_cfg
from .object_cfg import get_inhand_object_cfg as get_inhand_object_cfg
from .strawberry_cfg import get_strawberry_cfg as get_strawberry_cfg

__all__ = [
  "get_cube_cfg",
  "get_dodecahedron_cfg",
  "get_inhand_object_cfg",
  "get_strawberry_cfg",
]
