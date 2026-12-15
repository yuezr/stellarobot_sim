# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Tip-spin MDP components.

Star-imports the reorient MDP first, then the spin-specific modules on top, so
local names shadow the inherited ones and ``tip_spin_terms`` can reference
everything through a single ``mdp.`` namespace (the same convention
``reorient/mdp/__init__.py`` uses).

The reorient package is imported strictly read-only; nothing here modifies it.
"""

from stella_reorientation.tasks.reorient.mdp import *  # noqa: F401,F403
from stella_reorientation.tasks.reorient.mdp import dr as dr  # noqa: F401

from .curriculums import (  # noqa: F401
  spin_progress_stats,
  spin_speed_curriculum,
)
from .events import (  # noqa: F401
  reset_hand_and_object_coupled,
  reset_spin_state,
)
from .metrics import (  # noqa: F401
  object_tilt_deg,
  object_z_palm_x_tilt_deg,
  spin_rate_abs,
  spin_rate_rad_s,
  total_revolutions,
)
from .observations import (  # noqa: F401
  object_pos_in_palm,
  object_rot_6d_in_palm,
  spin_progress,
  tip_contact_summary,
)
from .rewards import (  # noqa: F401
  PadContactReward,
  SpinRateReward,
  fingertip_drop_penalty,
  joint_work_penalty,
  object_airborne_penalty,
  object_held_reward,
  object_linvel_penalty,
  object_z_palm_x_alignment,
  palm_distance_penalty,
  spin_axis_alignment,
  spin_axis_wobble_penalty,
)
from .spin_axis import (  # noqa: F401
  AXIS_CHOICES,
  DEFAULT_LOCAL_AXIS,
  carried_object_pose,
  hand_to_object_offsets,
  object_axis_in_hand_root,
  resolve_local_axis,
  spin_about_local_axis,
  spin_axis_w,
  target_axis_in_object_frame,
)
from .spin_state import (  # noqa: F401
  TipSpinState,
  get_tip_spin_state,
  reset_tip_spin_state,
)
from .terminations import object_tipped_over  # noqa: F401
