# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Termination terms specific to the spin task.

MEASURED RESULT: do not enable ``object_tipped_over``. It is kept because the
measurement behind that conclusion is worth preserving, not because it is useful.

The idea was that tilt is the real failure channel -- 68 % of episodes end in a
drop, and at the instant of the drop the object sits at ~94 deg -- so terminating
on tilt should give an earlier, more attributable signal than ``cage_drop``, which
only fires once the object has already left the fingertip cage. The coverage
numbers looked ideal: rolling out the converged policy, 100 % of cage drops
crossed 75 deg first, with a median lead of 14 steps.

The converse killed it. Of the episodes that crossed 75 deg, **44 % recovered**
and went on to reach ``time_out``. Sweeping the threshold does not rescue the
idea, because the recovery rate barely moves:

    threshold   65    75    85    95   105   120   140  deg
    recovered  41 %  40 %  39 %  39 %  38 %  37 %  33 %

There is no point of no return. The policy pulls the object back from past
horizontal -- even from 140 deg, essentially inverted, it recovers a third of the
time. Any threshold would therefore destroy a third to a half of the episodes it
fired on, which is precisely the objection ``build_tip_spin_terminations``
documents.

The wider lesson is about the failure model rather than this term. "Tips over,
then loses grip" is the right *sequence* but the wrong *causality*: tipping does
not determine the outcome, so tilt is not the bottleneck it appeared to be, and
the discriminator between a recovery and a drop is still unidentified.
"""

from __future__ import annotations

import math

import torch

from stella_reorientation.tasks.tip_spin.mdp.spin_state import get_tip_spin_state


def object_tipped_over(env, max_tilt_deg: float = 75.0) -> torch.Tensor:
  """Terminate once the spun axis has tipped past ``max_tilt_deg``.

  "The spun axis" is the object-body marker aligned with the target axis at
  reset: the object's own axis under ``axis_frame="object"``, the palm-aligned
  marker under ``axis_frame="palm"``. Disabled by default and measured to be
  harmful at every threshold tried -- see the module docstring. Kept only so the
  negative result stays reproducible.

  Args:
    max_tilt_deg: threshold in degrees.
  """
  state = get_tip_spin_state(env)
  # cos_tilt is the cosine of the angle between the spun marker (carried by the
  # object) and the commanded spin axis; comparing in cosine space avoids a
  # per-step acos.
  cos_threshold = math.cos(math.radians(float(max_tilt_deg)))
  tipped = state.cos_tilt < cos_threshold
  # `valid` is False on the first step after a reset, when prev_object_quat has
  # no meaningful predecessor; terminating there would kill fresh episodes.
  return tipped & state.valid
