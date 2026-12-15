# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Constants owned by the lightning_grasp route for the hammer family.

The route is: an upstream Lightning Grasp search produces ``grasps.npz``
somewhere it can run (it needs CUDA extensions this repo does not build), and
``scripts/import_lightning_grasps.py`` -> ``scripts/validate_lightning_import.py``
-> ``scripts/validate_lightning_paper_gate.py`` turn that into the 32-column cache
the training resets read.

What lives here is only what those three steps and the cache manifest must agree
on: which family, which file, and the four per-row constants that are not part of
the search result. The object's geometry is *not* here -- it belongs to
``assets/objects/inhand_object/hammer_cfg.py``, which is also where the collision
digest comes from, so a mesh change cannot leave a stale fingerprint behind here.

Deliberately independent of ``gaiapro_constants``: that module resolves a *tuned
grasp* (``cache/hammer_initial_state_gaiapro.npy``) to build the reset state, and
this route must not depend on the artifact it feeds. Importing the legacy resolver
would also make it probe ``cache/cube_grasps_gaiapro_hammer_n*.npy`` at import
time, which is exactly the file these scripts are about to write.
"""

from __future__ import annotations

import numpy as np

from stella_reorientation.assets.objects.inhand_object.hammer_cfg import (
  HAMMER_DEFAULT_MASS_KG,
  HAMMER_HANDLE_AXIS_LOCAL,
  HAMMER_SIZE_SCALE,
)

LIGHTNING_HAMMER_FAMILY = "hammer"
"""The shape family these candidates belong to (``shape_families.TRAINED_FAMILY``)."""

LIGHTNING_HAMMER_CACHE = "cache/cube_grasps_gaiapro_hammer_n20000.npy"
"""Where the qualified cache is written -- the same path the training resets
already resolve to, so promotion needs no change on the training side. The
``_n20000`` in the name is inherited from the collector's naming and is NOT a row
count: ``resolve_grasp_cache`` picks the candidate with the largest ``_n<N>``, so
renaming this to the true count would silently make it lose to a smaller-N file.
The truth is in the manifest's ``row_count``."""

LIGHTNING_HAMMER_SCREENED_CACHE = (
  "cache/cube_grasps_gaiapro_hammer_lightning_screened.npy"
)
"""Working cache for candidates that passed the static screen but not yet the
2 s dynamic gate. Never read by training -- it exists so a gate run can be
inspected and re-run without redoing the static pass, and its name carries no
``_n<N>`` suffix so the resolver cannot pick it up by accident."""

# The four per-row constants that are not part of an upstream search result.
# Layout is ``[0:21] joints, [21:24] pos, [24:28] quat, [28:29] hand_y_deg,
# [29:30] size_scale, [30:31] mass_kg, [31:32] axis_idx``.
LIGHTNING_HAMMER_HAND_Y_DEG = -90.0
"""Root Y rotation, DEGREES, as the column is named. Matches the tuned grasp and
the collector's rows, so a mix of the two caches would describe the same wrist."""

LIGHTNING_HAMMER_SIZE_SCALE = HAMMER_SIZE_SCALE
"""``0.99876``: the shipped hammer is trained at the length it was drawn, and the
scale is the 0.21 mm correction between the mesh's PCA long axis and its bbox --
see ``hammer_cfg``. It was a flat 1.0 while the object was the 215 mm
``plastic_hammer``, whose drawn length and PCA length agreed."""

LIGHTNING_HAMMER_MASS_KG = HAMMER_DEFAULT_MASS_KG
"""66 g, the training mass. Written into every row so the reset carries it."""

LIGHTNING_HAMMER_AXIS_IDX = 0.0
"""Unused by pose_reach (``grasp_gen_env_cfgs`` writes 0.0 for the same reason).
It is a tip_spin column that survived into the shared row layout."""

LIGHTNING_HAMMER_QUALIFICATION_EVIDENCE_ID = (
  "20261015-gaiapro-hammer-lightning-paper-gate-v2mesh-172mm-tip-screen-pool179k"
)
"""Stamped into the manifest so a cache can be traced to the run that qualified it.

Re-dated rather than reused when the **asset** changes, not only when the criteria
do: the id names a candidate set as much as a predicate set, and two caches
searched against different meshes must not share one. History:
``20261013-…-paper-gate`` (the 258-row cache before the handle screen),
``20261014-…-paper-gate-handle-perp`` (190 rows, the screen in, 215 mm hammer),
``20261015-…-v2mesh-172mm`` (the box screen, never shipped),
``20261015-…-v2mesh-172mm-tip-screen`` (4 rows, the fingertip-contact screen in),
``20261015-…-v2mesh-172mm-tip-screen-pool58k`` (68 rows, pool widened from
11 112 to 57 833 candidates),
and this one, which applies the same predicate set to the **whole accumulated
search, 179 423 candidates** (``.tmp/lh-v2-pool-{1..487}.jsonl``). Same criteria,
same mesh, different candidate set -- by the rule above it still gets its own id.
Running the search to exhaustion before gating matters here beyond the row count:
the gate's dynamic outcome is not reproducible row-for-row, so qualifying the
pool in one pass is what makes the resulting list a single screen's verdict
rather than several stitched together."""

LIGHTNING_HAMMER_MIN_STABLE_HOLD_S = 2.0
LIGHTNING_HAMMER_MAX_INITIAL_PENETRATION_M = 0.001
LIGHTNING_HAMMER_MIN_HANDLE_PERPENDICULARITY_DEG = 60.0
LIGHTNING_HAMMER_MIN_TIP_CONTACTS = 2
LIGHTNING_HAMMER_MIN_TIP_CONTACT_FRAC = 0.5
"""The paper gate's thresholds, repeated here because the *manifest* has to carry
them and the validator re-checks them on load: a cache that claims weaker
thresholds than the gate actually applied must not load.

The two tip ones are the collector's second acceptance condition, imported into
the gate because the gate otherwise cannot tell *grasped* from *cradled*: its hold
test is satisfied by anything that stays in the hand, and ``_has_hand_contact``
counts a palm force, so an object lying on the palm passes three seconds of
"hold" with no fingertip on it at all. Measured over the 172 mm pool, that is
about half of every candidate set the gate produced -- 12 of 25 at the shipped
criteria, 26 of 51 with the handle screen off -- so the fraction is a property of
the predicate, not of any one threshold, and it carries into training as reset
anchors that start the episode from a palm rest."""

LIGHTNING_HAMMER_PALM_NORMAL_BASE = (1.0, 0.0, 0.0)
"""The palm's outward normal, in the **hand base frame** the cache stores poses in.

Three places state this same convention and they have to stay one convention:
``grasp_synthesis/lightning_grasp/adapter.PALM_CONTACT_NORMAL`` (upstream's contact
field, and the reason the canonical sampling box sits at x in [0.055, 0.100] --
i.e. in front of the palm face), and the collector's
``COLLECTOR_MIN_PALM_FRAME_X_M`` / ``COLLECTOR_PALM_BODY_PATTERN``, which read
``pos_palm[:, 0] >= 0.04`` as "off the palm". The hand base frame *is* the palm
body frame: the robot root is the palm link, so ``world_from_hand_base`` is that
body's pose."""


def handle_perpendicularity_deg(pose_base: np.ndarray) -> np.ndarray:
  """Angle between the hammer's handle and the palm normal, degrees, in [0, 90].

  ``pose_base`` is one or more object poses in the hand base frame -- the same
  frame the 32-column cache stores its ``[21:24]`` / ``[24:28]`` columns in, and
  the one ``reset_grasp_from_cache`` reproduces. 90 means the handle lies in the
  palm plane (a power grasp); 0 means it points straight out of the palm face.

  The handle is a *line*, not an arrow, so the sign is folded out with ``abs``:
  a grip on the head end and a grip on the butt end score the same. Pure numpy
  and no model: this is a static pose test, so it costs nothing to run before
  anything is loaded, and it can be checked against an npz on its own.
  """
  pose = np.asarray(pose_base, dtype=np.float64)
  if pose.shape[-2:] != (4, 4):
    raise ValueError(f"pose_base must be (..., 4, 4); got {pose.shape}")
  handle = pose[..., :3, :3] @ np.asarray(HAMMER_HANDLE_AXIS_LOCAL, dtype=np.float64)
  along_normal = np.abs(handle[..., 0]) / np.linalg.norm(handle, axis=-1)
  return np.degrees(np.arccos(np.clip(along_normal, 0.0, 1.0)))
