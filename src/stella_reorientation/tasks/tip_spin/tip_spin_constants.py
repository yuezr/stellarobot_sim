# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Robot-agnostic constants for the tip-spin task.

Object entity naming is parameterized throughout ``tip_spin_terms`` rather than
hardcoded: reorient bakes ``"cube"`` into 6 sensors and 3 DR events, which is
exactly why the nailong could not reuse it directly.
"""

from __future__ import annotations

# Policy/critic observation history window, in control steps (50 ms each).
# 3 frames = 0.15 s. A blind policy infers the object's state from contact
# dynamics alone, so this is the single most likely knob to need raising -- HORA's
# comparable blind spin task used 30 frames. Exposed as a parameter on
# ``make_tip_spin_env_cfg`` so it can be swept without touching structure.
# 5, raised from 3. A blind policy has to infer the object's state from contact
# dynamics alone, so the history window is its only source of that information;
# HORA's comparable blind spin task used 30 frames. 3 -> 8 was tried once and
# scored -10.3%, but that measurement predates the seed-variance study: the
# noise floor is CV 5.6% and a single-run difference needs to exceed ~15.6% to
# mean anything, so that result was never significant. 5 frames = 0.25 s.
HISTORY_LENGTH = 5

# Nailong entity naming (see assets/objects/inhand_object/nailong_cfg.py).
OBJECT_BODY = "object"
OBJECT_COLLISION_GEOM = "nailong"
OBJECT_FREEJOINT = "object_freejoint"

# 20 Hz control. The physics step is 2.5 ms, not reorient's 10 ms: MEASURED, a
# 10 ms step makes the solver diverge to NaN within ~15-100 control steps on this
# scene, even with all domain randomization removed. The cause is the contact
# pair -- reorient collides the hand's meshes against a primitive box, whereas the
# nailong is a 1998-face convex hull, and the object is only 30 g, so a coarse step
# lets contact impulses overshoot. Raising nconmax/njmax/solver iterations only
# delays the divergence; halving (then quartering) the timestep removes it.
# Control rate is held at 20 Hz by raising decimation in step.
PHYSICS_TIMESTEP = 0.0025
DECIMATION = 20

# 100 control steps. MEASURED over a full 1000-iteration run: mean survival
# plateaued at ~44 steps, so a 400-step (20 s) episode spent ~89 % of every
# rollout simulating an already-dropped object -- pure wasted sample budget, and
# it also starved the spin-speed curriculum, whose survival-based gate then
# admitted only ~10 % of episodes. 100 steps sits comfortably above the current
# survival horizon while cutting the dead tail. Raise it again once survival
# improves; it is not a task property, just a sample-efficiency knob.
EPISODE_LENGTH_S = 5.0

# Target spin-rate curriculum bounds, rad/s.
# 0.3 rad/s ~= 21 s/rev, 2.0 rad/s ~= 3.1 s/rev.
#
# Start at 0.3, not 0.5. MEASURED by binning 2048 random open-loop gaits on the v2
# grasp by the rate they achieve and reading off the contact they keep:
#   0.20-0.35 rad/s -> 3.60 tips, 73.6 step life, 38.1% survive 100 steps
#   0.35-0.50 rad/s -> 3.54 tips, 56.6 step life, 16.4%
#   0.50-0.80 rad/s -> 3.49 tips, 43.7 step life,  9.1%
#   0.80+    rad/s -> 3.33 tips, 31.3 step life,  2.3%
# Rotation and contact are NOT in conflict here (contact barely varies with rate),
# but survival falls off steeply above ~0.35. Starting the curriculum inside the
# band where episodes actually survive gives the policy a reachable first rung.
SPIN_SPEED_START = 0.3
SPIN_SPEED_END = 2.0
