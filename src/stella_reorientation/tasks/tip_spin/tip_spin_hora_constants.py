# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Settings for the HORA two-stage tip-spin variants.

Kept apart from ``tip_spin_slow_constants`` for the same reason that module was
kept apart from ``tip_spin_constants``: it should be obvious at a glance which
constants belong to which family of tasks. The `_slow` module's premise is
"0.65 x the MEASURED baseline"; this one's numbers do not come from that
relationship and would read as if they did.

What HORA adds over the `_slow` tasks
-------------------------------------
The `_slow` policies are blind: the actor sees 5 frames of proprioception and
nothing else, so the domain-randomized physics (friction, mass, COM, PD gains)
is unobservable noise it can only average over. HORA gives the actor an explicit
extrinsics latent:

  * **stage 1** feeds the actor ``tanh(env_mlp(priv_info))`` alongside its
    proprioception, so it learns a policy conditioned on knowing the physics;
  * **stage 2** freezes all of that and trains a temporal conv to regress the
    same latent from 30 frames of proprioception alone.

The stage-2 product is still a blind policy -- same deployment contract, same
single ONNX input -- but with an explicit online system-identification module
inside it rather than an implicit 5-frame one.

Reference implementation: ``thirdparty/RevoLab/source/BrainCo_DexHand/
BrainCo_DexHand/algo/hora/`` (``models/models.py``, ``padapt/padapt.py``).
"""

from __future__ import annotations

import math

from stella_reorientation.tasks.tip_spin.tip_spin_slow_constants import (
  SLOW_EMA_ALPHA,
  SLOW_FRICTION_SCALE,
  SLOW_OVERSPEED_SLOPE,
  SLOW_PROFILES,
)

# Target spin rate, rad/s.
#
# REQUESTED, not measured -- this is the one number here that is not derived
# from anything. Against the fast +Z baseline of 2.26 rad/s (measured, see
# ``tip_spin_slow_constants``) it is 0.44 x, i.e. well below the 0.60-0.70 band
# the `_slow` tasks target and their tests assert. That is precisely why these
# constants are NOT entries in ``SLOW_PROFILES``: adding them would force
# weakening ``test_slow_targets_sit_in_the_requested_speed_band``, an assertion
# that currently encodes a real contract of the `_slow` family.
#
# For calibration, ``measure_hand_speed.py`` on the released +Z_slow checkpoint
# independently suggests 0.891 rad/s for a further 65 % reduction, so 1.0 sits
# just above what the existing gait would give if slowed by the same factor
# again -- a reachable target rather than an arbitrary one.
HORA_SPIN_SPEED_END = 1.0

# Observation history window for the HORA tasks, in control steps (50 ms each).
# 30 frames = 1.5 s, against the 5 frames (0.25 s) every other tip-spin task
# uses.
#
# Two independent reasons for 30 specifically:
#
#   * It is what HORA's own blind spin task used, and ``tip_spin_constants``
#     already records that as the comparison point.
#   * MEASURED on the reference ``ProprioAdaptTConv`` conv stack (kernels 9/5/5,
#     strides 2/1/1), the temporal output length is:
#         T:  24 -> RuntimeError (input shorter than the kernel)
#         T:  25 -> 1     T: 29 -> 3     T: 30 -> 3     T: 32 -> 4
#     The reference hardcodes ``Linear(32 * 3, 8)``, which is a T=30 artifact.
#     Taking T=30 makes the published geometry valid unchanged. Our
#     implementation computes the projection width from T anyway, so this is a
#     defensive alignment rather than a load-bearing constraint.
#
# NOT a change to ``tip_spin_constants.HISTORY_LENGTH``: that constant is shared
# by all six existing tasks and raising it would invalidate every released
# checkpoint. This rides the ``history_length`` parameter already plumbed
# through ``gaia20_nailong_tip_spin_env_cfg``.
HORA_HISTORY_LENGTH = 30

# How many of the most recent frames the ACTOR MLP reads. The remaining 27 go
# only to the adaptation module.
#
# These are two different numbers in the reference and must stay two here. HORA's
# actor reads ``obs_buf`` = the last 3 frames (``revo3_hand_hora_env.py:475``)
# while ``adapt_tconv`` reads a separate 30-frame ``proprio_hist_buf`` (:483).
# The long window is what an ESTIMATOR needs to identify physics; the actor needs
# only enough context to act.
#
# MEASURED, and the reason this constant exists at all: a first stage-1 run gave
# the actor all 30 frames, inflating its first layer 5.8x (126,976 -> 741,376
# parameters). By iteration 250 only 43 % of envs rotated within 30 deg of the
# commanded axis at coherence 0.261, against 100 % / 0.591 for the +Z_slow
# baseline at the same iteration -- the incoherent-agitation failure this task
# has to watch for. The physics was ruled out by ablation: dropping the RELEASED
# +Z_slow policy into the tendon environment at the 1.0 rad/s target, with no
# retraining, scores coherence 0.650 and 100 % alignment. A good gait exists
# there; the oversized actor simply failed to find it.
#
# 5, not the reference's 3: it matches ``HISTORY_LENGTH``, the window every
# working tip-spin policy was trained with, so the actor's input is exactly the
# baseline's plus the 8-dim latent. Choosing the reference's 3 would change two
# things at once.
HORA_ACTOR_FRAMES = 5

# The critic keeps the 5-frame window every other tip-spin task uses.
#
# ``history_length`` is applied per observation term, so raising it for the actor
# would raise it for the critic's six history-stacked terms too. MEASURED, that
# takes the critic group 556 -> 3131 dims and the rollout buffer at 4096 envs x
# 40 steps from 1.31 GB to 3.00 GB -- 2.05 GB spent on 1.5 s of proprioceptive
# history for a value function that already reads the privileged state directly.
# The long window exists so the stage-2 conv can infer extrinsics; the critic has
# no such problem to solve.
HORA_CRITIC_HISTORY_LENGTH = 5

# The extrinsics encoder, straight from the HORA reference
# (``models/models.py`` ``priv_mlp_units``). The final 8 is the latent width the
# stage-2 conv has to reproduce; it is the whole information bottleneck, so it
# is the number to move if stage 2 tracks stage 1 poorly (too narrow) or if
# stage 1 learns to depend on physics detail no history could reveal (too wide).
HORA_PRIV_MLP_UNITS = (256, 128, 8)

# Hand-speed and contact settings are INHERITED from the `_slow` tasks rather
# than re-typed. The user's requirement for this round was to lower the OBJECT's
# rotation only; the hand-speed limits were measured for hardware and that
# measurement is unchanged, so a future re-measurement should propagate here
# automatically instead of silently diverging.
HORA_EMA_ALPHA = SLOW_EMA_ALPHA
HORA_MAX_TARGET_DELTA = SLOW_PROFILES["+Z"]["max_target_delta"]
HORA_OVERSPEED_SLOPE = SLOW_OVERSPEED_SLOPE
HORA_FRICTION_SCALE = SLOW_FRICTION_SCALE

# The joint_3 -> joint_4 linkage model the HORA tasks are built on. The tendon
# variant models the physical hand's under-actuated linkage; see the tendon
# XML's header for the measured difference from the equality model and why a
# checkpoint does not transfer between them.
#
# MEASURED before committing to it (``check_grasp.py --grasp v4
# --friction-scale 0.8``, both couplings, across the whole trained wrist band):
# passive hold is the full 10 s at every angle under both, and the free-finger
# count is identical at -90/-75/-45/-15 deg (5/4/3/2) with tendon one higher at
# -30. The linkage change does not cost the v4 grasp anything.
HORA_HAND_COUPLING = "tendon"


# The per-joint action-lag τ table (``GAIA20_EMA_TAU_PER_JOINT``) moved to
# ``config/gaia20_hand/spin_hora_config.py`` as ``SPIN_EMA_TAU_PER_JOINT`` — the
# ball HORA task is its only consumer, and the tunables lived better in the one
# file that task reads. Only ``ema_alpha_from_tau`` (the lag -> smoothing-factor
# conversion) stays here, imported by that module.


def ema_alpha_from_tau(tau, dt: float = 0.05):
  """First-order EMA factor that reproduces a real-hand first-order-LPF lag.

  ``alpha = 1 - exp(-dt / tau)``, the discrete-time smoothing factor whose time
  constant (``-dt / ln(1 - alpha)``) equals ``tau``. ``dt`` is the control step
  (``physics_timestep`` × ``decimation`` = 0.05 s at 20 Hz); the spin chain halves
  the timestep and doubles decimation, so ``dt`` — and every ``alpha`` — is
  unchanged. A scalar ``tau`` returns a
  float; a per-joint sequence returns a same-length tuple, ready to hand to
  ``JointPositionOffsetEMAActionCfg(ema_alpha=...)``.
  """
  if isinstance(tau, (float, int)):
    return 1.0 - math.exp(-dt / float(tau))
  return tuple(1.0 - math.exp(-dt / float(t)) for t in tau)
