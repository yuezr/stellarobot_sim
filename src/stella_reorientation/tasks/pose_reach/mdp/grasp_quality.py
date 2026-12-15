# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""POISE Eq. (8)-(9): grasp-wrench quality, as pure tensor functions.

Everything here takes and returns tensors -- no env, no managers, no mjlab
scene. The training reward, the standalone CPU-MuJoCo probe in ``tooling/`` and
the unit tests all call the *same* code. That is deliberate: the paper's grasp
term is the one piece of the reward whose constants it does not give, so the
probe's calibration is only transferable to training if there is exactly one
implementation of the math to calibrate.

The quantity is a friction-cone wrench margin. Each active contact is
approximated by four rays on the boundary of its friction cone; each ray is a
6D wrench ``[f; tau/s]``; for each of the three force and three torque axes we
take the *smaller* of the largest ray projection in the + and - directions; and
the six margins are aggregated by a generalized mean of power -8, which is
close to a min and so is dominated by the weakest axis.

The design intent is balanced coverage rather than grip strength: a grasp that
can push along an axis but not resist a push back scores near zero on that axis
however hard it squeezes, and Eq. (8) then drags the whole score down to it.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

MARGIN_EPSILON = 0.005
"""``eps`` in Eq. (8). Not a tuning knob, and it cannot be zero.

``m_k`` is *not* bounded away from zero -- an axis covered from one side only
gives ``m_k = 0`` exactly (see ``bidirectional_margins``) -- and ``0 ** -8`` is
inf, which poisons the whole batch's gradient with NaN.

Three identities pin down what it does, and they are worth stating because two
of them are counter-intuitive:

  * six equal margins ``m``      -> ``Q = m``, eps cancels exactly;
  * one weak axis, five strong   -> ``Q -> 6^(1/8) (m_min + eps) - eps``, so
    ``Q`` sits ~25 % *above* the weakest margin, never below it;
  * all six margins zero         -> ``Q = 0`` exactly, since
    ``((eps^-8))^(-1/8) = eps``. The *value* vanishes but the gradient does
    not: every margin still pulls with ``dQ/dm_k = 1/6`` there.

So it only shapes the near-zero regime, and it does so in the direction the
paper wants -- raising it blunts the emphasis on the weakest axis, which is
what Eq. (8) exists for.

Note the first and third identities disagree in the limit, which is not a
contradiction: with six margins at ``eps`` the sum carries a factor of six that
survives the ``-1/8`` power as ``6^(1/8)``, and with one it does not. That
factor *is* the generalized mean, so both have to come out as stated.
"""

POWER = 8.0
"""The ``-8`` of Eq. (8). ``p -> inf`` would be a hard min over the axes."""

FORCE_SATURATION = 6.0
"""``f_sat`` in ``sigma = clip(|f| / f_sat, 0, 1)``, in newtons. Calibrated, not guessed.

The paper says only "contact contributions saturate with force, preventing the
policy from increasing the score merely by squeezing harder". That sentence is
load-bearing for the *scale*, not just the gradient: a purely geometric reading
-- unit rays, no force dependence at all -- leaves every margin in 0.4-0.8 and
``Q ~ 0.5``, whereas Table III measures ``Q ~ 0.032-0.045``. The saturation
factor is what sets the observable magnitude, so it has to be pinned against a
real grasp.

``scripts/probe_grasp_quality.py`` does that on the tuned reset grasp, and its
result is where this number comes from: at ``f_sat = 6 N`` the reset grasp's
minimum force-axis margin is 0.092, matching Table III's 0.092 (the midpoint of
its 0.077 / 0.107 pair), with 0 % of contacts clamped. The *force margin* is the
calibration target rather than ``Q`` because ``Q`` is a power -8 mean dominated
by the single weakest axis, while the margin scale moves smoothly in ``1/f_sat``.

Consequence worth expecting rather than debugging: the reset ``Q*`` comes out at
0.064, *below* the paper's ``[0.08, 0.35]`` clip. The floor then engages, which
is the job the paper gives it. Lowering ``f_sat`` to push ``Q*`` into the window
would inflate the margins past Table III's measured scale -- the wrong direction.
"""

REFERENCE_STEPS = 4
"""``Q*`` is "the mean quality over the first four control steps"."""

REFERENCE_CLIP = (0.08, 0.35)
"""The window ``Q*`` is clipped into.

Both ends are load-bearing. The floor keeps a poorly-initialized grasp from
making ``r^grasp`` a soft absolute threshold, which is the failure the paper's
"relative to the episode's stable reset" wording exists to avoid; the ceiling
keeps a lucky one from making the term unreachable.
"""


def safe_normalize(v: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
  """Unit vectors, with zero-length inputs mapped to zero instead of NaN.

  Sensor slots with no contact carry zeros in ``normal``/``tangent``, and a
  plain ``v / |v|`` would put NaN through the batch. Masking afterwards does
  not rescue it -- ``NaN * 0`` is still NaN -- so the zero has to be produced
  here. Returning zero makes every downstream product vanish by itself, which
  is what "this slot carries nothing" should mean anyway.
  """
  norm = torch.linalg.norm(v, dim=dim, keepdim=True)
  return torch.where(norm > eps, v / norm.clamp_min(eps), torch.zeros_like(v))


def force_saturation(
  force: torch.Tensor,
  found: torch.Tensor | None = None,
  f_sat: float = FORCE_SATURATION,
) -> torch.Tensor:
  """``sigma = clip(|f| / f_sat, 0, 1)``, shape ``[B, M]``.

  Applied per contact and *before* the per-axis max, which is the whole point
  of the paper's sentence. Applied to the aggregated margin instead, a single
  hard-pressing contact could lift a weak axis past its neighbours and
  squeezing harder would raise the score again.

  ``found`` gates empty slots explicitly. They should already carry zero force,
  but relying on that makes the sensor's padding convention a silent
  correctness dependency.
  """
  magnitude = torch.linalg.norm(torch.nan_to_num(force), dim=-1)
  sigma = (magnitude / max(float(f_sat), 1e-6)).clamp(0.0, 1.0)
  if found is not None:
    sigma = torch.where(found > 0, sigma, torch.zeros_like(sigma))
  return sigma


def friction_cone_rays(
  normal: torch.Tensor, tangent: torch.Tensor, mu: torch.Tensor
) -> torch.Tensor:
  """The four cone-boundary ray directions, shape ``[B, M, 4, 3]``.

  ``normal`` is the world-frame contact normal pointing primary -> secondary
  and ``tangent`` the world-frame contact tangent; both are re-orthonormalized
  and re-normalized here rather than trusted, because they arrive as float32
  sensor fields whose orthonormality is not guaranteed to the precision the
  projections below need.

  The rays are ``n +- mu t`` and ``n +- mu t2`` -- the *axis* directions, not
  the ``n +- mu t +- mu t2`` diagonals. This is easy to get wrong and silent
  when you do: ``|n +- mu t|`` has tangential magnitude exactly ``mu f_n``, so
  the four rays lie on the boundary of the true elliptical cone and their
  convex hull is inscribed in it. A diagonal has ``|f_t| = mu sqrt(2) f_n``,
  outside the cone, which inflates every margin by up to 41 %. Under MuJoCo's
  pyramidal cone the axis rays stay conservative for the same reason.
  """
  n_hat = safe_normalize(normal)
  tangent_orth = tangent - (tangent * n_hat).sum(-1, keepdim=True) * n_hat
  t_hat = safe_normalize(tangent_orth)
  t2_hat = torch.cross(n_hat, t_hat, dim=-1)

  mu_col = mu.unsqueeze(-1)
  rays = torch.stack(
    [
      n_hat + mu_col * t_hat,
      n_hat - mu_col * t_hat,
      n_hat + mu_col * t2_hat,
      n_hat - mu_col * t2_hat,
    ],
    dim=-2,
  )
  return safe_normalize(rays)


def inward_sign(
  normal: torch.Tensor, pos: torch.Tensor, object_pos: torch.Tensor
) -> torch.Tensor:
  """``+1``/``-1`` per slot, shape ``[B, M, 1]``, making the normal point into the object.

  A contact can only push, so the force direction must oppose the outward arm
  from the object's centre to the contact point. With ``primary = finger`` and
  ``secondary = object`` the sensor already reports the correct side and this
  is identically ``+1``; it exists so that a sensor configured the other way
  round -- or a body-vs-body match whose order the compiler chose -- fails
  loudly in the margins instead of quietly inverting the wrench.

  The guard is per slot, not global: flipping *every* ray leaves the
  bidirectional margins unchanged, so a global sign error is invisible, while a
  sign that is right for some contacts and wrong for others corrupts the score.
  The tests cover both directions of that.
  """
  arm = pos - object_pos.unsqueeze(-2)
  return torch.where(
    (normal * (-arm)).sum(-1, keepdim=True) >= 0,
    torch.ones_like(normal[..., :1]),
    -torch.ones_like(normal[..., :1]),
  )


def wrench_rays(
  force: torch.Tensor,
  pos: torch.Tensor,
  normal: torch.Tensor,
  tangent: torch.Tensor,
  mu: torch.Tensor,
  object_pos: torch.Tensor,
  object_radius: torch.Tensor,
  found: torch.Tensor | None = None,
  f_sat: float = FORCE_SATURATION,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-contact friction-cone wrenches. Returns ``([B, M, 4, 6], [B, M])``.

  A ray's wrench is ``[f; tau / s]`` with ``tau = (p - c) x f`` about the
  object's centre and ``s`` the object's bounding-sphere radius. Dividing the
  moment by the object size is what makes the torque axes commensurate with the
  force axes, and it is *not* a free knob: it sets the relative weight of the
  two groups, which Table III measures. Its margin ratio
  (``0.107 / 0.047 ~ 2.3``) is the calibration target for ``s``, so a ratio far
  from that says the size normalization is wrong rather than that the weights
  want retuning.

  The 6D unit normalization is what bounds a projection by 1, and hence what
  makes ``m_k <= 1`` hold *given* ``sigma <= 1``. It is a precondition of the
  clamp in ``bidirectional_margins``, not a cosmetic step.

  The second return value is the saturation, handed back so callers can report
  it without recomputing the norm.
  """
  sigma = force_saturation(force, found=found, f_sat=f_sat)

  sign = inward_sign(normal, pos, object_pos)
  n_hat = safe_normalize(sign * normal)
  t_hat = safe_normalize(sign * tangent)
  rays = friction_cone_rays(n_hat, t_hat, mu)  # [B, M, 4, 3]

  arm = pos - object_pos.unsqueeze(-2)  # [B, M, 3]
  torque = torch.cross(arm.unsqueeze(-2), rays, dim=-1)  # [B, M, 4, 3]

  scale = object_radius.clamp_min(1e-6).view(-1, 1, 1, 1)
  wrenches = safe_normalize(torch.cat([rays, torque / scale], dim=-1), dim=-1)
  return wrenches * sigma.view(*sigma.shape, 1, 1), sigma


def bidirectional_margins(
  wrenches: torch.Tensor, object_quat: torch.Tensor
) -> torch.Tensor:
  """Eq. (8)'s ``m_k``, shape ``[B, 6]``, expressed in the object frame.

  The margins are *bidirectional*::

      m_k = min( max_j proj_jk ,  max_j -proj_jk )

  Taking only the first ``max`` would score a grasp that can push along +x but
  cannot resist a push back along -x as fully covering x, which is exactly the
  asymmetry the term exists to catch.

  The result is **not** automatically in ``[0, 1]`` even though every ray is a
  unit wrench. The upper bound does follow, by Cauchy-Schwarz, but only from two
  preconditions -- 6D-unit wrenches and ``sigma <= 1`` -- so it is asserted by
  tests rather than assumed. The lower bound does not follow at all and is
  routinely violated: when every ray on some axis projects the same way (a
  palm-only grasp asked about the axis the palm pushes along) the smaller of the
  two maxima is negative. ``clamp(0, 1)`` is what expresses "this direction
  cannot be resisted at all", and how often it fires is a real diagnostic --
  it is the fraction of axes with one-sided coverage, not numerical noise.
  """
  rotation = matrix_from_quat(object_quat)  # [B, 3, 3], object -> world
  # A wrench is [force; torque], so the rotation acts on each half separately
  # rather than on the 6-vector as a whole.
  projected = torch.cat(
    [
      torch.einsum("bmrj,bkj->bmrk", wrenches[..., :3], rotation),
      torch.einsum("bmrj,bkj->bmrk", wrenches[..., 3:], rotation),
    ],
    dim=-1,
  )
  positive = projected.amax(dim=(1, 2))
  negative = (-projected).amax(dim=(1, 2))
  return torch.minimum(positive, negative).clamp(0.0, 1.0)


def generalized_mean(
  margins: torch.Tensor, eps: float = MARGIN_EPSILON, power: float = POWER
) -> torch.Tensor:
  """Eq. (8): ``[(1/6) sum_k (m_k + eps)^-p]^(-1/p) - eps``.

  See ``MARGIN_EPSILON`` for what ``eps`` does and why it cannot be zero.
  """
  return ((margins + eps).pow(-power).mean(dim=-1)).pow(-1.0 / power) - eps


def grip_quality(
  force: torch.Tensor,
  pos: torch.Tensor,
  normal: torch.Tensor,
  tangent: torch.Tensor,
  mu: torch.Tensor,
  object_pos: torch.Tensor,
  object_quat: torch.Tensor,
  object_radius: torch.Tensor,
  found: torch.Tensor | None = None,
  f_sat: float = FORCE_SATURATION,
  eps: float = MARGIN_EPSILON,
  power: float = POWER,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Eq. (8) end to end. Returns ``(Q, m, sigma)``, shapes ``[B]``, ``[B,6]``, ``[B,M]``.

  Returning the margins and the saturation alongside ``Q`` is not convenience:
  ``Q`` alone is a scalar that a dozen different mistakes all push in the same
  direction, whereas the six margins say *which axis* is uncovered and the
  saturation says whether the force reading is plausible at all. The probe and
  the tests both assert on those, not on ``Q``.
  """
  wrenches, sigma = wrench_rays(
    force,
    pos,
    normal,
    tangent,
    mu,
    object_pos,
    object_radius,
    found=found,
    f_sat=f_sat,
  )
  margins = bidirectional_margins(wrenches, object_quat)
  return generalized_mean(margins, eps=eps, power=power), margins, sigma


def clip_reference(mean_quality: torch.Tensor) -> torch.Tensor:
  """``Q*``: the first ``REFERENCE_STEPS`` steps' mean quality, clipped.

  See ``REFERENCE_CLIP``. Note this is a *once per episode* quantity -- not per
  goal, and not recomputed when the target changes.
  """
  low, high = REFERENCE_CLIP
  return mean_quality.clamp(low, high)


def grasp_maintenance_reward(
  quality: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
  """Eq. (9): ``1 - clip( ((Q* - Q)_+ / Q*)^2, 0, 1 )``.

  Maximal while the grasp is at least as good as the episode's settled
  reference, so what is rewarded is *keeping* the initial wrench coverage and
  an improving grasp earns nothing extra. Only the shortfall below ``Q*``
  costs, and it does so quadratically -- gently at first, so a brief wobble is
  cheap, then steeply, so losing the grasp is not.
  """
  deficit = (reference - quality).clamp_min(0.0)
  return 1.0 - (deficit / reference.clamp_min(1e-6)).square().clamp(0.0, 1.0)
