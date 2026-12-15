# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for ``palm_contact`` -- the one registered non-paper term.

The task is manipulation *on the fingers*, but ``object_held`` deliberately counts
palm support as a grasp ("贴掌也算"), and POISE's own instrument for pricing that,
Eq. (8)'s ``Q_t``, measures near-inert on this hand: 0.014-0.038 across the
1250-iteration run of 2026-09-22, against a 0.05 registration weight. So a policy
that parks the cube on its palm pays ~0.001 where ``r^pose`` pays 2.08 (the
Eq. (5) ceiling at the registered ``DENSE_REWARD_SCALE``).

``palm_contact_penalty`` is the counterweight. It is the first non-paper term this
stage registers, after a rewrite whose whole contract was "delete every non-paper
penalty", so these tests exist to hold its two ends apart:

* the **shape of the charge** -- proportional to the palm-face force up to a
  reference of one cube-weight, clamped, so a 0.1 N graze costs a tenth of the
  ceiling and not the ceiling itself;
* the **sensor it reads**, which is the part that is easy to get wrong by name:
  ``palm_object_contact`` is the palm face; ``palm_object_found`` is the palm
  *plus every finger's proximal phalanges*, and charging that would penalise the
  fingertip grasp the task wants;
* the **agreement with the collector**, since the reset distribution is what
  decides whether this is a tax on the behaviour or a tax on the *starting state*
  -- the ``palm_detach_reward`` failure, where a penalty the resets keep re-creating
  becomes a constant offset that teaches nothing.

That last piece used to be a shared number and is now a shared *state*: the
collector's gate asked this term's own question in this term's own units (a palm
face force against 0.05 N, five times below ``force_ref_n``) until 2026-09-24, and
asks where the cube sits in the palm frame instead. The two are no longer
arithmetically coupled, and the test below says what still holds.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from stella_reorientation.tasks.pose_reach import pose_reach_terms as terms
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand import (
  grasp_gen_env_cfgs as collector,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  _GAIAPRO_PROXIMAL_OBJECT_CONTACT_BODIES,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (
  GAIAPRO_POSE_REACH_OBJECT_MASS_KG,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  TRAINED_FAMILY,
  family_of,
)
from stella_reorientation.tasks.pose_reach.mdp import rewards as mdp_rewards
from stella_reorientation.tasks.pose_reach.mdp.metrics import palm_contact_force
from stella_reorientation.tasks.pose_reach.mdp.rewards import (
  DEFAULT_PALM_FORCE_REF_N,
  DENSE_REWARD_SCALE,
  PALM_CONTACT_WEIGHT,
  palm_contact_penalty,
)
from stella_reorientation.tasks.pose_reach.pose_reach_terms import (
  build_pose_reach_metrics,
  build_pose_reach_rewards,
)

DEVICE = "cpu"

# The shipped binding's reference: the trained object's own weight. Read from the
# same constant the binding reads, so a swap of the trained object moves both
# sides of this file's comparisons together.
_OBJECT_WEIGHT_N = GAIAPRO_POSE_REACH_OBJECT_MASS_KG * 9.81


def _env(force: torch.Tensor | None, num_envs: int | None = None) -> SimpleNamespace:
  """A fake env whose ``palm_object_contact`` reports ``force`` (``[B, N, 3]``)."""
  n = num_envs if num_envs is not None else force.shape[0]
  return SimpleNamespace(
    scene={"palm_object_contact": SimpleNamespace(data=SimpleNamespace(force=force))},
    num_envs=n,
    device=DEVICE,
  )


def _force(values_n: list[float], slots: int = 1) -> torch.Tensor:
  """``[B, slots, 3]`` from a per-env total, all of it on the x component."""
  n = len(values_n)
  f = torch.zeros((n, slots, 3), dtype=torch.float32)
  f[:, 0, 0] = torch.tensor(values_n, dtype=torch.float32)
  return f


# ── the shape of the charge ────────────────────────────────────────────────


def test_no_palm_contact_costs_nothing() -> None:
  """A force-free palm must be exactly free, not "small".

  A nonzero floor here would be a per-step tax on every fingertip grasp, which is
  the entire population the term is supposed to leave alone.
  """
  term = palm_contact_penalty(_env(torch.zeros((3, 1, 3))))

  assert torch.equal(term, torch.zeros(3))
  assert term.shape == (3,)


def test_a_missing_force_reads_as_no_contact() -> None:
  """``force`` is ``None`` only before the first sensor update.

  Zero is the right reading for a step with no sensor data: the term must not
  crash the very first step, and it must not invent a charge either. (Contrast the
  collector's gate, which raises on the same condition -- there a silent zero
  would *accept* every palm cradle, which is the state the gate exists to reject.)
  """
  term = palm_contact_penalty(_env(None, num_envs=4))

  assert torch.equal(term, torch.zeros(4))


def test_the_charge_is_proportional_below_the_reference() -> None:
  """Half a cube-weight costs half, a tenth costs a tenth.

  Proportionality is the whole reason this is not a contact flag: the policy can
  rest an edge on the palm for free-ish and pays in full only when the palm is
  actually carrying the cube.
  """
  half = _OBJECT_WEIGHT_N / 2.0
  term = palm_contact_penalty(
    _env(_force([0.1 * _OBJECT_WEIGHT_N, half, 0.0])),
    force_ref_n=_OBJECT_WEIGHT_N,
  )

  assert torch.allclose(term, torch.tensor([0.1, 0.5, 0.0]), atol=1e-6)


def test_the_charge_saturates_at_the_ceiling() -> None:
  """Clamped at 1.0: a 4 N press is not charged four cube-weights.

  Without the clamp the term is unbounded, and one hard shove against the palm
  would outweigh the 45-point success bonus (``r^goal``). The clamp makes the
  worst step 0.5 raw, i.e. ``PALM_CONTACT_WEIGHT`` in weighted terms -- and note
  that against the *scaled* dense reward that is now a quarter of
  ``r^pose``'s ceiling rather than more than all of it. See
  ``test_the_palm_tax_ratio_is_pinned`` for that ratio and why it moved.
  """
  term = palm_contact_penalty(
    _env(_force([_OBJECT_WEIGHT_N, 4.0 * _OBJECT_WEIGHT_N])),
    force_ref_n=_OBJECT_WEIGHT_N,
  )

  assert torch.allclose(term, torch.tensor([1.0, 1.0]))
  assert float(term.max()) * PALM_CONTACT_WEIGHT <= 1.0


def test_the_norm_is_over_the_force_vector_not_its_components() -> None:
  """A diagonal push is one force, not three.

  The sensor reports ``[B, N, 3]`` in the global frame; summing the components
  would make the charge direction-dependent, and squaring them would make it
  magnitude-squared. Both would read a 45-degree cradle as a different size than a
  vertical one.
  """
  f = torch.zeros((1, 1, 3))
  f[0, 0] = torch.tensor([3.0, 4.0, 0.0])  # ||.|| = 5
  term = palm_contact_penalty(_env(f), force_ref_n=10.0)

  assert torch.allclose(term, torch.tensor([0.5]))


def test_the_slots_of_a_multi_body_palm_are_summed() -> None:
  """``sum`` over slots, not ``amax``.

  The regex resolves to one body today, so this is a guard on the future: if the
  asset grows a second palm body, the term should charge the *total* force the palm
  carries, which is what "is the palm holding the cube up" means.
  """
  f = torch.zeros((1, 2, 3))
  f[0, 0, 0] = 0.4
  f[0, 1, 2] = 0.3
  term = palm_contact_penalty(_env(f), force_ref_n=1.0)

  assert torch.allclose(term, torch.tensor([0.7]), atol=1e-6)


# ── the sensor it reads ────────────────────────────────────────────────────


def test_the_reward_and_the_metric_read_the_same_sensor() -> None:
  """Both must name ``palm_object_contact``; a drift between them is silent.

  The reward's default and the metric's default are separate ``SceneEntityCfg``
  objects, so nothing but this test stops one of them from being pointed at the
  misleading sensor later.
  """
  assert mdp_rewards._DEFAULT_PALM_SENSOR_CFG.name == "palm_object_contact"
  assert palm_contact_penalty.__defaults__[0].name == "palm_object_contact"

  f = _force([0.25])
  env = _env(f, num_envs=1)
  assert torch.allclose(palm_contact_force(env), torch.tensor([0.25]))


def test_the_metric_reports_newtons_not_the_normalised_charge() -> None:
  """The logging column must stay readable against the cube's weight.

  ``Episode_Reward/palm_contact`` saturates at 1.0, so on its own a 1 N cradle and
  a 4 N press are the same number. The metric exists to tell them apart.
  """
  env = _env(_force([2.5]), num_envs=1)

  assert torch.allclose(palm_contact_force(env), torch.tensor([2.5]))
  assert torch.allclose(palm_contact_penalty(env, force_ref_n=1.0), torch.tensor([1.0]))


def test_the_palm_face_is_not_the_proximal_bodies() -> None:
  """The name trap, pinned as a test rather than as a comment.

  ``palm_object_contact`` matches ``.*_palm_link`` alone. ``palm_object_found``
  -- the sensor ``object_held`` reads -- matches the palm *and* every finger's
  ``link_1``/``link_2``. Charging that would penalise a cube pinched against the
  finger roots, which is a grasp this task wants.

  Asserted against the constant the scene is actually built from, so this test
  fails if that list is ever widened to include the palm alone (or narrowed).
  """
  proximal = tuple(_GAIAPRO_PROXIMAL_OBJECT_CONTACT_BODIES)

  assert ".*_palm_link" in proximal
  assert any("link_" in p for p in proximal), (
    "proximal_object_contact_bodies no longer names any finger link; if the palm "
    "is now the only proximal body, palm_object_found and palm_object_contact "
    "have collapsed into the same sensor and this test's premise is gone"
  )
  assert len(proximal) > 1, (
    "palm_object_found's primary is no longer a superset of the palm; re-read "
    "its docstring before trusting the reward's sensor choice"
  )


def test_the_metric_is_registered_and_zero_when_the_sensor_is_silent() -> None:
  """The metric is wired up under its own name and survives a missing sensor."""
  metrics = build_pose_reach_metrics()

  assert "palm_contact_force" in metrics
  cfg = metrics["palm_contact_force"]
  assert cfg.params["sensor_cfg"].name == "palm_object_contact"
  assert torch.equal(palm_contact_force(_env(None, num_envs=2)), torch.zeros(2))


# ── the registration ───────────────────────────────────────────────────────


def _reward_cfg():
  rewards = build_pose_reach_rewards(cage_escape_bodies=(".*_palm_link",))
  assert "palm_contact" in rewards
  return rewards["palm_contact"]


def test_the_term_is_registered_negative_at_the_documented_weight() -> None:
  """A positive weight would be a *reward* for pressing the cube into the palm."""
  cfg = _reward_cfg()

  assert cfg.weight == -PALM_CONTACT_WEIGHT
  assert cfg.weight < 0.0


def test_the_registered_reference_is_one_object_weight_computed_not_hardcoded(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The binding must derive ``force_ref_n`` from the grasp constants.

  If the mass is re-tuned in ``pose_editor`` and this were a literal, the penalty's
  scale would silently stop matching the object -- the charge for "the palm is
  carrying it" would drift away from 1.0 without anything going red.

  Asserted by *moving the mass* and rebuilding, not by comparing against a
  hardcoded newton figure: a literal would pass that comparison too, and the whole
  point of this test is to distinguish the two.
  """
  registered = _reward_cfg().params["force_ref_n"]
  assert registered == pytest.approx(_OBJECT_WEIGHT_N)
  # The bare default is what a probe or a notebook gets when it calls the function
  # without the binding. It is allowed to be a literal -- its job is to be the
  # right number for *this* object -- but it has to agree with the binding, or a
  # probe would report a different charge than training pays. This is the one
  # assertion that fails when the trained object is swapped without re-deriving
  # the default, which is why the default's docstring names the object.
  assert DEFAULT_PALM_FORCE_REF_N == pytest.approx(registered)

  monkeypatch.setattr(
    terms, "GAIAPRO_POSE_REACH_OBJECT_MASS_KG", GAIAPRO_POSE_REACH_OBJECT_MASS_KG * 2.0
  )
  doubled = _reward_cfg().params["force_ref_n"]

  assert doubled == pytest.approx(2.0 * _OBJECT_WEIGHT_N), (
    "force_ref_n did not follow the object mass -- it is a literal, and a mass "
    "re-tune will silently re-scale what the palm penalty charges"
  )


def test_the_registered_sensor_is_the_palm_face() -> None:
  cfg = _reward_cfg()

  sensor_cfg = cfg.params["sensor_cfg"]
  assert isinstance(sensor_cfg, SceneEntityCfg)
  assert sensor_cfg.name == "palm_object_contact"


# ── agreement with the collector ───────────────────────────────────────────


def _trained_family_min_half_extent_m() -> float:
  """Smallest half-extent of the trained object, from its **compiled** geometry.

  This is the resting depth that matters: an object lying on the palm face puts
  its own origin half its thinnest dimension out along the palm normal, and the
  attitude it rests in is whichever of its faces is flattest against the palm. The
  minimum over all of its extents bounds every one of those attitudes, so the
  assertion below is about the object as a *shape* rather than about one pose.

  Read from the compiled model rather than written as a literal, and every geom on
  the object's body rather than just the declared collision geom, because the
  object is a parameter of this task now (a hammer today, a 43 mm cube before it)
  and a mesh may declare several hulls -- the hammer's are ``hammer``,
  ``hammer_butt`` and ``hammer_head``. A swap that made the object thinner than
  the gate's floor would
  otherwise leave this test stating a fact about the previous object.

  For a mesh the canonical ``mesh_vert`` is used as-is: its axis extents are a
  permutation of the body frame's, and taking the minimum of the three makes the
  result the smallest principal extent, which is the conservative direction here.
  """
  family = family_of(TRAINED_FAMILY)
  model = family.build().spec_fn().compile()
  bid = next(i for i in range(model.nbody) if model.body(i).name == family.body_name)

  halves: list[float] = []
  for gid in range(model.ngeom):
    if int(np.asarray(model.geom_bodyid).ravel()[gid]) != bid:
      continue
    mid = int(np.asarray(model.geom(gid).dataid).ravel()[0])
    if mid >= 0:
      n = int(np.asarray(model.mesh_vertnum).ravel()[mid])
      a = int(np.asarray(model.mesh_vertadr).ravel()[mid])
      verts = np.asarray(model.mesh_vert[a : a + n], np.float64)
      halves.append(0.5 * float(np.ptp(verts, axis=0).min()))
    else:
      # A primitive: ``geom.size`` already holds half-extents (radius for a
      # sphere/cylinder's circular axes), so there is nothing left to halve.
      sizes = [s for s in np.asarray(model.geom(gid).size).ravel()[:3] if s > 0.0]
      if sizes:
        halves.append(float(min(sizes)))

  assert halves, f"{family.name}: no geoms on body {family.body_name!r}"
  return min(halves)


def test_the_gate_rejects_an_object_resting_on_the_palm() -> None:
  """The cross-invariant that keeps the penalty behavioural rather than a tax.

  The ``palm_detach_reward`` precedent is what happens when the reset
  distribution disagrees with the penalty: a charge every reset re-creates teaches
  the policy nothing and just shifts the reward baseline. What the collector has
  to guarantee is that a row cannot *start* in the state this term saturates on --
  the cube's weight carried by a surface that cannot manipulate it.

  **This used to be an arithmetic relation and is now a geometric one.** Until
  2026-09-24 the gate rejected a palm force above ``palm_force_max = 0.05 N`` and
  this test asserted ``palm_force_max * 5 < force_ref_n`` -- the same quantity in
  the same units, so "a row pays at most a fifth of the ceiling" was a fact about
  two numbers. The gate reads a *position* now (see ``_grasp_gate``), so there is
  no ratio to pin against ``force_ref_n``, and the reading below is deliberately a
  floor rather than a target.

  **What is lost, stated plainly.** The geometric floor is looser: a cube the palm
  is carrying but that has been pushed out past the threshold passes it, where the
  force ceiling would have caught it. So this test no longer proves a bound on
  what a row pays. It proves the case the term exists for -- a cube down on the
  palm face -- is still refused, and ``_grasp_gate``'s docstring carries the rest.
  """
  # By name, not by position: this default is the one the test is about, and
  # reading it off the tail of ``__defaults__`` breaks whenever a parameter is
  # added after it (``workspace_params`` was).
  min_palm_frame_x = inspect.signature(collector._grasp_gate).parameters[
    "min_palm_frame_x"
  ].default

  assert min_palm_frame_x == pytest.approx(0.04)
  # The palm face sits at palm-frame x = 0.0269 m (measured off the GaiaPro palm's
  # collision mesh; ``gaiapro_constants`` records the same figure for the cube
  # placeholder's derivation). An object resting on it therefore puts its origin at
  # that offset plus half its own thinnest dimension -- a property of the object,
  # not a number to repeat here.
  #
  # **This is the assertion that nearly did not survive the floor being lowered
  # on 2026-10-12** (0.06 -> 0.04, user-set). The hammer's thinnest dimension was
  # then its thinned handle across the flats (12.31 mm), so the deepest a resting
  # hammer could sit was 39.21 mm -- 0.79 mm under the floor. The floor still
  # refused a palm rest, but only just.
  #
  # The 2026-10-14 swap to the 172 mm ``画个锤子 v2`` widened that daylight rather
  # than closing it, because the new handle is slender as drawn and needs no
  # thinning: its thinnest dimension is the handle across the flats (15.588 mm), so
  # the deepest a resting hammer can now sit is 34.69 mm -- **5.31 mm** under the
  # floor. The margin is the thing to watch here, and it moves the *other* way from
  # what the 0.79 mm history suggests: red comes when the object's smallest
  # half-extent reaches 13.1 mm, i.e. when its thinnest face is ~26.2 mm across.
  # A fatter handle is what kills this test now; a thinner one is safe.
  palm_face_x_m = 0.0269
  resting_depth_m = palm_face_x_m + _trained_family_min_half_extent_m()
  assert resting_depth_m < min_palm_frame_x, (
    f"the gate's floor is {min_palm_frame_x * 1e3:.0f} mm along the palm normal, "
    f"but a {TRAINED_FAMILY} resting on the palm face (at {palm_face_x_m * 1e3:.1f} "
    f"mm) sits {resting_depth_m * 1e3:.1f} mm out; the collector would accept palm "
    "cradles into the reset distribution"
  )


def test_the_palm_tax_ratio_is_pinned() -> None:
  """How much of a maxed ``r^pose`` the palm charge takes -- 12 %, not 120 %.

  This test used to assert ``PALM_CONTACT_WEIGHT > _POSE_COEF_R + _POSE_COEF_P``:
  the palm's saturating charge exceeding ``r^pose``'s entire ceiling, so that a
  cube parked on the palm could out-earn no pose at all on the steps it spent
  there. Registering the dense pair at ``DENSE_REWARD_SCALE`` (``mdp/rewards.py``)
  broke that inequality on purpose -- the denominators moved and the penalties did
  not -- and asserting it now would mean asserting against the shipped
  configuration.

  **It was an over-strong condition anyway, and saying so is the point.** The
  choice a policy actually faces is cradle-vs-grip *at the same pose error*, and
  there the charge is a strict per-step cost at any weight: a cradled cube at the
  goal earns ``10 * 0.4167 - 0.5`` against a gripped cube's ``10 * 0.4167``. What
  the old inequality bought was not correctness but *margin* -- it made cradling
  lose by more than the whole dense reward, so no amount of pose-reward shaping
  could tip it. That margin is gone, and this test records by how much rather
  than pretending it is not.

  **The ratio has halved twice and the pin is the only place that says so.** The
  scale went 1.0 (the paper's implicit reading) -> 5.0 (at or before 2026-09-22)
  -> 10.0 (2026-09-24), and ``PALM_CONTACT_WEIGHT`` did not move on either step,
  so the tax went 120 % -> 24 % -> 12 %. Note what the last step cost: ``4.1667``
  is the weight at which the charge takes exactly a whole ``r^pose``, so at 12 %
  the "cradling is worse than any pose" property no longer holds at all -- it is
  a cost, not a deterrent, and the docstring on ``DENSE_REWARD_SCALE`` carries
  what it would take to put back.

  Pinned as a ratio and not as ``0.5 > x``: the number is only meaningful
  against the scale that is actually registered, so moving either constant
  without the other has to come through here.
  """
  from stella_reorientation.tasks.pose_reach.mdp.rewards import (
    _POSE_COEF_P,
    _POSE_COEF_R,
  )

  pose_ceiling = (_POSE_COEF_R + _POSE_COEF_P) * DENSE_REWARD_SCALE
  tax = PALM_CONTACT_WEIGHT / pose_ceiling

  assert _POSE_COEF_R + _POSE_COEF_P == pytest.approx(0.4167, abs=5e-5)
  assert DENSE_REWARD_SCALE == pytest.approx(10.0)
  assert tax == pytest.approx(0.12, abs=0.005), (
    f"the palm's saturating charge ({PALM_CONTACT_WEIGHT}) is now {tax:.0%} of "
    f"r^pose's ceiling ({pose_ceiling:.4f}); if this moved, it was because "
    f"DENSE_REWARD_SCALE or PALM_CONTACT_WEIGHT moved, and the two are the pair "
    f"to move against each other"
  )
