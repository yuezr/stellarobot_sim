# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Calibrate the free constants of POISE Eq. (8) against a real settled grasp.

The paper gives ``Q_t``'s formula but not five of its inputs: the force
saturation ``f_sat``, the friction coefficient ``mu``, the ray directions, the
object-size normalisation ``s`` and ``eps``. Four of those *are* derivable --
``eps`` from the identities in :mod:`...mdp.grasp_quality`, ``mu`` from the live
``geom_friction``, the rays from the cone geometry -- but ``f_sat`` and ``s`` are
only pinned by matching the paper's own measurement. Table III reports

    Q ~ 0.032 +- 0.002 (narrow) / 0.045 +- 0.005 (diverse)      -- over training
    min force  margin ~ 0.077 / 0.107
    min torque margin ~ 0.036 / 0.047

``s`` is *not* tuned to those; it is the object's bounding-sphere radius, and the
margin ratio is printed as a check on that choice rather than as a target to hit.

This script answers those two questions **without training**. It builds the real
scene on the CPU-MuJoCo path (``tooling/scene_builder.py``), resets to the tuned
grasp exactly as the env does, and steps it with the zero action -- i.e. it
measures the grasp the RL reset actually produces, not the one
``calibrate_grasp.py`` produced under its zero-gravity settle protocol.

It calls :func:`...mdp.grasp_quality.grip_quality` rather than reimplementing it.
That is the point: the math has exactly one implementation, so a calibration done
here transfers to the training reward by construction.

Which measurement to trust, and why: **the force margin, not Q.** ``Q`` is a
power -8 mean of the six margins, so it is dominated by whichever axis is
weakest and is barely responsive to the rest; the margin scale moves smoothly
and predictably with ``f_sat``. Table III also reports ``Q`` over a *training
window*, so it includes every degraded grasp along the way, while this probe
measures the freshly-reset grasp -- the two are not the same quantity and a
reset ``Q*`` somewhat above Table III's ``Q`` is expected rather than
suspicious. Table III's internally consistent ratios are the real constraints:
``min F / min T ~ 2.2`` and ``Q / min F ~ 0.42``.

Expect ``Q*`` to land *below* the paper's ``[0.08, 0.35]`` clip floor at the
calibrated ``f_sat``. That is not a failure to calibrate: the floor then does
exactly the job the paper describes for it, and the calibrated margins still
match the paper's measured scale. The tempting "fix" -- lowering ``f_sat`` until
``Q*`` enters the window -- would inflate the margins past Table III and make the
floor decorative, which is the wrong direction.

Reads assets and ``cache/``; writes nothing but stdout and an optional
``--json-out``.

Examples:
  # default: sample the reset instant, report Q_t and both calibration sweeps
  ./.pixi/envs/deploy/bin/python scripts/probe_grasp_quality.py

  # let it settle first, like the env's 0.4 s warmup
  ./.pixi/envs/deploy/bin/python scripts/probe_grasp_quality.py --settle-s 0.4

  # what does the sensor's per-geom reduction cost vs seeing every contact?
  ./.pixi/envs/deploy/bin/python scripts/probe_grasp_quality.py --reduce all
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import torch
from stella_reorientation.tasks.pose_reach.mdp.grasp_quality import (
  FORCE_SATURATION,
  REFERENCE_STEPS,
  grip_quality,
)
from stella_reorientation.tasks.pose_reach.tooling.scene_builder import (
  apply_action,
  build_pose_reach_scene,
  reset_scene,
)

# The hand geoms the friction DR randomizes -- the same three patterns the
# binding passes as ``hand_contact_geoms``, re-anchored for the ``robot/`` attach
# prefix the composed scene adds. Matched with ``re.fullmatch``, which is what
# mjlab's ``resolve_matching_names`` uses, so the semantics are the sensor's.
# Every pattern therefore needs a leading ``.*``: the binding's palm pattern is a
# bare exact name (``right_base_link_col``), and anchoring it to the whole
# prefixed string silently drops the palm -- 20 geoms where the sensor builds 21
# slots. The count is printed and checked so that goes noticed.
_HAND_GEOM_PATTERNS = (
  r".*right_base_link_col",
  r".*_thumb_link_[1-5]_col",
  r".*_(index|middle|ring|little)_link_[1-4]_col",
)
# What the training sensor's primary expands to, for the count check above:
# 1 palm + 4 thumb (link_2 has no collision geom) + 4 fingers x 4 phalanges.
_EXPECTED_HAND_GEOMS = 21
# The object entity's collision geom, from ``shape_families.TRAINED_CUBE_FAMILY``
# (``entity_name`` is ``object_<family>``, so the attach prefix makes it this).
_OBJECT_GEOM = "object/cube"

_COMPILED_HAND = tuple(re.compile(p) for p in _HAND_GEOM_PATTERNS)


def _is_hand_geom(name: str) -> bool:
  return any(p.fullmatch(name) for p in _COMPILED_HAND)


@dataclass
class ContactSet:
  """One control step's hand-object contacts, as plain numpy."""

  force: np.ndarray  # (M, 3) contact-frame [normal, t1, t2] components
  pos: np.ndarray  # (M, 3) world
  normal: np.ndarray  # (M, 3) world, oriented hand -> object
  tangent: np.ndarray  # (M, 3) world
  mu: np.ndarray  # (M,)
  geom_names: list[str] = field(default_factory=list)
  normal_force: np.ndarray | None = None  # raw force_buf[0], for the sign check

  def __len__(self) -> int:
    return int(self.force.shape[0])


def collect_contacts(
  model: mujoco.MjModel, data: mujoco.MjData, object_pos: np.ndarray
) -> ContactSet:
  """All hand-object contacts in the model's current state.

  MuJoCo's contact frame has the normal in **column 0** -- this repo's own
  ``scene_builder.get_contact_info`` relies on that when it reads
  ``force_buf[0]`` as the normal force -- so the world-frame normal and tangent
  are columns 0 and 1 of ``c.frame``.

  The normal is then flipped to point hand -> object, matching what the
  ``primary = hand`` sensor reports. The margins are *invariant* to that flip
  (negating every ray leaves ``m_k`` unchanged, since it takes the smaller of the
  two directional maxima), so this cannot mask a convention error -- it is here
  to make the printed wrenches readable, not to rescue the math.
  """
  force, pos, normal, tangent, mu, names, fn = [], [], [], [], [], [], []
  force_buf = np.zeros(6, dtype=np.float64)

  for i in range(data.ncon):
    c = data.contact[i]
    g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
    g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
    hand_first = _is_hand_geom(g1) and g2 == _OBJECT_GEOM
    object_first = _is_hand_geom(g2) and g1 == _OBJECT_GEOM
    if not (hand_first or object_first):
      continue

    mujoco.mj_contactForce(model, data, i, force_buf)
    if np.linalg.norm(force_buf[:3]) < 1e-6:
      continue

    frame = c.frame.reshape(3, 3)
    n = frame[:, 0].copy()
    t = frame[:, 1].copy()
    if (n @ (object_pos - c.pos)) < 0.0:
      n = -n
      t = -t

    hand_geom = c.geom1 if hand_first else c.geom2
    obj_geom = c.geom2 if hand_first else c.geom1
    # MuJoCo combines two geoms' friction element-wise by max, not product.
    combined_mu = max(
      float(model.geom_friction[hand_geom, 0]), float(model.geom_friction[obj_geom, 0])
    )

    force.append(force_buf[:3].copy())
    fn.append(float(force_buf[0]))
    pos.append(c.pos.copy())
    normal.append(n)
    tangent.append(t)
    mu.append(combined_mu)
    names.append(f"{g1} | {g2}")

  if not force:
    zeros = np.zeros((1, 3), dtype=np.float64)
    return ContactSet(
      force=zeros,
      pos=zeros.copy(),
      normal=zeros.copy(),
      tangent=zeros.copy(),
      mu=np.zeros(1),
      geom_names=["(no contact)"],
      normal_force=np.zeros(1),
    )

  return ContactSet(
    force=np.array(force, dtype=np.float64),
    pos=np.array(pos, dtype=np.float64),
    normal=np.array(normal, dtype=np.float64),
    tangent=np.array(tangent, dtype=np.float64),
    mu=np.array(mu, dtype=np.float64),
    geom_names=names,
    normal_force=np.array(fn, dtype=np.float64),
  )


def reduce_contacts(contacts: ContactSet, how: str) -> ContactSet:
  """Apply the sensor's reduction. ``how`` is ``per_geom`` | ``top_k:K`` | ``all``.

  ``per_geom`` is what the training sensor actually does, and it is *not* the
  same as keeping the single strongest contact overall. The primary is a
  ``mode="geom"`` pattern matching all 20 non-visual hand geoms, and
  ``_resolve_primary_names`` expands that to 20 separate primaries, each with its
  own slot count. So ``num_slots=1`` yields one slot **per hand geom** -- the
  strongest contact that geom has with the object -- for up to 20 contacts, not
  one. Getting this wrong is costly in exactly the way Eq. (8) cares about: a
  single contact's four rays span only the +/-35 deg friction cone, so its
  projections along most object axes are one-sided and most margins floor at
  zero.
  """
  if how == "all":
    return contacts
  if how.startswith("top_k:"):
    k = int(how.split(":", 1)[1])
    if k <= 0 or k >= len(contacts):
      return contacts
    order = np.argsort(-np.linalg.norm(contacts.force, axis=-1))[:k]
  elif how == "per_geom":
    # One slot per hand geom, so group by that geom and keep its strongest
    # contact. ``geom_names`` are stored as "<geom1> | <geom2>"; the hand side is
    # whichever half matches the hand pattern.
    best: dict[str, int] = {}
    for i, name in enumerate(contacts.geom_names):
      g1 = name.split(" | ")[0]
      hand = g1 if _is_hand_geom(g1) else name.split(" | ")[1]
      mag = float(np.linalg.norm(contacts.force[i]))
      if hand not in best or mag > float(np.linalg.norm(contacts.force[best[hand]])):
        best[hand] = i
    order = np.array(sorted(best.values()), dtype=int)
  else:
    raise ValueError(f"unknown reduction {how!r}")

  return ContactSet(
    force=contacts.force[order],
    pos=contacts.pos[order],
    normal=contacts.normal[order],
    tangent=contacts.tangent[order],
    mu=contacts.mu[order],
    geom_names=[contacts.geom_names[i] for i in order],
    normal_force=contacts.normal_force[order],
  )


def tensorize(
  contacts: ContactSet,
  object_pos: np.ndarray,
  object_quat: np.ndarray,
  size_m: float,
) -> dict[str, torch.Tensor]:
  """One-step batch (B = 1) of the tensors ``grip_quality`` takes."""

  def t(a: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.asarray(a), dtype=torch.float64).unsqueeze(0)

  return {
    "force": t(contacts.force),
    "pos": t(contacts.pos),
    "normal": t(contacts.normal),
    "tangent": t(contacts.tangent),
    "mu": t(contacts.mu),
    "object_pos": t(object_pos),
    "object_quat": t(object_quat),
    "object_radius": t(np.array([size_m])),
    "found": t(np.ones(len(contacts))),
  }


def evaluate(
  kwargs: dict[str, torch.Tensor], f_sat: float
) -> tuple[float, np.ndarray, np.ndarray]:
  """``(Q, m[6], sigma[M])`` from the real ``grip_quality``.

  ``f_sat`` is swept by passing it through, not by rescaling the stored force:
  ``grip_quality`` already takes it as a parameter, and doing both would apply
  the change twice.
  """
  Q, m, sigma = grip_quality(**kwargs, f_sat=f_sat)
  return float(Q[0]), m[0].numpy(), sigma[0].numpy()


@dataclass
class Step:
  """One sampled control step: the raw contacts plus the frame they lived in."""

  index: int
  object_pos: np.ndarray
  object_quat: np.ndarray
  contacts: ContactSet
  kept: ContactSet

  def kwargs(self, size_m: float) -> dict[str, torch.Tensor]:
    return tensorize(self.kept, self.object_pos, self.object_quat, size_m)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

_AXES = ("fx", "fy", "fz", "tx", "ty", "tz")


# Table III's measured margins, the anchor f_sat is calibrated against. Midpoints
# of (0.077, 0.107) and (0.036, 0.047).
_PAPER_FORCE_MARGIN = 0.092
_PAPER_TORQUE_MARGIN = 0.0415


def _sweep(
  steps: list[Step], size_m: float, f_sats: list[float]
) -> list[dict[str, float]]:
  """Q, sigma and the margins for each ``f_sat``, over the reference steps.

  The margins are the useful column. ``Q`` is a power -8 mean of the six, so it
  is dominated by whichever axis is weakest and barely responds to the others;
  the margin *scale* moves smoothly and monotonically with ``f_sat`` (exactly
  linearly while nothing clamps), which is what makes it the calibratable
  quantity.
  """
  rows = []
  for f in f_sats:
    Qs, sigmas, clamp, fm, tm = [], [], [], [], []
    for s in steps:
      Q, m, sigma = evaluate(s.kwargs(size_m), f_sat=f)
      Qs.append(Q)
      sigmas.append(float(np.mean(sigma)))
      clamp.append(float(np.mean((sigma >= 1.0).astype(np.float64))))
      fm.append(float(m[:3].min()))
      tm.append(float(m[3:].min()))
    rows.append(
      {
        "f_sat": f,
        "sigma_typ": float(np.mean(sigmas)),
        "Q_ref": float(np.mean(Qs)),
        "clamped": float(np.mean(clamp)),
        "force_margin": float(np.mean(fm)),
        "torque_margin": float(np.mean(tm)),
      }
    )
  return rows


def main() -> None:  # noqa: C901 - a report is linear by nature
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
    "--settle-s",
    type=float,
    default=0.0,
    help="hold the default joint pose this long before sampling; the env's "
    "warmup_time_s is 0.4, and 0.0 samples the reset instant itself",
  )
  parser.add_argument(
    "--steps",
    type=int,
    default=REFERENCE_STEPS,
    help="control steps of Q_t to report (Q* averages the first 4)",
  )
  parser.add_argument(
    "--reduce",
    choices=["per_geom", "all", "top_k:1", "top_k:2", "top_k:3", "top_k:6"],
    default="per_geom",
    help="how the sensor reduces contacts; per_geom mirrors the training "
    "sensor's 20-geom primary with num_slots=1",
  )
  parser.add_argument(
    "--f-sat",
    type=float,
    nargs="*",
    default=None,
    help="f_sat values to sweep (default: a geometric grid)",
  )
  parser.add_argument("--json-out", type=Path, default=None)
  args = parser.parse_args()

  scene = build_pose_reach_scene()
  model, data = scene.model, scene.data
  reset_scene(scene)

  obj_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, _OBJECT_GEOM)
  if obj_geom_id < 0:
    sys.exit(f"object collision geom {_OBJECT_GEOM!r} not found in the scene")
  obj_body_id = int(model.geom_bodyid[obj_geom_id])
  rbound = float(model.geom_rbound[obj_geom_id])
  obj_mu = float(model.geom_friction[obj_geom_id, 0])

  hand_geoms = [
    i
    for i in range(model.ngeom)
    if _is_hand_geom(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
  ]
  if not hand_geoms:
    sys.exit("no hand geoms matched -- the binding's pattern has drifted")
  hand_mu = max(float(model.geom_friction[i, 0]) for i in hand_geoms)
  if len(hand_geoms) != _EXPECTED_HAND_GEOMS:
    print(
      f"WARNING: matched {len(hand_geoms)} hand geoms, expected "
      f"{_EXPECTED_HAND_GEOMS} -- this probe is not looking at the same set the "
      "training sensor does, so the margins below are not the margins it scores"
    )

  print("=" * 74)
  print("POISE Eq. (8) calibration probe -- real physics, no policy, no training")
  print("=" * 74)
  print(f"object geom   : {_OBJECT_GEOM}   rbound = {rbound * 1e3:.2f} mm")
  print(f"object mu     : {obj_mu:.4f}")
  print(f"hand geoms    : {len(hand_geoms)} matched, max mu = {hand_mu:.4f}")
  print(f"combined mu   : {max(hand_mu, obj_mu):.4f}   (MuJoCo max, not product)")
  print(f"settle        : {args.settle_s:.2f} s   (env warmup is 0.4 s)")
  print(f"reduction     : {args.reduce}")

  prev_target = scene.default_joint_pos.copy()
  action = np.zeros(len(scene.joint_qpos_adr))
  settle_steps = int(round(args.settle_s / scene.ctrl_dt))

  steps: list[Step] = []
  for step in range(settle_steps + args.steps):
    prev_target = apply_action(scene, action, prev_target, step)
    for _ in range(scene.n_substeps):
      mujoco.mj_step(model, data)
    if step < settle_steps:
      continue

    object_pos = data.xpos[obj_body_id].copy()
    object_quat = data.xquat[obj_body_id].copy()
    contacts = collect_contacts(model, data, object_pos)
    steps.append(
      Step(
        index=step - settle_steps,
        object_pos=object_pos,
        object_quat=object_quat,
        contacts=contacts,
        kept=reduce_contacts(contacts, args.reduce),
      )
    )

  # -- per-step Q_t --------------------------------------------------------
  print()
  print(f"{'step':>4} {'#all':>5} {'#kept':>5} {'|f| kept (N)':<34} Q_t")
  for s in steps:
    mags = " ".join(f"{v:7.3f}" for v in np.linalg.norm(s.kept.force, axis=-1))
    Q, _, _ = evaluate(s.kwargs(rbound), FORCE_SATURATION)
    print(f"{s.index:>4} {len(s.contacts):>5} {len(s.kept):>5} {mags:<34} {Q:.4f}")

  # -- margins -------------------------------------------------------------
  print()
  print("margins m_k   (0 = that direction cannot be resisted at all)")
  print(f"{'step':>4}  " + " ".join(f"{a:>6}" for a in _AXES))
  margins = []
  for s in steps:
    _, m, _ = evaluate(s.kwargs(rbound), FORCE_SATURATION)
    margins.append(m)
    print(f"{s.index:>4}  " + " ".join(f"{v:6.3f}" for v in m))
  margins = np.array(margins)

  # -- contact identity ----------------------------------------------------
  print()
  print("strongest contact per step (geom pair | force | mu | raw f_n sign)")
  for s in steps:
    if len(s.kept) == 0 or not s.kept.geom_names or s.kept.geom_names[0] == "(no contact)":
      print(f"{s.index:>4}  (no contact)")
      continue
    print(
      f"{s.index:>4}  {s.kept.geom_names[0]:<58} "
      f"|f|={np.linalg.norm(s.kept.force[0]):7.3f}  "
      f"mu={s.kept.mu[0]:.3f}  f_n={s.kept.normal_force[0]:+8.3f}"
    )

  n_ref = min(REFERENCE_STEPS, len(steps))
  ref_mean = float(np.mean([evaluate(s.kwargs(rbound), FORCE_SATURATION)[0] for s in steps[:n_ref]]))
  ref_steps = steps[:n_ref]
  print()
  print(f"Q*  = mean Q over the first {n_ref} control steps = {ref_mean:.4f}")
  print(f"      clipped to [0.08, 0.35]                     = "
        f"{min(max(ref_mean, 0.08), 0.35):.4f}")

  # -- diagnostics ---------------------------------------------------------
  floor_rate = float((margins <= 0.0).mean())
  force_m = margins[:, :3].min(axis=1).mean()
  torque_m = margins[:, 3:].min(axis=1).mean()
  print()
  print("diagnostics")
  print(f"  margin-floor (== 0) rate   : {floor_rate * 100:5.1f} %   (want low)")
  print(f"  mean min force  margin     : {force_m:.4f}   (paper ~0.077 / 0.107)")
  print(f"  mean min torque margin     : {torque_m:.4f}   (paper ~0.036 / 0.047)")
  if torque_m > 1e-9:
    print(f"  force / torque margin ratio: {force_m / torque_m:.2f}    (paper ~2.3 -> sets s)")
  print(
    f"  (at the module defaults s = rbound and f_sat = {FORCE_SATURATION:g}; the "
    "sweep below re-reads them)"
  )

  # -- f_sat sweep ---------------------------------------------------------
  grid = args.f_sat or [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0, 40.0]
  sweep = _sweep(ref_steps, rbound, grid)
  print()
  print(
    "f_sat sweep   (sigma = clip(|f|/f_sat, 0, 1); margins move ~linearly with "
    "1/f_sat until contacts clamp)"
  )
  print(
    f"{'f_sat':>8} {'sigma_typ':>10} {'clamped':>9} {'min F margin':>13} "
    f"{'min T margin':>13} {'Q*':>9}"
  )
  for row in sweep:
    print(
      f"{row['f_sat']:>8.1f} {row['sigma_typ']:>10.3f} {row['clamped'] * 100:>8.1f}% "
      f"{row['force_margin']:>13.4f} {row['torque_margin']:>13.4f} {row['Q_ref']:>9.4f}"
    )
  print(
    f"  paper's Table III, averaged over training: min F {_PAPER_FORCE_MARGIN:.3f}, "
    f"min T {_PAPER_TORQUE_MARGIN:.4f}, Q 0.032-0.045"
  )
  print(
    "  -> match the *force margin* column, not Q: the reset grasp should sit at "
    "or above the\n     paper's training average, and Q* is separately expected "
    "above Table III (see module docstring)"
  )

  best = min(sweep, key=lambda r: abs(r["force_margin"] - _PAPER_FORCE_MARGIN))
  print()
  print(
    f"  -> f_sat = {best['f_sat']:.0f}  gives min F margin {best['force_margin']:.3f} "
    f"(paper {_PAPER_FORCE_MARGIN:.3f}), sigma_typ {best['sigma_typ']:.2f}, "
    f"clamped {best['clamped'] * 100:.0f}%"
  )
  print(f"     Q* = {best['Q_ref']:.4f}")
  if best["Q_ref"] < 0.08:
    print(
      "     Q* lands *below* the paper's [0.08, 0.35] floor, so the floor engages "
      "and lifts it to 0.08.\n     That is the floor doing its documented job "
      "(keeping a poorly-initialized grasp from\n     turning r^grasp into a soft "
      "absolute threshold), not a mis-calibration -- do not\n     raise f_sat's "
      "inverse (lower f_sat) just to push Q* into the window, because that\n     "
      "would also inflate the margins past the paper's measured scale. Only "
      "revisit s."
    )
  elif best["Q_ref"] > 0.35:
    print(
      "     !! Q* is above the paper's ceiling: the whole r^grasp term would be "
      "clipped to a\n        constant. Lower f_sat's inverse -- i.e. raise f_sat "
      "-- until Q* enters the window."
    )
  if best["clamped"] > 0.5:
    print(
      f"     !! {best['clamped'] * 100:.0f}% of contacts clamp: sigma is mostly a "
      "constant here, so the\n        margin scale is set by geometry alone."
    )

  # -- object-size sweep ---------------------------------------------------
  print()
  print("object-size sweep   (tau/s; sets the force:torque axis-group weighting)")
  print(f"{'size':>24} {'Q*':>9} {'force:torque':>13}")
  sizes = {
    "rbound (sphere)": rbound,
    "half-edge (inscribed)": rbound / math.sqrt(3.0),
    "edge (circumscribed)": 2.0 * rbound / math.sqrt(3.0),
  }
  size_rows = []
  for label, size in sizes.items():
    Qs, ratios = [], []
    for s in ref_steps:
      Q, m, _ = evaluate(s.kwargs(size), f_sat=best["f_sat"])
      Qs.append(Q)
      torque_min = float(m[3:].min())
      # A floored torque axis makes the ratio unbounded, not large: it says the
      # grasp cannot resist rotation about *any* axis, which is a different
      # failure from an unbalanced size normalization. Report the median over
      # the steps where the ratio is meaningful and count the rest separately.
      if torque_min > 1e-6 and float(m[:3].min()) > 1e-6:
        ratios.append(float(m[:3].min()) / torque_min)
    size_rows.append(
      {
        "label": label,
        "size_m": size,
        "Q_ref": float(np.mean(Qs)),
        "ratio_median": float(np.median(ratios)) if ratios else None,
        "ratio_n": len(ratios),
      }
    )
    ratio_txt = (
      f"{np.median(ratios):.2f} ({len(ratios)}/{len(ref_steps)})" if ratios else "n/a"
    )
    print(f"{label + f' ({size * 1e3:5.1f} mm)':>24} {np.mean(Qs):>9.4f} {ratio_txt:>13}")
  print(
    "  rbound is the value the reward uses (``active_collision_radius``). Its "
    "ratio comes out\n  below Table III's 2.2, and reaching 2.2 would need a "
    "normaliser well outside the cube's\n  own geometry -- so the gap is left as "
    "a known deviation rather than tuned away. Table\n  III's ratios are measured "
    "on a different object and hand; matching them is not worth an\n  unphysical "
    "constant."
  )

  if args.json_out is not None:
    payload = {
      "object_geom": _OBJECT_GEOM,
      "rbound_m": rbound,
      "hand_mu": hand_mu,
      "object_mu": obj_mu,
      "settle_s": args.settle_s,
      "reduction": args.reduce,
      "Q_reference_mean": ref_mean,
      "reference_steps": n_ref,
      "margin_floor_rate": floor_rate,
      "mean_min_force_margin": float(force_m),
      "mean_min_torque_margin": float(torque_m),
      "f_sat_sweep": sweep,
      "f_sat_recommended": best["f_sat"],
      "size_sweep": size_rows,
      "steps": [
        {
          "index": s.index,
          "n_contacts": len(s.contacts),
          "n_kept": len(s.kept),
          "geom_names": s.kept.geom_names,
          "force": s.kept.force.tolist(),
          "normal_force": s.kept.normal_force.tolist(),
          "mu": s.kept.mu.tolist(),
          "object_pos": s.object_pos.tolist(),
          "object_quat": s.object_quat.tolist(),
          "margins": margins[i].tolist(),
        }
        for i, s in enumerate(steps)
      ],
    }
    args.json_out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
  main()
