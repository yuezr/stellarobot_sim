#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Policy-free diagnostics that compare spin axes before spending training time.

Three measurements, all with the fingers FREE to move (unlike
``sweep_axis_clearance.py``, whose frozen-grasp tests could not separate the
axes -- see its module docstring):

1. **Zero-action baseline.** Survival and termination cause with the policy
   emitting nothing. This is the floor the reward has to beat, and its
   termination breakdown says WHY episodes end.

2. **Open-loop gait sweep.** Random smooth sinusoidal joint gaits, binned by the
   |spin about the target axis| they achieve. Reading contact count and survival
   per bin is exactly how ``SPIN_SPEED_START`` was chosen for +Z
   (``tip_spin_constants.py``). It answers the question that matters before
   training: *is there any open-loop motion that rotates this object about this
   axis at all, and what does it cost in stability?*

   Sinusoids rather than i.i.d. noise on purpose: white noise at 20 Hz is not a
   gait, it is a shake, and it under-reports what a policy could reach.

3. **Exploration signal.** How much of a random gait's angular motion becomes NET
   rotation about the commanded axis (vector sum vs scalar sum of the same
   finite-difference omega).

   **This does NOT predict trainability, and must not be used as a gate.**
   MEASURED on the v4 grasp, it ranks the axes in the exact reverse of their
   training outcome:

       useful_frac p99:   +X 0.728    +Y 0.615    +Z 0.565
       trains?            NO          yes         yes

   Kept because the negative result is informative: +X is the EASIEST axis to
   rotate open-loop (mean |spin| 1.47 vs +Z's 0.93, max 6.84 vs 4.77) and random
   exploration finds coherent +X rotation more readily than for either working
   axis. So +X's failure is not a lack of exploration signal, and not the grasp
   failing to permit the motion.

Usage:
  pixi run python src/.../diagnose_axis_feasibility.py
  pixi run python src/.../diagnose_axis_feasibility.py --axes +X --num-envs 2048
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse
from stella_reorientation.assets.objects.inhand_object.nailong_cfg import (
  NAILONG_DEFAULT_MASS_KG,
  get_nailong_object_cfg,
)
from stella_reorientation.assets.objects.inhand_object.nailong_grasp_constants import (
  NAILONG_V4_OBJECT_INIT_STATE,
)
from stella_reorientation.tasks.tip_spin.config.gaia20_hand.env_cfgs import (
  gaia20_nailong_tip_spin_env_cfg,
)
from stella_reorientation.tasks.tip_spin.mdp.spin_state import get_tip_spin_state

# Bin edges on |spin| (rad/s). The first bin is "did not rotate"; the rest match
# the bands the +Z study used so the two are directly comparable.
_BINS = [0.0, 0.05, 0.20, 0.35, 0.50, 0.80, 1.20, 99.0]


def _build(
  axis: str,
  num_envs: int,
  device: str,
  episode_s: float,
  reset_spin: bool = True,
  size_scale: float | None = None,
  cage_margin: float | None = None,
  wrist_delta_deg: float | None = None,
  grasp_file: str | None = None,
):
  cfg = gaia20_nailong_tip_spin_env_cfg(
    num_envs=num_envs, spin_axis=axis, grasp_file=grasp_file
  )
  cfg.episode_length_s = episode_s
  _apply_scale(cfg, size_scale)
  _apply_cage_margin(cfg, cage_margin)
  _apply_wrist(cfg, wrist_delta_deg)
  if not reset_spin:
    # Control condition. The reset spins the object by a uniform random angle
    # about the TARGET axis, so switching axis also switches the start-pose
    # distribution. Disabling it isolates "is this axis harder to spin" from
    # "does this axis start the object somewhere the grasp does not fit".
    ev = cfg.events["reset_hand_and_object_coupled"]
    ev.params["spin_range"] = (0.0, 0.0)
  return ManagerBasedRlEnv(cfg=cfg, device=device)


def _apply_scale(cfg, size_scale: float | None) -> None:
  """Override the object's size without touching the grasp joint angles.

  Mass is held at the authored value rather than scaled geometrically, matching
  the task's own convention (``nailong_cfg``): a 2.15x object scaled by volume
  would be ~10x heavier, which changes the problem far more than the size does.

  The init_state must be re-applied because replacing the entity cfg drops it,
  and the coupled reset derives the carry transform from it.
  """
  if size_scale is None:
    return
  obj = get_nailong_object_cfg(mass_kg=NAILONG_DEFAULT_MASS_KG, size_scale=size_scale)
  obj.init_state = NAILONG_V4_OBJECT_INIT_STATE
  cfg.scene.entities["object"] = obj


def _apply_cage_margin(cfg, margin: float | None) -> None:
  """Override the cage AABB margin.

  The cage compares the object's body ORIGIN against a box built from the hand's
  body origins, which excludes the fingertip geometry the object actually rests
  on -- 0.03 rather than reorient's 0.01 already exists to compensate. Sweeping it
  is the direct test of whether a low-survival phase is the grasp failing or the
  box firing on an object that is still held.
  """
  if margin is None:
    return
  cfg.rewards["cage_escape"].params["margin"] = margin


def _apply_wrist(cfg, delta_deg: float | None) -> None:
  """Pin the wrist to nominal(-60 deg) + delta instead of randomizing it.

  Wrist pitch is the knob that changes the GRAVITY direction in the palm frame,
  which is the mechanism behind "the grasp does not fit here". If a phase wall is
  gravity pulling the object out of a pose the fingers only weakly enclose, the
  wall should move with wrist angle; if it is pure finger/object geometry, it
  should not. Pinning rather than randomizing is what makes the comparison clean.
  """
  if delta_deg is None:
    return
  d = math.radians(delta_deg)
  cfg.events["reset_hand_and_object_coupled"].params["pitch_range"] = (d, d)


def _termination_counts(env) -> dict[str, int]:
  out = {}
  for name in env.termination_manager.active_terms:
    term = env.termination_manager.get_term(name)
    out[name] = int(term.sum().item())
  return out


def _rollout(env, steps: int, gait: str, seed: int, action_scale_frac: float = 1.0):
  """Roll out with a fixed open-loop action law; return per-env summary tensors.

  ``gait='zero'`` emits nothing. ``gait='sine'`` gives each env its own random
  per-joint sinusoid (random amplitude, frequency and phase), i.e. a crude
  open-loop gait rather than white noise.
  """
  torch.manual_seed(seed)
  n, dim = env.num_envs, env.action_manager.total_action_dim
  dev = env.device

  amp = torch.rand(n, dim, device=dev) * action_scale_frac
  freq = 0.5 + torch.rand(n, dim, device=dev) * 3.0  # 0.5-3.5 Hz
  phase = torch.rand(n, dim, device=dev) * 2.0 * math.pi

  env.reset()
  spin_sum = torch.zeros(n, device=dev)
  spin_cnt = torch.zeros(n, device=dev)
  # Vector sum vs scalar sum of the SAME finite-difference omega. This is the
  # metric that exposed the trained +X policy as incoherent shaking, applied here
  # BEFORE training: it asks whether random exploration ever stumbles on directed
  # rotation about the commanded axis, which is the signal PPO has to bootstrap
  # from. Motion that cancels out is invisible to mean |spin| but not to this.
  omega_vec_sum = torch.zeros(n, 3, device=dev)
  omega_abs_sum = torch.zeros(n, device=dev)
  tilt_sum = torch.zeros(n, device=dev)
  tips_sum = torch.zeros(n, device=dev)
  alive = torch.ones(n, device=dev, dtype=torch.bool)
  life = torch.zeros(n, device=dev)
  term_counts: dict[str, int] = {}

  tip = env.scene["tip_object_contact"]
  obj = env.scene["object"]
  palm_ids, _ = env.scene["robot"].find_bodies((".*_palm_link",))
  pid = int(palm_ids[0])

  def _offset_in_palm():
    """Object position in the PALM frame -- the exact quantity the cage tests.

    ``cage.py`` compares the object's BODY ORIGIN against an AABB built from the
    hand's body origins, so pure rotation cannot trigger it: the origin has to
    actually translate. Measuring the full offset VECTOR (not its norm, which is
    blind to lateral drift at constant radius) is therefore what separates the two
    stories -- "the grasp failed and the object fell out" versus "the object
    barely moved and the AABB fired anyway", the latter being a known behaviour of
    this cage since it excludes the fingertip geometry the object rests on.
    """
    robot = env.scene["robot"]
    palm_p = robot.data.body_link_pose_w[:, pid, :3]
    palm_q = robot.data.body_link_pose_w[:, pid, 3:7]
    return quat_apply_inverse(palm_q, obj.data.root_link_pos_w - palm_p)

  d0 = _offset_in_palm()
  off_at_end = d0.clone()
  for i in range(steps):
    if gait == "zero":
      act = torch.zeros(n, dim, device=dev)
    else:
      t = i * env.step_dt
      act = amp * torch.sin(2.0 * math.pi * freq * t + phase)
    _, _, terminated, truncated, _ = env.step(act)

    st = get_tip_spin_state(env)
    # Accumulate only while an env is still on its FIRST episode: after an
    # auto-reset the same slot is a different trial and would pollute the bin.
    spin_sum += torch.where(alive, st.spin_rate, torch.zeros_like(st.spin_rate))
    spin_cnt += alive.float()
    om = st.omega_fd
    omega_vec_sum += torch.where(alive.unsqueeze(-1), om, torch.zeros_like(om))
    omega_abs_sum += torch.where(
      alive, om.norm(dim=-1), torch.zeros_like(omega_abs_sum)
    )
    tilt_sum += torch.where(
      alive, torch.acos(st.cos_tilt.clamp(-1, 1)), torch.zeros_like(st.cos_tilt)
    )
    if tip.data.found is not None:
      tips_sum += torch.where(
        alive,
        (tip.data.found > 0).float().sum(dim=-1),
        torch.zeros(n, device=dev),
      )
    life += alive.float()

    # Freeze the displacement reading at the moment each env first ends.
    cur = _offset_in_palm()
    off_at_end = torch.where(alive.unsqueeze(-1), cur, off_at_end)

    done = terminated | truncated
    for k, v in _termination_counts(env).items():
      term_counts[k] = term_counts.get(k, 0) + v
    alive = alive & ~done

  cnt = spin_cnt.clamp_min(1.0)
  return {
    "spin": spin_sum / cnt,
    # Fraction of ALL angular motion that became net rotation about the target.
    # 1.0 = every bit of motion advanced the task; 0.0 = pure shaking.
    "useful_frac": spin_sum.abs() / omega_abs_sum.clamp_min(1e-6),
    # Is the motion directed at all, regardless of which axis?
    "directed_frac": omega_vec_sum.norm(dim=-1) / omega_abs_sum.clamp_min(1e-6),
    "tilt_deg": torch.rad2deg(tilt_sum / cnt),
    "tips": tips_sum / cnt,
    "life": life,
    "displacement": (off_at_end - d0).norm(dim=-1),
    "terms": term_counts,
  }


def phase_sweep(
  axis,
  num_envs,
  device,
  episode_s,
  steps,
  n_phases,
  seed,
  size_scale=None,
  cage_margin=None,
  wrist_delta_deg=None,
  grasp_file=None,
):
  """Zero-action survival as a function of WHERE in the revolution the object starts.

  The single most diagnostic measurement for a candidate axis, and the reason it
  exists: the reset spins the object by a uniform random angle about the target
  axis, so switching axis silently switches the start-pose distribution too. That
  confounds "is this axis hard to spin" with "does the calibrated finger pose fit
  the object at this phase".

  Sweeping the phase separates them, and the result is directly meaningful for the
  task rather than only for the reset: a SUSTAINED spin has to carry the object
  through every phase. A phase the nominal grasp cannot hold is a phase the policy
  must actively re-grip through, and a contiguous band of them is a wall the
  rotation has to climb once per revolution.

  Zero action is the point -- it measures the GRASP, not a policy. A policy can
  move its fingers and do better; this is the floor.
  """
  cfg = gaia20_nailong_tip_spin_env_cfg(
    num_envs=num_envs, spin_axis=axis, grasp_file=grasp_file
  )
  cfg.episode_length_s = episode_s
  _apply_scale(cfg, size_scale)
  _apply_cage_margin(cfg, cage_margin)
  _apply_wrist(cfg, wrist_delta_deg)
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  ev = env.event_manager.get_term_cfg("reset_hand_and_object_coupled")
  rows = []
  for k in range(n_phases):
    lo = 2.0 * math.pi * k / n_phases - math.pi
    hi = 2.0 * math.pi * (k + 1) / n_phases - math.pi
    ev.params["spin_range"] = (lo, hi)
    res = _rollout(env, steps, "zero", seed + k)
    rows.append(
      {
        "deg_lo": math.degrees(lo),
        "deg_hi": math.degrees(hi),
        "survived": float((res["life"] >= steps - 1).float().mean()),
        "life": float(res["life"].mean()),
        "tips": float(res["tips"].mean()),
        "tilt": float(res["tilt_deg"].mean()),
        "disp_mm": float(res["displacement"].mean() * 1000.0),
        "disp_mm_dropped": (
          float(res["displacement"][res["life"] < steps - 1].mean() * 1000.0)
          if bool((res["life"] < steps - 1).any())
          else 0.0
        ),
      }
    )
  env.close()
  return rows


def _summarize_bins(res, steps: int) -> list[dict]:
  s = res["spin"].abs()
  rows = []
  for lo, hi in zip(_BINS[:-1], _BINS[1:], strict=True):
    m = (s >= lo) & (s < hi)
    k = int(m.sum().item())
    if k == 0:
      continue
    rows.append(
      {
        "lo": lo,
        "hi": hi,
        "n": k,
        "frac": k / s.numel(),
        "tips": float(res["tips"][m].mean()),
        "life": float(res["life"][m].mean()),
        "survived": float((res["life"][m] >= steps - 1).float().mean()),
        "tilt": float(res["tilt_deg"][m].mean()),
      }
    )
  return rows


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--axes", nargs="+", default=["+Z", "+X", "+Y"])
  p.add_argument("--num-envs", type=int, default=1024)
  p.add_argument("--steps", type=int, default=100)
  p.add_argument("--episode-length-s", type=float, default=5.0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument(
    "--no-reset-spin",
    action="store_true",
    help="disable the reset's random spin about the target axis (control)",
  )
  p.add_argument(
    "--phase-sweep",
    type=int,
    default=0,
    help="N phase bins: zero-action survival vs start angle about the axis",
  )
  p.add_argument(
    "--size-scale",
    type=float,
    default=None,
    help="override object size (v4 grasp was tuned at 2.15)",
  )
  p.add_argument(
    "--cage-margin",
    type=float,
    default=None,
    help="override cage AABB margin (task default 0.03)",
  )
  p.add_argument(
    "--wrist-delta-deg",
    type=float,
    default=None,
    help="pin wrist to nominal(-60) + this delta, in degrees",
  )
  p.add_argument(
    "--pose-file",
    type=Path,
    default=None,
    help="a pose_editor TASK SETUP block; overrides the built-in v4 grasp",
  )
  p.add_argument("--json-out", type=Path, default=None)
  args = p.parse_args()

  report: dict[str, dict] = {}
  for axis in args.axes:
    env = _build(
      axis,
      args.num_envs,
      args.device,
      args.episode_length_s,
      not args.no_reset_spin,
      args.size_scale,
      args.cage_margin,
      args.wrist_delta_deg,
      str(args.pose_file) if args.pose_file else None,
    )
    entry: dict = {}
    for gait in ("zero", "sine"):
      res = _rollout(env, args.steps, gait, args.seed)
      entry[gait] = {
        "mean_life": float(res["life"].mean()),
        "median_life": float(res["life"].median()),
        "survived_frac": float((res["life"] >= args.steps - 1).float().mean()),
        "mean_abs_spin": float(res["spin"].abs().mean()),
        "p95_abs_spin": float(res["spin"].abs().quantile(0.95)),
        "max_abs_spin": float(res["spin"].abs().max()),
        "mean_tips": float(res["tips"].mean()),
        "mean_tilt_deg": float(res["tilt_deg"].mean()),
        "useful_frac_mean": float(res["useful_frac"].mean()),
        # PPO only needs SOME envs to stumble on the behaviour, so the tail
        # matters more than the mean: a policy bootstraps from the best rollouts
        # in the batch, not the average one.
        "useful_frac_p90": float(res["useful_frac"].quantile(0.9)),
        "useful_frac_p99": float(res["useful_frac"].quantile(0.99)),
        "directed_frac_mean": float(res["directed_frac"].mean()),
        "terminations": res["terms"],
        "bins": _summarize_bins(res, args.steps) if gait == "sine" else [],
      }
    report[axis] = entry
    env.close()

  print()
  print("=" * 78)
  print(f"AXIS FEASIBILITY  ({args.num_envs} envs, {args.steps} steps, fingers FREE)")
  print("=" * 78)
  for gait, label in (("zero", "ZERO ACTION"), ("sine", "OPEN-LOOP SINE GAITS")):
    print()
    print(f"  {label}")
    hdr = (
      f"  {'axis':>5} {'mean life':>10} {'survived':>9} {'|spin| mean':>12}"
      f" {'p95':>7} {'max':>7} {'tips':>6} {'tilt':>7}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for axis in args.axes:
      e = report[axis][gait]
      print(
        f"  {axis:>5} {e['mean_life']:>10.1f} {e['survived_frac'] * 100:>8.1f}%"
        f" {e['mean_abs_spin']:>12.3f} {e['p95_abs_spin']:>7.3f}"
        f" {e['max_abs_spin']:>7.3f} {e['mean_tips']:>6.2f}"
        f" {e['mean_tilt_deg']:>6.1f}d"
      )
    for axis in args.axes:
      t = report[axis][gait]["terminations"]
      tot = max(sum(t.values()), 1)
      share = ", ".join(f"{k} {100 * v / tot:.0f}%" for k, v in sorted(t.items()))
      print(f"    {axis} terminations: {share}")

  print()
  print("  EXPLORATION SIGNAL -- can a random gait rotate about the commanded axis?")
  print("  useful = net rotation about the target / total angular motion.")
  print("  The p99 column is the one that matters: PPO bootstraps from the best")
  print("  rollouts in a batch, not the average. Low p99 = nothing to learn from.")
  hdr3 = f"  {'axis':>5} {'useful mean':>12} {'p90':>8} {'p99':>8} {'directed':>9}"
  print(hdr3)
  print("  " + "-" * (len(hdr3) - 2))
  for axis in args.axes:
    e = report[axis]["sine"]
    print(
      f"  {axis:>5} {e['useful_frac_mean']:>12.3f} {e['useful_frac_p90']:>8.3f}"
      f" {e['useful_frac_p99']:>8.3f} {e['directed_frac_mean']:>9.3f}"
    )

  print()
  print("  OPEN-LOOP BINS -- what rotation costs in stability")
  for axis in args.axes:
    print(f"    {axis}:")
    print(
      f"      {'|spin| band':>16} {'share':>7} {'tips':>6} {'life':>7} {'survive':>8}"
      f" {'tilt':>6}"
    )
    for b in report[axis]["sine"]["bins"]:
      band = f"{b['lo']:.2f}-{b['hi']:.2f}" if b["hi"] < 90 else f"{b['lo']:.2f}+"
      print(
        f"      {band:>16} {b['frac'] * 100:>6.1f}% {b['tips']:>6.2f}"
        f" {b['life']:>7.1f} {b['survived'] * 100:>7.1f}% {b['tilt']:>5.1f}d"
      )

  if args.phase_sweep:
    print()
    print("  ZERO-ACTION SURVIVAL vs START PHASE about the target axis")
    print("  (a phase the nominal grasp cannot hold is one a revolution must")
    print("   actively re-grip through; zero action measures the GRASP, not a policy)")
    for axis in args.axes:
      rows = phase_sweep(
        axis,
        args.num_envs,
        args.device,
        args.episode_length_s,
        args.steps,
        args.phase_sweep,
        args.seed,
        args.size_scale,
        args.cage_margin,
        args.wrist_delta_deg,
        str(args.pose_file) if args.pose_file else None,
      )
      report.setdefault(axis, {})["phase_sweep"] = rows
      worst = min(r["survived"] for r in rows)
      bad = sum(1 for r in rows if r["survived"] < 0.5)
      print(
        f"    {axis}:  worst-phase survival {worst * 100:.0f}%,"
        f"  {bad}/{len(rows)} phases below 50%"
      )
      print(
        f"      {'start deg':>14} {'survive':>8} {'life':>7} {'tips':>6} {'tilt':>6}"
      )
      for r in rows:
        bar = "#" * int(round(r["survived"] * 20))
        print(
          f"      {r['deg_lo']:>6.0f}..{r['deg_hi']:>5.0f} {r['survived'] * 100:>7.0f}%"
          f" {r['life']:>7.1f} {r['tips']:>6.2f} {r['tilt']:>5.1f}d"
          f" {r['disp_mm_dropped']:>9.1f}  {bar}"
        )

  if args.json_out:
    args.json_out.write_text(json.dumps(report, indent=2))
    print(f"\n  wrote {args.json_out}")
  print()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
