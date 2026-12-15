# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Simulation twin of ``deploy/reorient/tools/dump_hand_tracking.py``.

Applies the same joint-space step to the SIMULATED Gaia20 right hand and reports
the same per-joint tracking metrics (peak |vel|, steady-state error, 63% time,
settle time, and the metric-B LPF-tau scan) so the simulation's action-response
delay can be tuned to match the real hand.

The real hand's ``smooth_level`` position-LPF and the simulation's ``ema_alpha``
EMA are the SAME kind of first-order low-pass. Alignment rule (control dt from
``--physics-dt * --decimation``):

    tau(s) = -dt / ln(1 - ema_alpha)          ema_alpha = 1 - exp(-dt / tau)

With the default 20 Hz control loop (dt = 0.05 s):

    ema_alpha 0.50 -> tau 0.072 s   (matches real fast group  ~0.08 s)
    ema_alpha 0.32 -> tau 0.130 s   (matches real mid group  ~0.13 s)
    ema_alpha 0.22 -> tau 0.201 s   (matches real slow group ~0.20 s)

The step chain mirrored here is: target qpos -> EMA (emulating the firmware
position LPF) -> MuJoCo position actuator PD (the XML kp/kv, emulating the motor
closed loop). So the per-joint ``B_tau`` below is comparable to the real hand's
``B_tau`` from ``dump_hand_tracking.py``.

Usage:
  ./.pixi/envs/deploy/bin/python scripts/tools/dump_hand_tracking_sim.py \
      --step-amp 0.2 --ema-alpha 0.5 --lpf-tau 0.03,0.05,0.08,0.12,0.15,0.2
"""
from __future__ import annotations

import argparse

import mujoco
import numpy as np

from stella_reorientation.assets.robots.gaiahand20_right.gaiahand20_right_cfg import (
  _get_spec,
  _resolve_gaia20_hand_xml,
)

_JOINT_LABELS = (
  "thumb_j1", "thumb_j2", "thumb_j3", "thumb_j4",
  "index_j1", "index_j2", "index_j3",
  "middle_j1", "middle_j2", "middle_j3",
  "ring_j1", "ring_j2", "ring_j3",
  "little_j1", "little_j2", "little_j3",
)

# qpos indices of the 16 ACTIVE joints, in _JOINT_LABELS order. The MJCF has 20
# hinge joints (thumb x4, then index/middle/ring/little x4); the non-thumb
# ``*_joint_4`` are passive (equality/tendon-coupled to joint_3) and skipped.
_ACTIVE_QPOS = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18])

# Actuator ctrl indices, already in _JOINT_LABELS order (thumb j1..j4, then the
# four fingers' j1..j3). Each is a <position> actuator whose ctrl is the target
# joint angle in rad.
_ACTUATOR_CTRL = np.arange(16)

# Per-joint (lo, hi) position limits in rad, straight from
# gaiahand20_right_tendon.xml `<joint range=...>` (j2/j3 lower bounds are 0.0 so
# the fingers can fully straighten).
_JOINT_RANGES = np.array([
  (-0.5236, 0.5236),   # thumb_j1
  (-0.5236, 1.2217),   # thumb_j2
  (0.0,     1.5708),   # thumb_j3
  (0.0,     1.5708),   # thumb_j4
  (-0.6981, 0.3491),   # index_j1
  (0.0,     1.5708),   # index_j2
  (0.0,     1.5708),   # index_j3
  (-0.5236, 0.5236),   # middle_j1
  (0.0,     1.5708),   # middle_j2
  (0.0,     1.5708),   # middle_j3
  (-0.3491, 0.6109),   # ring_j1
  (0.0,     1.5708),   # ring_j2
  (0.0,     1.5708),   # ring_j3
  (0.0,     0.6981),   # little_j1
  (0.0,     1.5708),   # little_j2
  (0.0,     1.5708),   # little_j3
], dtype=np.float64)


def _first_order_ref(t, x0, amp, tau):
  """Reconstructed first-order-LPF reference for a step at t=0."""
  return x0 + amp * (1.0 - np.exp(-t / tau))


def _parse_lpf_taus(s):
  return [float(x) for x in s.split(",") if x.strip()]


def _tau63(t, x, x0, amp):
  """Time to 63.2% of the step = first-order time-constant proxy (s)."""
  if amp == 0:
    return 0.0
  idx = np.where((x - x0) >= 0.632 * amp)[0]
  return float(t[idx[0]]) if idx.size else None


def _settle_time(t, err_abs, eps):
  """First time after which |err| stays <= eps (s); None if never settles."""
  idx = np.where(err_abs > eps)[0]
  if idx.size == 0:
    return float(t[0])
  return float(t[idx[-1] + 1]) if idx[-1] + 1 < t.size else None


def _metric_b(tj, x, x0, amp, taus):
  """Scan first-order-LPF taus over one recorded step trace.

  Returns (best_tau, best_ss, best_maxerr): the tau whose reconstructed
  reference minimizes max |err|, plus the steady-state err at that tau.
  """
  if not taus or tj.size < 2 or amp == 0:
    return None, None, None
  tail = max(1, int(0.3 * tj.size))
  best_tau, best_max, best_ss = None, float("inf"), None
  for tau in taus:
    e = np.abs(_first_order_ref(tj, x0, amp, tau) - x)
    if not np.isfinite(e).any():
      continue
    mx = float(np.nanmax(e))
    if mx < best_max:
      best_max, best_tau = mx, tau
      best_ss = float(np.nanmean(e[-tail:]))
  return best_tau, best_ss, best_max


def _fmt(v):
  return f"{v:.3f}" if v is not None else "-"


def _parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--step-amp", type=float, default=0.2,
                 help="Step amplitude per active joint in rad (default 0.2).")
  p.add_argument("--duration", type=float, default=3.0,
                 help="Seconds to record after the step.")
  p.add_argument("--eps", type=float, default=0.01,
                 help="Settling band in rad (default 0.01).")
  p.add_argument("--ema-alpha", type=float, default=0.5,
                 help="Simulation EMA smoothing factor (emulates the firmware "
                      "smooth_level LPF). Lower = slower. Default 0.5.")
  p.add_argument("--ema-alpha-per-joint", type=_parse_lpf_taus, default=None,
                 help="Optional 16-value per-joint EMA alpha (actuator order, "
                      "thumb_j1..little_j3). Overrides --ema-alpha.")
  p.add_argument("--lpf-tau", type=_parse_lpf_taus, default=None,
                 help="Comma-separated first-order LPF taus (s) for the metric-B "
                      "scan, e.g. '0.03,0.05,0.08,0.12,0.15,0.2'.")
  p.add_argument("--coupling", choices=["equality", "tendon"], default="equality",
                 help="joint_3 -> joint_4 coupling variant of the MJCF.")
  p.add_argument("--physics-dt", type=float, default=0.0025,
                 help="MuJoCo physics timestep (tip_spin PHYSICS_TIMESTEP).")
  p.add_argument("--decimation", type=int, default=20,
                 help="Physics steps per control step (tip_spin DECIMATION = 20 "
                      "-> 20 Hz EMA).")
  return p.parse_args()


def main() -> None:
  args = _parse_args()

  spec = _get_spec(_resolve_gaia20_hand_xml("right", args.coupling))
  model = spec.compile()
  model.opt.timestep = args.physics_dt
  data = mujoco.MjData(model)

  dt_ctrl = args.physics_dt * args.decimation
  base16 = np.clip(np.zeros(16, dtype=np.float64),
                   _JOINT_RANGES[:, 0], _JOINT_RANGES[:, 1])
  target16 = np.clip(base16 + args.step_amp,
                     _JOINT_RANGES[:, 0], _JOINT_RANGES[:, 1]).astype(float)

  # Initial pose = extended, and hold the PD target there so the step starts
  # from a settled state. Set active qpos directly, then forward resolves the
  # passive joint_4 couplings.
  data.qpos[_ACTIVE_QPOS] = base16
  data.ctrl[_ACTUATOR_CTRL] = base16
  mujoco.mj_forward(model, data)

  # Per-joint EMA factor vector. Default: broadcast the scalar ``--ema-alpha`` to
  # all 16 joints; ``--ema-alpha-per-joint`` overrides with one factor per joint
  # (actuator order). Mirrors ``JointPositionOffsetEMAAction`` scalar/list input.
  if args.ema_alpha_per_joint is not None:
    if len(args.ema_alpha_per_joint) != 16:
      raise SystemExit(
        f"--ema-alpha-per-joint needs 16 values, got {len(args.ema_alpha_per_joint)}"
      )
    ema_alpha_vec = np.asarray(args.ema_alpha_per_joint, dtype=np.float64)
  else:
    ema_alpha_vec = np.full(16, args.ema_alpha, dtype=np.float64)

  ema = base16.copy()  # EMA state; mirrors JointPositionOffsetEMAAction._prev_target
  n_ctrl = int(round(args.duration / dt_ctrl))
  t_rows = [0.0]
  q_rows = [data.qpos[_ACTIVE_QPOS].copy()]

  for _ in range(n_ctrl):
    ema = ema_alpha_vec * target16 + (1.0 - ema_alpha_vec) * ema
    data.ctrl[_ACTUATOR_CTRL] = ema
    for _ in range(args.decimation):
      mujoco.mj_step(model, data)
    t_rows.append((len(q_rows)) * dt_ctrl)
    q_rows.append(data.qpos[_ACTIVE_QPOS].copy())

  t = np.asarray(t_rows)
  qpos = np.asarray(q_rows)  # (n_ctrl+1, 16)
  if args.ema_alpha_per_joint is not None:
    ema_desc = "per-joint α=" + ",".join(f"{a:.3f}" for a in ema_alpha_vec)
  else:
    ema_desc = (f"ema_alpha={args.ema_alpha} -> "
                f"tau~{-dt_ctrl / np.log(1 - args.ema_alpha):.3f}s")
  print(f"[dump_hand_tracking_sim] coupling={args.coupling} "
        f"control_dt={dt_ctrl:.3f}s ({args.decimation}x{args.physics_dt}) "
        f"{ema_desc} step_amp={args.step_amp}")

  hdr_b = f" {'B_tau':>8} {'B_ssErr':>9}" if args.lpf_tau else ""
  print(f"\n{'joint':>10} {'max|v|':>8} {'ssErr_A':>8} {'tau63':>7} "
        f"{'settle_A':>8}" + hdr_b)
  print("-" * (44 + (18 if args.lpf_tau else 0)))

  for j in range(16):
    x = qpos[:, j]
    err = np.abs(target16[j] - x)
    ss = float(np.mean(err[-max(1, int(0.3 * x.size)):]))
    vel_fd = np.gradient(x, t)
    peak_v = float(np.max(np.abs(vel_fd)))
    tau63 = _tau63(t, x, base16[j], target16[j] - base16[j])
    settle = _settle_time(t, err, args.eps)

    line = (f"{_JOINT_LABELS[j]:>10} {peak_v:8.3f} {ss:8.4f} {_fmt(tau63):>7} "
            f"{_fmt(settle):>8}")
    if args.lpf_tau:
      b_tau, b_ss, _ = _metric_b(t, x, base16[j], target16[j] - base16[j],
                                 args.lpf_tau)
      line += f" {_fmt(b_tau):>8} {_fmt(b_ss):>9}"
    print(line)

  print(f"\n(control dt {dt_ctrl:.3f}s; to match the real hand's B_tau, tune "
        f"--ema-alpha. 0.5~tau0.072 / 0.32~tau0.130 / 0.22~tau0.201)")


if __name__ == "__main__":
  main()