# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Diagnose the real Gaia20 hand's step-response tracking & peak joint speed.

Drives a single joint-space step (home -> home + ``step_amp`` on all 16 active
joints), then records (timestamp, actual position, actual velocity) from the
motor telemetry via ``get_all_joints_pos_vel`` (position + velocity same
source, consistent timestamps), and reports per joint:

  - peak |velocity|  (rad/s)
  - tracking metric A:  error vs the *raw commanded* target (includes the
                        firmware position-LPF lag from ``smooth_level``)
  - tracking metric B:  error vs a *reconstructed* first-order-LPF reference
                        (``--lpf-tau``, comma-separated to scan), to strip the
                        smoothing and expose the motor's own closed-loop lag.
                        The tau with the smallest residual is the firmware LPF's
                        effective time constant. Skipped if ``--lpf-tau`` is not
                        given.

Metrics per joint: peak velocity, max |error|, steady-state error, 10-90% rise
time, 63% time (first-order time-constant proxy), settle time to within
``--eps`` of the target, and -- in ``--single-joint`` mode -- the command->motion
dead time (the first detectable movement, stamped against the command clock and
thresholded at 3x the baseline encoder scatter; this is the transport + board
latency, free of the firmware LPF / ``command_speed`` slew).

Usage:
  ./.pixi/envs/deploy/bin/python deploy/reorient/tools/dump_hand_tracking.py \
      --port /dev/ttyACM0 --smooth-level 3 --step-amp 0.4 \
      --lpf-tau 0.05 --eps 0.01 --duration 2.0
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

# Allow ``deploy.reorient.*`` imports when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deploy.reorient.lib.hand_driver import (
    Gaia20HandDriver,
    _gaia20_active16_from_qpos20,
)

_JOINT_LABELS = (
    "thumb_j1", "thumb_j2", "thumb_j3", "thumb_j4",
    "index_j1", "index_j2", "index_j3",
    "middle_j1", "middle_j2", "middle_j3",
    "ring_j1", "ring_j2", "ring_j3",
    "little_j1", "little_j2", "little_j3",
)

# Per-joint (lo, hi) position limits, in rad, straight from
# src/.../gaiahand20_right/mjcf/gaiahand20_right_tendon.xml `<joint range=...>`.
# Same order as _JOINT_LABELS (the 16 active joints; j4 of non-thumb fingers is
# a passive equality joint and is not commanded).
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


class _Tee:
    """Duplicate writes to several streams (console + report file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
            except Exception:
                pass

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default="/dev/ttyACM0", help="Gaia20 serial port")
    p.add_argument("--use-slcan", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--smooth-level", type=int, default=3,
                   help="Firmware position LPF level 0-5 (default 3).")
    p.add_argument("--command-speed", type=float, default=1.0,
                   help="SDK move_joints_pos speed factor 0-1 (default 1.0).")
    p.add_argument("--step-amp", type=float, default=0.4,
                   help="Step amplitude per active joint in rad (default 0.4).")
    p.add_argument("--duration", type=float, default=2.0,
                   help="Seconds to record after the step (default 2.0).")
    p.add_argument("--eps", type=float, default=0.01,
                   help="Settling band in rad (default 0.01).")
    p.add_argument("--telemetry-timeout", type=float, default=0.30,
                   help="Broadcast telemetry total timeout in s (default 0.30). "
                        "The board forwards motor replies ~sequentially at ~50/s, "
                        "so a full 16-joint read needs ~0.3s; lower values drop "
                        "joints to NaN.")
    p.add_argument("--single-joint", type=str, default=None,
                   help="Fast single-axis poll mode: measure ONE joint at a time "
                        "with a sync per-joint read (tens of Hz, catches the true "
                        "velocity peak). Value is a joint name (e.g. index_j2), "
                        "a 0-15 index, or 'all' to sweep all 16 in sequence.")
    p.add_argument("--single-timeout", type=float, default=0.04,
                   help="Per single-axis sync read timeout in s (default 0.04).")
    p.add_argument("--init-pose", type=str, default="extended",
                   choices=["extended", "training"],
                   help="Initial pose before the step. 'extended' = fingers straight "
                        "(each joint at its extension limit, j1 roots at 0); "
                        "'training' = the Gaia20 reorient training home pose "
                        "(default: extended).")
    p.add_argument("--lpf-tau", type=_parse_lpf_taus, default=None,
                   help="Comma-separated first-order LPF time constants (s) for "
                        "metric B, e.g. '0.02,0.05,0.1,0.2'. Each tau reconstructs "
                        "the smoothed command reference to strip firmware lag; the "
                        "tau with the smallest residual is the firmware LPF's "
                        "effective time constant. Omit to skip metric B.")
    p.add_argument("--out", type=str, default=None,
                   help="Optional .npz path to dump raw traces.")
    p.add_argument("--report", type=str, default=None,
                   help="Write the whole diagnostic report to this file. "
                        "Default: <repo>/cache/dump_hand_tracking/dump_hand_tracking_<timestamp>.txt")
    return p.parse_args()


def _read_telemetry(instance, joints, total_timeout):
    """One broadcast read -> (pos16, vel16), NaN where a motor did not answer."""
    telem = instance.get_all_joints_pos_vel(
        sync=False, use_broadcast=True,
        timeout_per_motor=0.03, total_timeout=total_timeout,
    )
    pos = np.full(16, np.nan, dtype=np.float64)
    vel = np.full(16, np.nan, dtype=np.float64)
    for i, fj in enumerate(joints):
        row = telem.get(fj) or {}
        if row.get("pos_rad") is not None:
            pos[i] = float(row["pos_rad"])
        if row.get("vel_rad_s") is not None:
            vel[i] = float(row["vel_rad_s"])
    return pos, vel


def _read_single_joint(instance, finger_joint, timeout):
    """One fast sync single-axis read -> (pos, vel); (nan, nan) on miss."""
    finger, joint = finger_joint
    try:
        row = instance.get_joints_pos_vel(finger, joint, timeout=timeout)
    except Exception:
        return float("nan"), float("nan")
    if not row:
        return float("nan"), float("nan")
    p = row.get("pos_rad")
    v = row.get("vel_rad_s")
    return (
        float(p) if p is not None else float("nan"),
        float(v) if v is not None else float("nan"),
    )


def _scan_single_joint(instance, finger_joint, duration, read_timeout, t_cmd=None):
    """Tight single-axis poll of one (finger,joint) for `duration` s.

    When ``t_cmd`` is given (the command timestamp, stamped just before
    ``write_target``), the returned time base is relative to it so the first
    detectable movement is a dead-time measurement on the command's own clock.
    Otherwise it is relative to the first read.
    """
    t_rows, pos_rows, vel_rows = [], [], []
    t0 = t_cmd if t_cmd is not None else time.monotonic()
    while time.monotonic() - t0 < duration:
        p, v = _read_single_joint(instance, finger_joint, read_timeout)
        t_rows.append(time.monotonic() - t0)
        pos_rows.append(p)
        vel_rows.append(v)
    return (
        np.asarray(t_rows, dtype=np.float64),
        np.asarray(pos_rows, dtype=np.float64),
        np.asarray(vel_rows, dtype=np.float64),
    )


def _run_single_mode(drv, inst, joints, args, base16):
    """Measure one joint at a time: initial pose -> step -> fast poll -> return."""
    base16 = np.asarray(base16, dtype=np.float64).copy()

    if args.single_joint == "all":
        idxs = list(range(16))
    elif args.single_joint in _JOINT_LABELS:
        idxs = [_JOINT_LABELS.index(args.single_joint)]
    else:
        try:
            idxs = [int(args.single_joint)]
        except ValueError:
            print(f"ERROR: unknown joint {args.single_joint!r} "
                  f"(use a name, 0-15, or 'all')")
            sys.exit(1)

    print(f"\nSingle-joint fast poll (read timeout {args.single_timeout}s, "
          f"step-amp {args.step_amp} rad):")
    hdr_b = f" {'B_tau':>8} {'B_ssErr':>8}" if args.lpf_tau else ""
    print(f"{'joint':>11} {'pollHz':>7} {'pk|v|tele':>11} {'pk|v|fd':>10} "
          f"{'ssErr':>8} {'tau63':>7} {'dead':>7} {'settle':>7}" + hdr_b)
    print("-" * (86 + (17 if args.lpf_tau else 0)))

    for j in idxs:
        fj = joints[j]
        # return to the initial pose and let it settle before this joint's step
        drv.write_target(base16.astype(float))
        time.sleep(0.5)

        # baseline: a few fast reads of this joint
        xs = []
        for _ in range(5):
            p, _ = _read_single_joint(inst, fj, args.single_timeout)
            if np.isfinite(p):
                xs.append(p)
        x0 = float(np.mean(xs)) if xs else float(base16[j])
        lo, hi = _JOINT_RANGES[j]
        target = float(np.clip(x0 + args.step_amp, lo, hi))
        amp = target - x0

        # dead-time threshold: 3x the baseline encoder scatter, floored by 2%
        # of the step so a tiny step clipped at the range limit still reads.
        noise = float(np.std(xs)) if len(xs) > 1 else 0.0
        thresh = max(3.0 * noise, 0.02 * abs(amp), 1e-4)

        # step only this joint; the other 15 stay at the initial pose.
        # Stamp t_cmd *before* write_target so the polled trace shares the
        # command's own clock; the first crossing of `thresh` is then the
        # command->motion dead time (transport + board latency).
        full = base16.copy()
        full[j] = target
        t_cmd = time.monotonic()
        drv.write_target(full)

        t, pos, vel = _scan_single_joint(
            inst, fj, args.duration, args.single_timeout, t_cmd=t_cmd
        )
        n = t.size
        rate = n / (t[-1] if t[-1] > 0 else 1e-9)
        m = np.isfinite(pos)
        tj = t[m]
        x = pos[m]
        vtele = vel[m]
        nv = int(m.sum())
        if nv < 2:
            print(f"{_JOINT_LABELS[j]:>11}  (no valid samples)")
            continue

        err = np.abs(target - x)
        ss = float(np.nanmean(err[-max(1, int(0.3 * nv)):]))
        pk_tele = float(np.nanmax(np.abs(vtele))) if np.isfinite(vtele).any() else 0.0
        vel_fd = np.gradient(x, tj)
        pk_fd = float(np.nanmax(np.abs(vel_fd)))
        tau63 = _tau63(tj, x, x0, amp)
        settle = _settle_time(tj, err, args.eps)
        dead = _dead_time(tj, x, x0, amp, thresh)

        line = (f"{_JOINT_LABELS[j]:>11} {rate:7.1f} {pk_tele:11.3f} {pk_fd:10.3f} "
                f"{ss:8.4f} {_fmt(tau63):>7} {_fmt(dead):>7} {_fmt(settle):>7}")
        if args.lpf_tau:
            b_tau, b_ss, _ = _metric_b(tj, x, x0, amp, args.lpf_tau)
            line += f" {_fmt(b_tau):>8} {_fmt(b_ss):>9}"
        print(line)

    # restore the initial pose before exiting the context manager
    drv.write_target(base16.astype(float))


def _initial_active16(mode, drv):
    """(16,) initial pose before the step.

    'extended' = fingers straight: j1 roots at 0 and each j2/j3 at its extension
    limit (the MJCF lower bound, 0.0 rad = fully straight).
    'training' = the Gaia20 reorient training home pose.
    """
    if mode == "extended":
        return np.clip(np.zeros(16, dtype=np.float64),
                       _JOINT_RANGES[:, 0], _JOINT_RANGES[:, 1])
    return _gaia20_active16_from_qpos20(drv._home_qpos20).astype(np.float64)


def _dead_time(t, x, x0, amp, thresh):
    """Command->motion dead time (s): first |x - x0| crossing ``thresh``.

    ``t`` is relative to the command timestamp (``_scan_single_joint``), so the
    first sample past ``thresh`` is the transport + board latency, independent
    of the firmware LPF / ``command_speed`` slew. Returns 0.0 if ``amp`` is 0
    (joint pinned at its range limit) and None if the joint never moves.
    """
    if amp == 0:
        return 0.0
    idx = np.where(np.abs(x - x0) >= thresh)[0]
    return float(t[idx[0]]) if idx.size else None


def _rise_time(t, x, x0, amp):
    """10-90% rise time (s); None if the joint never gets there."""
    if amp == 0:
        return 0.0
    t10 = t[np.where((x - x0) >= 0.10 * amp)[0]]
    t90 = t[np.where((x - x0) >= 0.90 * amp)[0]]
    if t10.size and t90.size:
        return float(t90[0] - t10[0])
    return None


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


def _first_order_ref(t, x0, amp, tau):
    """Reconstructed first-order-LPF reference for a step at t=0."""
    return x0 + amp * (1.0 - np.exp(-t / tau))


def _parse_lpf_taus(s):
    """'0.02,0.05,0.1' -> [0.02, 0.05, 0.1]."""
    return [float(x) for x in s.split(",") if x.strip()]


def _metric_b(tj, x, x0, amp, taus):
    """Scan first-order-LPF taus over one recorded step trace.

    Returns (best_tau, best_ss, best_maxerr): the tau whose reconstructed
    reference minimizes max |err|, plus the steady-state err at that tau.
    (None, None, None) if the trace has no usable data / no motion.
    """
    if not taus or tj.size < 2 or amp == 0:
        return None, None, None
    tail = max(1, int(0.3 * tj.size))
    best_tau, best_max, best_ss = None, float("inf"), None
    for tau in taus:
        e = np.abs(_first_order_ref(tj, x0, amp, tau) - x)
        fin = np.isfinite(e)
        if not fin.any():
            continue
        mx = float(np.nanmax(e)) if fin.any() else float("nan")
        if mx < best_max:
            best_max, best_tau = mx, tau
            best_ss = float(np.nanmean(e[-tail:]))
    return best_tau, best_ss, best_max


def main() -> None:
    args = _parse_args()

    # Silence the hand SDK's per-read INFO logs (one line per telemetry command;
    # at ~56 Hz single-joint polling that's hundreds of lines a second).
    logging.getLogger("hand").setLevel(logging.WARNING)

    # Tee stdout into a report file so the results survive the SDK's stderr noise.
    if args.report:
        report_path = Path(args.report)
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        report_path = Path(__file__).resolve().parents[3] / "cache" / "dump_hand_tracking" / f"dump_hand_tracking_{ts}.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_fh = open(report_path, "w", buffering=1)  # line-buffered: survives Ctrl+C
    sys.stdout = _Tee(sys.stdout, report_fh)
    print(f"[dump_hand_tracking] report -> {report_path}")

    # Record the parameters for this run so the report is self-describing.
    print("[dump_hand_tracking] parameters:")
    for k, v in vars(args).items():
        print(f"  {k:>18} = {v}")

    with Gaia20HandDriver(
        port=args.port,
        use_slcan=args.use_slcan,
        smooth_level=args.smooth_level,
        command_speed=args.command_speed,
        encoder_mode="command",  # we read telemetry directly, not via read_encoders
    ) as drv:
        base16 = _initial_active16(args.init_pose, drv)
        drv.write_target(base16)
        # smooth_level ramps the command; wait for it to reach + settle.
        time.sleep(1.5)

        target16 = np.clip(base16 + args.step_amp,
                           _JOINT_RANGES[:, 0], _JOINT_RANGES[:, 1]).astype(float)

        inst = drv._hand._hand_instance
        joints = drv._active_finger_joints

        if args.single_joint:
            _run_single_mode(drv, inst, joints, args, base16)
            return

        # --- baseline: sample actual pose a few times before the step ---
        base_samples = []
        for _ in range(5):
            pos, _ = _read_telemetry(inst, joints, args.telemetry_timeout)
            base_samples.append(pos)
        x0 = np.nanmean(np.asarray(base_samples), axis=0)
        amp = target16 - x0  # per-joint actual commanded delta
        clipped = np.where(np.abs(target16 - (base16 + args.step_amp)) > 1e-9)[0]
        if clipped.size:
            print(f"[diag] clipped at joint limit: "
                  + ", ".join(_JOINT_LABELS[i] for i in clipped))
        print(f"[diag] baseline x0   = {np.array2string(x0, precision=3, max_line_width=200)}")
        print(f"[diag] step target   = {np.array2string(target16, precision=3, max_line_width=200)}")
        print(f"[diag] step amp/join = {np.array2string(amp, precision=3, max_line_width=200)}")

        # --- apply the step once, then record ---
        drv.write_target(target16)
        t0 = time.monotonic()
        t_rows, pos_rows, vel_rows = [], [], []
        while time.monotonic() - t0 < args.duration:
            pos, vel = _read_telemetry(inst, joints, args.telemetry_timeout)
            t_rows.append(time.monotonic() - t0)
            pos_rows.append(pos)
            vel_rows.append(vel)

        n = len(t_rows)
        rate = n / (t_rows[-1] if t_rows[-1] > 0 else 1e-9)
        t = np.asarray(t_rows)
        pos = np.asarray(pos_rows)  # (n, 16)
        vel = np.asarray(vel_rows)  # (n, 16)
        print(f"[diag] recorded {n} samples over {t_rows[-1]:.3f}s "
              f"-> effective sampling ~{rate:.1f} Hz")

        # velocity fallback: finite-difference position where telemetry vel is NaN.
        # (Gradient stays NaN where pos itself is NaN — those samples are unknown.)
        if not np.isfinite(vel).all():
            vel_fd = np.gradient(pos, t, axis=0)
            vel = np.where(np.isfinite(vel), vel, vel_fd)

        # Keep pos NaN where a motor did not answer; metrics use valid samples only.

    # ---- metrics ----
    print(
        f"\n{'joint':>10} {'cov':>4} {'max|v|':>8} {'maxErr_A':>9} {'ssErr_A':>8} "
        f"{'rise':>6} {'tau63':>6} {'settle_A':>8}"
    )
    print("-" * 88)

    summary = {}
    errA_peak_all, settleA_all, vel_peak_all = [], [], []
    b_traces = []  # (joint_index, tj, x, x0, amp) for the metric-B tau scan
    for j in range(16):
        # Drop samples where this joint did not answer (NaN), then compute on
        # the valid subset so missing telemetry can't fake motion or error.
        m = np.isfinite(pos[:, j])
        tj = t[m]
        x = pos[:, j][m]
        v = vel[:, j][m]
        nv = int(m.sum())
        if nv < 2:
            print(f"{_JOINT_LABELS[j]:>10}  no valid samples (telemetry missed this joint)")
            vel_peak_all.append(0.0)
            errA_peak_all.append(float("nan"))
            settleA_all.append(None)
            continue

        cov = nv / n
        err_a = target16[j] - x
        err_a_abs = np.abs(err_a)
        peak_v = float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 0.0
        max_err_a = float(np.nanmax(err_a_abs))
        # steady-state error: mean |err| over last 30% of the VALID record
        tail = max(1, int(0.3 * nv))
        ss_err_a = float(np.nanmean(err_a_abs[-tail:]))
        rise = _rise_time(tj, x, x0[j], amp[j])
        tau63 = _tau63(tj, x, x0[j], amp[j])
        settle_a = _settle_time(tj, err_a_abs, args.eps)

        line = (f"{_JOINT_LABELS[j]:>10} {cov:4.0%} {peak_v:8.2f} {max_err_a:9.4f} {ss_err_a:8.4f} "
                f"{_fmt(rise):>6} {_fmt(tau63):>6} {_fmt(settle_a):>8}")

        if args.lpf_tau:
            b_traces.append((j, tj, x, x0[j], amp[j]))

        print(line)
        vel_peak_all.append(peak_v)
        errA_peak_all.append(max_err_a)
        settleA_all.append(settle_a)

    # summary
    finite = [s for s in settleA_all if s is not None]
    if finite:
        i_fast = settleA_all.index(min(finite))
        i_slow = settleA_all.index(max(finite))
    else:
        i_fast = i_slow = int(np.argmax(errA_peak_all))
    i_vmax = int(np.argmax(vel_peak_all))
    print("-" * 80)
    print(f"Fastest joint   : {_JOINT_LABELS[i_fast]:>10}  settle {_fmt(settleA_all[i_fast])} s")
    print(f"Slowest joint   : {_JOINT_LABELS[i_slow]:>10}  settle {_fmt(settleA_all[i_slow])} s")
    print(f"Peak joint speed: {_JOINT_LABELS[i_vmax]:>10}  {vel_peak_all[i_vmax]:.2f} rad/s")

    # ---- metric B: scan tau over the SAME recorded trace (no extra hardware time) ----
    if args.lpf_tau and b_traces:
        print(f"\nMetric B: |err| vs reconstructed first-order-LPF reference (firmware lag stripped)")
        print(f"{'lpf_tau':>9} {'mean maxErr':>12} {'worst maxErr':>13} {'worst joint':>12} {'mean ssErr':>11}")
        print("-" * 63)
        best_tau, best_mean = None, float("inf")
        for tau in args.lpf_tau:
            maxes, sss = [], []
            worst, worst_lbl = -1.0, ""
            for j, tj, x, xx0, a in b_traces:
                e = np.abs(_first_order_ref(tj, xx0, a, tau) - x)
                if not np.isfinite(e).any():
                    continue
                mx = float(np.nanmax(e))
                tail = max(1, int(0.3 * e.size))
                sss.append(float(np.nanmean(e[-tail:])))
                maxes.append(mx)
                if mx > worst:
                    worst, worst_lbl = mx, _JOINT_LABELS[j]
            if not maxes:
                print(f"{tau:>9.3f}  (no valid data)")
                continue
            mean_mx = float(np.mean(maxes))
            if mean_mx < best_mean:
                best_mean, best_tau = mean_mx, tau
            print(f"{tau:>9.3f} {mean_mx:12.4f} {worst:12.4f} {worst_lbl:>12} {float(np.mean(sss)):11.4f}")
        if best_tau is not None:
            print(f"(smallest mean maxErr at lpf_tau={best_tau:.3f}s -> effective firmware LPF ~ {best_tau:.3f}s)")
        else:
            print("(metric B: no usable trace data — broadcast sampling too coarse; use --single-joint)")

    if args.out:
        np.savez(args.out, t=t, pos=pos, vel=vel, target=target16, x0=x0,
                 step_amp=amp, smooth_level=args.smooth_level,
                 lpf_tau=args.lpf_tau, eps=args.eps)
        print(f"[diag] raw traces -> {args.out}")


def _fmt(v):
    return f"{v:.3f}" if v is not None else "-"


if __name__ == "__main__":
    main()