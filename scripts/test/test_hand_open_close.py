"""Standalone open-close cycle test for the current Gaia20 hand model.

Loads the shared Gaia20 robot configuration, alternates ctrl between fully-open and
fully-closed positions every 0.5 s (1 Hz cycle). Prints per-switch
position error so you can judge whether the actuators are fast enough
for the target "one open-close per second" spec.

Usage:
    pixi run python scripts/test/test_hand_open_close.py
"""

from __future__ import annotations

import time

import mujoco
import mujoco.viewer
import numpy as np

from stella_reorientation.assets.robots.gaiahand20_right import get_gaia20_hand_cfg

HALF_CYCLE_S = 0.5


def _build_model() -> mujoco.MjModel:
    return get_gaia20_hand_cfg().spec_fn().compile()


def _ctrl_limits(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    nu = model.nu
    ctrl_lo = np.array([model.actuator_ctrlrange[i][0] for i in range(nu)])
    ctrl_hi = np.array([model.actuator_ctrlrange[i][1] for i in range(nu)])
    return ctrl_lo, ctrl_hi


def _actuator_names(model: mujoco.MjModel) -> list[str]:
    return [model.actuator(i).name for i in range(model.nu)]


def main() -> None:
    print("Loading GaiaHand20 right-hand MJCF")
    model = _build_model()
    data = mujoco.MjData(model)

    dt = model.opt.timestep
    steps_per_half = int(HALF_CYCLE_S / dt)

    ctrl_open, ctrl_closed = _ctrl_limits(model)
    names = _actuator_names(model)

    print(f"\nTimestep: {dt:.4f} s")
    print(f"Steps per half-cycle: {steps_per_half}")
    print(f"Actuators ({model.nu}):")
    for i, n in enumerate(names):
        print(f"  [{i:2d}] {n:30s}  ctrl=[{ctrl_open[i]:+.4f}, {ctrl_closed[i]:+.4f}]")

    mujoco.mj_resetData(model, data)
    data.ctrl[:] = ctrl_open
    for _ in range(200):
        mujoco.mj_step(model, data)

    print(f"\n{'='*70}")
    print("Starting open-close cycle (press Ctrl-C or close viewer to stop)")
    print(f"Target: 1 full cycle per second ({HALF_CYCLE_S}s open + {HALF_CYCLE_S}s close)")
    print(f"{'='*70}\n")

    cycle = 0
    closing = True

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            target = ctrl_closed if closing else ctrl_open
            data.ctrl[:] = target

            t_start = time.monotonic()
            for step in range(steps_per_half):
                mujoco.mj_step(model, data)
                viewer.sync()

                elapsed_real = time.monotonic() - t_start
                elapsed_sim = (step + 1) * dt
                sleep_time = elapsed_sim - elapsed_real
                if sleep_time > 0:
                    time.sleep(sleep_time)

            qpos_actual = np.array([data.qpos[model.actuator(i).trnid[0]] for i in range(model.nu)])
            error = np.abs(qpos_actual - target)
            max_err_idx = np.argmax(error)

            phase = "CLOSE" if closing else " OPEN"
            print(
                f"Cycle {cycle:3d} [{phase}]  "
                f"mean_err={np.mean(error):.4f} rad  "
                f"max_err={error[max_err_idx]:.4f} rad @ {names[max_err_idx]}  "
                f"sim_time={data.time:.1f}s"
            )

            closing = not closing
            if not closing:
                cycle += 1


if __name__ == "__main__":
    main()
