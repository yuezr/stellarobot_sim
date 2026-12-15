# `gaia20_nailong_tip_z` — continuous in-hand spin

Gaia20 right hand spinning a custom "nailong" object continuously about the
object's own +Z axis. The policy is **blind**: it sees only joint encoders, so
deployment needs no camera, no AprilTag and no arm forward kinematics.

Companion document: [findings](gaia20-nailong-tip-z-findings.md) — what was tried,
what failed, and the measurement protocol. Read it before tuning anything.

---

## Result

Best checkpoint: seed 1 of the wide-DR run, shipped in
`releases/gaia20_nailong_tip_z/`.

| Condition | Hold rate | Spin rate |
|---|---|---|
| Wrist −90° / −75° / −60° | 99.8 / 100 / 99.9 % | 2.14–2.18 rad/s |
| Wrist −45° / −30° / −15° | 100 / 99.4 / 98.9 % | 2.16–2.19 |
| **Wrist 0° (upright)** | **97.4 %** | **2.12** |
| Object scale 2.00 / 2.15 / 2.30 | 99.5 / 99.7 / 100 % | 2.02–2.24 |
| Friction μ 1.0 / 1.6 / 2.2 | 99.6 / 99.8 / 99.6 % | 1.95–2.30 |

All 14 conditions hold ≥97.4 %. Sustained-gait ratio `last/peak` = 0.96, i.e. the
spin rate at the end of an episode is 96 % of its peak rather than decaying.
Roughly 3 fingertips stay in contact throughout and object tilt stays near 17°.

Wrist 0° is **outside** the trained span and the grasp is not even passively
stable there — the policy holds it by actively regrasping.

## Task design

**Observation (policy, 240-dim, blind).** 16 driven joint angles (with ±0.06 rad
noise), qpos error, previous action — each with 5 frames of history. Gaia20 has
20 joints but only 16 are readable on hardware; the four non-thumb `joint_4` are
MJCF equality polynomials of `joint_3`, so they are excluded to keep the
observation exactly what an encoder can produce.

**Observation (critic, privileged).** Adds true joint state, fingertip positions,
object pose/velocity in the palm frame, spin progress, contact summary and the
domain-randomization parameters. Training-only.

**Action.** 16 joint position targets, `action_scale = 0.70`, EMA-smoothed,
20 Hz (2.5 ms physics step × decimation 20).

Three design choices carry most of the weight:

**1. Spin is measured by finite differences, not `cvel`.** `root_link_ang_vel_w`
is the instantaneous angular velocity at the *last* physics substep, and rewards
are always evaluated at that same substep phase. That is phase-locked sampling: a
20 Hz limit cycle with the right phase shows a persistently positive sampled ω
while net rotation is zero. On a light object with soft contacts that is a
reachable exploit. Differencing the quaternion across the whole control step
measures net displacement and is immune.

**2. The spin axis is palm-fixed, not world-fixed and not object-fixed.** It is
resolved once from the two entities' default poses into the palm frame and held
there. A world-fixed axis is unobservable to a blind policy under wrist
randomization, turning the task into a POMDP for nothing. An axis re-read from
the object is worse: it is maximised by letting the object flop over and roll,
which is a reachable degenerate optimum. For the shipped grasp the palm-frame
axis is `(+0.95589, +0.17415, +0.23651)`.

**3. Holding rewards are gated on delivered rotation.** `axis_align`,
`object_held` and `pad_contact` are multiplied by the fraction of target spin
achieved, with a 0.3 floor. Without the gate, a grasp that holds the object by
construction makes them unconditional income and the policy learns to do nothing;
with a pure gate and no floor, zero spin is an absorbing state.

Physics step is **2.5 ms, not 10 ms**: at 10 ms the solver diverges to NaN within
15–100 control steps on this scene, and raising buffer sizes and solver iterations
only delays it. Control rate is held at 20 Hz by raising decimation.

## The grasp is the design

The largest single factor in this task is the initial grasp, not the reward. Two
measurements characterise a candidate, both under **zero action**:

- **Passive hold** — how long frozen joints keep the object.
- **Free fingers** — how many fingers can be retracted while the rest still hold.

| grasp | passive hold | free fingers | learned behaviour |
|---|---|---|---|
| v2 — 1.0× object, 4 fingers | 4.01 s | 0 | single stroke, `last/peak` 0.09 |
| **v4 — 2.15× object, 5 fingers** | >10 s | 4 | **sustained gait, 0.96** |

With no finger free to leave, the release-reposition-reengage cycle a gait
requires cannot exist. The v2 policy's mean episode (4.26 s) was already at its
grasp's 4.01 s ceiling. Check any new grasp with `check_grasp.py` before training.

The shipped grasp uses a **2.15× scaled** nailong (4.5 × 6.2 × 7.8 cm) at 30 g.
Mass is deliberately independent of scale: geometric scaling would make a 2.15×
object ~10× heavier, which changes the problem far more than the size does.

## Domain randomization

19 terms. Wrist pitch is the important one — it is what varies the gravity
direction in the palm frame, and therefore what a single model needs in order to
tolerate several mounting angles.

| Object | Range |
|---|---|
| Wrist pitch | **−90° … −15°** |
| Friction (sliding) | μ 0.96 – 2.24 |
| Mass | ×0.4 – 1.8 |
| COM offset | ±4 mm |
| Disturbance force | 0.05 – 0.15 m/s, curriculum-ramped |
| Initial spin phase / tilt / position | ±180° / 0–10° / ±2 mm |

| Hand | Range |
|---|---|
| PD gains | kp ×0.75–1.5, kd ×0.5–2.0 (log-uniform) |
| Joint damping / armature / frictionloss | ×0.3–3.0 / ×0.75–1.3 / ×0.5–2.0 |
| Link mass / inertia | ×0.4–1.5 |
| Finger friction | ×0.7–1.3 |
| Contact solref/solimp | palm+thumb and fingers randomized separately |
| Joint reset jitter | ±0.02 rad |

| Sensor | Range |
|---|---|
| Joint angle noise (per step) | ±0.06 rad |
| Encoder bias (persistent) | ±0.03 rad |

**Object size is not randomizable.** `dr.geom_size` raises `ValueError` on mesh
geoms and mesh vertices are shared across worlds, so scale is fixed per run.
Robustness to it is *measured* (2.00–2.30 all ≥99.5 %), not trained — which means
it is only evidenced at the tested points, unlike the trained axes.

## Reproducing

```bash
# 1500 iterations, ~4.3 h on one RTX 4090. Seed 1 is the shipped checkpoint.
pixi run python scripts/train/train_rsl_rl.py \
  --task gaia20_nailong_tip_z \
  env.scene.num_envs=4096 \
  agent.max_iterations=1500 \
  agent.logger=tensorboard \
  agent.seed=1
```

Seed-to-seed spread is **CV 5.6 %**, so a single run cannot resolve differences
below about 15.6 %. Compare configurations with 3 seeds, and prefer structural
changes with large effects over reward-weight tuning.

## Known limits

- **Real-hand deployment scripts now ship under `deploy/tip_spin/scripts/`.**
  `play_real_tip_spin.py` runs the blind spin loop; `home_tip_spin.py` homes to
  the v4 grasp. The play script resolves its task id from the checkpoint path
  (`infer_task`) and builds the deploy env from the sidecar, so a slow/HORA
  checkpoint gets the tendon hand and its own rate limits, not the fast +Z
  defaults. Verify a checkpoint with `--port mock` before touching hardware:
  `python deploy/tip_spin/scripts/play_real_tip_spin.py --ckpt PATH --port mock
  --no-grasp-home --duration 3`.
- Object scale robustness is measured, not trained (above).
- Spin direction is fixed; the opposite direction is untested. The spin AXIS is
  now a task parameter — see [gaia20-nailong-tip-xy.md](gaia20-nailong-tip-xy.md)
  for the +X/+Y result (+Y works, +X does not).
- The curriculum ceiling (`SPIN_SPEED_END = 2.0 rad/s`) is below what policies
  reach (up to 3.5 rad/s pre-DR), so it stops binding late in training.
