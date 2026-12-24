# stella-reorientation

Reinforcement-learning training, evaluation, robot models, and sim-to-real deployment for Stellarobot dexterous-hand reorientation tasks. The repository supports Gaia20 and Pantheon15Q on [mjlab](https://github.com/mujocolab/mjlab), MuJoCo, and RSL-RL.

[Gaia20 cube reorientation · two reward revisions, backlash training and simulation results (中文)](docs/gaia20_wear_v2_zh.md)

## Supported Models

| Hand | Task ID | URDF | MJCF |
|---|---|---|---|
| Gaia20 | `Gaia20Hand_Reorient` | `src/stella_reorientation/assets/robots/gaiahand20_right/urdf/gaiahand20_right.urdf` | `src/stella_reorientation/assets/robots/gaiahand20_right/mjcf/gaiahand20_right.xml` |
| Pantheon15Q | `Pantheon15QHand_Reorient` | `src/stella_reorientation/assets/robots/pantheon15q_hand/urdf/right_pantheon15q.urdf` | `src/stella_reorientation/assets/robots/pantheon15q_hand/mjcf/right_pantheon15q.xml` |

Each model directory contains its referenced meshes. Gaia20 uses the current mass/inertia model and collision meshes supplied with the Gaia20 CAD export.

## Installation

Requirements: Linux x86_64 with glibc 2.35 or newer, Python 3.11, an NVIDIA GPU for training, and [pixi](https://pixi.sh) 0.66 or newer.

```bash
git clone https://github.com/stellarobot/stella-reorientation
cd stella-reorientation
pixi install
```

Install deployment dependencies, including the PyPI `handsdk` package:

```bash
pixi install -e deploy
```

For an existing non-pixi hardware environment, install the same SDK directly:

```bash
pip install handsdk
```

The SDK distribution is named `handsdk` and its Python import module is `hand`. No vendored SDK checkout is required.

## Training And Evaluation

```bash
# Gaia20
pixi run train --task Gaia20Hand_Reorient --agent.upload-model False

# Pantheon15Q
pixi run train --task Pantheon15QHand_Reorient --agent.upload-model False

# Play a checkpoint
pixi run play --task Gaia20Hand_Reorient \
  --checkpoint-file logs/rsl_rl/gaia20_reorient/<run>/model_<iteration>.pt \
  --num-envs 8 --viewer native

# Inspect all registered tasks
pixi run list-envs
```

Evaluation and ONNX export tools live in `src/stella_reorientation/tasks/reorient/scripts/`.
```bash
pixi run python -m stella_reorientation.tasks.reorient.scripts.export_onnx \
    logs/rsl_rl/gaia20_reorient/<run>/model_<iteration>.pt \
    --filename policy_10000.onnx
```
## Sim-to-real

The deployment loop uses a RealSense or Hikvision camera for cube tracking, a wrist AprilTag frame, an ONNX policy, and the Gaia20 driver provided by `handsdk`.

```bash
pixi run -e deploy home
pixi run -e deploy vision
pixi run -e deploy play-real --ckpt <policy.onnx>
```

`vision` is the native AprilTag3 calibrated 24-unique-tag RealSense pipeline.
The former repeated-face-ID board-PnP pipeline remains available as
`vision-4-same-id`.

For the current Gaia20 hardware setup, start the vision process in one terminal:

```bash
pixi run -e deploy vision
```

Then start the policy and real-hand control loop in a second terminal:

```bash
pixi run -e deploy play-real \
  --ckpt <your-reorient-policy.onnx> \
  --driver gaia20 \
  --gaia-port /dev/ttyACM0 \
  --gaia-use-slcan \
  --gaia-smooth-level -1 \
  --gaia-command-speed 1.0 \
  --gaia-encoder-mode command \
  --cube-position-calibration start \
  --cube-position-mode lock \
  --goal-mode auto \
  --auto-goal-sampler face-aligned \
  --deploy-action-gain 1.25 \
  --deploy-ema-alpha 0.85 \
  --deploy-warmup-time 0.1 \
  --no-benchmark \
  --duration 600 \
  --show-sim \
  --viz-cube-position-mode calibrated \
  --viz-goal-offset 0,-0.16,0.04 \
  --no-stuck-recovery
```

### Goal Switching

With `--goal-mode auto --no-benchmark`, the target cube does not change on a
fixed schedule. A new target is selected when any of these conditions occurs:

- **Achievement:** orientation error remains below `--success-threshold 0.3`
  radians for `--auto-hold-sec 3` seconds (about 60 control steps at 20 Hz).
- **Timeout:** the current target has not been achieved within
  `--auto-timeout-sec 20` seconds.
- **Stuck detection:** the joints show no significant movement for about 5
  seconds. `--no-stuck-recovery` disables the recovery motion, but the target
  still switches.

With `--show-sim`, each completed achievement displays `Success` and keeps the
achieved goal active for `--success-pause-sec 3` seconds before switching. The
top-center notification uses green text approximately 15 px high.

Change the auto-mode timing directly in the launch command, for example:

```bash
--auto-hold-sec 1.0 \
--auto-timeout-sec 20
```

For a strictly time-based target that changes every 10 seconds, use:

```bash
--goal-mode random \
--goal-period 10
```

`random` samples uniform SO(3) targets and does not use the auto mode's
face-aligned achievement logic. `--duration 600` controls the total deployment
runtime, not the target-switch interval.

See [deploy/reorient/README.md](deploy/reorient/README.md) and [docs/sim2real/gaia20_setup_zh.md](docs/sim2real/gaia20_setup_zh.md).

## In-Hand Spin (Gaia20 + nailong)

`gaia20_nailong_tip_z` spins a custom object continuously about its own +Z axis.
Unlike the reorientation tasks, the policy is **blind** — its observation is 16
joint encoders plus history, so deployment needs no camera, no AprilTag and no
arm forward kinematics.

### See it run

One command, no setup — the released policy is in the repository:

```bash
pixi run python src/stella_reorientation/tasks/tip_spin/scripts/evaluate_robustness.py \
  releases/gaia20_nailong_tip_z/policy_seed1_wideDR.pt --view
```

This opens the MuJoCo viewer and walks six conditions — wrist −90°, −60°, −30°,
**0° (upright, an angle it was never trained at)**, then object scale 2.00 and
2.30. Close the window to advance to the next one. Domain randomization stays on,
so what you see is the distribution the policy is scored against.

Drop `--view` for the measured numbers instead of the picture.

### Best checkpoint

The current best policy is versioned in this repository — no download step:

```text
releases/gaia20_nailong_tip_z/
├── policy_seed1_wideDR.pt      # PyTorch checkpoint (12 MB), seed 1, 1500 iterations
├── policy_seed1_wideDR.onnx    # deployable export (1.2 MB)
├── config.json                 # control contract; tools expect it beside the policy
└── wrist_angle_grid.mp4        # six wrist angles side by side
```

Measured over 14 conditions, all at **>= 97.4 % hold rate**:

| Axis | Range tested | Hold rate | Spin rate |
|---|---|---|---|
| Wrist pitch (trained) | -90 deg ... -15 deg | 98.9-100 % | 2.14-2.19 rad/s |
| Wrist pitch (untrained) | 0 deg, upright | 97.4 % | 2.12 rad/s |
| Object scale (untrained axis) | 2.00 / 2.15 / 2.30 | 99.5-100 % | 2.02-2.24 rad/s |
| Friction mu | 1.0 / 1.6 / 2.2 | 99.6-99.8 % | 1.95-2.30 rad/s |

Sustained-gait ratio `last/peak` = 0.96, i.e. the spin rate at the end of an
episode is 96 % of its peak rather than decaying. About 3 fingertips stay in
contact throughout and object tilt holds near 17 deg.

Reproduce any of these numbers:

```bash
CKPT=releases/gaia20_nailong_tip_z/policy_seed1_wideDR.pt
pixi run python src/stella_reorientation/tasks/tip_spin/scripts/evaluate_robustness.py \
  $CKPT --num-envs 256 --steps 500
```

Design rationale and the full domain-randomization table:
[docs/tasks/gaia20-nailong-tip-z.md](docs/tasks/gaia20-nailong-tip-z.md).
What was tried and rejected, plus the measurement protocol:
[docs/tasks/gaia20-nailong-tip-z-findings.md](docs/tasks/gaia20-nailong-tip-z-findings.md).

### Train

```bash
# 1500 iterations, ~4.3 h on one RTX 4090. Seed 1 is the released checkpoint.
pixi run python scripts/train/train_rsl_rl.py \
  --task gaia20_nailong_tip_z \
  env.scene.num_envs=4096 agent.max_iterations=1500 \
  agent.logger=tensorboard agent.seed=1
```

Seed-to-seed spread is CV 5.6 %, so a single run cannot resolve differences below
about 15.6 %. Use 3 seeds before believing a configuration change.

### Evaluate

```bash
TS=src/stella_reorientation/tasks/tip_spin/scripts
CKPT=releases/gaia20_nailong_tip_z/policy_seed1_wideDR.pt

# Sustained gait or a single stroke? Bins metrics by position WITHIN an episode.
# last/peak near 1.0 is a gait; near 0.1 is one stroke followed by decay.
pixi run python $TS/diagnose_gait.py $CKPT

# Hold rate and spin rate across wrist angle, object scale and friction.
# Add --view to watch these conditions instead of measuring them.
pixi run python $TS/evaluate_robustness.py $CKPT --num-envs 256 --steps 500

# Composite score for the released policy on its own.
pixi run python $TS/evaluate_checkpoint.py $CKPT

# Comparing your own run against it? Pass BOTH in ONE invocation -- absolute
# scores are not comparable across invocations or code versions.
pixi run python $TS/evaluate_checkpoint.py $CKPT logs/rsl_rl/gaia20_nailong_tip_z/<your-run>/model_1499.pt
```

### Deploy

```bash
TS=src/stella_reorientation/tasks/tip_spin/scripts
CKPT=releases/gaia20_nailong_tip_z/policy_seed1_wideDR.pt

# Export to ONNX; writes policy.onnx and a config.json sidecar next to the ckpt.
# The released ONNX was produced this way, so re-running it is a no-op check.
pixi run python $TS/export_onnx.py $CKPT

# Confirm the export IS the trained policy: per-step parity plus a closed-loop
# rollout, because a feedback loop can compound a small per-step deviation.
pixi run python $TS/verify_onnx_parity.py $CKPT \
  --onnx releases/gaia20_nailong_tip_z/policy_seed1_wideDR.onnx
```

The released ONNX (see [Best checkpoint](#best-checkpoint)) is ready to use as is.

**Real-hand driver contract.** No hardware driver ships for this task yet;
`deploy/tip_spin/` contains the deploy-side configuration and its tests. A driver
must satisfy the sidecar `config.json`:

| Field | Value | Meaning |
|---|---|---|
| `ctrl_dt` | 0.05 | 20 Hz control loop |
| `history_len` | 5 | frames per observation term |
| `policy_obs_terms` | `noisy_joint_angles`, `qpos_error`, `action_history` | concatenation order, 240 dims total |
| `action_scale` | 0.70 | rad of travel at \|action\| = 1 |
| `control_mode` | `absolute` | targets are absolute joint positions |
| `requires_vision` | `false` | encoder-only |

Observations use the **16 driven joints only**. Gaia20 reports 20 joints, but the
four non-thumb `joint_4` are MJCF equality polynomials of `joint_3` and are not
readable on hardware.

### Grasp tuning

The initial grasp dominates this task: with no finger free to leave the grasp,
the release-reposition-reengage cycle a sustained spin needs cannot exist, and no
reward shaping recovers it. Check a candidate before training.

```bash
# Passive hold time and how many fingers can be lifted while the rest hold.
# ACCEPT = holds the full window AND >= 2 free fingers.
pixi run python src/stella_reorientation/tasks/tip_spin/scripts/check_grasp.py --grasp v4

# The same grasp carried rigidly to another wrist pitch.
pixi run python src/stella_reorientation/tasks/tip_spin/scripts/check_grasp.py \
  --grasp v4 --y-angle-deg 0

# Interactive editor: hand sliders shape the grip, keys move/rotate/scale the
# object, a red arrow shows the spin axis. P prints a paste-ready TASK SETUP.
pixi run pose-editor --from-v4
```

Editor keys: `I/K/J/L/U/O` move the object, `W/S`+`A/D`+`Q/E` rotate it about the
world axes, `1`/`2` scale it, `X` cycles the spin axis, `SPACE` runs physics, `R`
restores, `P` prints.

### Spinning about other axes (+Y, +X)

The spin axis is a task parameter, not a constant: `gaia20_nailong_tip_y` and
`gaia20_nailong_tip_x` command rotation about the object's own +Y and +X, sharing
the +Z task's hand, v4 grasp and 240-dim blind observation.

**+Y works and is released.** **+X does not** — see below and
[docs/tasks/gaia20-nailong-tip-xy.md](docs/tasks/gaia20-nailong-tip-xy.md).

| axis | objective | spin rate | tilt | envs within 30 deg | coherence |
|---|---|---|---|---|---|
| +Z (released) | 0.962 | 2.13 | 17.0 deg | — | — |
| **+Y** (3 seeds) | **1.109 +/- 0.041** | 2.50 | 19.9 deg | **100 %** | **0.624** |
| +X | 0.812 | 3.07 | 75.2 deg | **30 %** | 0.262 |

```bash
CK=releases/gaia20_nailong_tip_y/policy_seed1.pt
TS=src/stella_reorientation/tasks/tip_spin/scripts

# Watch it. Six wrist angles, DR on.
pixi run python $TS/evaluate_robustness.py $CK --view

# Train (3.5 h per seed on one RTX 4090). Use 3 seeds before believing a delta.
pixi run python scripts/train/train_rsl_rl.py --task gaia20_nailong_tip_y \
  env.scene.num_envs=4096 agent.max_iterations=1500 \
  agent.logger=tensorboard agent.seed=1

# Score it, and check the rotation is REAL rather than incoherent shaking.
pixi run python $TS/evaluate_checkpoint.py $CK
pixi run python $TS/measure_spin_axis.py $CK --task gaia20_nailong_tip_y

# Export and verify the deployable artifact.
pixi run python $TS/export_onnx.py $CK
pixi run python $TS/verify_onnx_parity.py $CK \
  --onnx releases/gaia20_nailong_tip_y/policy_seed1.onnx
```

Every tool infers the axis from the checkpoint path, so the same commands work for
+Z; pass `--task` when the path carries no task id. This matters: the reference
environment decides which axis `spin_rate` projects onto, and scoring a +Y policy
in the +Z environment reports a confident, meaningless number.

**Always check `measure_spin_axis.py` before trusting a spin rate.** The +X policy
posts the *highest* rate of the three axes and a `last/peak` of 0.97 while only
30 % of its environments rotate about the commanded axis — `spin_rate`, the
composite objective and `last/peak` all rate it at or above the working baselines.
Only the per-env axis distribution and the coherence ratio separate them, and the
population-*mean* axis does not: +X's mean sits 11 deg from commanded, as good as
+Z, because the scattered per-env axes average back onto the target.

Released +Y artifacts and the full 3-seed table:
[releases/gaia20_nailong_tip_y/README.md](releases/gaia20_nailong_tip_y/README.md).

### Slower variants for hardware (`_slow`)

`gaia20_nailong_tip_z_slow` and `gaia20_nailong_tip_y_slow` are the same two
working axes retrained for hardware: the hand moves at about half the released
policies' speed and the object's friction is cut 20 % (mu 1.6 -> 1.28), on the
view that the physical object is less grippy than the calibrated one.

Full rationale, the measured speed baseline and the failure analysis:
[docs/tasks/gaia20-nailong-tip-slow.md](docs/tasks/gaia20-nailong-tip-slow.md).

| | fast +Z | +Z slow | fast +Y | +Y slow |
|---|---|---|---|---|
| joint target speed (p99) | 0.521 | **0.267** (0.51 x) | 0.540 | **0.316** (0.59 x) |
| joint velocity (p99) | 8.49 | **4.36** (0.51 x) | 7.62 | **4.70** (0.62 x) |
| spin rate | 2.26 | **1.38** (0.61 x) | 2.77 | **1.60** (0.58 x) |
| envs within 30 deg | 100 % | **100 %** | 100 % | **100 %** |
| coherence | ~0.60 | **0.626** | 0.624 | **0.599** |

Slowing is done with `ema_alpha` (0.5 -> 0.32) plus a hard per-step target cap,
**not** by shrinking `action_scale`: that sets reachable finger travel, and travel
is what lets a finger leave the grasp and return, which is the gait.

```bash
CK=releases/gaia20_nailong_tip_z_slow/policy_seed1.pt
TS=src/stella_reorientation/tasks/tip_spin/scripts

# How fast does the hand actually move? (Also works on any fast checkpoint.)
pixi run python $TS/measure_hand_speed.py $CK

pixi run python scripts/train/train_rsl_rl.py --task gaia20_nailong_tip_z_slow \
  env.scene.num_envs=4096 agent.max_iterations=1500 \
  agent.logger=tensorboard agent.seed=1
```

Three caveats before using these. +Z's speed reduction **overshot** to ~52 %
against the 60-70 % target (+Y landed inside it). **+Y does not train from
scratch** at these settings — it must be warm-started from the fast +Y
checkpoint, so its seeds are not independent draws. And **+Y is weak at shallow
wrist angles** (94.2 % hold at -15 deg, 80.8 % upright); mount it at -90...-45 deg.
All documented in the doc above. `objective` is proportional to spin rate and
therefore not comparable between fast and slow.

Released artifacts:
[+Z slow](releases/gaia20_nailong_tip_z_slow/README.md) ·
[+Y slow](releases/gaia20_nailong_tip_y_slow/README.md).

Screening a candidate grasp before training:

```bash
# Zero-action survival vs the start phase of the revolution, per axis.
pixi run python $TS/diagnose_axis_feasibility.py --axes +Z +Y +X --phase-sweep 12

# A grasp saved from pose_editor, without baking it into constants first.
pixi run python $TS/diagnose_axis_feasibility.py --axes +X --pose-file /tmp/v5.py \
  --phase-sweep 12
```

Note the honest limitation: **no pre-training measurement currently predicts
trainability.** The start-phase wall, kinematic clearance and open-loop
exploration signal were each tried as a screen and each is refuted in
[the findings doc](docs/tasks/gaia20-nailong-tip-xy.md) — one of them ranks the
axes in the exact reverse of their outcome. They are useful for comparing axes
within one grasp, not for deciding whether to spend GPU time.

### Object meshes

```bash
# Decimate a high-poly mesh (MuJoCo caps meshes at 200k faces).
pixi run simplify <input.stl> --target-faces 2000 --show

# View an object next to the hand.
pixi run view-object <input.stl> --target-size 0.06
```

Only the decimated visual mesh and the collision hull are versioned; the authored
high-poly source is not required at runtime.

### Demo video

```bash
# One clip per wrist angle, tiled into a labelled grid. record_video.py cannot
# show this: play mode pins num_envs to 1 and leaves the wrist angle random.
pixi run python src/stella_reorientation/tasks/tip_spin/scripts/record_angle_grid.py \
  releases/gaia20_nailong_tip_z/policy_seed1_wideDR.pt \
  --angles -90 -75 -60 -45 -30 0 --seconds 25 --cols 3 \
  --out releases/gaia20_nailong_tip_z/wrist_angle_grid.mp4
```

## Repository Layout

```text
stella-reorientation/
├── src/stella_reorientation/   # assets, task configs, MDP, evaluation tools
├── src/rl_libs/rsl_rl/         # vendored RSL-RL backend
├── deploy/reorient/            # Gaia20 sim-to-real pipeline
├── deploy/tip_spin/            # blind in-hand-spin deploy config
├── releases/                   # released checkpoints, ONNX, demo video
├── scripts/                    # train, play, and utility entry points
└── docs/                       # setup and workflow documentation
```

## Acknowledgements

Thanks to [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) for the original reorientation training framework on which this repository is based.

This project also builds on mjlab, MuJoCo, mujoco-warp, and RSL-RL.

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution.
