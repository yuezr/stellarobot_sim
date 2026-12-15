# HORA two-stage in-hand spin on a tendon hand

`gaia20_nailong_tip_z_slow_hora` and `gaia20_nailong_tip_z_slow_hora_s2`: the +Z
slow task rebuilt around HORA's two-stage extrinsics estimator, on a hand model
whose joint_3 → joint_4 linkage is a tendon rather than a solved polynomial, at
a ~1.0 rad/s spin target.

Companion documents: [gaia20-nailong-tip-slow.md](gaia20-nailong-tip-slow.md)
(the task this derives from), [gaia20-nailong-tip-z.md](gaia20-nailong-tip-z.md)
(the base task) and
[gaia20-nailong-tip-z-findings.md](gaia20-nailong-tip-z-findings.md) (the
measurement protocol and the CV 5.6 % noise floor, which applies here
unchanged).

---

## Why

The `_slow` policies are blind in a strong sense: the actor sees 5 frames
(0.25 s) of proprioception and nothing else, so every domain-randomized physical
parameter — friction, mass, COM, PD gains — is unobservable noise it can only
average over. That is the problem HORA was written for.

**Stage 1** gives the actor an explicit extrinsics latent: it reads
`tanh(env_mlp(priv_info))` alongside its proprioception, where `priv_info` is
ground-truth object pose and the DR parameter ratios. It learns a policy
conditioned on *knowing* the physics.

**Stage 2** freezes every stage-1 weight and trains a temporal conv
(`adapt_tconv`) to regress the same latent from 30 frames (1.5 s) of
proprioception alone. The policy itself never moves.

The stage-2 product is still a blind policy with the same deployment contract as
every other tip-spin policy — one proprioception tensor in, joint targets out —
but with an explicit online system-identification module inside it instead of an
implicit 5-frame one.

Two other changes ride along: the spin target drops to 1.0 rad/s, and the hand
uses the tendon linkage.

## The tendon hand

`mjcf/gaiahand20_right_tendon.xml` replaces the four `<equality>` polynomials
with four `<fixed>` tendons (`coef 0.46` on joint_3, `-1.0` on joint_4,
`stiffness 0.1`, `damping 0.005`). joint_4 becomes a contact-driven DOF on a
soft spring, which is what the physical hand's under-actuated linkage does.

**The two are not equivalent.** MEASURED on the middle finger at steady state,
same joint_3 command:

| j3 | equality (polycoef) | tendon (coef 0.46) | delta |
|---|---|---|---|
| 0.213 | 0.051 | 0.102 | +2.9° |
| 0.686 | 0.257 | 0.322 | +3.7° |
| 1.510 | 0.943 | 0.698 | **−14.0°** |

So **checkpoints do not transfer across the coupling change, in either
direction**. The five equality tasks stay registered precisely so the two hand
models can be compared; `get_gaia20_hand_cfg(coupling=...)` selects between them
and `gaia20_nailong_tip_z_env_cfg` refuses the argument outright, since it is the
shipped task by definition.

**Everything else about the swap is free.** MEASURED in the full tip-spin
+Z_slow environment:

| | equality | tendon |
|---|---|---|
| policy / critic obs dims | 240 / 556 | 240 / 556 |
| throughput (256 envs) | 5745 env-steps/s | 5701 |
| v4 grasp passive hold, 600 steps | 89.8 % | 89.1 % |
| random-action life (median) | 52 steps | 50 |

### Grasp gate

`check_grasp.py` is the cheap gate that predicted v2's failure and v4's success
before either was trained, and the property that actually predicts trainability
is the **free-finger count** — a finger has to be able to leave the grasp and
come back for a release-reposition-reengage cycle to exist at all. Run at
`--grasp v4 --friction-scale 0.8` across the whole trained wrist band:

| wrist | equality | tendon |
|---|---|---|
| −90° | 10.00 s, 5 free | 10.00 s, 5 free |
| −75° | 10.00 s, 4 free | 10.00 s, 4 free |
| −60° | 10.00 s, 3 free | 10.00 s, 3 free |
| −45° | 10.00 s, 3 free | 10.00 s, 3 free |
| −30° | 10.00 s, 3 free | 10.00 s, 4 free |
| −15° | 10.00 s, 2 free | 10.00 s, 2 free |

ACCEPT everywhere, under both. The one difference (−30°, +1 free finger) is
within what a binary per-finger test resolves. **The linkage change costs the v4
grasp nothing.**

## Architecture

`HoraActor` (`src/stella_reorientation/rl/hora/models.py`) subclasses rsl-rl's
`MLPModel` and overrides five things — `_get_obs_dim`, `_get_latent_dim`,
`get_latent`, `update_normalization`, and the two export methods. Everything
else (distribution, entropy, KL, log-prob, state_dict) is inherited unchanged,
which is what keeps a HORA checkpoint readable by the existing evaluation tools.
It is selected through `RslRlModelCfg.class_name`, so **neither rsl-rl nor mjlab
is forked**.

```
stage 1   proprio(1440) ─ obs_normalizer ─────────────────┐
          priv_info(9) ── priv_normalizer ─ env_mlp ─ tanh ┴─ cat ─ mlp ─ actions

stage 2   proprio(1440) ─ obs_normalizer ─────────────────┐   (all frozen)
                        └ unflatten ─ hist_norm ─ tconv ─ tanh ┴─ cat ─ mlp ─ actions
                                      ▲ the only thing trained
```

### Three decisions worth knowing

**The history is reused, not duplicated.** `proprio_hist` is not a separate
observation group; the HORA task simply raises `history_length` 5 → 30 and the
model reshapes the `policy` group internally. A separate 3D group would cost
**944 MB** of rollout buffer at 4096 envs × 40 steps for information that is
100 % redundant with `policy`.

This is the single easiest thing in the design to get silently wrong. mjlab's
`ObservationManager` flattens each term's `(N, H, D)` buffer to `(N, H*D)` and
only *then* concatenates terms, so the vector is **term-major** with each term
internally time-major:

```
[ angles(t0..t29) | qpos_err(t0..t29) | action(t0..t29) ]
```

A bare `view(N, T, 48)` produces exactly the right shape and completely wrong
semantics — each "frame" would mix three different timestamps. The correct
recovery is `view(N, 3, T, 16).permute(0, 2, 1, 3)`, and it is pinned by a test
that encodes `(term, time, joint)` arithmetically so a wrong regrouping is
visible rather than merely unequal.

**`priv_info` is 9 dims, not the critic's 556.** Six of the critic's terms are
history-stacked, so ~480 of its dims are proprioception the actor *already sees*.
Feeding that to `env_mlp` would make the latent a function of proprioception, and
stage 2 — whose entire job is to recover the latent *from* proprioception — would
have nothing left to learn. The 9 dims are object position in the palm frame (3)
plus the DR parameter ratios (6): exactly what proprioception cannot reveal.

**The critic keeps its 5-frame window.** `history_length` applies per term, so
raising it for the actor raises it for the critic's six stacked terms too.
MEASURED, that takes the critic group 556 → 3131 dims and the rollout buffer from
1.31 GB to 3.00 GB — 2.05 GB spent on history for a value function that already
reads privileged state directly. `HORA_CRITIC_HISTORY_LENGTH` pins it back.

### Deviations from the HORA reference

| | reference | here | why |
|---|---|---|---|
| `env_mlp` last layer | ELU | linear | `tanh(elu(·))` is bounded to (−0.762, 1.0) — asymmetric, because ELU floors at −1 — while `adapt_tconv` ends in a bare Linear spanning (−1, 1). Keeping it would make 24 % of the student's range unreachable target. |
| `low_dim_proj` width | hardcoded `32*3` | computed from T | The 3 is a T=30 artifact. MEASURED: T→out is `{24: error, 25: 1, 29: 3, 30: 3, 32: 4}`. |
| stage-2 batching | one fwd/bwd per env step | mini-batches from the rollout buffer | Same gradient signal at a fraction of the Python overhead; 4096 envs make the data free. |
| stage-2 rollout | deterministic `mu` | stochastic | The student must see the states its own (initially wrong) latents lead to, not only the teacher's on-distribution states. DAgger-correct, and free here. |

### Why not rsl-rl's `Distillation`

It regresses the **student's actions** against a teacher's actions and holds two
independent model instances. Stage 2 regresses an 8-dim latent *inside one
model* whose actor MLP is frozen and shared. Using it would mean double memory,
a student MLP free to drift (when preserving the stage-1 policy exactly is the
entire point), a loss strictly weaker than the latent one, and a third
checkpoint format (`student_state_dict`/`teacher_state_dict`) that none of the
seven evaluation scripts can read.

`HoraStage2(PPO)` instead replaces only `update()`, so `OnPolicyRunner.learn` is
reused unchanged and the checkpoint stays `actor_state_dict`/`critic_state_dict`.

## The freeze, and the bug it hid

Stage 2 fits an estimator against a **fixed** teacher. If any of the teacher
drifts, the regression target moves and the validated stage-1 policy is quietly
gone — and the symptom is a *faster*-falling loss, i.e. it looks like stage 2
working unusually well.

The first implementation froze the normalizers with `.eval()`. That holds for
exactly one iteration: `PPO.train_mode()` calls `actor.train()` at the top of
every iteration and `nn.Module.train` recurses into every submodule. MEASURED on
a 20-iteration smoke run — all 8 weight tensors bit-identical, **all 12
normalizer buffers drifted**.

The unit test in place at the time passed, because it only inspected
`requires_grad`. Two things fixed it:

* the freeze is now a `_stage1_frozen` flag read by `update_normalization`,
  which `train()` cannot touch;
* `scripts/check_stage2_freeze.py` compares a teacher and a student **by role** —
  22 tensors that must be bit-identical, 16 that must have moved — because two
  of them (`adapt_tconv`, `hist_normalizer`) are *supposed* to change and a
  wholesale comparison would flag them.

Run it after every stage-2 run. It is the acceptance gate for D1.

## Deployment

Only **stage 2** is exportable. A stage-1 actor reads `priv_info`, which does not
exist on hardware — that is what stage 2 exists to replace — so
`hora_onnx_export.py` refuses a stage-1 checkpoint rather than emitting a second
input nothing can supply.

The exported graph has the same signature as every other tip-spin export, since
the estimator is internal:

```
obs (1, 1440) → [obs_normalizer → proprio ; unflatten → hist_norm → tconv → tanh]
              → cat → mlp → mean-slice → actions (1, 16)
```

MEASURED: max |torch − onnx| = **7.2e-07** over 20 batches (tolerance 1e-4). The
deploy side changes only by `history_len: 30`. `play_real_tip_spin.py` picks it
up from the sidecar after resolving `task_id = infer_task(ckpt)`; the released
checkpoint deploys as:

```bash
./.pixi/envs/deploy/bin/python deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt releases/gaia20_nailong_tip_z_slow_hora/policy_seed1.onnx \
  --port /dev/ttyACM0 --no-grasp-home --duration 600
```

The sidecar gains two keys. `hand_coupling` is there because the linkage is
**not recoverable from the serialized env cfg** — the XML path is bound inside a
`functools.partial` that yaml cannot round-trip — so the sidecar is the only
record of which physical hand a policy was trained against. `hora_stage` marks
which stage the weights came from.

## Two pre-existing bugs this work had to fix

Both are the failure mode `gaia20-nailong-tip-slow.md` already documents three
times: a tool that silently resolves a checkpoint to the wrong environment and
reports a confident, wrong number.

**`infer_task` matched a prefix.** `_TASK_RE` used `re.search`, so MEASURED,
`gaia20_nailong_tip_z_slow_hora` resolved to `gaia20_nailong_tip_z_slow` — and
did **not** raise. That is strictly worse than failing: every evaluation tool
would proceed to score the policy in a neighbouring environment. Resolution now
reads the task registry and matches **longest-first**, which removes the whole
class rather than the instance.

**`friction_scale_for_task` disagreed with it.** `.endswith("_slow")` is False
for the same id, so it returned 1.0 (mu 1.6) for a task built at 0.8 (mu 1.28).
The two bugs reached opposite conclusions about the same checkpoint. It now
reads the value off the registered cfg.

Two smaller ones fixed along the way: the ONNX guard `_check_unsupported` read
`agent_cfg["policy"]["class_name"]` while mjlab writes `agent_cfg["actor"]`, so
it passed vacuously for every mjlab run — inert precisely where it was needed;
and `_extract_actor_mlp_state_dict` dropped unrecognized keys silently, which for
an exporter means a valid ONNX file with a branch missing and nothing downstream
able to tell. Both now fail loudly, which is a net gain for the reorient task too.

## Reproduce

```bash
TS=src/stella_reorientation/tasks/tip_spin/scripts

# The grasp gate, before spending any GPU time. Free fingers >= 2 is the bar.
pixi run python $TS/check_grasp.py --grasp v4 --friction-scale 0.8 --coupling tendon

# Stage 1, from scratch (~8.6 h at 4096 envs on one 4090; 7.8 s/iteration).
pixi run python scripts/train/train_rsl_rl.py --task gaia20_nailong_tip_z_slow_hora \
  env.scene.num_envs=4096 agent.max_iterations=4000 \
  agent.logger=tensorboard agent.seed=1

# Is the rotation real? Check this before believing any spin rate.
CK1=logs/rsl_rl/gaia20_nailong_tip_z_slow_hora/<run>/model_3999.pt
pixi run python $TS/measure_spin_axis.py $CK1 --task gaia20_nailong_tip_z_slow_hora
pixi run python $TS/evaluate_checkpoint.py $CK1

# Stage 2, distilling that teacher (~3 h).
pixi run python scripts/train/train_rsl_rl.py --task gaia20_nailong_tip_z_slow_hora_s2 \
  env.scene.num_envs=4096 agent.max_iterations=1500 \
  agent.logger=tensorboard agent.seed=1 \
  agent.algorithm.teacher_checkpoint=$CK1

# Did stage 2 actually freeze the teacher? Run this every time.
CK2=logs/rsl_rl/gaia20_nailong_tip_z_slow_hora_s2/<run>/model_1499.pt
pixi run python $TS/check_stage2_freeze.py $CK1 $CK2

# Export (stage 2 only) and verify parity.
pixi run python src/stella_reorientation/tasks/tip_spin/tooling/hora_onnx_export.py $CK2
pixi run python $TS/verify_onnx_parity.py $CK2
```

## Results

Single seed, +Z, 4096 envs on one 4090. Both stages were stopped at convergence
rather than at their registered iteration counts — stage 1 at 1250 of 4000
(~3 h), stage 2 at 950 of 1500 (~2 h).

### Stage 1

The composite objective was flat from iteration 700 onward:

| checkpoint | objective | rate | timeout | tilt |
|---|---|---|---|---|
| 700 | 0.4132 | 0.922 | 100 % | 18.7° |
| 900 | 0.4157 | 0.929 | 100 % | 18.9° |
| 1100 | 0.4113 | 0.919 | 100 % | 18.9° |
| 1200 | 0.4117 | 0.919 | 100 % | 18.7° |

A 1.1 % spread over 500 iterations, well inside the CV 5.6 % noise floor. The
spin-speed curriculum reached its 1.0 rad/s endpoint at ~360 iterations and
`spin_rate` moved +0.4 % over the last two 250-iteration windows. The remaining
2750 iterations would have bought nothing.

Against the `_z_slow` baseline at matched iterations, tilt tracks it within
~2°: 36.9 → 22.1 → 19.2 → 19.0 here, against 36.0 → 20.8 → 17.8 → 16.9. Both
fall and flatten. (Contrast the failed first attempt, below, which rose to 57°.)

### Stage 2

| | stage 1 (teacher) | stage 2 (shipped) | retention |
|---|---|---|---|
| objective | 0.4117 | **0.4092** | **99.4 %** |
| spin rate | 0.919 rad/s | 0.917 | 99.8 % |
| hold (timeout) | 100 % | 100 % | — |
| tilt | 18.7° | 19.4° | — |
| envs within 30° | 100 % | 96 % | — |
| coherence | 0.560 | **0.494** | 88 % |

**Stage 2 retains 99.4 % of the teacher's objective**, comfortably past the
≥ 90 % acceptance gate. It cannot exceed the teacher by construction, so this is
near the best available outcome on the metric that scores the task.

`check_stage2_freeze.py` passed at both 450 and 950 iterations: 22 tensors
bit-identical, 16 moved.

**Coherence is the one criterion that missed** (0.494 against a 0.55 bar), and
the cause was measured rather than assumed.

### Where the coherence goes: latent recovery

MEASURED over 87 040 samples, teacher latent vs student estimate:

| dim | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| corr | 0.975 | **0.815** | 0.935 | 0.978 | 0.950 | 0.950 | 0.938 | 0.967 |
| mae/std | 0.12 | **0.46** | 0.21 | 0.12 | 0.12 | 0.19 | 0.22 | 0.14 |

**92.0 % of the latent's variance is recovered from 1.5 s of proprioception**,
with 7 of 8 dimensions at correlation 0.94–0.98. So the premise holds: the
extrinsics largely *are* inferable from contact dynamics.

Dimension 1 is the sole weak one, and it bounds the result. This is not a
training-budget problem — between iterations 450 and 950 the recovery improved
91.1 % → 92.0 % while coherence stayed flat at 0.496 → 0.494 and `latent_mse`
plateaued at −1.0 % over the last two 150-iteration windows. The residual error
surfaces as axis wobble rather than as lost rotation or dropped objects: 96 % of
environments still rotate within 30° of the commanded axis, and hold is 100 %.

For scale, the working axes sit at coherence 0.59–0.62 and the documented `+X`
failure at 0.26. 0.494 is much nearer the working range than the failure one.

Untried levers: widening the latent past 8 dims, or narrowing the DR range on
whichever physical parameter dim 1 encodes.

### Robustness (stage 2, 256 envs × 500 steps)

| axis | range tested | hold rate | spin rate |
|---|---|---|---|
| wrist pitch (trained) | −90 … −15° | 99.6–100 % | 0.906–0.931 |
| wrist pitch (**untrained**) | 0°, upright | **98.5 %** | 0.901 |
| object scale | 2.00 / 2.15 / 2.30 | 99.6–100 % | 0.767–1.006 |
| friction mu | 0.8 / 1.3 / 1.8 | 99.8–100 % | 0.897–0.949 |

All 14 conditions hold ≥ 98.5 %, tilt 18.2–20.6°, ~3.5 fingertips throughout.

**The upright case is worth noting.** 0° is outside the trained band and is the
v4 grasp's known weak angle — the fast +Y policy holds 84.1 % there and the slow
+Y only 80.8 %. This policy holds 98.5 %. Not tested as a hypothesis, but
consistent with the extrinsics latent giving the policy something to adapt with
when the gravity direction leaves the trained range.

### The first attempt, and why it failed

The first stage-1 run failed its 250-iteration gate: 43 % of envs within 30° at
coherence 0.261, with tilt rising monotonically 35 → 57°. That is the
incoherent-agitation signature, not a slow start.

An ablation isolated it. Dropping the **released** `_z_slow` policy into partial
HORA configurations, with no retraining:

| condition | coherence | within 30° |
|---|---|---|
| control (`_z_slow`, equality) | 0.631 | 100 % |
| tendon hand only | **0.650** | 100 % |
| spin target 1.0 only | 0.627 | 100 % |
| tendon + target 1.0 | **0.647** | 100 % |

A good gait exists under the full new physics — the tendon hand is if anything
marginally *better* — so the physics was not the cause. The history unflatten was
also verified against the live env (newest frame matches a recomputed observation
to 0.0e+00), ruling out the plumbing.

The cause was a mis-transfer of the reference architecture: the actor was given
all 30 frames, inflating its first layer 5.8× (126,976 → 741,376 parameters) with
25 frames of context it cannot use. Splitting `actor_frames` (5) from
`history_length` (30) fixed it — see [Architecture](#architecture). The corrected
run's tilt falls and flattens instead of rising.

This is why the gate is at 250 iterations rather than 1000: the failure was
visible in ~35 minutes.


## Known limits

- **Coherence 0.494 is below the 0.55 bar.** The cause is measured (latent
  dim 1, correlation 0.815) and is not a training-budget problem. Everything
  else passed: objective retention 99.4 %, hold 100 %, 96 % of envs within 30°.
- **Checkpoints do not transfer across the coupling change.** Stage 1 is trained
  from scratch for this reason; the released +Y/+Z policies cannot be
  warm-started from and must not be evaluated in the HORA environment, nor this
  policy in theirs.
- **Single seed, single axis.** The measured seed-to-seed spread on this task is
  CV 5.6 %, so a single run cannot resolve differences below ~15.6 %. +Y has no
  HORA variant this round.
- **1.0 rad/s is requested, not derived.** It is 0.44 × the fast +Z baseline,
  outside the 0.60–0.70 band the `_slow` tasks target — which is exactly why the
  HORA constants are a separate module rather than entries in `SLOW_PROFILES`.
- **Stage 1 is not deployable** and never will be; it reads privileged state.
- **Deployment scripts restored under `deploy/tip_spin/scripts/`** — `play_real_tip_spin.py`
  resolves `task_id` from the checkpoint path (selecting the tendon hand via
  `gaiahand20_right_tendon.xml`) and reads `history_len: 30` plus the speed cap
  from the sidecar. Verify with `--port mock` before touching hardware.
