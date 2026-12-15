# Slowing the nailong tip-spin down for hardware

`gaia20_nailong_tip_y_slow` and `gaia20_nailong_tip_z_slow`: the two axes that
work, retrained to move the hand at ~65 % of the released policies' speed against
a less grippy object.

Companion documents: [gaia20-nailong-tip-z.md](gaia20-nailong-tip-z.md) (the base
task), [gaia20-nailong-tip-xy.md](gaia20-nailong-tip-xy.md) (why +Y works and +X
does not — +X is deliberately **not** given a slow variant, since it does not
train in the first place) and
[gaia20-nailong-tip-z-findings.md](gaia20-nailong-tip-z-findings.md) (measurement
protocol and the CV 5.6 % noise floor, which applies here unchanged).

---

## Why

Two separate complaints about the released policies:

1. **The hand moves too fast to run comfortably on hardware.**
2. **The physical object is less grippy than the simulated one.** The nailong's
   authored `mu = 1.6` was raised from 0.3 during grasp calibration to make the
   v4 five-finger grip hold — it was tuned, not measured off the real object.

Both are addressed here. Note this makes the slow tasks a **different problem**,
not a better-tuned version of the same one, so their numbers are not comparable
to the fast tasks' (see [Reading the numbers](#reading-the-numbers)).

## Baseline: how fast is "too fast"?

Nothing in the repo measured hand speed before this — every tool scored the task
(spin rate, alignment, survival), none the quantity that decides whether a policy
is safe to run. `scripts/measure_hand_speed.py` fills that gap.

MEASURED on the released checkpoints, 256 envs x 500 steps, two independent runs
agreeing within 1 %. Warmup and post-reset steps excluded; quantiles taken over
every (env, joint, step) sample, not over per-step means — a mean hides the one
fast joint that is the actual hazard.

| | +Z | +Y |
|---|---|---|
| spin rate | 2.26 | 2.77 rad/s |
| `\|dtarget\|` p50 | 0.073 | 0.082 rad/step |
| `\|dtarget\|` p99 | 0.521 | 0.540 rad/step |
| `\|dtarget\|` max | 0.684 | 0.682 rad/step |
| `\|qvel\|` p99 | 8.49 | 7.62 rad/s |
| `\|qvel\|` max | 25.8 | 16.7 rad/s |

**The key reading.** `action_scale` 0.70 with `ema_alpha` 0.5 puts the
single-step ceiling at `0.70 x 0.5 x 2 = 0.70` rad, and the observed max is 0.68.
The policies run essentially bang-bang against their own control limit. "Too
fast" is a property of the trained gait, not an artifact of the measurement.

Note the released READMEs quote 2.14 (+Z) and 2.50 (+Y) rad/s. Those come from
`evaluate_robustness.py` with a different env count, step budget and burn-in; the
numbers above are what the slow targets are set against, and the acceptance gate
uses the same script for both sides so the ratio is apples-to-apples.

## The three knobs, and what each one does not touch

The requested "reduce to 60-70 %" can be delivered several ways, and they are not
interchangeable. What separates them is what they leave alone.

| knob | bounds | leaves alone | used? |
|---|---|---|---|
| `action_scale` | travel AND rate | — | **no** |
| `ema_alpha` | rate of approach | reachable travel | 0.5 -> **0.32** |
| `max_target_delta` | per-step ceiling | typical motion (p50) | **0.34 / 0.35** rad |
| `spin_speed_end` + `overspeed_slope` | object rotation | hand speed | **1.47 / 1.80** rad/s, slope 1.0 |

**`action_scale` is deliberately unchanged at 0.70.** It is the obvious knob and
the wrong one: it sets reachable travel, and travel is what lets a finger leave
the grasp and come back. That release-reposition-reengage cycle is the single
property that separated the v4 grasp from v2 — measured in `check_grasp.py`, v2
had zero free fingers and learned one opening stroke (`last/peak` 0.09), v4 had
four and learned a real gait (0.96). Slowing the hand by shrinking travel would
attack exactly the thing the gait is built on.

**`ema_alpha` is the main lever** because it slows the whole distribution while
leaving the endpoint reachable: a saturated action still walks the target all the
way to `action_scale`, it just takes more steps. 0.32 lowers the single-step
ceiling from 0.70 to 0.45 rad.

**`max_target_delta` is a safety limit, not a way to slow typical motion.** At a
p50 of 0.08 rad/step it does nothing to the median; it exists to cap the tail and
to give hardware a number to enforce. It is published in the deploy sidecar both
as `max_target_delta` (rad/step) and as `max_joint_speed_rad_s`.

**Lowering the spin ceiling alone would not have worked.** `SpinRateReward`
returns `clamp(spin / target, -1, 1)`, which saturates: every rate above the
target pays exactly the same, so the target is a floor the policy is free to blow
past, not a setpoint. That is directly visible in the baseline — both policies
run 13-38 % above the 2.0 rad/s curriculum endpoint. `overspeed_slope = 1.0`
charges for the excess, which is what turns the ceiling into something that
binds. At slope 0 the term is bit-identical to the old `clamp`, so the shipped
checkpoints are unaffected.

### The overspeed cap must not track the curriculum

The first implementation measured the penalty against the *live curriculum
target*, which is the obvious reading of "don't exceed the target" and is wrong.

The curriculum target is a **lower** expectation. It starts at 0.3 rad/s and
promotes by 0.1 every ~50 iterations, so reaching 1.8 takes ~750 of the 800
pilot iterations. Measuring an **upper** cap against it makes the cap ratchet
along with it, so for essentially the whole run the policy is punished for
exceeding a speed far below its capability — punished, that is, for the very
exploration the curriculum exists to elicit.

MEASURED, 19 iterations into the first +Y_slow pilot:

```
Episode_Reward/spin_rate: -3.2185      <- largest term in the set, and negative
Episode_Reward/axis_align: 1.5830
Mean reward: -24.41
Episode_Metrics/spin_rate_rad_s: 0.8805
Curriculum/spin_speed/target_speed: 0.3000
```

The policy was turning at 0.88 rad/s while the target sat at its 0.3 floor. The
ratio saturated the penalty, and the task reward was actively punishing rotation.

The fix separates the two roles: pay for progress toward the **moving** target,
charge for exceeding a **fixed** `overspeed_reference` (the curriculum endpoint).
Same run, same 30 iterations, after the fix:

```
Episode_Reward/spin_rate: +3.1518
Mean reward: +22.11
```

`SpinRateReward` now refuses `overspeed_slope > 0` without a finite reference,
rather than falling back to an infinite cap — that fallback would disable the
speed limit entirely while the run still looked configured for it.

## Friction

All three components x0.8: `(1.6, 0.10, 0.0001) -> (1.28, 0.08, 0.00008)`.

Scaling only the sliding term would leave the contact model inconsistent.
Torsional friction is precisely the component an enclosing five-finger grip uses
to resist spin about the contact normal — it was raised 0.05 -> 0.10 for the v4
grasp for that reason — so a "less grippy object" has to move both.

The `object_friction` DR event is unchanged at scale `(0.6, 1.4)`, so the trained
band simply shifts: `0.96-2.24 -> 0.77-1.79`.

Hand geoms sit at `mu = 0.7` with `priority = 1`, the same priority as the
object, and MuJoCo combines equal-priority friction by element-wise **max**. The
object's value therefore governs hand<->object contact entirely — at 1.28 it
still dominates, and the DR floor of 0.77 stays above 0.7. Below that the hand's
0.7 would take over and the knob would silently saturate.

### Grasp precheck

Lowering friction can break the grasp outright, which would waste the training
budget. `check_grasp.py` is the cheap gate — it is the measurement that predicted
v2's failure and v4's success before either was trained. Run at `--friction-scale
0.8` (which moves all three components, unlike `--friction`):

| wrist | mu x1.0 | mu x0.8 |
|---|---|---|
| -90 deg | hold 10/10 s, 4 free fingers | hold 10/10 s, 5 free |
| -60 deg | hold 10/10 s, 4 free | hold 10/10 s, 3 free |
| -15 deg | hold 10/10 s, 2 free | hold 10/10 s, 2 free |

ACCEPT at every angle. Passive hold is unaffected — the full window in all six
conditions. The free-finger count moves by +-1 non-monotonically, which is about
what a binary per-finger test can resolve. -15 deg sits at the minimum of 2 in
**both** conditions, so that is a pre-existing property of the v4 grasp at a
shallow wrist angle and not a consequence of the friction cut.

## Reading the numbers

**The composite `objective` is not comparable across fast and slow.** It is
`rate x survival x tilt` (`tooling/objective.py`), i.e. proportional to spin
rate, so a policy configured for 65 % of the rate scores roughly 65 % by
construction. It is useful here only to detect a collapse.

Judge a slow policy on:

| metric | gate | why |
|---|---|---|
| `\|dtarget\|` p99 | <= 0.70 x baseline | the requested reduction, directly |
| spin rate | 0.60-0.75 x baseline | both bounds matter; too slow is also a miss |
| envs within 30 deg | >= 95 % | below this it is +X-style incoherent agitation |
| coherence ratio | >= 0.55 | same (fast +Y/+Z are 0.59-0.62, +X is 0.26) |
| hold rate | >= 95 % at mu 1.28 | the friction cut must not cost the grasp |

## Two traps this work had to fix

Both are the same shape: a tool that silently resolves a slow checkpoint to the
fast environment and reports a confident, wrong number.

**`infer_task` matched the prefix.** `_TASK_RE` was
`gaia20_nailong_tip_([xyz])`, and `gaia20_nailong_tip_y_slow` contains
`gaia20_nailong_tip_y`. Every evaluation tool would have scored a slow policy
under mu 1.6, no rate limit and a 2.0 rad/s target it was never trained for. This
is the third instance of the failure mode that file's docstring already warns
about. Fixed by making `_slow` part of the pattern; locked by
`tests/test_task_resolution.py`.

**`evaluate_robustness` rebuilt the object.** Object size is a compile-time mesh
scale, so each condition reconstructs the entity — which resets every unspecified
argument to its default, restoring the authored mu 1.6. Only the friction sweep
passed an explicit value, so the wrist and size rows (9 of 14 conditions) would
have measured the slow policy under the fast contact model. Fixed by carrying
`friction_scale_for_task(task)` through the rebuild, and the sweep points now
scale with the task's authored mu instead of being pinned to 1.0/1.6/2.2.

A third, milder one: play mode pinned `default_target_speed` to the module-level
`SPIN_SPEED_END`, so every slow evaluation would have been scored against 2.0
rad/s and read as failing to reach a target the task deliberately never asks for.

## Results

### +Z: works

3 seeds x 1500 iterations, 4096 envs, trained from scratch. Scored in the
`gaia20_nailong_tip_z_slow` reference environment.

| seed | spin rate | `\|dtarget\|` p99 | `\|qvel\|` p99 | tilt | within 30 deg | coherence | curriculum reached |
|---|---|---|---|---|---|---|---|
| 1 | 1.38 | 0.267 | 4.36 | 18.5 deg | 100 % | 0.626 | 1.47 (endpoint) |
| 2 | 0.78 | 0.240 | 3.54 | 22.8 deg | 100 % | 0.335 | 1.10 (stalled) |
| 3 | 1.22 | 0.277 | 4.42 | 18.0 deg | 100 % | 0.629 | 1.47 (endpoint) |
| baseline (fast) | 2.26 | 0.521 | 8.49 | ~17 deg | 100 % | ~0.60 | 2.0 |

**Seeds 1 and 3 are the result; seed 2 stalled.** It never reached the curriculum
endpoint and its coherence (0.335) sits about halfway between a real gait and the
+X-style agitation this task has to watch for. It is reported rather than hidden:
2 of 3 seeds converging is a materially weaker claim than the fast +Y's 3 of 3,
and the pilot's +Y failure (below) shows the same fragility from the same cause.

**The speed reduction overshot.** Against the requested 60-70 %:

| | seed 1 | seed 3 | requested |
|---|---|---|---|
| `\|dtarget\|` p99 | 0.51 x | 0.53 x | 0.60-0.70 x |
| `\|qvel\|` p99 | 0.51 x | 0.52 x | — |
| spin rate | 0.61 x | 0.54 x | 0.60-0.70 x |

Hand speed landed at ~52 % of baseline rather than 65 %. Spin rate is at the
bottom of the band (seed 1) or just below it (seed 3). The three knobs compound —
`ema_alpha` alone measured 0.67 x on the probe below, and the rate limiter and
spin cap each take a further bite — so the composition is multiplicative in a way
the per-knob targets did not account for. **This is safe-direction overshoot**
(slower than asked, not faster), so the checkpoints are usable; closing to 65 %
means raising `ema_alpha` to ~0.38 and retraining.

### Robustness (seed 1, 256 envs x 500 steps)

| axis | range tested | hold rate | spin rate |
|---|---|---|---|
| wrist pitch (trained) | -90 ... -15 deg | 100 % | 1.32-1.33 |
| wrist pitch (untrained) | 0 deg, upright | 99.7 % | 1.32 |
| object scale | 2.00 / 2.15 / 2.30 | 99.0-100 % | 1.13-1.40 |
| friction mu | 0.8 / 1.3 / 1.8 | 99.9-100 % | 1.29-1.34 |

All 14 conditions hold >= 98.9 %, tilt 17-22 deg, ~3.5 fingertips in contact
throughout. Notably the upright case, which is the v4 grasp's known weak angle,
holds at 99.7 % here against 97.4 % for the fast +Z — consistent with a slower
gait being easier to keep hold of, though this was not tested as a hypothesis.

Friction points scale with the task's authored mu, so these are the endpoints of
the slow task's own trained band, not the fast one's.

### +Y: does not train from scratch

The pilot (800 iterations, seed 1) collapsed into exactly the failure mode
`measure_spin_axis.py` was written to catch:

| | +Y_slow pilot | +Z_slow pilot |
|---|---|---|
| envs within 30 deg | **38 %** | 100 % |
| coherence | **0.101** | 0.642 |
| mean `\|omega\|` | 1.69 | 1.85 rad/s |
| coherent component | **0.17** | 1.19 rad/s |
| curriculum promotions | **0** | 12 |

90 % of the motion cancels itself out. Note the population-mean axis was only
5.9 deg off the commanded one — the trap that file warns about, and the reason
per-env alignment must be read separately.

**The cause is training, not physics.** Dropping the released FAST +Y policy into
each partial slow configuration (no retraining) isolates which constraint the
gait cannot survive:

| condition | `\|omega\|` | coherence | within 30 deg |
|---|---|---|---|
| fast (control) | 3.66 | 0.633 | 100 % |
| friction x0.8 only | 3.63 | 0.622 | 100 % |
| rate limiter only | 3.65 | 0.631 | 100 % |
| `ema_alpha` 0.32 only | 2.47 | 0.562 | 100 % |
| all three (registered) | 2.49 | 0.532 | 100 % |

Three things follow. The friction cut is nearly free for +Y. The rate limiter
barely binds on a real gait — as intended, it is a tail cap. And **`ema_alpha` is
the only knob that actually slows anything**, delivering 0.67 x on its own, which
is the designed effect.

Most importantly: a good +Y gait **exists** under the full slow configuration
(coherence 0.532, 100 % aligned). From-scratch training simply lands in the wrong
basin — the curriculum never promoted once, and at a 0.3 rad/s target agitation
saturates the reward, so `spin_rate` paid +38.4 (essentially the same as +Z's
+39.1, since both are normalized by their own target) while `action_rate` charged
double (-2.60 vs -1.24), the signature of thrashing.

+Y is therefore trained **warm-started from the released fast +Y checkpoint**,
which begins inside the correct basin. Cost: the slow +Y policy shares a lineage
with the fast one, and its three seeds share a starting point, so their spread
understates true seed variance.

### +Y: works when warm-started

3 seeds x 1500 iterations resumed from `releases/gaia20_nailong_tip_y/policy_seed1.pt`.
All three reached the 1.80 rad/s curriculum endpoint.

| seed | spin rate | `\|dtarget\|` p99 | `\|qvel\|` p99 | tilt | within 30 deg | coherence |
|---|---|---|---|---|---|---|
| 1 | 1.60 | 0.319 | 4.80 | 18.2 deg | 100 % | 0.595 |
| 2 | 1.58 | 0.314 | 4.63 | 18.4 deg | 100 % | 0.603 |
| 3 | 1.61 | 0.315 | 4.69 | 18.2 deg | 100 % | 0.600 |
| **mean** | **1.60** | **0.316** | **4.70** | **18.3** | **100 %** | **0.599** |
| baseline (fast) | 2.77 | 0.540 | 7.62 | 19.9 | 100 % | 0.624 |
| **ratio** | **0.58 x** | **0.59 x** | **0.62 x** | — | — | — |

Coherence 0.60 against the pilot's 0.101, and 100 % alignment against 38 %. The
warm start resolved it completely — which is itself the strongest evidence that
the from-scratch failure was an exploration problem and not a physical one.

**+Y hit the requested band; +Z did not.** `|qvel|` p99 at 0.62 x is inside
60-70 %, and `|dtarget|` p99 at 0.59 x is just below. Spin rate at 0.58 x is
marginally under. This is the axis to look at for what the settings were meant to
deliver; +Z's ~0.52 x is the overshoot.

Seed spread is very tight (coherence CV 0.7 %), but that is expected and not
meaningful — the seeds share a starting point.

### +Y robustness: weak at shallow wrist angles

Seed 1, 256 envs x 500 steps:

| axis | range tested | hold rate | spin rate |
|---|---|---|---|
| wrist pitch, -90 ... -30 deg | trained | 98.8-99.9 % | 1.48-1.53 |
| wrist pitch, -15 deg | trained | **94.2 %** | 1.54 |
| wrist pitch, 0 deg | untrained | **80.8 %** | 1.58 |
| object scale | 2.00 / 2.15 / 2.30 | 99.5-99.6 % | 1.28-1.50 |
| friction mu | 0.8 / 1.3 / 1.8 | 99.3-100 % | 1.43-1.53 |

The -15 deg point sits *inside* the trained band and still loses 5.8 % of
episodes; the fast +Y holds >= 97.1 % everywhere in that band and 84.1 % upright.
Measured on all three seeds (94.2 / 93.9 / 93.5 % at -15 deg, 80.8 / 77.6 / 75.6 %
upright), so it is a property of the slow +Y task, not a seed artifact.

Note the contrast with +Z slow, which *improved* at shallow angles (99.7 %
upright against the fast +Z's 97.4 %). The two axes respond to slowing in
opposite directions at the wrist angles where the v4 grasp is weakest. Not
investigated; recommendation is simply to mount at -90 ... -45 deg for +Y.

## Reproduce

```bash
TS=src/stella_reorientation/tasks/tip_spin/scripts

# The baseline the 65 % target is derived from.
pixi run python $TS/measure_hand_speed.py \
  releases/gaia20_nailong_tip_z/policy_seed1_wideDR.pt \
  releases/gaia20_nailong_tip_y/policy_seed1.pt

# The grasp gate, before spending any GPU time.
pixi run python $TS/check_grasp.py --grasp v4 --friction-scale 0.8 --y-angle-deg -60

# Train (3 seeds; a single run cannot resolve differences below ~15.6 %).
pixi run python scripts/train/train_rsl_rl.py --task gaia20_nailong_tip_y_slow \
  env.scene.num_envs=4096 agent.max_iterations=1500 \
  agent.logger=tensorboard agent.seed=1

# Did the hand actually slow down, and is the rotation still real?
CK=logs/rsl_rl/gaia20_nailong_tip_y_slow/<run>/model_1499.pt
pixi run python $TS/measure_hand_speed.py $CK
pixi run python $TS/measure_spin_axis.py $CK --task gaia20_nailong_tip_y_slow
pixi run python $TS/evaluate_robustness.py $CK --num-envs 256 --steps 500
```

All of these infer the task from the checkpoint path, including the `_slow`
suffix.

+Y needs the warm start, which the trainer supports natively:

```bash
WS=logs/rsl_rl/gaia20_nailong_tip_y_slow/warmstart
mkdir -p $WS && cp releases/gaia20_nailong_tip_y/policy_seed1.pt $WS/model_0.pt

pixi run python scripts/train/train_rsl_rl.py --task gaia20_nailong_tip_y_slow \
  env.scene.num_envs=4096 agent.max_iterations=1500 agent.seed=1 \
  agent.resume=True agent.load_run=warmstart agent.load_checkpoint=model_0.pt
```

## Known limits

- **The speed reduction overshot on +Z**, to ~52 % of baseline hand speed against
  the requested 60-70 %. +Y landed inside the band (`|qvel|` 0.62 x), so the
  settings are right and +Z's extra margin comes from its own gait. Safe
  direction, but not the specification; `ema_alpha` ~0.38 would close +Z's gap.
- **+Z seed 2 of 3 stalled** below the curriculum endpoint at coherence 0.335.
  Use seed 1.
- **+Y does not train from scratch** and is warm-started from the fast +Y
  checkpoint, so its seeds are not independent draws.
- **+Y is weak at shallow wrist angles** — 94.2 % hold at -15 deg (inside the
  trained band) and 80.8 % upright, both worse than the fast +Y. Mount at
  -90 ... -45 deg.
- **+X has no slow variant**, since it does not train at any speed.
- **Deployment scripts restored under `deploy/tip_spin/scripts/`** — see the
  fast task doc for the workflow. `play_real_tip_spin.py` reads the speed cap
  (`max_target_delta`) from the sidecar and the tendon/equality hand from the
  task id it infers from the checkpoint path.
