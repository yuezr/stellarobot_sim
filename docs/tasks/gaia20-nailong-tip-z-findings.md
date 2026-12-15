# `gaia20_nailong_tip_z` — what the search actually found

Condensed record of the autoresearch iterations behind the shipped baseline. It
is kept because the **negative** results are the expensive part: most of the
compute went into ruling things out, and the failures are what a reader is most
likely to repeat.

Raw per-iteration logs are not versioned. Everything load-bearing is below.

---

## 1. The single most important number: the noise floor

Six runs of the **identical** configuration, differing only in RNG seed,
200 iterations each:

| seed | 42 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| objective | 0.1857 | 0.1869 | 0.1934 | 0.1781 | 0.1641 | 0.1772 |

```
mean 0.1809   std 0.0102   CV 5.62%   range 16.2% of mean
std of a DIFFERENCE between two single runs = 7.95%
=> 95% of spurious single-run deltas fall within +/-15.6%
```

**Any single-run A/B difference below ~15.6% is not evidence.**

This was measured *after* fifteen search iterations had already been judged on
single runs. Re-reading them against the noise floor, **only one of the fifteen
was outside it** (`object_held`/`pad_contact` raised together, −27.1%). Every
other kept-or-discarded verdict — including several reported at the time as
findings — was noise. Two examples worth naming, because both were argued
confidently and both were wrong:

- *"`torque_weight` −12 beats −4 by 9.1%"* — a real shadowing bug was found and
  fixed underneath this, but the −9.1% measured after the fix was itself noise.
- *"`action_scale` 0.70 is the optimum, the gradient turns negative at 0.90"* —
  the three steps that built the +20.6% total (+3.0, +9.2, +7.2%) are each inside
  the noise band. The *direction* 0.32 → 0.70 is probably real; the claim that
  0.70 specifically is optimal is not supported.

**Consequence for the protocol:** reward-weight tuning on single 200-iteration
runs cannot work here. The shipped baseline was reached by structural changes
with effects far larger than 15.6%, each confirmed with 3 seeds at 1500
iterations.

## 2. The bottleneck was the grasp, not the reward

Four separate reward-side interventions were designed, implemented and measured.
All four failed, because all four were treating a symptom.

| Intervention | Result |
|---|---|
| Tilt termination | Refuted before training — see §3 |
| Contact-maintenance constraint | Refuted before training — see §3 |
| Longer episode + revolution milestone bonus | 3 seeds, −1.3%; `last/peak` got **worse** (0.04/0.02/0.06 vs 0.09) |
| Higher object friction (1.0 → 1.5) | No effect on contact loss |

What they were all missing is visible only when metrics are binned by position
**within** an episode:

```
ep step    rate   tips   tilt        <- the v2-grasp policy
  0-10    0.576   3.88   16.3
 10-20    2.006   3.82   31.9   <- peak
 40-50    1.196   2.54   27.3
 90-100   0.179   0.11   87.7   <- no rotation, no contact, tipped over
last/peak = 0.09
```

It is **one opening stroke followed by a slow controlled loss**, not a gait. The
episode-averaged numbers reported before this ("2.31 fingertip contacts",
"1.09 rad/s", "median tilt 30°") describe no steady state the policy ever
occupies — they average over that decay.

The cause is physical. Passive hold time with joints frozen at the tuned pose:

| grasp | passive hold | fingers that can be lifted while the rest hold |
|---|---|---|
| v2 (1.0× object, 4-finger) | 4.01 s | **0** |
| v4 (2.15× object, 5-finger) | >10 s (test cap) | **4** |

The v2 policy's mean episode was **4.26 s** — already at its grasp's 4.01 s
physical ceiling. With no finger able to leave the grasp, the
release-reposition-reengage cycle a sustained gait requires does not exist, so no
reward could have produced one. Enlarging the object and re-tuning the grasp
changed `last/peak` from 0.09 to **0.96 / 0.68 / 0.43** across three seeds, with
the same reward function and the same hyperparameters.

**The two grasp numbers above are the cheapest useful predictor in this project.**
Measure them before training anything.

## 3. Intermediate state variables do not predict failure

Two hard constraints were proposed on the reasoning that they would catch a
failure earlier than `cage_drop` and give better credit assignment. Both were
killed by measuring the *converse* of the property that motivated them, before
any training time was spent.

**Tilt termination.** 100% of drops crossed 75° first, median 14 steps of lead —
which looks ideal. But of the episodes that crossed 75°, **44% recovered**, and
sweeping the threshold does not help:

| threshold | 65° | 75° | 85° | 95° | 105° | 120° | 140° |
|---|---|---|---|---|---|---|---|
| recovered | 41% | 40% | 39% | 39% | 38% | 37% | 33% |

There is no point of no return: the policy pulls the object back from past
horizontal, a third of the time even from 140°.

**Contact-loss constraint.** Same shape of result:

| trigger | contacts<2, 1 step | contacts<2, 10 steps | contacts=0, 1 step | contacts=0, 10 steps |
|---|---|---|---|---|
| recovered | 45.9% | 45.4% | 44.3% | **37.5%** |

Even a full ten-step detachment recovers 37.5% of the time.

**Generalization:** this policy recovers strongly from states that look doomed, so
no intermediate observable is a reliable failure predictor. Only the drop itself
is. Each of these measurements cost ~20 minutes and saved ~11 hours of training.

## 4. Passive stability predicts *learnability*, not *deployability*

A late and initially confusing result. The v4 grasp carried rigidly to an upright
wrist (0°) **fails** the acceptance test — 8.65 s passive hold, zero free
fingers. The obvious inference was that 0° needs its own tuned grasp.

That inference was wrong. The trained policy holds **97.4%** of episodes at 0°
and spins at 2.12 rad/s. Passive tests freeze the joints; a trained policy is
actively regrasping the whole time.

So the free-finger criterion is the right gate for *"can a gait be learned in this
configuration"* — it cleanly separated v2 from v4 — but it is **not** a bound on
where a finished policy can operate. Do not use it to reject deployment
conditions.

## 5. HORA: what was borrowed and what was measured away

Evaluated component by component against `thirdparty/hora`.

| Component | Verdict |
|---|---|
| Angular-velocity reward, penalty structure | **Adopted** |
| Blind proprioceptive policy, privileged critic | **Adopted** (already the design) |
| Finite-difference spin measurement | **Adopted** — see the task doc for why `cvel` is exploitable |
| 50k pre-settled grasp cache | **Rejected on measurement** |
| RMA two-stage privileged distillation | **Rejected on analysis** |
| `work_penalty` (τ·q̇)² | **Rejected on measurement** |

*Grasp cache.* Diversity and stability trade off directly here, so the cache
would hold either near-duplicates of the seed or states that drop early:

| joint noise | 0.05 | 0.12 | 0.25 |
|---|---|---|---|
| acceptance | 67.4% | 33.3% | 10.6% |
| joint diversity (rad rms) | 0.046 | 0.078 | 0.140 |
| mean life | 2.09 s | 1.46 s | 1.34 s |

*RMA.* Its benefit scales with how much the randomized physics actually varies.
HORA randomizes object scale over 9 values, mass 25×, friction 10×; here the
object is fixed, mass varies 4.5× and friction 2.3×. A distilled extrinsics
latent has correspondingly little to encode, which does not justify a two-stage
pipeline and a second deployment path.

*Work penalty.* At 200 iterations it scored −7.5%; rechecked at 1500 iterations,
−2.9%, i.e. inside the noise floor. It is better on every stability metric and
worse on rate. Genuinely undecided rather than rejected — but not adopted,
because nothing shows it helps.

## 6. Things that are true but easy to get wrong

- **`survival_steps` is a sawtooth.** It averages `episode_length_buf` over the
  episode and therefore reads about **half** the true episode length. It is fine
  as a monotonic ranking proxy and misleading as an absolute number.
- **Object size cannot be randomized.** `dr.geom_size` raises `ValueError` on
  mesh geoms and mesh vertex data is shared across worlds, so scale is fixed for
  a whole run. Robustness to it can only be *measured* (`evaluate_robustness.py`),
  never trained in. The *mass* consequence of size change is covered by the mass
  DR; the *geometric* consequence is not.
- **Evaluation scores are not comparable across code versions.** The reference
  env is built from the current config, so it moves whenever that config moves —
  the same checkpoint read 0.3947 and then 0.3691 after only the friction range
  changed. Always evaluate the baseline alongside the candidate in one
  invocation.
- **Episode-averaged metrics can hide a decaying trajectory.** This is what hid
  the single-stroke failure for a long time. `diagnose_gait.py` exists because of
  it; the `last/peak` ratio is the summary that matters.

## 7. Iteration ledger

Fifteen search iterations plus the structural changes. Recall from §1 that only
the −27.1% row is outside the noise floor.

| # | change | Δ | verdict |
|---|---|---|---|
| 1 | `promote_ratio` 0.72→0.60 | −6.2% | noise |
| 2 | `cooldown` 2000→800 | −1.2% | noise |
| 3–5 | `action_scale` 0.32→0.70 | +20.6% total | direction probably real |
| 6 | `action_scale` →0.90 | −0.8% | noise |
| 7 | `torque` →−4 (shadowed) | +0.6% | invalid measurement |
| 8 | `object_held`/`pad_contact` raised | −27.1% | **real** — slow-grip exploit |
| 9 | `torque` −4 clean re-measure | −9.1% | noise |
| 10 | `airborne` −10→−18 | −6.7% | noise |
| 11–12 | `work_penalty` −4.0 | −7.5% @200, −2.9% @1500 | undecided |
| 13 | episode 100→300 + milestone bonus | −1.3%, `last/peak` worse | **real failure** |
| 14 | **v4 grasp + history 3→5** | `last/peak` 0.09→0.96/0.68/0.43 | **real, the breakthrough** |
| 15 | **wide wrist DR + encoder bias** | all 14 conditions ≥97.4% hold | **shipped** |
