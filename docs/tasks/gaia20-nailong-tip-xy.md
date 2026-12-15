# Spinning the nailong about axes other than its +Z

Whether the `gaia20_nailong_tip_z` setup transfers to the object's own **+X** and
**+Y** axes, what the bottleneck is, and which parts of it are fixable by tuning
versus not.

Companion documents: [gaia20-nailong-tip-z.md](gaia20-nailong-tip-z.md) (the +Z
task) and [gaia20-nailong-tip-z-findings.md](gaia20-nailong-tip-z-findings.md)
(measurement protocol and the noise floor, which applies here unchanged).

---

## Answer

**+Y works. +X does not, and none of the available knobs fix it.**

800 iterations, 4096 envs, seed 1, with +Z retrained on the same code as a
control. Scored in each axis's own reference environment:

| axis | objective | rate | tilt | ep_len | **per-env axis error** | **within 30 deg** | **coherence** |
|---|---|---|---|---|---|---|---|
| +Z (control) | 0.845 | 1.89 | 19.0 deg | 100.0 | 10.8 deg | **100 %** | 0.595 |
| **+Y** | **0.964** | 2.20 | 21.6 deg | 99.5 | 12.4 deg | **100 %** | 0.591 |
| +Y, 1500 it, 3 seeds | **1.109** | 2.50 | 19.9 deg | 99.7 | 11.2 deg | **100 %** | 0.624 |
| +X | 0.812 | 3.07 | 75.2 deg | 90.9 | 55.4 deg | **30 %** | 0.262 |
| +X, wrist -90..-60 | — | 0.30 | 47.4 deg | — | 49.7 deg | **34 %** | 0.143 |

+Y matches the +Z control on every alignment measure and scores higher on the
composite objective. It is usable as-is.

## +Y at full length: 3 seeds

Retrained at the +Z recipe (1500 iterations, 4096 envs, seeds 1/2/3):

| seed | objective | rate | tilt | tips | within 30 deg | coherence |
|---|---|---|---|---|---|---|
| 1 | 1.153 | 2.60 | 19.8 deg | 3.28 | 100 % | 0.633 |
| 2 | 1.070 | 2.43 | 21.2 deg | 3.12 | 100 % | 0.611 |
| 3 | 1.106 | 2.48 | 18.7 deg | 3.14 | 100 % | 0.627 |
| **mean** | **1.109** | **2.50** | **19.9 deg** | 3.18 | **100 %** | **0.624** |
| std (CV) | 0.041 (3.7 %) | 0.087 (3.5 %) | 1.25 (6.3 %) | — | — | 0.011 (1.8 %) |

**+Y is robust, not a lucky seed.** All three seeds put 100 % of envs within
30 deg of the commanded axis with coherence 0.61-0.63 — i.e. genuine directed
rotation, not the +X wobble. Seed spread is *tighter* than this task's documented
CV 5.6 % (objective 3.7 %, coherence 1.8 %).

**On +Y vs +Z, be careful.** Every +Y seed beats both +Z reference points
(vs the released 1500-iteration +Z: +15.4 % on the mean, +11.3 % on the worst
seed; 3/3 seeds ahead). But **neither +Z reference is a clean control**:

- the released +Z policy was trained on the code *before* the reset tilt-axis fix,
  so it is evaluated slightly out of its training distribution;
- the +Z control trained here ran 800 iterations, not 1500.

And the +Y side has 3 seeds while the +Z side has one draw, which carries its own
unquantified seed variance. Treating +Z's spread as the documented CV 5.6 %, the
gap is roughly 2.5 sigma — suggestive, not decisive.

So: **"+Y works, and is at least on par with +Z" is supported. "+Y is better than
+Z" is not yet established.** Closing it needs a 1500-iteration +Z control on the
current code (~3.5 h).

## +X's score is not real

+X posts the highest spin rate of the three (3.07 vs the control's 1.89) and a
`last/peak` of 0.97. Both are artifacts.

`spin_rate` rewards the **projection** of the object's rotation onto the
commanded axis. High-frequency incoherent agitation has a positive mean
projection, so it collects reward without rotating the object anywhere. Measured
on the trained +X policy: mean |omega| 4.76 rad/s but the vector-summed component
only 1.32 — **73 % of the motion cancels itself out**.

**No standard metric detects this.** `spin_rate`, `spin_rate_abs`, the composite
objective and `last/peak` all rate +X at or above the +Z control. `last/peak`
measures whether a rate is *sustained*, and incoherent wobble sustains perfectly
well (0.97).

Two measurements do detect it, and both are needed:

- **Per-env axis error distribution.** Only 30 % of +X envs rotate within 30 deg
  of the commanded axis, versus 100 % for +Z and +Y.
- **Coherence ratio** (vector-summed rotation / scalar-summed): 0.26 for +X
  versus ~0.59 for +Z and +Y.

The **population-mean axis is not sufficient** and is actively misleading: +X's
mean axis sits 11.0 deg from commanded, as good as +Z's 10.5 deg, because the
per-env axes scatter roughly symmetrically about +X and average back onto it.
Aggregate before per-env and the failure is invisible.

`measure_spin_axis.py` reports all of these.

## A start-phase wall exists, but it is not what decides trainability

**The axes are dynamically equivalent.** The reset event rotates the object by a
uniform random angle about the *target* axis, so changing the axis also changes
the start-pose distribution. Disabling it (`spin_range=(0,0)`) makes all three
axes statistically identical — 100 % zero-action survival, 0 % `cage_drop`,
open-loop |spin| 0.98 / 1.06 / 0.94. With it enabled, +X drops 24 % of episodes
and +Z 1 %. The entire difference is *where the object starts*, not how it turns.

**Zero-action survival by start phase** (measures the grasp, not a policy):

```
+Z   worst phase 97 %    0/12 phases below 50 %     no wall
+X   worst phase 31 %    1/12                       wall at +90..120 deg
+Y   worst phase 47 %    1/12                       same place, shallower
```

This matters beyond the reset: a sustained spin must carry the object through
every phase, so a phase the grasp cannot hold is a barrier that recurs once per
revolution.

It is tempting to stop here and call the wall the cause. **Do not** — the next
two sections show a +X configuration with a *better* wall than +Y on every
metric that still fails to train.

## What moves the wall, and what does not

**Wrist pitch — large effect, but it does not make +X trainable.** Wrist pitch
sets the gravity direction in the palm frame:

| wrist | worst phase | phases below 50 % |
|---|---|---|
| **-90 deg** | **71 %** | **0/12 — wall gone** |
| -60 deg (nominal) | 37 % | 1/12 |
| -30 deg | 3 % | 4/12 |
| 0 deg (upright) | 0 % | 10/12 |

At -90 deg the wall disappears and contacts at the worst phase hold at 4.06
instead of collapsing to 2.57. **But training +X with the wrist restricted to
-90..-60 did not help**: it plateaued after ~250 iterations at spin ~0.30 with the
curriculum stuck on its first rung for 500+ iterations, and coherence *fell* to
0.143 (measured at 800 iterations; 0.141 at 550, i.e. flat). Lower tilt
(46 deg vs 75 deg) with less coherent rotation — it converged to a near-stall.

So the wall is real and removable, and removing it is not sufficient.

**Object scale — modulates depth, never removes the wall** (+X, wall stays at
+90..120 deg at every scale):

| scale | 1.70 | 1.90 | **2.00** | 2.15 (current) | 2.40 | 2.70 |
|---|---|---|---|---|---|---|
| worst phase | 41 % | 43 % | **45 %** | 27 % | 1 % | 0 % |
| phases <50 % | **4/12** | 1/12 | 1/12 | 1/12 | 4/12 | 5/12 |

A U-shape with an optimum near 2.00, and the two ends fail differently: too large
deepens the wall, too small loosens the grasp everywhere (4/12 bad phases at 1.70
despite a decent worst case).

**Cage margin — refuted.** The cage AABB is built from body origins and excludes
the fingertip geometry the object rests on, so it was a plausible culprit.
Doubling the margin (0.03 -> 0.06) moved the worst phase only 33 % -> 39 % with
the `cage_drop` share unchanged at 85 %. At the wall, contacts fall to 2.2 and
tilt reaches 43 deg: the grasp genuinely fails, the cage is not mis-firing.

*Measurement note:* judging "did the object actually fall" requires the palm-frame
displacement **vector**. The norm of the palm-to-object distance is blind to
lateral drift at constant radius and initially suggested a false "displacement
~0 mm, so the cage must be mis-firing" reading.

## Why +X fails: no validated explanation

Two explanations were proposed and both are **refuted by the data in this
document**. Recorded because they are the obvious guesses and someone will
re-derive them.

**"+X sweeps the 7.8 cm long axis, so the finger envelope rebuilds every 90 deg."**
Refuted: +Y also sweeps the long axis (its swept cross-section is 4.5 x 7.8, the
*least* circular of the three) and +Y trains fine. +X's swept cross-section is
6.2 x 7.8, aspect 1.26 — the most circular, i.e. geometrically the *easiest*.

**"+X's spin axis points along the fingers, so they cannot drive it."** Refuted:
measured against the fingertip-centroid direction in the palm frame, |cos| is
0.68 for +Z (works) and 0.73 for +X (fails) — indistinguishable. +Y is 0.08.

**The start-phase wall does not predict trainability either.** It is a real
property and it separates +X from +Z, but not +X from +Y:

| | worst phase | phases <50 % | trains? |
|---|---|---|---|
| +Y | 47 % | 1/12 | **yes** |
| +X, wrist -90..-60 | **71 %** | **0/12** | **no** |

The narrow-wrist +X grasp has a *better* wall than +Y on every measure and still
converged to a near-stall. So "fix the phase wall" is not a sufficient design
target, and worst-phase survival must not be used as a go/no-go gate for a
candidate grasp.

What is actually established: +X fails robustly across four independent
interventions (wrist angle, object scale 1.70-2.70, cage margin, and 800
iterations at two wrist ranges), and no pre-training measurement currently
available separates it from +Y. Finding such a measurement is the open problem —
without one, the only reliable test of a new grasp is a short training run.

## If you want +X

The untested lever is a **purpose-built grasp** (`pose-editor` then
`check_grasp.py`), not a parameter. Every knob tried here leaves per-env alignment
at ~30 %. This mirrors the +Z task's own history, where four reward-side
interventions failed because the grasp was the binding constraint. A rounder
object would also make +X easy, but that changes the problem rather than solving
it.

## How this landed, in order

A compressed record of the path, because the negative results cost the most and
are the easiest to repeat.

**1. Made the axis a parameter.** It was hardcoded to +Z in three places: the
reward's target axis, `cos_tilt`'s reference axis, and the reset's free-spin
symmetry. Changing only the first would have left the anti-tumble term fighting
the commanded motion and the reset silently re-aiming the target every episode.
Two real bugs fell out: `cos_tilt` measured the object's +Z unconditionally, and
the reset's tilt disturbance built its perpendicular against world +Z (correct for
the v1/v2 grasps at exactly 0.0 deg, but 18.9 deg off for v4 and 74-80 deg off for
+X/+Y). The second fix shifts the +Z DR distribution by ~1 %.

**2. Separated the axis from the start pose.** The reset spins the object by a
uniform random angle about the *target* axis, so switching axis also switched the
start-pose distribution. With that disabled all three axes are statistically
identical. Without this control, every later measurement would have conflated the
two.

**3. Trained all three with a +Z control on the same code.** +Y matched the
baseline; +X posted the best-looking curve of the four runs and was in fact
incoherent.

**4. Built the measurement that caught it.** `measure_spin_axis.py` reports the
per-env axis-error distribution and a coherence ratio. It was validated on the
known-good +Z policy first (|Z| = 0.980, 100 % within 30 deg) before being pointed
at the ambiguous case — otherwise a null result would have been unattributable.

**5. Swept every available lever on +X.** Wrist angle removed the start-phase wall
entirely and training still failed. Object scale has a U-shaped optimum near 2.00
and never removes the wall. Cage margin was refuted as a cause.

### What actually worked

- Making the axis a parameter, with all three consumers changed together.
- Running a +Z control on the same code rather than quoting the shipped numbers —
  absolute scores are not comparable across code versions.
- Validating each new measurement against a known-good policy before trusting it.
- Three seeds. The single-run "+Y > +Z" claim sat inside the noise floor.

### Failed screens worth remembering

Four pre-training screens were proposed for +X. **All four were refuted**, three of
them by data already collected:

| Screen | Why it failed |
|---|---|
| Kinematic penetration depth | ANTI-correlates with outcome across grasps (the failed v2 penetrates least) |
| Start-phase wall | Narrow-wrist +X beats +Y on every wall metric and still does not train |
| Open-loop exploration signal | Ranks the axes in the exact reverse of their outcome |
| "Shaking exploits the per-step reward" | Refuted by unit test: pure shaking already scores 0, and +X banks *more* net revolutions than +Z or +Y |

Two geometric explanations ("+X sweeps the long axis", "+X's axis points along the
fingers") were also refuted — see the section above.

### Where it stands

+Y is released. +X fails robustly and **the failure is not explained**; no
available measurement separates it from +Y before training. The one untried lever
is a purpose-built grasp (`pose-editor` -> `check_grasp.py` -> `--pose-file`),
which is why the +X task stays registered.

## Caveats

- **One seed per axis.** The measured seed-to-seed spread on this task is CV
  5.6 %, so single-run differences below ~15.6 % are not evidence. The +Y-vs-+X
  gap is far larger than that (100 % vs 30 % axis alignment) and is corroborated
  by three independent measurements, but the +Y-vs-+Z ordering (0.964 vs 0.845)
  is **not** resolved by one run each.
- **800 iterations, not the 1500 the shipped +Z policy used.** The +X plateau
  lasted 500+ iterations with a stalled curriculum, so more iterations are
  unlikely to change its verdict; +Y was still improving slowly and may do better
  with a full-length run.
- Object scale and wrist sweeps used 256 envs; the training runs used 4096.

## Reproducing

```bash
# Zero-action + open-loop feasibility, and the start-phase wall.
pixi run python src/stella_reorientation/tasks/tip_spin/scripts/diagnose_axis_feasibility.py \
  --axes +Z +X +Y --num-envs 2048 --steps 100
pixi run python src/stella_reorientation/tasks/tip_spin/scripts/diagnose_axis_feasibility.py \
  --axes +X --phase-sweep 12 --num-envs 256            # add --size-scale / --wrist-delta-deg
# Isolate the axis from the start-pose distribution.
pixi run python src/stella_reorientation/tasks/tip_spin/scripts/diagnose_axis_feasibility.py \
  --axes +Z +X +Y --no-reset-spin

pixi run python scripts/train/train_rsl_rl.py --task gaia20_nailong_tip_y \
  env.scene.num_envs=4096 agent.max_iterations=800 agent.logger=tensorboard agent.seed=1

# Is the rotation real? Run this before believing any spin_rate.
pixi run python src/stella_reorientation/tasks/tip_spin/scripts/measure_spin_axis.py \
  <ckpt.pt> --task gaia20_nailong_tip_y
```

`evaluate_checkpoint.py` and `diagnose_gait.py` infer the reference environment
from the checkpoint path and print which task they used. They previously
hardcoded the +Z environment, which scored an +X policy on rotation about +Z and
reported a confident, entirely wrong ~0.
