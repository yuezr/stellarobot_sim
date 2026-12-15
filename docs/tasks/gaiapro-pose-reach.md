# `GaiaproHand_PoseReach` — in-hand 6D pose reaching

A reproduction of POISE's hand-in-hand 6D pose-reaching task on the **GaiaPro
right hand**, with a 43 mm / 50 g cube held in a pinch grasp. The policy must
rotate and translate the cube to a commanded pose **without letting go**, using
only the four fingertips that carry it. The commanded pose is expressed in the
palm frame and is redrawn in-episode, so a single rollout asks for many goals.

This is the third task in the repo's GaiaPro line and the first that is not a
tip-spin variant: `tasks/tip_spin/` spins an object about one axis,
`tasks/reorient/` is the Gaia20 lineage, and this one reproduces a different
POISE chapter with its own hand, its own grasp, and its own reward.

## Status

| Item | Value |
|---|---|
| Task ids | `GaiaproHand_PoseReach` (8192 env / 5000 iter), `GaiaproHand_PoseReach_Light` (4096 env / 7500 iter, run name `PoseReach_Light`) |
| Registered in | `config/gaiapro_hand/__init__.py` |
| Runner | `StellaOnPolicyRunner` |
| Logger | wandb, project `gaiapro_pose_reach_mjlab`, `save_interval=50` |
| Released checkpoint | **none yet** — no success rate is quoted in this document |
| Trained object | `hammer` — the **172 mm / 66 g hex-shaft hammer** since 2026-10-14 (the user's own STL `assets/self_objects/画个锤子 v2.stl`, trained at the length it was drawn, `HAMMER_SIZE_SCALE` 0.99876; collision is 3 convex hulls — two handle halves plus the head; **no handle thinning**, `HAMMER_HANDLE_CROSS_SCALE` = 1.0, which is what `geom_rbound` **38.11 mm** is measured at); before it the 215 mm / 50 g hex-shaft hammer (2026-10-12, handle thinned to 0.724, rbound 52.95 mm), before that the 239.6 mm / 100 g MakerWorld plastic hammer (2026-10-08, reshaped in code), and before that a 140 mm / 24 g claw hammer; was `cube_43` (43 mm / 50 g) until 2026-09-30 |
| Grasp cache in use | `cube_grasps_gaiapro_hammer_n20000.npy` for the hammer — written by the lightning paper gate, and **paired with its `.json` manifest**, which `qualified`-mode validation checks field by field against the asset about to be built (the cube's own `cube_grasps_gaiapro_n20000.npy`, 23 253 × 32, is no longer read — per-family stems) |
| Test suite | 30 modules under `tasks/pose_reach/tests/` |

Because no policy has been trained to convergence, every number below is either
a **design constant**, a **measured property of the environment** (probe runs on
64 CPU envs, zero action), or an **explicitly marked measurement from the
collector**. There is no success rate to report and this document does not
invent one.

## Timing and episode

| Property | Value | Note |
|---|---|---|
| `sim.mujoco.timestep` | 0.0025 s | `iterations=10`, `ls_iterations=20`, `nconmax=180`, `njmax=1500` |
| `decimation` | 20 | → control dt **0.05 s = 20 Hz** — unchanged, which is why nothing downstream moved |
| `episode_length_s` | 20.0 | 400 control steps |
| play `episode_length_s` | 60.0 | 3×, not 5×/6× — see below |
| `env_spacing` | 0.75 (0.5 in play) | plane terrain, `extent=0.8` |

**`episode_length_s` was 50.0 and is now 20.0.** This is not a cosmetic change:
`Episode_Reward/*` is normalized by `max_episode_length_s`, so every reward
value from a run on either side of this change is on a different scale. Runs
before and after are not comparable.

**Play is 60 s, not 6× training.** The command term's goal-expiry check reads
the *training* horizon, so a play episode long enough to look like several
training episodes is not actually several training episodes.

**The physics step was 10 ms and is now 2.5 ms.** Measured, 2026-09-30, on 256
envs over one full 400-step episode: at 10 ms the solver diverges to NaN at
control steps 5/12/10 on three seeds, at step 12 with **zero** actions, and at
step 7 with both reset randomizers disabled starting from a zero-penetration
grasp — so it depends on neither the action nor the reset distribution nor the
solver (`cg` at 10 ms diverges too, at steps 8/4/8). 5 ms only delays it (steps
38/42/230). At 2.5 ms all three seeds run the full 400 steps with the object
still held. The cause is the contact pair: the hammer is a **mesh** collision
(three convex hulls) against a mesh hand, and a light object at a coarse step lets
the contact impulse overshoot; raising `nconmax`/`njmax`/iterations only puts the
divergence off. Control rate is held at 20 Hz by raising `decimation` in step,
so `success_hold_steps`, the observation history and `episode_length_s` are all
untouched — the cost is 4× the physics substeps per policy step.

> **The sweep above was run on the 140 mm / 24 g hammer** (2026-09-30) and has
> not been re-run since — the object has been swapped three times more (the
> 239.6 mm / 100 g plastic hammer on 2026-10-08, the 215 mm / 50 g hex-shaft
> hammer on 2026-10-12, and the 172 mm / 66 g `画个锤子 v2` on 2026-10-14). The
> contact *pair* is unchanged (mesh vs. mesh, same friction), so treating 2.5 ms
> as still required is the safe reading; but the mass in the impulse argument has
> been 24 g -> 100 g -> 50 g -> 66 g, and the object is 1.23× longer than the one
> swept, so "2.5 ms is necessary but not sufficient" below should be
> re-confirmed on the current object rather than assumed.

2.5 ms is necessary but not sufficient: runs at this step still hit NaN, the
last of them at iteration 1542 (2026-10-02, wandb `20261002_111801-mhpk1sas`),
~90 iterations after the goal curriculum reached its 45° ceiling. That one was
launched with `--enable-nan-guard` (`env.sim.nan_guard`, mjlab), which buffers
the last 100 physics steps plus the model and writes both out at the first NaN,
so the blow-up is no longer a guess. **It is not the hand — it is the floor.**

| physics step | object z | \|v\| | \|ω\| | |
|---|---|---|---|---|
| 170685 | 0.502 | 2.05 | 91.6 | already clear of the hand, **zero** object↔hand contacts |
| … | ↓ | ↓ | ↓ | free fall, 76 steps = **3.8 control steps** |
| 170761 | 0.049 | 3.25 | 153 | last step before impact |
| 170762 | 0.042 | 3.38 | **305** | hits the terrain; ω doubles in one step |
| 170778 | 0.349 | 133 | 3669 | bouncing back up, already non-physical |
| 170780 | **−18.97** | 7983 | 454123 | NaN |
| 170784 | −304.5 | 41111 | 2289742 | outside the model |

All six contacts at the NaN step are `terrain ↔ object_hammer` /
`object_hammer_head`; the hand is not in the contact list for the entire
window. Contact-point speed at impact is ~10 m/s, i.e. 26 mm of travel per
2.5 ms step against a **1 mm** `_HAMMER_SOLIMP` width, so the solver tunnels and
ω runs 153 → 454123 rad/s in 14 steps. This is why coarser steps are worse and
why nothing in the reward or reset distribution mattered.

`cage_drop` structurally cannot stop it: it needs `CAGE_DROP_MAX_OUTSIDE_STEPS`
= 10 *consecutive* outside-the-cage control steps and the whole flight is 3.8,
so the window is longer than the fall. `nan_detection` is therefore registered
as a third termination (`mdp.terminations.nan_detection`, wrapping mjlab's
`NanGuard.detect_nans`). It is a survival net, not a task constraint: mjlab
computes terminations before `_reset_idx` and observations after
`sim.forward()`, so a poisoned env is recycled inside the same `step()` and the
observation handed to the learner stays finite — the episode is discarded and
`Episode_Termination/nan_detection` counts how often. Cost is 100 µs per control
step at 8192 envs (~0.01% of a 22 s iteration). It does nothing about *why* the
object leaves the hand at 875 rpm; that is still open.

## Observations

Policy group: **225 dims**. Critic group: **440 dims**. History length 3,
`flatten_history_dim=True`, so history is **term-major** — the term order is the
contract, not the widths. (The eval tooling reproduces this order by hand and a
term in the wrong slot is correctly sized and silently misaligned.)

| Policy term | Shape | |
|---|---|---|
| `noisy_joint_angles` | 63 = 3×21 | noise scales with the curriculum's current limits |
| `qpos_error` | 63 = 3×21 | joint target error |
| `cube_pos_in_tag` | 9 = 3×3 | |
| `cube_ori_error` | 18 = 3×6 | 6D rotation encoding |
| `goal_pos_err_in_tag` | 9 = 3×3 | both cube and goal re-expressed in the **current** tag frame |
| `action_history` | 63 = 3×21 | |

`cube_ori_error`'s noise is `noise_std * (rot_limit_env / ROT_LIMIT_MAX_RAD)`
(`mdp/observations.py:204`), so the *range* is the normaliser as well as the
ladder's ceiling: at the same rung the 2026-10-12 cap (180° → 80°) multiplies the
injected noise by **2.25**, and only a run that switched task definitions should
be read across it.

Critic adds, after the six above: `true_joint_pos` (63), `true_joint_vel` (63),
`fingertip_positions` (45, scaled 5.0), `cube_pos_in_tag_clean` (3),
`cube_ori_error_clean` (6), `goal_pos_err_clean` (3), `cube_linvel` (3),
`cube_angvel` (3), `pert_dir` (3), `pert_velocity` (6), `state_progress` (4),
`cage_counter` (1), `dr_params` (6), `palm_rot_6d` (6).

**The tag frame is not the palm frame.** It is a fixed rigid transform of it
(`TAG_IN_PALM_POS`, `TAG_IN_PALM_QUAT_WXYZ = R_y(+90°)`), mirroring the physical
AprilTag a real deployment would track. Everything the policy sees about the
cube and the goal is expressed there.

`goal_pos_err_in_tag` re-expresses **both** the cube and the goal in the current
tag frame, so the error vector is measured inside the hand. A goal frozen in the
tag frame at sample time would stop following the hand the moment the wrist
moves.

## Action

| Property | Value |
|---|---|
| Term | `JointPositionOffsetEMAAction` |
| Dim | 21 — one per joint, all individually driven, no coupling |
| `action_scale` | 0.5 |
| `ema_alpha` | 0.5 |
| `warmup_time_s` | 0.4 |
| Clamp | ±1, then clip to soft joint limits (`soft_joint_pos_limit_factor = 0.9`) |

The hand is **fixed-base mocap**: root writes go through `write_mocap_pose_to_sim`
because `write_root_link_pose_to_sim` raises on a fixed-base entity. During
warmup the EMA action holds the reset pose, so every episode starts from the
sampled grasp rather than from whatever the first policy output happens to be.

The robot root is `pos=(0,0,0.5)` with `rot = R_y(−90°)`, which turns the palm
frame's +X (palm normal) onto world +Z: **palm up, fingers pointing world −X**.
Gaia20 used `R_y(−110°)`; the extra 20° was tuned for Gaia20's cage and is
deliberately dropped here. Palm-frame axes: **+X = palm normal, +Y = finger
spread, +Z = along the fingers**.

## Reward

POISE's shape, `10·(r^pose + r^goal) + 0.05 r^grasp − 80 d_t − 0.10‖τ‖² −
0.15(τᵀq̇)²`, with two substitutions.

**Every weight below is a constant in `config/pose_reach_config.py` §2** — that is
the file to edit, and `test_every_registered_weight_is_the_config_knob_of_the_same_name`
is what keeps the table and the registration the same thing.

| Term | Weight | |
|---|---|---|
| `cage_escape` | −80.0 | the paper's `d_t` |
| `pose_reach` | **10.0** | `r^pose`, an exponential on the rotation error |
| `goal_completion` | **10.0** | Eq. (7)'s `s_t` |
| `torque` | −0.10 | Eq. (10) |
| `power` | −0.15 | Eq. (10) |
| `palm_contact` | −0.5 | **ours, not the paper's** |

**The 10.0 is a departure from the paper, and it is the only one.** Eq. (10) writes
`r^pose` and `r^goal` with no coefficient, so the paper's reading is 1.0 — the
value this task shipped originally. `POSE_REACH_WEIGHT` / `GOAL_COMPLETION_WEIGHT`
(§2) now scale *both* dense terms against the paper's own penalty block, which stays
at its literals; `mdp/rewards.py`'s `DENSE_REWARD_SCALE` is the paper-side literal
those two are compared against. Ratios *inside* the pair (Eq. (5)'s 1/6 : 1/4, Eq. (7)'s 0.5 : 45)
are still the paper's; every ratio *between* a dense term and a penalty is now
10× what the paper specifies. The scale was **5.0 until 2026-09-24 and 10.0
since**, so a run either side of that date is not comparable on any of these.
Two consequences are worth carrying in your head:

- **the palm tax falls from 120 % to 12 %** of a maxed `r^pose` (it was 24 %
  while the scale was 5.0) — `palm_contact`'s 0.5/step no longer exceeds
  `r^pose`'s ceiling, so cradling the cube is deterred ten times less than the
  paper's sizing intended. `test_the_palm_tax_ratio_is_pinned` holds the number;
  if palm-cradling shows up in the success diagnostics, move
  `POSE_REACH_WEIGHT` and `PALM_CONTACT_WEIGHT` (§2) against each other — at
  10.0, a weight of 4.1667 is where the charge takes a whole `r^pose` again;
- **one goal (450) is now worth 5.6 drops (80)**, where a drop used to be worth
  1.8 goals. That is a change in what the reward says matters, not a rescaling.

**`0.05 r^grasp` is not registered.** The `grasp_quality` mathematics (Eq. 8–9:
friction-cone discretization, bidirectional min, generalized mean) is implemented
and tested against a live env, but it enters as a *metric*, not as a reward term.

**`palm_contact` exists because `Q_t` cannot do its job on this hand.** Measured
grasp quality on a GaiaPro pinch sits at 0.014–0.038 against a 0.05 weight — the
term is present and effectively inert. The palm penalty prices the one failure
the fingertip terms miss: carrying the cube on the palm face instead of in the
fingers. The grasp collector asks the same question, geometrically: the object's
centre must sit at least 0.04 m out along the palm normal. (It read the palm force
against a 0.05 N ceiling until 2026-09-24, and the geometric floor was 0.06 m
until 2026-10-12 — see the acceptance criteria below.)

**`r^pose` is a ladder, not a smooth exponential.** `sigma` is a step function of
the rotation error (15/20/30 mm at the 25°/45° boundaries). This is deliberate
and it has a consequence worth knowing: the *position* goal distribution depends
on the orientation error at the moment of the draw, so the same physical pose
can be given different position goals at different times.

`cage_counter` is shared ownership between the `cage_drop` termination and the
`cage_escape` reward, and the counter's semantics are pinned by a test: +1
outside the cage per step, −0.5 inside as decay, clamped to [0, 15].

## Termination

| Term | Time out | |
|---|---|---|
| `time_out` | yes | 400 steps |
| `cage_drop` | no | fires when the counter reaches 10 |

The cage predicate is the AABB of the 22 escape bodies' **origins** plus a
10 mm margin, with an extra 30 mm on the +z face.

`cage_drop` is **not** the same rule as the goal workspace, and the two disagree
on the reference grasp by a wide margin: **49 of 64 envs fail `cage_drop` at the
tuned reference pose** (57 of 64 with the margin at 0), because a cube pinched at
the fingertips has its centre 10–15 mm outside that box by construction. The goal
workspace is the palm-frame box of the next section, and it judges a different
instant — the settled snapshot, five steps in, where it admits 99.1 % of
candidates. Confusing these two is the single easiest mistake to make in this
task.

## The 6D goal

### Rotation half

A rotation of the curriculum's current amplitude about **one fixed axis**: the
palm-frame x, which is the palm normal, so on this hand the goal is the object
spun in place about the vertical — yaw, and only yaw. `sample_goal_rotation`
composes it on the *left* (`Rot(u_palm, amp) ⊗ object_quat_palm`), because a fixed
axis means fixed relative to the **hand**; with the paper's uniform axis the two
sides give the same distribution, so the side only becomes visible once the axis
is restricted. `GOAL_ROT_AXIS` is the knob (`None` restores the uniform draw, and
`GOAL_ROT_AXIS_BOTH_SIGNS` picks whether both signs are sampled).

**2026-10-12, user-set.** The ladder stalled at 85° over several runs, so the task
is now defined as the range the policy is actually being asked to earn instead of
the paper's full SO(3): one axis, 0–80°. Everything that reads the goals inherits
it — the ghost, the observation error, the eval-time comparison — and the two
things that are *not* the goal distribution but ride on `ROT_LIMIT_MAX_RAD` are
called out where it is defined.

No feasibility test — any orientation is reachable in principle by regrasping, and
the criterion is what decides whether it was reached.

### Translation half: anchor → offset → backstop

The position goal is **anchor + offset**, in the palm frame:

1. `anchor` = the cube's current position in the palm frame.
2. `anchor` is **projected into the workspace** (`project_into_workspace`).
3. `offset` is drawn with `sample_admissible_goal_offsets` from the *projected*
   anchor, magnitude-bucketed and rejection-sampled.
4. `goal = anchor_projected + offset`, and if the draw was exhausted without an
   admissible offset, the **goal itself** is projected as a backstop.

Step 2 is the change this document is mostly about; see the next section.

### Amplitude buckets

| Bucket | Probability | |
|---|---|---|
| `BUCKET_NEAR_BOUNDARY` | 0.6 | near the current limit |
| `BUCKET_EXPOSED` | 0.3 | mid-range |
| `BUCKET_AT_LIMIT` | 0.1 | at the limit — the curriculum's frontier probe |

**Stage 1 is degenerate.** Both axes start at or below their step
(`ROT_LIMIT_START_RAD = 5°` ≤ `ROT_LIMIT_STEP_RAD = 10°`, same for translation),
so the mixture collapses to `0.9·U[0, L] + 0.1·L`. That is the intended shape of
a first stage — almost everything near zero, a tenth exactly at the limit to
probe the frontier.

The redraw budget is `DEFAULT_MAX_ATTEMPTS = 16`. Exhausting it does not hang and
does not bias silently: the last draw is taken and the fact is counted (see
`goal_redraws_exhausted_frac`).

### The handle-off-wrist-z constraint (2026-10-23)

**User-set requirement:** a goal may not put the hammer's handle within 30° of
**the palm frame's `z`, which is the direction along the fingers**. It applies to
training and to `play_rsl_rl.py`, and it is on the *goal*, not on the grasp: a
goal that leaves the handle lying along the fingers is refused and redrawn.

It lives on the family, not on the task. `ShapeFamily.handle_axis_local` carries
the handle's direction in the object's **body** frame
(`hammer_cfg.HAMMER_HANDLE_AXIS_LOCAL = (0, 0, 1)`), and
`build_pose_reach_commands` threads it plus `GOAL_MIN_HANDLE_OFF_WRIST_Z_DEG`
(`config/pose_reach_config.py`) into `InHandPoseReachCommandCfg`. The other nine
families leave it `None`, which **short-circuits to the old sampler bit for bit**
— a cube run draws exactly the goals it drew before this existed. That identity
is asserted in `test_goal_handle_constraint.py`.

The angle is folded into `[0, 90]` with `abs` (a handle is a *line*, so head- and
butt-first are the same pose), which is the convention the grasp screen's
`handle_perpendicularity_deg` already uses — except that screen asks the handle
about the palm **normal** (`x`) on a *grasp*, while this asks it about the
fingers (`z`) on a *goal*.

**Why it is nearly a rotation-amplitude cap.** The goal is a yaw about the palm
normal, and the handle is held across the palm: measured over 8192 resets of the
shipped cache, the handle sits a median **87.4°** off the fingers (p05 83.7,
p95 89.7). Yawing by the held angle therefore sweeps the handle *onto* `z`, so
"keep the handle >30° off `z`" is, to first order, "keep the amplitude below
~58°". Measured against the real cache (8192 draws per row, threshold 30°):

| stage limit | draws per goal | frontier (`at_limit`) share | near-boundary share | `left-violating` |
|---|---|---|---|---|
| 45° | 1.00 | 10.0 % | 60.2 % | 0.00 % |
| 65° | 1.90 | 1.40 % | 53.5 % | 0.00 % |
| **75° (current)** | **3.55** | **0.16 %** | **2.6 %** | **0.92 %** |
| 80° (ladder top / play) | 3.90 | 0.09 % | 1.0 % | 1.01 % |
| 180° (curriculum cleared) | 1.11 | 11.3 % | 67.5 % | 0.00 % |

**The cost, stated plainly.** At the current 75° stage the near-boundary band and
the at-limit probe — the two buckets the curriculum exists to read — collapse by
roughly 20× and 60× respectively. The rotation ladder still runs and its limits
are untouched, but it now decides each window on ~0.16 % of goals at the frontier
instead of ~10 %: at 8192 envs and ~2000-step windows that is on the order of tens
of samples rather than thousands, so `rot_judged_rate` is a much noisier estimate
and its 0.40 threshold will be crossed later and less predictably. This is the
**accepted consequence** of keeping the curriculum unchanged (user decision,
2026-10-23), not an implementation defect; the two metrics below are what make it
visible in a log.

**Reading the two new metrics.** `goal_handle_redraws` is the mean number of
orientation draws spent per goal (1.0 = the constraint never fired; 3.5 at 75° is
expected). `goal_handle_rejected_frac` is the residue the 16-draw budget could not
fix — goals that are still valid mixture draws but violate the constraint. It is
~1 % at 75–80°, and a run where it climbs past that means the threshold is not
reachable from the current grasps rather than that the sampler is broken.

**Where the redraw goes.** A rejected row redraws the *amplitude and its bucket*
together, not just the spin sign: both signs cross the forbidden cone, and a goal
relabelled with the bucket of an amplitude it was never drawn at would be measured
against the wrong frontier. The accepted amplitude is the one the returned bucket
describes.

## The workspace

The legal set for a goal centre is

```
{ inside the goal box } ∩ { base_clearance(centre) ≥ radius + base_margin }
```

| Quantity | Value |
|---|---|
| Box | `GOAL_BOX_MIN_M`..`GOAL_BOX_MAX_M` = `[0, 0.08] × [±0.023] × [0.1, 0.135]` m, palm frame, **a literal**. The `x`/`z` ceilings were 0.1 / 0.145 until 2026-10-23 (user-set) |
| `base_margin` | 0.0 (no override anywhere in the repo) ⟹ `need == radius` |
| `radius` | the object's bounding-sphere radius, **per env** (37.24 mm for the 43 mm cube) |
| Base geometry | a triangle soup, 2418 triangles |
| Built from | **env 0**, cached and reused |

Palm frame: `x` is the palm normal, +x *out of* the palm surface; `y` is lateral;
`z` runs along the fingers. The wrist has no actuator and is welded to the world,
so the frame is fixed for a whole rollout and the box is the same object in every
env and every call.

**The box replaced a derived region on 2026-09-24, and the difference is what it
is for.** The region used to be the `geom_rbound` envelope of the hand's own
collision geometry plus `CAGE_MARGIN_M`, which answered "can the fingers reach
this?" — a question that moved with the asset and could not be argued with when a
goal came out somewhere unwanted. The box answers "is this a goal we want?". The
cost is real and worth naming: **reachability is no longer enforced**, so a goal
outside the fingers' envelope is now drawn rather than refused. What is enforced
is containment, and the only thing standing between an unwanted goal and the
sampler is the box's own six numbers.

**The base test is absolute, and it used to be relative.** The retired rule
measured clearance against a 178 mm AABB derived from the reference grasp. It was
removed because the absolute test against that box refused the object's own grasp,
and in relative form it refused 29 % of a 25 600-goal sample with at least 88 % of
those refusals false. The absolute rule is what the collector verifies against and
what `TestTheReferenceIsRepairable` pins — and the two halves disagree on the tuned
reference, which is now the point of that test: the bounding sphere clears the base
by 32–51 mm while the centre sits 10–28 mm **outside** the box, so the pose is
admitted by `project_into_workspace`'s repair rather than by the box. (Both
intervals were measured on the 239.6 mm / 100 g hammer's tuned reference and need
re-measuring after the 2026-10-12 object swap and re-tune.) Demanding
membership instead — the collector's rule until 2026-10-08 — refused the pose it
perturbs around and took the hammer's yield to 0.6 %.

**The distance is unsigned and the triangles have no consistent winding.**
`_BOX_TRIANGLES` winds outward on +x/−y/+z and inward on −x/+y/−z, and meshes are
whatever the asset says. So there is no signed distance and no reliable face
normal — which is why the repair below is a *march* and not a projection onto a
plane.

### Why not project onto the base AABB

Expressing the base as `AABB ⊕ radius` would be closed-form and provably
sufficient. It was rejected on **direction and distribution**, not because the
shell is empty (it is not: the box's faces sit +61.2/+65.4/+63.2/+137.2/+16.7 mm
outside `AABB ⊕ r` on −x/−y/+y/−z/+z, and 33.2 mm *inside* it on +x, so their
intersection is non-empty).

The real objection is that the AABB is only 54.8 × 100.2 × 124.5 mm and its **+x
face cuts through the palm's concavity**: at the reference grasp that face is
15.1 mm from the object while the true mesh distance is 40–86 mm. Projecting onto
`AABB ⊕ r` therefore means pushing the goal to a corner of the legal set *away
from the object* (~22 mm), whereas the radial march moves it ~12 mm in the
direction away from the surface the object is actually resting against — which is
exactly the boundary the acceptance test itself defines.

## `project_into_workspace` — repairing an illegal anchor

An illegal anchor cannot be rescued by any offset of ≤ 30 mm: redrawing changes
the point, never the origin. Measured on the training env (64 CPU envs × 300
steps, zero action = 19 200 env-steps):

| | before (projection disabled) | after (shipped) |
|---|---|---|
| goal illegal | 2871 / 19200 = **14.95 %** | **0 / 19200 = 0.00 %** |
| `goal_inadmissible_frac` | 0.244991 | 0.000000 |
| `goal_redraws_exhausted_frac` | 0.244991 | 0.000000 |
| `anchor_projected_frac` | 0.000000 | 0.212481 |
| `anchor_projection_cap_blocked_frac` | 0.000000 | 0.000000 |
| `anchor_projection_blocked_frac` | 0.000000 | 0.000000 |
| `goal_draws` | 4.775304 | 1.178367 |

Without a backstop the first two counters are the same question asked twice, which
is why they are identical in the left column.

The raw-anchor-illegal rate is 25.93 % (before) vs 27.22 % (after) — **not
comparable**, the two arms have different RNG streams. The decisive line is the
goal-illegal one.

The algorithm:

1. **Fast path.** `positions_are_admissible(pos)` already true ⟹ return the input
   **bitwise**, after only the cheap AABB prefilter and no triangle query. The
   shipped reference grasp takes this path every time.
2. **Short-circuit the over-cap rows** before any triangle query.
3. **Box**: a closed-form inclusive clamp (`torch.clamp`).
4. **Base**, at most `PROJECTION_ITERATIONS = 4` rounds, each querying only the
   rows not yet clean: march `p += u · (need − d + _OVERSHOOT)` where
   `u = (p − closest)/max(d, eps)`, with `u` clipped against the goal box so a
   radial step is not immediately undone by the clamp. If `u` is entirely blocked
   the row is abandoned.
5. The final round's query doubles as verification — no extra triangle query.
6. `moved > cap` ⟹ abandoned; otherwise projected.
7. **All-or-nothing:** an abandoned row gets back its input bitwise, so the
   shipped behaviour is a strict superset of the old one and the two can be
   compared and bisected.

Four states, and the two abandonment reasons are kept separate on purpose —
merging them would collapse "the cap is too small" and "the box is too tight"
into one number and destroy the change's diagnostic value:

| State | Name | |
|---|---|---|
| 0 | `legal` | already admissible |
| 1 | `moved` | repaired |
| 2 | `cap_blocked` | a legal repair exists but exceeds the cap |
| 3 | `blocked` | the box and the base contradict each other |

**`cap = need = radius + base_margin`**, per env. Not a fixed 50 mm: `radius` is
per-env because the nine families differ in size, and a fixed constant would be
1.34× the radius for the 43 mm cube and 2–3× for a small family — permitting a
goal to be moved several body-lengths away. A quantity that only means anything
per-env cannot be capped by an absolute constant.

For a non-penetrating anchor `d ≥ inradius`, so the defect is at most
`radius − inradius` (**15.74 mm** for the cube), and combined with the one-step
exactness proof below, **`cap = need` is never binding on the base half**. Its
expected trigger rate is 0, and any non-zero reading means either "this anchor is
not a grasp pose at all" or "there is a narrow groove" — both worth alerting on.

**One-step exactness where the base is locally convex.** For convex `S` the
variational inequality `⟨u, p−s⟩ ≥ d ∀s ∈ S` gives `|q−s|² ≥ (d+δ)² = need²` for
`q = p + δu`, with `|q−c| = need` — the repaired point lands exactly on the legal
boundary. A cube resting flat on the palm is exactly this case. The iterations
exist for the cases where it fails: narrow grooves (where the escape distance
diverges as `need/sin(α/2)` and **no finite bound exists**), sharp convex edges,
box and base fighting each other, and points inside the material. So
`PROJECTION_ITERATIONS = 4` is **a budget, not a guarantee**, and the honest
statement of the cap is "an upper bound on a *legal repair*, not a guarantee of
success".

`_OVERSHOOT = 1e-4` m exists because the acceptance test is the exact comparison
`d ≥ need` and a radial step lands exactly on the boundary; floating-point
equality would leave a batch of already-repaired rows still judged illegal. It is
a floating-point argument, not a physical margin.

**Autograd was considered and rejected.** `∇base_clearance` is exactly `(p−c)/d`
and one backward pass would produce it for free. It is not usable: the gradient
is non-finite at `d = 0`; the step length needs `d` anyway so the forward pass
cannot be skipped; and the sampling path may run under `no_grad`/`inference_mode`
where `backward()` raises outright. This is written down so that nobody later
"optimizes" it back in.

`d == 0` does not produce NaN: `max(d, eps)` yields a zero direction, the point
does not move, and the row is abandoned rather than corrupted.

### What this changes about the command

The goal is no longer "the object's current position plus an offset of at most
`amp`". After projection, the goal is born with a constant position error equal
to the projection distance — one that finger motion cannot remove.

- In the current training regime that bias is **0**, because the policy rarely
  lets the anchor go illegal; it appears only when the anchor *is* illegal, which
  is the point of the change: it turns "the object is sunk in the palm" into "the
  object is being asked to leave the palm".
- The magnitude is not small. At `sigma = 15 mm` a typical repair (~12 mm) gives
  `r^p = exp(−12/15) = 0.45`; at the cap it is 0.084.
- **`need = 37.24 mm` already exceeds `TRANS_LIMIT_MAX_M = 30 mm`.** A repaired goal
  is a demand no curriculum stage ever covered, and no cap ≥ 30 mm can change
  that. The only mitigation is publishing how often it happens
  (`anchor_projected_frac`).
- Total bound: `|goal − object| ≤ amp + 2·cap` (**104.5 mm** worst case for the
  cube). Readers will assume the bound is `cap`; it is not.
- The rotation half is untouched, and `amp_trans` keeps its curriculum meaning
  only for the **projected** anchor.
- The projection consumes no random numbers, but it changes the accept/reject
  pattern, so **a given seed does not reproduce the pre-change goal sequence.**

### Metrics

Counter pattern: buffer + metrics placeholder in `__init__`, cleared in
`_enter_rollout`, accumulated in `_sample_goal_in_palm`, divided by `goals` in
`_update_metrics`. Missing the clear step means cross-episode accumulation.

| Key | Meaning |
|---|---|
| `goal_inadmissible_frac` | **still means "illegal after everything"** — now ≈ 0 |
| `goal_redraws_exhausted_frac` | the backstop's trigger rate (`~admissible`) |
| `anchor_projected_frac` | how often the anchor needed repair — **the label-distortion rate** |
| `anchor_projection_cap_blocked_frac` | repairs abandoned for exceeding the cap |
| `anchor_projection_blocked_frac` | repairs abandoned because the box blocks them |
| `goal_draws` | mean draws per goal |

**`goal_inadmissible_frac` deliberately keeps its old meaning.** Repurposing it as
"how often the anchor was illegal" would make runs before and after the change
incomparable under the same key — the same class of accident as the pre-existing
metric-alias bug in this file, where `ori_threshold`/`pos_threshold` had to be
`.clone()`d because `CommandTerm.reset` zeroes `self.metrics` in place, handing
the criterion the buffer and making it read `err < 0`.

There are 14 metrics terms in total: `action_delta_rms`, `action_jerk_rms`,
`cage_escape_frequency`, `fingertip_contact_count`, `palm_contact_force`,
`grasp_quality`, `torque_saturation_ratio`, `joint_acceleration_rms`,
`joint_vel_rms`, `cube_height_above_palm`, `finger_collision_frequency`,
`cube_survival_steps`, `success_interval`, `goal_reach_count`.

## Curriculum

Two independent axes, each a ladder, both driven by **one** trigger.

| Axis | Start | Step | Max | Rungs |
|---|---|---|---|---|
| Rotation | 5° | 10° | **80°** | 8 |
| Translation | 10 mm | 10 mm | 30 mm | 3 |

The rotation maximum is the paper's 180° **only** on paper — it is 80° here since
2026-10-12, and the last rung is the clamp to 80 rather than a full step to 85.
The translation row is the paper's unchanged.

| Parameter | Value |
|---|---|
| Trigger | the success rate of the **`BUCKET_AT_LIMIT` bucket only** |
| `success_rate_threshold` | 0.4 |
| `stage_window_steps` | 2000 control steps |
| `min_boundary_samples` | 10 |
| `warmup_windows` | 1 — the window that opens with the process is measured and discarded |
| Progress | per shape family |

Only the at-limit bucket counts, because that is the frontier: a policy can hold a
90 % overall success rate while never succeeding at the hardest tenth of goals it
is given, and the average would hide it.

**`stage_window_steps = 2000` is the fix for a real production failure.** A
previous run climbed the entire 5° → 180° ladder in **20 iterations** and pinned
the task at 180°. The window was being counted in compute calls rather than
control steps, averaging ~44 control steps per rung. The new value is 45× that.
At `num_steps_per_env = 40`, 2000 steps is 50 iterations.

**`warmup_windows = 1` is the fix for the second one, and it is the opposite
mistake.** Splitting the run that was resumed twice (2026-10-04 21:47 → 10-06
21:20) into windows and reading each one's boundary rate: in *each* segment the
only window that ever cleared 0.40 was the first one after the process started.

| Segment | First window | Every later window |
|---|---|---|
| 13950 → 15311 | **0.4835** over 10554 at-limit samples → 85° → 95° | max 0.2085 over 26 windows (mean 0.1898) |
| 15300 → 19078 | **0.4164** over 9870 samples → 95° → 105° | max 0.1679 over 74 windows (mean 0.1499) |

At ~10⁴ samples a window the standard error of a rate is ~0.004, so 0.17 against
0.42 is not a fluctuation. The ladder therefore moved **only when the process
restarted**: every restart handed the policy a rung it had not earned, and the
run went on training at 105° with a measured steady-state rate of 0.15 there. The
mechanism is unidentified — the likeliest candidate is that a process starts from
a synchronized all-envs reset, so every env's first goal is attempted from a
freshly placed object, while a steady-state window is filled by envs at every
point of the episode — but it is over immediately: from the second window on both
segments sat at steady state. Hence one window, discarded.

The discarded window is **published before it is dropped**: `{rot,trans}_rate_mean`
and `{rot,trans}_has_evidence` read as usual, `{rot,trans}_warmup` is 1, and
`judged`/`bumped` stay 0 while `judged_rate` keeps its previous value. So "the
ladder has stopped" has three distinguishable readings — a rate short of 0.4, a
window still filling, or a warm-up window just discarded — and the anomaly stays
visible on every restart, which is where it is worth watching. Set
`env.curriculum.goal_curriculum.params.warmup_windows=0` to gate on the very first
window again (the behaviour before 2026-10-07). Each process start costs one
extra window — 50 iterations — before its first rung can be bought.

**But the window is a floor on a rung, not its cost.** An earlier version of this
section said "the full ladder needs ~900 iterations — it is never the
bottleneck". The 2026-10-02 run measured otherwise. Iterations spent per rung:

| Rung reached | At iteration | Iterations spent |
|---|---|---|
| 15 / 25 / 35 / 45° | 1550 / 1600 / 1650 / 1700 | 50 each — the window floor, four in a row |
| 55° | 2150 | 450 |
| 65° | 4400 | 2250 |
| 75° | not in 6500 | 2099 spent at 65°, rate 0.359 against the 0.40 trigger |

So the ladder is **the** bottleneck, not a formality: the last rung cost 45× the
window. At ~2250 iterations a rung the paper's 65° → 180° would have been 12 more
of them — ~26 000 iterations, ~7 days at the measured 22.5 s/iteration — and the
2026-10-12 cap puts the top at 80°, i.e. **two** more rungs, ~4500 iterations, for
as long as the policy earns them at all. That is the whole reason for the cap: the
runs that stalled spent their wall clock at 85° collecting evidence for a rung
that the 0.40 trigger never bought. The window is what stops the ladder outrunning
the policy; what makes a rung expensive is the policy having to earn 0.4 on it.

**Resuming does not carry the ladder.** `model_*.pt` holds weights, the optimizer
and `common_step_counter` (`mjlab/rl/runner.py` writes `infos={'env_state': ...}`)
and no curriculum state, so a plain resume restarts at 5°. Two ways out, one
automatic:

* **The checkpoint's own `infos` (automatic).** `StellaOnPolicyRunner` adds a
  `curriculum_state` key to `infos` before the parent writes the file, and reads
  it back on `load` (`stella_reorientation/rl/curriculum_state.py`). Inside the
  `.pt` and not beside it — deliberately: `get_checkpoint_path` matches
  `agent.load_checkpoint` with `re.match` and no end anchor and takes the last
  name in sort order, so a sibling `model_1500.pt.curriculum.json` wins the
  pattern `model_1500.pt` *and* the default `.*`, and the resume feeds
  `torch.load` a JSON file. Riding inside the checkpoint also means the ladder
  cannot be out of step with the weights it belongs to, and that it survives a
  W&B upload. The decision window is deliberately *not* stored — it is re-opened
  at the restored step, because the window's clock comes from the checkpoint and
  a window restored from a different one would open in the future. The warm-up is
  re-armed at the same moment and for the same reason a fresh run has one: the
  population a restored process starts from is that same synchronized reset.
  Checkpoints written before this (and any downloaded from W&B) carry no such key;
  that is a no-op with a printed line, not an error.
* **The start params (manual).** `rot_limit_start_deg` / `trans_limit_start_mm`
  (defaults `5` / `10`, the values above) set the opening rung:

  ```
  env.curriculum.goal_curriculum.params.rot_limit_start_deg=65
  ```

The checkpoint's state, when present, wins — the runner loads the checkpoint
after building the env, so the param is the fallback for a hand-picked or W&B
checkpoint.

Log directories from 2026-10-03/04 predate this and hold their ladder only in
`model_*.pt.curriculum.json` siblings. Those files still *poison* checkpoint
resolution, so a resume from such a directory must either name the checkpoint
with an anchored regex (`'agent.load_checkpoint=model_8998\.pt$'`) or sweep the
siblings out of the way — `mkdir -p curriculum && mv *.curriculum.json
curriculum/`, which the reader still finds, since `get_checkpoint_path` resolves
with a non-recursive `iterdir`.

**No DR term is curriculum-ramped, and that is after removing two.** A
`success_curriculum` term was a pure log line — nothing read its attribute back;
the limits come from `AdaptiveGoalCurriculum`. An `adaptive_episode` term drove
disturbance strength toward `target_steps = 800`, which became unreachable when
the episode went to 400 steps: it would have pinned at the 0.05 floor while the
log looked healthy.

The invariant worth keeping: **a rung costs at least `stage_window_steps`.**

## Success criterion

| Constant | Value |
|---|---|
| `success_threshold` | `radians(10)` |
| `pos_success_threshold` | 0.010 m |
| `success_hold_steps` | 20 (1.0 s) |
| `goal_switch_delay` | 2 |
| `goal_switch_timeout` | `0.0` (off) |

Orientation and position must both hold for 20 consecutive control steps, then the
goal is redrawn.

**The criterion is written in four places with no import keeping them in step** —
the training command term, the eval tooling, the criterion test, and the docs. The
compensating control is `test_pose_reach_criterion`, which exists because a real
drift happened: training carried `min(cap, 0.5·L)` while eval carried the caps, and
the two agreed only at full range.

The thresholds used to scale with the curriculum (`min(cap, success_threshold_frac
* L)`) and are now **fixed**. The scaling version would have made the criterion
loosen exactly when the goals got hard.

**`goal_switch_delay = 2` is not arbitrary.** `success_achieved` is seen by the
reward a step late, and `window_timer` is already 1 on the success step. A delay
of 20 paid a second full `0.5·s_t` phase against a goal that had not moved yet; 2
is the smallest value that still lets Eq. (7)'s `s_t` be read.

**`goal_switch_timeout` is off (as of 2026-09-24).** POISE Sec. III retires a
target by being *reached*, never by outliving anything, so training now holds one
goal per episode — the same thing an eval trial holds. Per-episode reach counts
and per-trial success rates are back on the same scale.

It was on at 5.0 s from 2026-09-22 to 2026-09-24. That was not a misreading: with
no expiry a goal the hand cannot reach *is* the episode, so `goal_reach_count`
counts only the goals the policy could already reach, and the `0.0` run
`2026-09-22_12-25-26_PoseReach_Long` measured what that costs (`goal_timer` at 301
of 400 steps, `ori_error` 12–22° against a 15° limit, reward flat from iteration
20, curriculum stuck at 15°). **If `ori_error` and `hold_counter` stop improving
while `goal_timer` climbs, turn it back on.** The full argument is on
`InHandPoseReachCommandCfg.goal_switch_timeout`.

When non-zero it must clear the successful cycle (`success_hold_steps +
goal_switch_delay` = 22 steps = 1.1 s); `__init__` asserts this.

## Domain randomization

Applied at `startup` (per reset) unless noted.

| Term | Target | Range |
|---|---|---|
| `object_com` | cube body | ±3 mm |
| `object_size` | cube collision geom (a **box** — per-world `geom_size` is live) | scale 0.85–1.15 |
| `object_mass` | cube body | scale 0.4–1.6 |
| `robot_friction` | all hand contact geoms | scale 0.7–1.3 |
| `contact_params_palm_thumb` | 5 hardcoded geoms | solref timeconst 1.0–2.0, dampratio 0.8–1.2, solimp width 2.0–5.0, dmin 0.5–1.0 |
| `contact_params_fingers` | non-thumb `link_[2-4]_col` | solref 1.0–2.0 / 0.8–1.2, solimp width 1.0–2.0, dmin 0.5–1.0 |
| `pd_gains` | robot | kp 0.75–1.5, kd 0.5–2.0, log-uniform |
| `robot_dof_damping` | all joints | scale 0.3–3.0, log-uniform |
| `robot_dof_armature` | all joints | scale 0.75–1.3 |
| `robot_dof_frictionloss` | all joints | scale 0.5–2.0 |
| `encoder_bias` | all joints | ±0.01 rad |
| `robot_link_inertia` | all bodies | 0.4–1.5 |
| `robot_link_mass` | all bodies | scale 0.4–1.5 |
| `shape_sampler` | — | publishes `env.active_shape_ids` (see below) |

Reset-mode events: `reset_robot_pose` (pitch −20°…+10°), `reset_robot_joints`
(per-joint offsets relative to the default pose — **sign-flipped versus Gaia20**,
because GaiaPro expresses flexion as negative values), `reset_object_pose`
(±10 mm translation and a **uniform SO(3)** reorientation — see the next
paragraph, this one is not the tuned grasp), `reset_object_disturbance_force`,
`reset_joint_acc_cache`. With a grasp cache active, `reset_grasp_from_cache`
**replaces all three of the pose/joint resets** — in **play as well as
training** since 2026-10-13 (`use_grasp_cache=False` restores the old play
reset).

**`reset_object_pose` is the single-tuned-grasp path in name only.** It puts a
*randomly oriented* object at the grasp site, and physics drops it. Measured over
256 resets of the shipped play cfg before 2026-10-13 (play was the mode that
skipped the cache): object attitude in the palm frame uniform SO(3) — median
pairwise angle 132.5°, 82 % of pairs past 90° — and 56 mm of drift in five
zero-action steps, against 16.9° and 3.6 mm with the cache active. Every goal is
anchored to that attitude (`goal = Rot(±palm_x, amp) ⊗ q_object`), so play was
displaying goal poses the task cannot generate from a grasp, the handle parallel
to the palm normal among them.

Interval event: `object_disturbance_force`, `(2.5, 4.0)` s, speed 0.05–0.15,
warmup 3.0 s.

**The disturbance floor is load-bearing and it is ours, not the paper's.** A hold
needs 20 consecutive steps = 1.0 s and a kick displaces several mm, so the
*shortest* gap must exceed the hold window. The previous `(0.6, 1.8)` s had a
0.6 s floor against a 1.0 s window — the one arrangement a hold-based criterion
cannot survive. Runs on either side of this change are not comparable.

**`robot_geom_size` is popped for GaiaPro, unconditionally.** Every GaiaPro hand
collision geom is a mesh, `dr.geom_size` is a silent no-op for meshes (mwarp's GJK
reads `geom.vert`, never `geom.size`), and the registered pattern matches nothing
on GaiaPro's finger naming anyway.

**Play mode strips 19 DR/disturbance events** by name via `pop(name, None)`,
clears the curriculum, and disables observation corruption.

## Shape families and BPS

Ten families, in registry order:

```
cube_38   cube_43   cube_48     # box collision   -> analytic BPS, size DR live
cyl_42    cyl_51    cyl_60      # native cylinder -> analytic BPS, size DR live
dodecahedron  nailong  ball_4cm # mesh collision  -> frozen BPS table, no size DR
hammer                          # mesh collision, 3 hulls -> same
```

`TRAINED_FAMILY` names the one family the shipped scene builds, and the ten
entries stay in the registry whether or not they are built. It is `hammer` today
(the 172 mm / 66 g hex-shaft hammer, mesh collision, 3 hulls) — it was the
215 mm / 50 g hex-shaft hammer before 2026-10-14, the 239.6 mm / 100 g plastic
hammer before 2026-10-12, `cube_43` (43 mm / 50 g) until 2026-09-30, and before
that a 140 mm / 24 g claw hammer under the same family
name. The cube ladder is anchored to `cube_43` regardless, so the
rungs do not follow the trained object. `cube_43` must reproduce the tuned object
exactly; a test compares the **compiled** geom half-extent and body mass.

**The trained object is not the cube ladder's anchor, in either direction.** Two
independent names (`TRAINED_FAMILY` = what runs, the ladder = the ten rungs),
pinned by `test_shape_families_contract`.

**The cube comes from `object_cfg` (the reorient cube), not `cube_cfg` (the
tip-spin cube).** Switching factories would invalidate the tuned grasp and the
reward margins.

**Why `collision_kind` matters, as measured rather than assumed:** for box and
cylinder, GJK reads `geom.size`, so per-world `geom_size` is live and the
descriptor can be computed from the size the env actually holds. For meshes, GJK
reads `geom.vert` and never `geom.size`, so a per-world size write is a **silent
no-op** — hence the frozen offline table.

**`BPS_DIM = 64` and `R_BPS = 0.06` m, fixed globally.** Two decisions here are
easy to "clean up" wrongly:

1. **The canonical frame is the collision geom's local frame, not the body's.**
   `nailong`'s collision geom is rotated ~90° and offset ~1 mm relative to its
   body; a body-frame descriptor would describe a nailong resting on a different
   face — wrong, plausible, and invisible.
2. **The denominator is the fixed `R_BPS`, never the object's own extent.** POISE
   trains one actor over nine shape-size combinations with no categorical identity
   input, while its DR varies object scale only over ±2.5 %. A per-object
   normalization would **collapse the nine combinations to three**, and nothing
   else in the observation could recover the size.

This does not conflict with `obs_normalization`: that is statistical whitening
applied afterwards; this is geometric normalization that encodes size. Two
normalizations, two jobs. Distances are unsigned on both paths, because mixing
signed primitives with unsigned meshes would be an inconsistency the actor cannot
see but the normalizer would.

**BPS is not yet wired into any runtime observation.** The descriptor, the
committed `(9, 64)` table `assets/objects/inhand_object/bps_table_gaiapro_n9.npy`
(written by `scripts/gen_bps_table.py`), and the tests all exist; the observation
group does not yet consume them. This is Stage-3 machinery.

### Running the nine families in one scene

The nine-family scene parks the inactive objects on a grid (not a stack — a stack
would need >1.6 m of height). Four measured facts hold it up, each of which must
never be optimized away:

1. `sim.reset(env_ids)` restores `qpos0` for every free body.
2. `cfg.init_state` does not reach `qpos0`; it fills the entity keyframe only.
   `qpos0` is the **asset XML's** authored pose, so two instances of the same
   asset are bit-identical. Parking therefore cannot be a model property: **the
   reset event must rewrite all K objects every reset.** This is the one thing
   that must never be "optimized" into writing only the active family.
3. Masking by `contype`/`conaffinity` is impossible — the collision-pair list is
   built once at `put_model` with no world axis.
4. `body_gravcomp` is live per-world, but only if the model already has a gravcomp
   body, because the kernel is gated on `m.ngravcomp`, frozen at **spec compile**.
   Hence `park_spec_hook` authors `gravcomp = 1.0` before compile; after compile
   it is a silent no-op that looks exactly like "the parked object fell out of the
   world".

`shape_ids_for` assigns families **balanced, not randomly** — a random draw can
starve a family for an entire run.

## The grasp cache G

The reset distribution is a collected pool of stable grasps, not a single pose.

| Property | Value |
|---|---|
| Row layout | `n + 11`, shared with every other collector (`npy_grasp_io`) |
| `[0:n]` | joint angles in `sim_joint_names` order |
| `[n:n+3]` / `[n+3:n+7]` | object pos / quat (wxyz) |
| `[n+7:n+8]` / `[n+8:n+9]` / `[n+9:n+10]` / `[n+10:n+11]` | `hand_y_deg` (**degrees**), `size_scale`, `mass_kg`, `axis_idx` |
| In use | the hammer's `cache/cube_grasps_gaiapro_hammer_n20000.npy`, **4 × 32**, from the lightning gate (`20261015-…-v2mesh-172mm-tip-screen`; the 215 mm predecessor was 190 rows and no longer loads — its manifest pins the old mesh digest); the cube's `cache/cube_grasps_gaiapro_n20000.npy` (23 253 × 32) predates it. The 20 006-row collector cache survives as `…npy.stale`, which `resolve_grasp_cache` will not pick (no `_n<N>` suffix) |
| Resolved by | `resolve_grasp_cache(family=...)` — the family's own stem (`grasp_cache_stem`), largest `_n<N>` suffix; unparseable suffix scores −1 rather than raising. Another family's cache is never a candidate |
| Last collection | 23 253 / 32 897 episodes (70.7 %), 23 253 / 25 280 settled candidates (92.0 %) |

`n` is **implicit in the file** — nothing records which hand wrote it. A 20-joint
read of a 21-joint file returns 20 plausible angles and builds the object pose
from the leftover one, so the loader takes `sim_joint_names` and rejects on
length.

**Rows record what the hand settled into, not what was commanded.** The snapshot
is taken at exactly `ep_len == settle_steps`, the first step the strict gate
applies.

### Acceptance criteria

| Condition | Threshold | |
|---|---|---|
| Held | `object_held` at every step | palm or proximal contact counts |
| Fingertips | ≥ 2 tips for ≥ 50 % of the hold window | a *fraction*, because a fingertip count on a friction grasp chatters |
| Off the palm | palm-frame `x` ≥ 0.04 m **at every step** after settling | per-step, and the asymmetry with the tip rule is deliberate |
| Workspace | the settled pose must be admissible | see below |

`hold_steps = 100` (5 s), `settle_steps = 5`. Both changed on 2026-10-12 at the
user's request: the window was 60 steps (3 s) and the floor 0.06 m, and that floor
sat right on the minimum of the tuned hammer grasp's own spread (0.060–0.076 m
across 64 perturbed candidates, mean 0.071), so it was killing good grasps for
sitting a few millimetres deeper toward the palm heel. The floor is 0.04 m now: it
still refuses a hammer resting on the palm face, but only by 0.8 mm — at its
thinnest the hammer is its handle across the flats (12.31 mm), so a palm rest
reaches 39.21 mm out. `test_palm_contact_contract.py` pins that margin.

**Where the object *is* is the condition that cannot be gamed by a fingertip
count.** One finger resting on an object the palm is carrying still counts as a
fingertip; an object down on the palm face is the state the `palm_contact` penalty
prices, and a per-step test of it is not a transient to be averaged away. `x` is
the palm normal, out of the palm surface — the palm face itself sits at 0.0269 m,
so a hammer lying on it reads 0.039–0.047 m against the tuned grasp's 0.071.

**This was a palm *force* ceiling of 0.05 N until 2026-09-24, and the swap is a
deliberate trade.** The force reading was a solver output on a friction grasp —
the same cradle crossed the threshold as the hand moved — and its value encoded
*the object*: 0.05 N is a tenth of one 50 g object's weight, so a new object meant
a new threshold. `x` is read off body poses, is the same number for any object of
any mass, and states the thing the gate means. What is given up is strictness: an
object the palm carries but that has been pushed out past the floor passes the
geometric test where the force ceiling would have caught it. Measured against the
shipped perturbation (64 envs, CPU, 2026-09-24) the two agree closely in practice —
**81.8 % of episodes and 83.6 % of settled candidates** accepted, against
**82.0 % / 85.4 %** under the force ceiling — so the looser rule is not admitting
the case the term exists for. Lowering the floor to 0.04 loosens it one notch
further; the acceptance figures above predate that and the hammer re-tune, so
re-measure them after the next collection.

**The cache in use predates the change.** `cube_grasps_gaiapro_n20000.npy` was
collected under the force ceiling, so re-collecting is what puts the new condition
into the reset distribution; nothing about the file is invalid in the meantime,
it is simply a pool vetted against a slightly different rule.

**The fingertip fraction is a correction, and the history is recorded because of
it.** The fraction was originally calibrated *against a palm cradle*: measured
over 256 envs × 60 steps (the 3 s window in force at the time; it is 100 steps /
5 s now), the "tuned grasp" carried **exactly one** fingertip at
the snapshot and 2+ in only **1.7 %** of hold steps, while `object_held` read 1
throughout — it held the cube cradled in the palm with one finger resting on it.
The gate had to be loosened to accept the reference at all, and **20 000 palm
cradles became the reset distribution**. Re-tuning the initial grasp to sit on the
fingers is what would make the strict `2 tips / 50 %` version legible.

### The workspace rule **rejects** what the goal sampler **repairs**

`_starts_in_workspace` asks whether a goal centre could sit at the candidate's
settled cube pose. It is the second implementation of the same predicate, and the
deliberate asymmetry is that it **throws the candidate away** where
`project_into_workspace` **repairs the goal**. A goal is worth repairing; a cached
grasp is worth vetting, because the cache is sampled around a hand-tuned
admissible pose and an outside candidate is off-distribution rather than merely
hard. **It rejects what the task repairs, and that is the decision, not an
oversight.**

What it actually costs is measured and small: over 335 snapshots at the shipped
perturbation (64 envs, CPU) it admitted **332 (99.10 %)** and refused **3 — two by
the box and one by the base**. Box slack at its tightest axis was +10.5 mm at the
median and −1.0 mm at the worst (always `x`); base slack +33.8 mm at the median
and −2.9 mm at the worst. (These were measured with the 239.6 mm / 100 g hammer's
tuned reference; the 2026-10-12 object swap invalidates the run, so re-collect
before quoting them again.) So it is not a filter that catches broken candidates; it
is what makes the acceptance rule *be* the task's workspace rule instead of
assuming it.

**The margin is thinner than the cage's was.** The `x` wall at 0.100 m sits within
a couple of millimetres of where this collector's candidates settle, and `x` is
the only axis with a negative slack anywhere in the run — the old cage carried
+17.1 mm here. The reference's *authored* pose, which is not an instant this
condition ever judges, is 0.0–9.6 mm past that wall on 3 of 4 envs; the five
settle steps pull it back inside, which is why admission is 99 % and not 25 %.
Re-tune the grasp or widen the perturbation and this is the number to re-read.

### Collector traps

- **Uniform SO(3) is a broken grasp, not a perturbed one.**
  **0 of 26 000 episodes survived at a uniform draw** against a 98 % settle rate:
  a uniformly re-oriented cube starts up to ~2 cm interpenetrating while the
  fingers stay at the tuned pose. The collector nudges the cube around the tuned
  grasp's own pose instead (10°, 5 mm).
- **The candidate must be commandable by one constant action**, so joints are
  clamped to `±action_scale` from the default.
- **Saving must run before resampling for the same envs**, inside one event.
  `EventManager.apply` runs reset terms in registration order; registering the
  sampler separately ahead of the saver zeroes the counters before the commit
  reads them, and the run reports **0 grasps out of thousands of episodes with
  every condition apparently satisfied**.
- **`shape_sampler` must be put back** after dropping all startup events by mode,
  or the first reset raises `AttributeError: env.active_shape_ids is not set` —
  silently, at collection time, in something CI never runs.
- **`write_hand_root_pose` must add `env_origins`.** Without it every hand sits at
  the global origin while the cube sits in its own env slot, which measured **0
  contacts on every candidate in thousands of episodes**.
- **`carry_object_with_hand` must use the world-frame delta** `q_new · conj(q_old)`.
  The body-frame delta is right by accident for a pure-Y root rotation and breaks
  the moment the root gains a tilt.
- **`cage_drop` is inert in the collector** — its only counter writer is a reward
  the collector strips — so it takes its "no counter, no drop" branch while a
  third of candidates sit outside that cage.

### The lightning route: a second producer of the same file

> **The numbers below are the 215 mm hammer's, and the shipped cache is no longer
> that one.** The 2026-10-14 swap to the 172 mm `画个锤子 v2` invalidated the pool
> (its candidates are grasps on a surface that no longer exists), so the route was
> re-run end to end against a **new 11 112-candidate pool**
> (`.tmp/lh-v2-pool.jsonl`) and now ships a **4-row cache** under evidence
> `20261015-…-v2mesh-172mm-tip-screen`. Read the 60° bucket table, the ρ ≈ 0.078
> and the 258/190 counts as the derivation of the *old* threshold, not as a
> description of anything in use. What the new pool says about that threshold is
> in "The handle screen" below, and it is not flattering.

> **The new cache is 4 rows, of which 3 are distinct poses.** Rows 2 and 3 are the
> same anchor to 0.00 mm / 0.04°. Coverage is comparable to the old 190's
> (pairwise object-orientation spread 128–154° against a 108° median), but the
> count is not: the three screens together keep 0.036 % of the pool. See
> "Why the new cache is four rows" below before treating this as a regression.

The collector above is a physics scanner, and one of its acceptance criteria is
that **the candidate must be commandable by one constant action** — joints within
`±action_scale` of the default posture. That bounds what it can ever find. A
contact-field search run outside this repo (POISE's `lightning_grasp`) has no such
bound, so it reaches grasps the scanner cannot, at the cost of an import-and-qualify
step. Four scripts, run in this order, all with `--help`-documented flags:

| Script | Produces |
|---|---|
| `scripts/import_lightning_grasps.py` | `.npz`: `q_rad (N,21)` / `object_pos_m` / `object_quat_wxyz`. Rearranges only — **never** writes a 32-column cache, **never** marks anything qualified |
| `scripts/validate_lightning_import.py` | Per-candidate JSONL + summary. Static only: `strict_geometry_valid` (≤ 0.2 mm penetration, ≥ 2 fingers) / `relaxed_geometry_valid` (≤ 1.0 mm) / `invalid`. Summary stays `qualification_status: "not_qualified"` |
| `scripts/validate_lightning_paper_gate.py` | The static screens (joint limits, handle orientation, penetration, goal-box membership), the 2 s **minimum** dynamic hold (run at 3 s), and the contact screen, plus the **only** writer of a cache + manifest (`--passed-cache`) |
| `config/gaiapro_hand/hammer_lightning_constants.py` | The four trailing row constants and the evidence id, so the writer has no private copy |

The upstream npz is `q (N,21)` plus `object_pose (N,4,4)` = `hand_base_from_object`;
the importer applies `world_from_hand_base` (from `scripts/gaiapro_grasp_scene.py`,
which deliberately does **not** import the tuned pose-reach init state — the search
scene must not depend on the artifact it produces).

**The gate drives candidates with the reference on.** This is a deliberate
divergence from the upstream gate, which left the reference at `default_joint_pos`
and flipped it only for training — making that gate a *reachability* filter: a row
further than one `action_scale` from the default is uncommandable (`process_actions`
clamps to ±1), so exactly the diverse grasps the search exists to find would be
rejected for a reason that says nothing about whether the grasp holds. The question
is "does this survive when the hand is told to hold it", which is about the row, so
the reference moves to the row here too. See `## Action` for `reset_reference`.

### The handle screen: the one criterion about orientation

Every other criterion constrains *where* the object sits — penetration, contact
count, cage membership, anchor repairability. None of them has an opinion about
which way the hammer points relative to the palm, so a candidate whose handle aims
straight out of the palm face — a grip the fingers cannot close around — was
admissible as long as nothing interpenetrated and nothing fell. The gate now
requires the handle to be at least **60° off the palm normal**: `acos(|handle_base
· x̂|) ≥ 60°`, the handle being the object-local ±z axis (`HAMMER_HANDLE_AXIS_LOCAL`,
read off the visual mesh's 172 mm bbox extent) and base-frame x being the palm
normal (`LIGHTNING_HAMMER_PALM_NORMAL_BASE`, the same convention as
`adapter.PALM_CONTACT_NORMAL` and the collector's `COLLECTOR_MIN_PALM_FRAME_X_M`).

**On the 215 mm mesh the 60° was not an invented number.** It is where the 2 s
gate's own survival rate plateaued — qualification rate by handle angle over the
8092-candidate pool:

| handle off normal | pool | qualified | rate |
|---|---|---|---|
| 0–10° | 350 | 2 | 0.57% |
| 10–20° | 382 | 3 | 0.79% |
| 20–30° | 346 | 13 | 3.76% |
| 60–70° | 1352 | 56 | 4.14% |
| 70–80° | 1860 | 78 | 4.19% |
| 80–90° | 1991 | 49 | 2.46% |

The dynamics were already rejecting handle-along-normal grasps at 5–7× the base
rate; the screen writes that preference down and makes it enforceable. It cost 75
of the 258 qualified rows.

**On the 172 mm mesh it has no support at all.** Re-derived over the new pool with
the screen disabled, the same bucket table is flat and slightly *inverted* — 0–10°
4.03 % against 70–80° 2.53 % over a 2223-row stride sample, ~1σ on 85 successes.
The screen's cost, measured on the full pool at the shipped criteria, is not
marginal either: **75° keeps 25 rows where no screen keeps 51.**

The physical reason is the handle. The old one measured 34.00 (x across) × 39.26 mm
(y diagonal); the new one is **18.0 × 15.588 mm** — roughly half. The 60° prior was
compensating for a fat handle the fingers could not close around side-on, and at
this thickness the hand wraps it from any angle, so the preference it encoded has
nothing left to describe. The threshold is **kept anyway** (the user's call,
2026-10-14): it is a shape prior with a documented lineage, and the cost is paid in
row count rather than in correctness. Anyone re-deriving it should start from the
measurement above, not from this paragraph.

The 215 mm cache shipped with **190** rows. The 7 over 183 are not slack in the screen: the
three static screens reproduce to the digit (498 `unrepairable_anchor`, 3749
`initial_penetration`, 2889 `handle_not_perpendicular`), so what moved is the
rollout. Re-running the identical gate on the identical input changed 53 of the
~2000 rows that reach the env, 2.6 %, in both directions (`cage_drop` ↔
`qualified` 26/17, and 10 more against `no_final_contact`). Most likely the screen
itself is the cause: the gate builds one env and resets it per candidate, so
filtering candidates out shifts the reset RNG stream for every candidate after
them. Either way, **`qualified` is reproducible as a rate, not row-for-row** — do
not read a difference of a few rows between two runs as a change in the policy or
the task.

**It is a shape prior, not a stability fix.** Rank correlation between the handle
angle and the gate's own `max_angular_speed_rad_s` is **0.078** (0.009 against
`max_linear_speed_m_s`). Whatever is behind the "shakes but does not rotate"
behaviour on the qualified cache, it is not this, and no threshold on this axis
should be picked hoping to move it.

Enforcement is stella-side only. Upstream's
`RobotInterface.get_canonical_space()` returns a **position** box with no
orientation hook, so the search samples handle direction freely and the screen can
only happen after — as a static classification in the gate, ahead of
`initial_penetration` because it is the cheaper test and the one a rejected row
would have to satisfy first. The threshold is also written into the manifest and
re-checked on load, so a cache qualified before the screen existed is a build error
rather than a cache that quietly loads with no orientation guarantee.

### The contact screen: the one criterion about *grasping*

The gate could not tell a grasp from an object lying on the palm, and this is
structural rather than a threshold that was set too loose. Its hold test is
satisfied by anything that stays in the hand, and `_has_hand_contact` is a
three-way OR that **counts a palm force** — so an object cradled on the palm
passes three seconds of "hold" with no fingertip on it at all. Measured over the
172 mm pool, about half of every set the gate passed was that: 12 of 25 at the
shipped criteria, 26 of 51 with the handle screen off.

The screen is the collector's second acceptance condition, imported rather than
reinvented: **at least `min_tip_contacts` (2) fingertips touching for at least
`min_tip_contact_frac` (0.5) of the hold**, computed per step. The per-step form
matters and the mean would not do: over the 25 rows that reached the screen, mean
tip count and `frac(≥2)` disagree exactly where it counts — a row with **`mean`
1.00 and `frac` 0.00** is one fingertip resting on the object for all three
seconds. A `mean ≥ 1` screen would have passed 13 rows, 9 of them that kind.

The finalists split cleanly, which is why the threshold sits where it does:

| `frac(≥2 tips)` | rows | mean tip count |
|---|---|---|
| 0.98 / 0.97 / 0.97 / 0.53 | **4 — kept** | 2.97 / 2.03 / 1.97 / 1.63 |
| 0.47 / 0.47 / 0.42 / 0.37 | 4 | 1.2–1.6 |
| ≤ 0.12 (14 of them exactly 0.00) | 17 | 0.00–1.03 |

It is written into the manifest and re-checked on load like the other thresholds,
and its weakening is the one that would be **invisible downstream** — a cache that
admits palm rests trains exactly like one that does not — so the contract tests
pin it directly.

### Why the new cache is four rows

All three screens, on the full 11 112-candidate pool:

| classification | candidates |
|---|---|
| `handle_not_perpendicular` | 7412 |
| `initial_penetration` | 2407 |
| `outside_goal_box` | 1126 |
| `cage_drop` | 141 |
| `insufficient_tip_contact` | 21 |
| `no_final_contact` | 1 |
| **`qualified`** | **4** |

Each screen priced on its own, same pool, changing one thing at a time:

| criteria | qualified | marginal cost |
|---|---|---|
| box + 3 s + tips, handle screen **off** | 51 | — |
| box + 3 s + tips, handle screen at 75° | **25** | −26 |
| 75° + 3 s + tips, box screen **off** | 128 | −103 |
| 75° + box + tips, hold at 2 s | 30 | −5 |
| 75° + box + 3 s, tip screen off | 25 | −21 |
| **all four (shipped)** | **4** | |

So the box screen is the expensive one (128 → 25) and the only one with *positive*
signal — among rows that reach it, in-box qualifies at 15.0 % against out-of-box
9.1 %, a 1.65× enrichment. The handle screen is the second most expensive and the
only one with **no** signal (see above). The tip screen costs 21 of the 25 that
reach it and is the one that decides whether the remaining rows are grasps.

This is a small cache and it is worth being plain about why: 0.036 % of the pool
survives the conjunction. The lever that would change it is **a larger pool** — the
upstream search yields 143–278 candidates per run — not a looser screen. Coverage
is not the problem (the 4 rows span 128–154° of object orientation); count is.

At four rows the "`qualified` is a rate, not a row list" caveat stops being a
footnote. The gate builds one env and resets it per candidate, so every screening
decision shifts the RNG stream for the candidates after it, and re-running the
identical command on the identical input has already been observed to move 2.6 %
of the rows that reach the env. **Expect a re-run of this exact command to land on
3–5 rows, not on these 4** — and do not read that difference as anything having
changed. What is stable is the criteria and the two facts the rows were screened
for (handle angle, box membership), both of which reproduce to the digit.

### Provenance, and why the two settings are derived rather than hardcoded

A cache is qualified or it is not, and the **manifest's presence is the record**.
`config/gaiapro_hand/env_cfgs.cache_provenance_settings` reads it: no `.json`
sidecar → `(cache_validation=None, action_reset_reference=False)`, i.e. a collector
cache, the historical behaviour, bit-identical. A manifest beside the `.npy` →
`("qualified", True)`. Both callers pass `"auto"`, so dropping the pair into
`cache/` is the whole promotion.

The two flip **together** on purpose: `action_reset_reference=True` reinterprets
what a policy's outputs *mean* (zero action = hold the row, not hold the default
posture), so **a checkpoint trained against a collector cache must not be resumed
against a qualified one** — the weights are not wrong, the action semantics are.

The honest limit: delete a manifest by hand and a qualified cache reads as a
collector cache. The reverse direction is caught — `payload_sha256` is verified
**before** `np.load`, so an edited payload is refused by the hash, not by numpy's
magic-number check. `cache_manifest_expectations()` is the single place that decides
what a manifest must match, shared by the writer (the gate) and the reader (env
build), so the two cannot drift; `test_grasp_cache_contract.py` pins the 16-field
set, the hammer's mesh digest, that the gate writes exactly that set, and that a
cache may not claim weaker thresholds than the gate it names.

**The manifest check is deferred for the registered cfgs.**
`config/gaiapro_hand/__init__.py` builds both task cfgs at **import** time, so
anything that makes this check raise makes `stella_reorientation.tasks`
unimportable — and that takes out every tool, including
`validate_lightning_paper_gate.py`, the one script that can write a manifest the
check would accept. A repair tool locked out by the breakage it repairs. (The same
worry already shaped `cache_provenance_settings`, which classifies by *presence*
rather than by constant so a missing manifest cannot brick the import; a **stale**
manifest reintroduced it.)

So the four registered cfgs pass `defer_cache_validation=True`, which skips the
check while the cfg is assembled and lets it land at the first reset, where
`get_grasp_cache_state` makes the identical call once per env — before a single
training step. Only the verification is deferred: whether a manifest exists is
knowable without trusting it, so a deferred cache still builds in the qualified
regime with `reset_reference` on. Every other caller — the collector, the gate,
the tests, anything passing `grasp_cache_file` by hand — is unchanged and still
fails while the cfg is being assembled.

Not hypothetical: adding the handle screen is exactly what broke it. The new
whitelist field made the shipped manifest stale, and on 2026-10-14 the gate could
not start until the package was importable again.

## Evaluation and export tooling

| Script | |
|---|---|
| `scripts/eval_success_rate.py` | success rate in MuJoCo; core in `tooling/eval_core.py` |
| `scripts/export_onnx.py` | checkpoint → ONNX; core in `tooling/onnx_export_core.py`, unit-tested without a sim |
| `scripts/view_task.py` | dummy-policy viewer for model/collision inspection |
| `scripts/visualize_frames_viewer.py` | palm-frame axes across four wrist orientations |

### Documented divergences from training

1. **Goal amplitude.** Eval draws a plain uniform full-range offset where training
   uses the curriculum's boundary-weighted 0.6/0.3/0.1 mixture. The first line to
   look at if eval and play ever disagree.
   **The rotation half is no longer just an amplitude simplification.** Eval still
   draws `random_quat_uniform()` with a **≥90° floor** (`tooling/eval_core.py:491`),
   where training since 2026-10-12 asks for a single palm-frame axis at ≤80°. Eval
   is therefore asking every trial for a rotation the task no longer contains:
   arbitrary axis, and *below* the floor is unreachable rather than easy. Expect an
   eval number near zero that says nothing about the policy — mirror
   `sample_goal_rotation` and the stage limit there before reading one, and compare
   eval against eval only.
2. **No workspace projection on the eval goal.** Eval draws an unconstrained
   offset, so it can ask for a goal the object could not reach. Left alone
   deliberately: eval wants the success rate under the goal distribution the
   *task* defines, and filtering it to the reachable subset would raise the number
   in a way that means nothing on hardware. It would also need a workspace this
   module deliberately does not build.
3. **Goal expiry is not mirrored, and the divergence is live again as of
   2026-09-22.** Training re-draws a goal outliving 5 s; an eval trial *is* one
   goal. So one 20 s episode can hold up to 4 goals while a trial holds 1. **The
   two rates are not on the same scale; compare eval against eval.**
4. **Criterion constants are duplicated literals**, not imports, because the
   tooling deliberately does not compile the training package. Pinned by
   `test_pose_reach_criterion`.
5. **No DR in the eval scene** — nominal authored physics, consistent with play.
6. **Eval's `J` comes from the built scene, not a literal.** It used to be a
   literal 20, which made every real GaiaPro checkpoint fail the obs-size check.

The eval drop threshold is `cube_z < default + drop_height` with
`drop_height = −0.15` m. The obs builder backfills the first post-reset frame
across the whole history, matching `CircularBuffer.append()`.

**The ONNX exporter's policy-class guard was inert for every mjlab run** — it read
`agent_cfg["policy"]` while mjlab serializes under `agent_cfg["actor"]`, so the
lookup returned `{}` → `None` and the check passed vacuously exactly when it
mattered. It also used to drop unmatched checkpoint keys silently. Both are now
loud refusals. HORA policies have their own exporter.

## Reproducing

```bash
# Collect the grasp pool (only needed when the cached pool is absent or stale).
# 8192 envs / 20 000 grasps took 39 s on one RTX 4090.
pixi run python scripts/gen_grasp_pose_reach.py --num-envs 8192 --target-count 20000

# Train. Training picks up cache/cube_grasps_gaiapro_hammer_n<N>.npy automatically
# (largest N, trained family only) and prints "[gaiapro] grasp cache G: <name>" when it does.
pixi run python scripts/train/train_rsl_rl.py \
  --task GaiaproHand_PoseReach \
  agent.logger=wandb
```

**Check the first log line.** If it says `fallback` instead of
`[gaiapro] loaded tuned grasp...`, the hand is at its home pose and there is **no
grasp at all** — measured: 0 fingertip contacts, cube sank 11 mm onto the palm
over 5 s. The fallback exists so CI (where `cache/*.npy` is gitignored) can build
the task, not so a training run can start from it. Re-tune with
`scripts/tools/pose_editor.py --hand gaiapro --object cube_reorient`.

Resuming after a crash or a finished run — see
[Curriculum](#curriculum) for what the ladder does across a restart. Note that
`max_iterations` is **how many more iterations this session runs** (`rsl_rl` does
`range(start_it, start_it + n)`), not an absolute target:

```bash
export WANDB_MODE=offline
./.pixi/envs/deploy/bin/python scripts/train/train_rsl_rl.py \
  --task GaiaproHand_PoseReach \
  agent.resume=True \
  agent.load_run=2026-10-03_20-58-40_PoseReach \
  agent.load_checkpoint=model_8998.pt \
  agent.max_iterations=2500
```
### 接着训
cd /home/cjc/stella-reorientation
export WANDB_MODE=offline
./.pixi/envs/deploy/bin/python scripts/train/train_rsl_rl.py \
  --task GaiaproHand_PoseReach \
  agent.resume=True \
  agent.load_run=2026-10-09_16-23-23_PoseReach \
  agent.load_checkpoint=model_8249.pt \
  agent.max_iterations=5000 \
  2>&1 | tee /tmp/posereach_seg3.log

`load_run` must name the directory the checkpoint is actually **in** — every
resume writes a new timestamped directory, so it is the *previous* segment's, not
the one being created. Drop the `rot_limit_start_deg` line when resuming from a
checkpoint that carries the ladder; the startup line says which rung it read:
`[pose_reach] adaptive goal curriculum: restored from checkpoint at rot 75.0 deg`.
Keep it for a checkpoint written before that mechanism existed (or fetched from
W&B), where the alternative is silently re-climbing from 5°.

If the run directory is one of the 2026-10-03/04 ones that still hold bare
`model_*.pt.curriculum.json` siblings, see [Curriculum](#curriculum) — either
anchor the checkpoint pattern (`'agent.load_checkpoint=model_8998\.pt$'`, quotes
required) or sweep the siblings into `curriculum/` first.

Tests:

```bash
env -u PYTHONPATH ./.pixi/envs/deploy/bin/python -m pytest \
  src/stella_reorientation/tasks/pose_reach/tests -m "not slow" -q
```

## Known limits

- **No trained policy, therefore no success rate.** Everything above is design or
  environment measurement.
- **The 0.00 % goal-illegal figure is a zero-action probe on 64 CPU envs**, not
  training behaviour. It shows the mechanism works; it does not show the policy
  never makes the anchor illegal under load.
- **A repaired goal is a demand the curriculum never covered.** `need = 37.24 mm`
  exceeds `TRANS_LIMIT_MAX_M = 30 mm`; `anchor_projected_frac` is the only
  mitigation and it is a *disclosure*, not a fix. The 0.212 above is the cube's
  zero-action rate; on the 2026-10-08 hammer's cache it reads **1.0**, because the
  tuned grasp sits ~10 mm outside the box and the collector now accepts poses the
  *repair* can fix rather than poses the box contains. Measured at the first reset of
  a 256-env run against that cache: `amp_trans` 10 mm and drawn offset median
  5.6 mm, but **actual travel median 14.2 mm, max 23.5 mm** — 226 of 256 envs start
  further from their goal than the 10 mm position threshold. Stage 1 is a hold when
  the grasp is interior to the box (the cube's was, with 7.9 mm to spare); here it
  is a move, and the curriculum's first rung no longer means what its label says.
- **`PROJECTION_ITERATIONS = 4` is a budget.** Narrow grooves have no finite
  escape bound; the counter for them is `anchor_projection_blocked_frac`.
- **The goal workspace is built from env 0 and reused.** The collector measured
  the resulting approximation at up to **6.1 mm at the shipped perturbation and
  15.6 mm at 4×**. One workspace per env would mean one build per env per episode
  for a rule that refuses 0.7 %.
- **`_starts_in_workspace` is conservative** — the bounding sphere against a flat
  face rejects valid rows (on a 50 mm cube the sphere grazes the palm while the
  flat face is still ~18 mm clear).
- **The `env.active_shape_ids` mechanism runs before startup events.** The
  observation manager calls every observation term at construction to push its
  shape, which is earlier than startup; anything reading `active_shape_ids` at
  build time will not find it.
- **A grasp cache is only valid for the family it was collected on, and the
  runtime used to be family-agnostic anyway.** `shape_families` declared
  `cube_grasps_gaiapro_<name>_n*.npy` while runtime resolution and the collector
  both used the bare `cube_grasps_gaiapro_n<N>.npy`, so the day the hammer became
  `TRAINED_FAMILY` the cube's 20 000 rows were silently replayed onto it: every
  reset put a 140 mm hammer at a 43 mm cube's grasp, the hand closed on air, and
  nothing reported it. Fixed by resolving per family (`grasp_cache_stem`, legacy
  naked stem for `cube_43` only); `test_grasp_cache_contract` pins the isolation,
  the collector/resolver round trip, and the non-overlap with every other
  family's `cache_glob`.
- **Per-family is necessary but not sufficient: a cache is pinned to the *mesh*.**
  The fix above keys on the family name, so replacing a family's object under the
  same name reproduces the original failure with the isolation intact.
  `cache/hammer_initial_state_gaiapro.npy` (the tuned grasp) and
  `cache/cube_grasps_gaiapro_hammer_n*.npy` (a collected G) both carry the *old*
  object's poses, and `resolve_grasp_cache` takes the largest `_n<N>`, so a stale
  file is used in preference to a fresh one. Deleting or renaming both is part of
  the 2026-10-08 plastic-hammer swap, and skipping it is silent: the file parses,
  the mass printed at import is the old one, and the hand closes on air. **The
  reshape and handle lengthening later the same day invalidated both again**, and
  so did the 2026-10-12 swap to the 215 mm / 50 g hex-shaft hammer, and again both
  thinnings of that hammer's handle later the same day (`HAMMER_HANDLE_CROSS_SCALE`,
  0.85 then 0.724), and again the 2026-10-14 swap to the 172 mm / 66 g
  `画个锤子 v2` (no thinning this time — the drawn handle is already slender)
  — each time with no family-name change at all, which is why the rule is stated
  on the mesh, not the family.
- **`min_std = 0.05`, and it is not a floor to raise.** `err / sigma` settles near
  47° per unit, so the 2.5° first stage needs `sigma ≤ 0.053`. A floor of 0.2 caps
  the mean error near 9° and makes stage 1 unreachable — raising it back
  **silently re-blocks stage 1**, and the symptom (a curriculum that never
  advances) shows up nowhere near that file.
- **The disturbance interval is ours, not the paper's**, and runs on either side
  of it are not comparable.
- **`right_thumb_link_5_col` must stay in the hardcoded contact-parameter tuple.**
  It is the thumb's distal pad and the main pinch surface; omitting it does not
  error, it leaves that patch at the default solref/solimp while everything else
  is randomized — "the thumb side occasionally slips for no reason", and very hard
  to attribute.
- **`dr.body_mass` scales mass without the inertia tensor** and emits a warning
  saying so. It is appropriate only for a point mass at the COM.
- **Stale comments to not trust:** `pose_reach_terms.py`'s header still says
  `tip_object_contact` has `num_slots=5 / reduce="mindist"` (the code has
  `num_slots=1`), and `scene_builder.py:222` annotates the robot frame quaternion
  `# (1, 0, 0, 0)` when the value is `R_y(−90°) = (0.7071, 0, −0.7071, 0)`. Both
  statements are wrong about code that is right.
