# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Diverse stable-grasp collector for pose_reach (the cache G).

POISE's task starts *after* grasp acquisition, so every episode must begin from a
stable hand-object state. With a single reset grasp the rollout explores little
beyond what the policy can reach from that one configuration, and other
object-palm poses and contact configurations stay unrepresented. The fix is to
train from a set of diverse stable grasps: sample candidates, perturb them,
simulate under gravity and position control, keep only the ones still holding the
object, and sample resets from what survives.

This module is that collector. It is built **on the training env itself**
(``gaiapro_hand_pose_reach_env_cfg``) so the physics, the contact sensors and the
acceptance criterion are the ones the policy will actually face -- only the RL
machinery (observations / rewards / commands / metrics / curriculum) and the
startup domain randomization are stripped, so a row is validated on nominal
physics. Ported from ``tip_spin``'s ``grasp_gen_env_cfgs`` with five deliberate
differences:

1. **The sampled pose is commanded, not left to a zero action.** tip_spin runs
   zero actions, and since ``target = default_joint_pos + action * scale`` that
   drags every env back to the single tuned pose over the hold window -- the
   collected rows end up nearly identical in their joints. Here the sampled
   ``q_cmd`` is sent as the constant action ``(q_cmd - default) / action_scale``
   for the whole window, so joint-space diversity is real. (With the warmup hold
   adopted at reset, this is exactly what a training episode's first steps do.)
2. **The acceptance gate speaks pose_reach's language.** ``object_held_reward``,
   a fingertip-contact *fraction* and a palm-load ceiling -- not tip_spin's five
   geometric conditions. The fingertip condition is a fraction rather than a
   per-step count because a fingertip count on a friction grasp chatters even when
   nothing was perturbed; the palm ceiling is per-step because a palm carrying the
   cube's weight is not a transient (see ``_grasp_gate``, which also records when
   and why the fingertip requirement was tightened from 1 to 2).
3. **Rejection sampling, not contact optimization.** Rows inherit the contact
   topology of the tuned grasp; the collector does not synthesize new ones.
4. **Candidates are perturbed *around* the tuned grasp, not re-rolled.** The cube
   is nudged rather than re-oriented uniformly: uniform SO(3) about the cube's
   centre is pose_reach's known-bad initial state (fingers at the tuned pose, cube
   turned out from under them) and measured a 0/26 000 acceptance rate. See
   ``_sample_grasp_candidate``.
5. **The workspace rule is enforced on the row, as repairability rather than as
   membership.** A snapshot must be a pose the training path can turn into a legal
   goal: ``project_into_workspace`` has to land it inside the goal box and clear of
   the fixed base without moving it further than its own step cap
   (``_start_is_repairable``). It used to demand the pose be legal *already*, which
   is stricter than anything training does -- the command term repairs an illegal
   anchor rather than discarding it. The training cfg expresses "the object is
   still in the hand" a second way, the ``cage_drop`` termination, and **that one
   is dead here**: it reads ``env._cage_penalty_counter``, whose only writer is the
   ``cage_escape`` reward that :func:`pose_reach_grasp_gen_env_cfg` strips. See
   ``_start_is_repairable`` and the note at the ``grasp_gate`` registration.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import (
  quat_apply_inverse,
  quat_from_euler_xyz,
  quat_mul,
)

from stella_reorientation.assets.objects.inhand_object.npy_grasp_io import (
  grasp_row_slices,
  grasp_row_width,
)
from stella_reorientation.assets.robots.Gaiapro_Right.joint_names import (
  GAIA_PRO_SIM_JOINT_NAMES_21,
)
from stella_reorientation.tasks.pose_reach import mdp
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (
  GAIAPRO_POSE_REACH_HAND_Y_DEG,
  GAIAPRO_POSE_REACH_OBJECT_MASS_KG,
  GAIAPRO_POSE_REACH_SIZE_SCALE,
  grasp_cache_filename,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  TRAINED_FAMILY,
)
from stella_reorientation.tasks.pose_reach.config.pose_reach_config import (
  COLLECTOR_HOLD_STEPS,
  COLLECTOR_JOINT_PERTURB,
  COLLECTOR_MIN_PALM_FRAME_X_M,
  COLLECTOR_MIN_TIP_CONTACTS,
  COLLECTOR_PALM_BODY_PATTERN,
  COLLECTOR_POS_PERTURB,
  COLLECTOR_ROT_PERTURB_DEG,
  COLLECTOR_SETTLE_STEPS,
  COLLECTOR_TIP_CONTACT_FRAC,
)
from stella_reorientation.tasks.pose_reach.mdp.event_utils import resolve_env_ids
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  PROJECTION_LEGAL,
  PROJECTION_MOVED,
  get_goal_workspace,
  invalidate_goal_workspace,
  project_into_workspace,
)

_N_JOINTS = len(GAIA_PRO_SIM_JOINT_NAMES_21)
_COLS = grasp_row_slices(_N_JOINTS)

# Events that must not run while collecting. The interval disturbance would be a
# push the grasp is not required to survive in training either (the policy is),
# and its two reset-mode helpers exist only to service it -- with it gone they
# would assert on state nothing creates.
_COLLECTOR_DROPPED_EVENTS = (
  "object_disturbance_force",
  "reset_object_disturbance_force",
)

# ═══════════════════════════════════════════════════════════════════
# Global collection buffers
# ═══════════════════════════════════════════════════════════════════

_collected_rows: torch.Tensor | None = None
_candidate_row: torch.Tensor | None = None
_candidate_valid: torch.Tensor | None = None
_hold_steps: torch.Tensor | None = None
_tip_hits: torch.Tensor | None = None
_q_cmd: torch.Tensor | None = None
_target_count: int = 0
# Only a default: ``gen_grasp_pose_reach.py`` passes the real name, which is the
# trained family's stem plus that run's target count. Named after the family so a
# cache collected here can only ever be replayed onto the object it was collected
# on (``gaiapro_constants.GRASP_CACHE_STEM``).
_output_name: str = (
  f"cache/{grasp_cache_filename(TRAINED_FAMILY, 0)}"  # the count is the caller's
)
_done: bool = False
_episodes: int = 0
_settled: int = 0


def _set_buffers(
  device,
  num_envs: int,
  target_count: int,
  output_name: str,
  n_joints: int = _N_JOINTS,
) -> None:
  """Allocate the module-level collection buffers for one run."""
  global _collected_rows, _candidate_row, _candidate_valid, _q_cmd
  global _hold_steps, _tip_hits
  global _target_count, _output_name, _done, _episodes, _settled
  width = grasp_row_width(n_joints)
  _collected_rows = torch.zeros((0, width), dtype=torch.float32, device=device)
  _candidate_row = torch.zeros((num_envs, width), dtype=torch.float32, device=device)
  _candidate_valid = torch.zeros((num_envs,), dtype=torch.bool, device=device)
  _hold_steps = torch.zeros((num_envs,), dtype=torch.long, device=device)
  _tip_hits = torch.zeros((num_envs,), dtype=torch.long, device=device)
  _q_cmd = torch.zeros((num_envs, n_joints), dtype=torch.float32, device=device)
  _target_count = int(target_count)
  _output_name = output_name
  _done = False
  _episodes = 0
  _settled = 0


def _get_buffers():
  """``(collected_rows, target_count, output_name, done, episodes, settled)``.

  ``episodes`` and ``settled`` are the two denominators an acceptance rate needs:
  ``settled / episodes`` is how many candidates even got as far as a snapshot,
  ``committed / settled`` how many of those survived the hold.
  """
  return _collected_rows, _target_count, _output_name, _done, _episodes, _settled


def get_commanded_joint_targets() -> torch.Tensor | None:
  """The pose each env is currently commanded to hold, in joint (qpos) order.

  The runner turns this into the constant action to send -- see
  ``JointPositionOffsetEMAAction.command_to_action``. Sending the pose the
  collector sampled (rather than re-deriving a command from wherever the
  simulation happens to be) is what makes the hold window a test of *that*
  candidate. The tensor is rewritten in place on every reset, so a caller must
  not hold on to it across a step.
  """
  return _q_cmd


# ═══════════════════════════════════════════════════════════════════
# Event: sample one grasp candidate
# ═══════════════════════════════════════════════════════════════════

def _sample_grasp_candidate(
  env,
  env_ids,
  joint_perturb: float = 0.15,
  rot_perturb_deg: float = 10.0,
  pos_perturb: float = 0.005,
  action_term: str = "joint_pos",
) -> None:
  """Write a fresh (hand pose, cube pose) candidate and remember its command.

  Three writes, in one event, mirroring ``reset_grasp_from_cache`` on the
  consuming side:

  * the robot root, at the asset default **plus the env origin**, through
    ``mdp.write_hand_root_pose`` (GaiaPro is fixed-base mocap, so the pose goes to
    the mocap fields). The origin part is not optional: ``sim.reset`` restores the
    qpos0 keyframe, which is a single-world pose with no origin in it, so a
    collector that skipped this would leave every hand at the global origin while
    the cube sits out in its own env slot -- 25 cm apart at the first grid spacing,
    which measured 0 contacts on every candidate in thousands of episodes;
  * the joints, jittered around the tuned grasp's default pose by
    ``joint_perturb`` of each joint's soft half-range;
  * the cube, nudged by ``rot_perturb_deg`` about a random axis and
    ``pos_perturb`` metres, **around the tuned grasp's own cube pose**.

  That last one is deliberately small, and deliberately not the uniform SO(3) the
  historical reset used. A uniformly re-oriented cube is not a perturbed grasp but
  a *broken* one: the fingers stay at the tuned pose while the cube's faces turn
  out from under them, so it starts up to ~2 cm interpenetrating, gets ejected,
  and is not held by anything -- which is the very defect this cache exists to
  remove (pose_reach's ``reset_object_pose`` is that uniform draw, and the plan's
  first risk). Measured: 0 candidates survived out of 26 000 episodes at a uniform
  draw, against a settle rate of 98%. Perturbing around the validated pose instead
  asks the question the collector is actually for -- which nearby grasps are still
  grasps.

  The joint jitter is additionally clamped to ``action_scale`` from the default,
  that being the reach of a single constant action: a candidate further out could
  not be commanded back to exactly, and its row would then record a pose the hold
  window never actually tested. At the default ``joint_perturb=0.15`` the clamp
  does not bite (a finger's half-range is ~0.8 rad against an ``action_scale`` of
  0.5), but a larger perturbation must not silently become a different test.
  """
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return

  n = env_ids.numel()
  device = env.device
  robot = env.scene["robot"]

  root_state = robot.data.default_root_state[env_ids].clone()
  root_state[:, :3] += env.scene.env_origins[env_ids]
  mdp.write_hand_root_pose(robot, root_state[:, :7], env_ids)

  soft_limits = robot.data.soft_joint_pos_limits[env_ids]
  lower, upper = soft_limits[..., 0], soft_limits[..., 1]
  default = robot.data.default_joint_pos[env_ids]

  reach = float(env.action_manager.get_term(action_term).cfg.action_scale)
  delta = (
    (torch.rand_like(default) * 2.0 - 1.0)
    * float(joint_perturb)
    * (upper - lower)
    * 0.5
  ).clamp(-reach, reach)
  q_cmd = torch.clamp(default + delta, lower, upper)

  robot.write_joint_state_to_sim(q_cmd, torch.zeros_like(q_cmd), env_ids=env_ids)

  obj_default = mdp.active_default_root_state(env, env_ids).clone()
  half_angle = float(rot_perturb_deg) * math.pi / 360.0
  euler = (torch.rand((n, 3), device=device) * 2.0 - 1.0) * half_angle
  # World-frame delta, composited on the left, as in ``carry_object_with_hand``.
  q_obj = quat_mul(
    quat_from_euler_xyz(euler[:, 0], euler[:, 1], euler[:, 2]), obj_default[:, 3:7]
  )
  p_obj = (
    obj_default[:, :3]
    + (torch.rand((n, 3), device=device) * 2.0 - 1.0) * float(pos_perturb)
    + env.scene.env_origins[env_ids]
  )
  # Through the accessor: ``EntityData.write_root_pose`` is bound to one entity's
  # free-joint address, so on a mixed-family batch it would write every env's row
  # into one family's slot -- silently, since the shapes still line up.
  mdp.write_active_root_pose(
    env, torch.cat([p_obj, q_obj], dim=-1), env_ids=env_ids
  )
  mdp.clear_active_root_velocity(env, env_ids=env_ids)

  # A candidate's validity belongs to its own episode: clear it here so the
  # saver's survival test can never pick up a stale True from the previous one,
  # and zero the window tally the gate accumulates into.
  _candidate_valid[env_ids] = False
  _hold_steps[env_ids] = 0
  _tip_hits[env_ids] = 0
  _q_cmd[env_ids] = q_cmd


# ═══════════════════════════════════════════════════════════════════
# Termination: the acceptance gate (+ the snapshot it guards)
# ═══════════════════════════════════════════════════════════════════

def _start_is_repairable(
  env, idx: torch.Tensor, workspace_params: dict
) -> torch.Tensor:
  """``(n,)`` bool: can the task make each candidate's snapshot pose a goal?

  The fourth acceptance condition. It hands the pose to the task's *own* repair --
  :func:`~...mdp.goal_sampling.project_into_workspace`, which is what the command
  term calls on an anchor before it draws anything from it -- and accepts the
  candidate when that repair succeeds. ``PROJECTION_LEGAL`` (the pose is already a
  legal goal) and ``PROJECTION_MOVED`` (repaired, within the step cap) both pass;
  ``PROJECTION_BLOCKED`` (a groove the march cannot leave, or a point inside the
  material) and ``PROJECTION_CAP_BLOCKED`` (the repair would exceed the cap) do
  not.

  **It used to demand the pose be legal already, and that was stricter than
  training.** The old predicate was ``positions_are_admissible`` on the raw
  pose -- inside :data:`GOAL_BOX_MIN_M` / :data:`GOAL_BOX_MAX_M` *and* clear of the
  fixed base. Nothing in the training path applies that test to a reset state: the
  command term repairs an illegal anchor rather than discarding it, and the cache
  is only ever a source of anchors. So the old form refused poses the task handles
  fine, and on the 2026-10-08 hammer it refused nearly all of them. Measured on 986
  settled candidates: the projection distance is a median **10.3 mm** (p90 13.7,
  max 23.5), box membership passed **1.3 %** while ``base_clearance`` passed
  **100 %**, and the collector's yield fell to **0.6 %** against the cube's
  historical 92 %. The base half had already been solved by splitting the hammer's
  handle into three convex hulls; the box half was rejecting candidates for sitting
  outside a *reach* region, which is not the same thing as being unusable.

  **The cap is the training path's, deliberately.** ``max_step_m`` is left at its
  default, so the bound is ``radius + base_margin`` -- exactly what
  ``InHandPoseReachCommandCfg.max_goal_projection_m = None`` resolves to. The two
  have to agree for this verdict to mean "training can use this pose", so
  ``test_grasp_cache_contract`` pins that field to ``None`` rather than leaving the
  agreement to a comment here.

  **The base half's margins, for scale.** With no tuned grasp in place the
  collector's candidates are the geometric placeholder: its ``base_clearance`` is
  **85.05 mm** against the shipped hammer's **38.11 mm** ``geom_rbound`` --
  **+46.94 mm** of slack -- where the same placeholder had only **+1.68 mm**
  against the single-hull-front hammer this collision mesh replaced (that one's
  handle hull measured an 83.37 mm ``geom_rbound``). So the base half is not a
  filter that catches broken candidates at the shipped settings, and it is not the
  half that was doing the damage. What costs is the
  bounding-sphere-against-a-flat-face conservatism ``goal_sampling`` documents (on
  a 43 mm cube the sphere grazes the palm while the flat face is still ~18 mm
  clear) -- i.e. valid rows, discarded.

  **The refusal rate is a property of the candidate distribution, so it is not
  written down here.** What it does *not* refuse on the shipped hammer is measured
  the way the old form was -- ``--num-envs 64 --target-count 200 --device cpu``
  accepts **244 of 261 settled candidates (93.5 %)**, against the **0.6 %** the
  membership form managed on the same scene. Either figure has to be re-taken (that
  same command) whenever the grasp is re-tuned or the geometry changes, and a count
  taken against a cache that no longer exists is not a fact about this rule.

  **Evaluated at the snapshot step only**, because that is the pose the row
  records: the condition is about the *initial* pose, not about the hold. The base
  test is a triangle-soup distance, per env per step O(triangles), which is why the
  training task also runs it only on resamples rather than every step.

  **The workspace is built from env 0 and reused**, which is what the task itself
  does (``get_goal_workspace`` caches, and ``build_goal_workspace`` reads
  ``body_link_pose_w[0]``). Only the *base* is read from the scene -- the box is a
  constant -- and unlike training the collector gives env 0 a *different* candidate
  every episode, which moves env 0's thumb. ``_snapshot_candidate`` therefore
  invalidates the cache whenever env 0 snapshots, so the base is always the one
  built from env 0's freshly-settled pose -- one rebuild per episode rather than
  one per run. The base is the palm's collision mesh (1700 triangles) plus the
  thumb proximal phalanx's (718); the other four ``*_link_1`` geoms are
  ``contype == 0 and conaffinity == 0`` and are skipped, and the palm is welded to
  the world, so the thumb is the only part that moves at all. Measured over 13
  collector builds the soup's vertices shift by up to 2.9 mm, but the *distance* it
  reports at 16 held poses does not move by so much as 1e-4 mm -- the nearest base
  surface is the welded palm for every one of them, so the thumb's travel never
  reaches the answer.

  **A re-tuned grasp can land outside the box, and the tuning tool cannot see
  that.** ``scripts/tools/pose_editor.py`` does not reference ``GOAL_BOX_MIN_M`` /
  ``GOAL_BOX_MAX_M``, ``base_clearance`` or the workspace rule at all -- it dials a
  grip, not an admissible goal. That is now *reported* by this condition rather
  than judged by it: the pose passes as long as the task can repair it, and how far
  the repair had to move it is what the 64-env probe is for.
  """
  workspace = get_goal_workspace(env, **workspace_params)
  robot = env.scene["robot"]
  palm_ids, _ = robot.find_bodies(workspace_params["palm_body_pattern"])
  palm_pose = robot.data.body_link_pose_w[idx, int(palm_ids[0])]
  pos_palm = quat_apply_inverse(
    palm_pose[:, 3:7], mdp.read_active_root_pos_w(env)[idx] - palm_pose[:, :3]
  )
  _, state = project_into_workspace(
    pos_palm, mdp.active_collision_radius(env)[idx], workspace
  )
  return (state == PROJECTION_LEGAL) | (state == PROJECTION_MOVED)


def _snapshot_candidate(
  env, mask: torch.Tensor, workspace_params: dict | None = None
) -> torch.Tensor | None:
  """Record the settled state of ``mask`` once, at the moment settling ends, and
  report which of those candidates are admissible rows.

  Returns ``(num_envs,)`` bool -- ``False`` for an env whose snapshot pose the task
  could not repair into a legal goal, ``True`` for every other env, snapshotted or
  not -- or ``None`` when no ``workspace_params`` were threaded through (a direct
  caller that is testing some other condition). **Full length, not one entry per
  candidate**: only a handful of envs snapshot on any given step, so a compact
  verdict could not be masked against the caller's own ``snapshot`` tensor, and
  getting that wrong is a shape error at 4096 envs rather than a wrong answer.

  The caller turns ``False`` into a termination, so an unrepairable candidate is
  dropped on the spot instead of burning the rest of the window.

  Read here rather than in the reset-mode saver on purpose. The saver runs after
  ``sim.reset`` and after the other reset events, so the joints it would read by
  then are the *next* episode's sample and the cube pose is whatever that reset
  wrote -- a row stitched together from two different episodes. This function
  runs from the termination check instead, on the live state of the episode that
  is actually being judged.

  ``data.joint_pos`` is a live ``qpos`` read, but the object's ``root_link_pose_w``
  comes from ``xpos``/``xquat``, which lag ``qpos`` by one physics substep
  (``ManagerBasedRlEnv.step`` documents this; it refreshes them only after the
  reset block). The mismatch is one 10 ms substep against a multi-second hold, and
  it is the same lag every reward and termination sees, so the pair is left as is
  rather than corrected into disagreement with them.
  """
  idx = mask.nonzero(as_tuple=False).squeeze(-1)
  placed = mdp.read_active_root_pose_w(env)[idx]
  _candidate_row[idx, _COLS["joint_pos"]] = env.scene["robot"].data.joint_pos[idx]
  # LOCAL, env-origin-relative -- the frame the grasp layout stores positions in,
  # and the frame ``reset_grasp_from_cache`` adds env_origins back onto.
  _candidate_row[idx, _COLS["object_pos"]] = (
    placed[:, :3] - env.scene.env_origins[idx]
  )
  _candidate_row[idx, _COLS["object_quat"]] = placed[:, 3:7]
  _candidate_row[idx, _COLS["hand_y_deg"]] = float(GAIAPRO_POSE_REACH_HAND_Y_DEG)
  _candidate_row[idx, _COLS["size_scale"]] = float(GAIAPRO_POSE_REACH_SIZE_SCALE)
  _candidate_row[idx, _COLS["mass_kg"]] = float(GAIAPRO_POSE_REACH_OBJECT_MASS_KG)
  _candidate_row[idx, _COLS["axis_idx"]] = 0.0  # unused by pose_reach

  admissible = None
  if workspace_params is None:
    # No workspace threaded through: a direct caller exercising one of the hold
    # conditions. Every snapshotted candidate is a row, as it was before this
    # condition existed.
    _candidate_valid[idx] = True
  else:
    # Rebuild the cage from env 0 whenever env 0 is one of the envs snapshotted
    # right now: its fingers have just settled, and it is env 0's configuration
    # the workspace is built from -- see ``_start_is_repairable``.
    if bool((idx == 0).any()):
      invalidate_goal_workspace(env)
    verdict = _start_is_repairable(env, idx, workspace_params)
    _candidate_valid[idx] = verdict
    admissible = torch.ones_like(mask)
    admissible[idx] = verdict

  global _settled
  _settled += idx.numel()
  return admissible


def _required_tip_hits(hold_steps: int, tip_contact_frac: float) -> int:
  """Hold steps that must show fingertips for a candidate to count as grasped."""
  return math.ceil(float(tip_contact_frac) * int(hold_steps))


def _grasp_gate(
  env,
  settle_steps: int = COLLECTOR_SETTLE_STEPS,
  hold_steps: int = COLLECTOR_HOLD_STEPS,
  min_tip_contacts: int = COLLECTOR_MIN_TIP_CONTACTS,
  tip_contact_frac: float = COLLECTOR_TIP_CONTACT_FRAC,
  min_palm_frame_x: float = COLLECTOR_MIN_PALM_FRAME_X_M,
  palm_body_pattern: str = COLLECTOR_PALM_BODY_PATTERN,
  workspace_params: dict | None = None,
) -> torch.Tensor:
  """``True`` for envs whose candidate stopped being a grasp.

  Three conditions, in pose_reach's own terms. The cube is still held
  (``object_held_reward`` -- palm contact counts) **at every step**; at least
  ``min_tip_contacts`` fingertips are on it for at least ``tip_contact_frac`` of
  the hold window; and the **cube's centre sits at palm-frame x >=
  ``min_palm_frame_x``** at every step after settling.

  **The third condition is what changed, and the first two alone could not do its
  job.** Note what ``object_held`` means here: palm-or-proximal contact, so a cube
  cradled in the palm satisfies it exactly as well as a pinched one. The fingertip
  fraction was meant to be the counterweight, but it was calibrated *against a
  palm cradle*: measured over 256 envs x 60 steps (the 3 s window in force at the
  time; it is 100 steps / 5 s now), the tuned grasp nothing was
  perturbed from carried **exactly one** fingertip at the snapshot and had 2+ of
  them in just 1.7% of hold steps, while ``object_held`` was 1 throughout. It held
  the cube cradled in the palm with one finger resting on it -- so the gate had to
  be loosened to ``>= 1 tip for >= 50% of steps`` (98% of reference-like draws, 55%
  of perturbed ones) to accept the reference at all. That is a gate that admits
  palm cradles by construction, and 20 000 of them became the reset distribution.

  Re-tuning the initial grasp to sit on the fingers is what makes the strict
  version legible: with a genuinely fingertip-held reference, ``2 tips for 50% of
  steps`` is a description of the target grasp rather than a filter that rejects it.
  Where the cube *is* is the condition that cannot be gamed by a fingertip count --
  one finger resting on a cube that the palm is carrying still counts as a fingertip.

  **Per-step, not a fraction, and that asymmetry with the fingertip condition is
  deliberate.** A fingertip count is a discrete, chattering quantity on a grasp
  that is fundamentally held by friction, so a per-step requirement rejects
  candidates for a transient. An object sitting below ``min_palm_frame_x`` is not a
  transient: it is resting on a surface that cannot manipulate it, which is the
  exact state the penalty in ``mdp/rewards.py`` prices and the reason this gate
  exists. One violation disqualifies, and no tally is needed to express that --
  the violation clears ``_candidate_valid`` directly, which also means
  ``_save_stable_grasp`` needs no re-check of this condition (it re-checks the
  fingertip *tally* only because the gate's early-kill arithmetic is what converts
  that tally into a decision).

  **This is a kinematics test, and until 2026-09-24 it was a dynamics one.** The
  condition used to be the palm face's contact force against
  ``COLLECTOR_PALM_FORCE_MAX = 0.05 N``. Two things were wrong with that. The
  reading is a solver output on a grasp held by friction, so the same cradle
  crossed the threshold as the hand moved, and the threshold itself encoded *the
  object*: 0.05 N is a tenth of a 50 g object's weight, so the number had to be
  re-derived for every new object rather than describing a pose. ``x`` in the palm
  frame is read straight off the body poses, is the same number for any object of
  any mass, and states the thing the gate actually means: the object's centre has
  to be off the palm face. The palm face itself sits at 0.0269 m, so a hammer
  lying on it puts its centre at 0.035-0.042 m (that offset plus half its own
  thickness: the handle is 18.00 x 15.588 mm, the head 31.18 mm), while the tuned
  grasp sits at 0.071 m. ``0.04`` still clears the resting case, by 5.3 mm; it was
  ``0.06`` until 2026-10-12, and that floor sat right on the minimum of the tuned
  grasp's own spread (0.060 m over 64 perturbed candidates), so it was rejecting
  good grasps for sitting a few millimetres deeper toward the palm heel.

  **It is looser than the force it replaced, and that is the trade being made.** An
  object the palm is carrying but that has been pushed out past the floor now
  passes this condition where it would not have passed the force one. Nothing here
  catches it; the two fingertip conditions are what have to, which is why all three
  are read together rather than as independent filters. What is bought is a
  threshold that does not move with the object and does not chatter -- and the
  reason to prefer it is that a gate which silently re-derives itself from the
  object's mass is a gate whose next object silently changes.

  The palm frame is taken from ``palm_body_pattern``, and it must be the same body
  the workspace rule (``_start_is_repairable``) uses: this ``x`` and the goal box's
  ``x`` axis are the same axis, so two different palm bodies would put the two
  rules in different frames.

  During the first ``settle_steps`` steps only the hold is required: the candidate
  is still seating under its command, and demanding fingertip contact or a cube
  already out at ``min_palm_frame_x`` there would reject candidates for a
  transient rather than a failure. The state is snapshotted at exactly ``ep_len == settle_steps`` -- the
  first step the strict gate applies, so a snapshot satisfies it by construction --
  and the snapshot runs *before* the invalidation below, so a candidate that fails
  the strict gate on that very step is snapshotted and then disqualified rather
  than the other way round. Everything the saver later commits has been defended
  for the rest of the window.

  Snapshotting as a side effect of a termination check is unusual but not
  arbitrary: this is the only hook mjlab calls every step with the pre-reset
  state of every env still in place (see ``_snapshot_candidate``).

  A snapshot carries a **fourth** condition, and it is the only one that is not
  about the hold: the pose must be one the task can repair into a legal goal
  (``_start_is_repairable``). It is folded in here rather than left to the saver
  so that an unrepairable candidate is dropped at its snapshot step instead of
  being held for the whole ``hold_steps`` window and only then thrown away.
  """
  ep_len = env.episode_length_buf
  settling = ep_len < int(settle_steps)

  held = mdp.object_held_reward(env) > 0.5
  found = env.scene["tip_object_contact"].data.found
  if found is None:
    # A sensor with no data would otherwise read as "no fingertips", failing
    # every candidate rather than none -- fail loudly instead of quietly.
    raise RuntimeError(
      "tip_object_contact has no data; the grasp gate cannot score contact."
    )
  n_tips = (found > 0).sum(dim=-1)

  # Where the cube is, in the palm's own frame. Same recipe as
  # ``_start_is_repairable`` -- the two must agree on both the frame's body and
  # the axis, since this ``x`` is the axis the goal box bounds.
  robot = env.scene["robot"]
  palm_ids, _ = robot.find_bodies(palm_body_pattern)
  if not palm_ids:
    # Without a palm there is no frame, and every comparison below would be
    # against nothing. Fail loudly, as with the fingertip sensor: a gate that
    # cannot read this condition would accept every palm cradle.
    raise RuntimeError(
      f"palm_body_pattern {palm_body_pattern!r} matched no bodies on 'robot'; "
      "the grasp gate cannot place the cube in the palm frame."
    )
  palm_pose = robot.data.body_link_pose_w[:, int(palm_ids[0])]
  pos_palm = quat_apply_inverse(
    palm_pose[:, 3:7], mdp.read_active_root_pos_w(env) - palm_pose[:, :3]
  )
  off_the_palm = pos_palm[:, 0] >= float(min_palm_frame_x)

  snapshot = ep_len == int(settle_steps)
  admissible = None
  if bool(snapshot.any()):
    admissible = _snapshot_candidate(env, snapshot, workspace_params)

  # Tally the window so far. An env that was just reset has both counters zeroed
  # by ``_sample_grasp_candidate``, and one still settling is not counted yet.
  holding = ep_len > int(settle_steps)
  _hold_steps[holding] += 1
  _tip_hits[holding & (n_tips >= int(min_tip_contacts))] += 1

  # Kill early once the fingertips cannot come back enough times to reach the
  # fraction -- otherwise a hopeless candidate burns the whole hold window.
  required = _required_tip_hits(hold_steps, tip_contact_frac)
  unreachable = _tip_hits + (int(hold_steps) - _hold_steps) < required
  ok = held & ~unreachable & (off_the_palm | settling)
  if admissible is not None:
    # The workspace verdict belongs to the snapshotting envs only, and to that
    # step only -- it is a property of the pose the row records, not of the hold.
    ok = ok & ~(snapshot & ~admissible)
  _candidate_valid[(~ok) & (~settling)] = False
  return torch.where(settling, ~held, ~ok)


# ═══════════════════════════════════════════════════════════════════
# Event: commit the candidates that survived the whole window
# ═══════════════════════════════════════════════════════════════════

def _save_stable_grasp(
  env,
  env_ids,
  hold_steps: int = COLLECTOR_HOLD_STEPS,
  tip_contact_frac: float = COLLECTOR_TIP_CONTACT_FRAC,
) -> None:
  """Commit the snapshots of envs that rode out the full settle + hold window.

  Must run **before** ``_sample_grasp_candidate`` for the same envs -- it reads
  the finished episode's counters, which that function zeroes. ``_reset_episode``
  is what registers them in that order.

  ``episode_length_buf`` still holds the finished episode's count here (the
  environment zeroes it only after the reset events), so ``>= max - 1`` is the
  "survived to the end" test -- anything killed early by the gate, including at
  the snapshot step by the workspace condition, is short of it. (``cage_drop``
  is the other early kill this sentence used to name, and in this cfg it never
  fires at all -- see the note at its registration.)

  The fingertip tally is re-checked here rather than trusted from the gate: the
  gate's early-kill arithmetic is the one thing that could quietly accept a
  window that never reached the fraction, and this is the function that decides
  what lands in the cache file.
  """
  global _collected_rows, _done, _episodes
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return
  _episodes += env_ids.numel()

  survived = env.episode_length_buf[env_ids] >= env.max_episode_length - 1
  grasped = _tip_hits[env_ids] >= _required_tip_hits(hold_steps, tip_contact_frac)
  # Clear every slot this reset touched, not only the rejected ones: a candidate
  # that never reached its snapshot step left the flag False anyway, and a
  # survived-but-rejected one must not be re-offered next episode.
  keep = env_ids[survived & _candidate_valid[env_ids] & grasped]
  _candidate_valid[env_ids] = False
  if _done or keep.numel() == 0:
    return

  _collected_rows = torch.cat([_collected_rows, _candidate_row[keep]], dim=0)
  count = _collected_rows.shape[0]
  print(
    f"\n[grasp_gen] +{keep.numel()} grasps -> {count}/{_target_count} "
    f"({_settled} settled, {_episodes} episodes)"
  )
  if count >= _target_count:
    os.makedirs(os.path.dirname(_output_name) or ".", exist_ok=True)
    np.save(_output_name, _collected_rows.cpu().numpy())
    _done = True
    print(f"\n[grasp_gen] Saved {count} grasps to {_output_name}")


# ═══════════════════════════════════════════════════════════════════
# Event: close the finished episode, then open the next one
# ═══════════════════════════════════════════════════════════════════

def _reset_episode(
  env,
  env_ids,
  joint_perturb: float = COLLECTOR_JOINT_PERTURB,
  rot_perturb_deg: float = COLLECTOR_ROT_PERTURB_DEG,
  pos_perturb: float = COLLECTOR_POS_PERTURB,
  hold_steps: int = COLLECTOR_HOLD_STEPS,
  tip_contact_frac: float = COLLECTOR_TIP_CONTACT_FRAC,
) -> None:
  """Commit the finished episode's candidate, then sample the next one.

  One event rather than two, in this order, because ``EventManager.apply`` runs
  reset terms in **registration order**: registering the sampler separately, ahead
  of the saver, zeroes ``_candidate_valid`` and the window tally before the commit
  reads them, and the run reports 0 grasps out of thousands of episodes with every
  condition apparently satisfied. Putting the order in a function body keeps that
  failure impossible to reintroduce from the config side.
  """
  _save_stable_grasp(
    env, env_ids, hold_steps=hold_steps, tip_contact_frac=tip_contact_frac
  )
  _sample_grasp_candidate(
    env,
    env_ids,
    joint_perturb=joint_perturb,
    rot_perturb_deg=rot_perturb_deg,
    pos_perturb=pos_perturb,
  )


# ═══════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════

def pose_reach_grasp_gen_env_cfg(
  num_envs: int = 4096,
  settle_steps: int = COLLECTOR_SETTLE_STEPS,
  hold_steps: int = COLLECTOR_HOLD_STEPS,
  joint_perturb: float = COLLECTOR_JOINT_PERTURB,
  rot_perturb_deg: float = COLLECTOR_ROT_PERTURB_DEG,
  pos_perturb: float = COLLECTOR_POS_PERTURB,
  min_tip_contacts: int = COLLECTOR_MIN_TIP_CONTACTS,
  tip_contact_frac: float = COLLECTOR_TIP_CONTACT_FRAC,
  min_palm_frame_x: float = COLLECTOR_MIN_PALM_FRAME_X_M,
) -> ManagerBasedRlEnvCfg:
  """Grasp-collection environment: the training env with only the collector left.

  Args:
    num_envs: parallel candidates in flight.
    settle_steps: control steps allowed for a candidate to seat under its command
      before the strict gate starts.
    hold_steps: control steps it must then survive (100 at ``step_dt`` 0.05 s = 5 s;
      it was 60 = 3 s until 2026-10-12). Sets ``episode_length_s`` with
      ``settle_steps`` and, through ``tip_contact_frac``, the finger tally a
      candidate has to reach.
    joint_perturb: joint jitter as a fraction of each joint's soft half-range.
    rot_perturb_deg: cube attitude perturbation, +/- degrees about a random axis.
    pos_perturb: cube position perturbation, +/- metres per axis.
    min_tip_contacts: fingertips that must be on the cube, for
      ``tip_contact_frac`` of the hold window. 2 now that the reference grasp is a
      fingertip hold; it was 1 only because the previous reference was a palm
      cradle whose single fingertip came and went -- see ``_grasp_gate``.
    tip_contact_frac: fraction of the hold window those fingertips must be there
      for. Not every step: a fingertip count on a friction grasp chatters, and a
      per-step requirement rejects candidates for a transient.
    min_palm_frame_x: metres along the palm normal (out of the palm face) the cube's
      centre must reach, at every step after settling. The palm face is at 0.0269 m,
      so an object resting on it reads 0.039-0.047 m (that offset plus half its own
      thickness) while the tuned grasp reads 0.071 m measured; 0.04 clears the
      resting case by 0.8 mm and is what says "held" rather than "cradled". It
      replaced a palm *force* ceiling on 2026-09-24: that reading chattered on a
      friction grasp and its threshold was a tenth of one particular object's
      weight. Lower this if the acceptance rate comes back near zero -- a fingertip
      grasp that lets the object settle deeper toward the palm heel is a real and
      useful grasp.

  The two workspace body patterns are deliberately *not* arguments: they are read
  off the training cfg's command term before it is stripped, so the collector can
  never be judging candidates against a different hand than the policy trains on.
  """
  cfg = gaiapro_hand_pose_reach_env_cfg(
    play=False, num_envs=num_envs, use_grasp_cache=False
  )
  step_dt = cfg.sim.mujoco.timestep * cfg.decimation

  # --- strip the RL task, keep the physics and the sensors -------------------
  # The command term is about to go, and with it the only copy of the two body
  # patterns the workspace rule needs. Read them out first: like ``shape_sampler``
  # below, this is a case where dropping a term by wholesale is right for the RL
  # machinery and wrong for the one thing the acceptance gate borrows from it.
  # The workspace's other half -- the goal box -- is a module literal and needs no
  # borrowing; the gate reaches it through ``project_into_workspace`` either way.
  command_cfg = cfg.commands["pose_reach_command"]
  workspace_params = {
    "base_body_patterns": command_cfg.base_body_patterns,
    "palm_body_pattern": command_cfg.palm_body_pattern,
  }

  cfg.observations = {}
  cfg.rewards = {}
  cfg.commands = {}
  cfg.metrics = {}
  cfg.curriculum.clear()
  cfg.episode_length_s = (settle_steps + hold_steps) * step_dt

  # --- strip every reset that would fight the candidate, and all DR ----------
  # Startup events are dropped by mode, not by name: that set is large and grows
  # whenever someone adds a randomizer, and a new one silently making the
  # acceptance statement false -- "survived on nominal physics" -- is exactly what
  # this loop exists to prevent.
  for key in [
    key for key, term in cfg.events.items() if term.mode == "startup"
  ] + list(_COLLECTOR_DROPPED_EVENTS):
    cfg.events.pop(key, None)
  for key in ("reset_robot_pose", "reset_robot_joints", "reset_object_pose"):
    cfg.events.pop(key, None)

  # ...and put back the one startup event that is not a randomizer. The loop above
  # drops by mode, which is right for DR, and wrong for ``shape_sampler``: it
  # publishes ``env.active_shape_ids``, which every object accessor resolves
  # through, and the collector's own reset reads the object's default pose via
  # ``active_default_root_state``. Without it the first reset raises
  # ``AttributeError: env.active_shape_ids is not set`` -- i.e. the collector stops
  # working the moment a shape-family refactor adds the accessor, silently, because
  # the failure is at collection time and nobody runs the collector in CI.
  #
  # One family, not the training set's: the collector validates candidates for the
  # object the current policy knows (``TRAINED_FAMILY``), and a row from
  # another family would be a grasp on different geometry.
  cfg.events["shape_sampler"] = EventTermCfg(
    mode="startup",
    func=mdp.shape_sampler,
    params={"families": (TRAINED_FAMILY,)},
  )

  cfg.events["reset_episode"] = EventTermCfg(
    mode="reset",
    func=_reset_episode,
    params={
      "joint_perturb": joint_perturb,
      "rot_perturb_deg": rot_perturb_deg,
      "pos_perturb": pos_perturb,
      "hold_steps": hold_steps,
      "tip_contact_frac": tip_contact_frac,
    },
  )

  # cage_drop and time_out ride along from the training cfg, and **cage_drop is
  # inert here**. It reads ``env._cage_penalty_counter``; the only thing that ever
  # writes that attribute is ``CageEscapePenalty``, the ``cage_escape`` reward term
  # that ``cfg.rewards = {}`` above just removed. ``read_cage_penalty_counter``
  # therefore returns ``None`` and ``cage_drop`` takes its "no counter, no drop"
  # branch -- verified: the attribute is unset on every step of a collection run
  # while a third of the candidates sit outside that cage. So the workspace rule is
  # enforced by ``workspace_params`` below, not by this.
  #
  # The two are not the same rule and would not even agree: ``cage_drop`` bounds
  # the escape bodies' *origins*, which a fingertip-pinched cube's centre sits
  # outside of by construction. See ``_start_is_repairable``.
  cfg.terminations["grasp_gate"] = TerminationTermCfg(
    func=_grasp_gate,
    params={
      "settle_steps": settle_steps,
      "hold_steps": hold_steps,
      "min_tip_contacts": min_tip_contacts,
      "tip_contact_frac": tip_contact_frac,
      "min_palm_frame_x": min_palm_frame_x,
      # The same body the workspace rule uses -- the gate's ``x`` and the goal
      # box's ``x`` are the same axis of the same frame.
      "palm_body_pattern": command_cfg.palm_body_pattern,
      "workspace_params": workspace_params,
    },
  )

  return cfg
