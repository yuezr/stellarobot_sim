# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Term-group builders for the tip-spin task.

Mirrors the structure of ``reorient_terms.py`` (a ``build_*`` per manager group,
assembled by ``tip_spin_env_cfg``) with three deliberate departures:

1. **The object's body/geom names are parameters**, not the literal ``"cube"``.
   That hardcoding in reorient is the reason a new object needed a new package.
2. **4 contact sensors instead of 7.** Reorient builds
   ``undesired_object_contact``, ``robot_contact`` and ``palm_object_contact``,
   none of which any of its rewards, observations or terminations read.
3. **No command term.** There is no goal pose to sample; the spin axis is derived
   from the palm frame inside the reward term.
"""

from __future__ import annotations

from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, SensorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from stella_reorientation.tasks.tip_spin import mdp
from stella_reorientation.tasks.tip_spin.tip_spin_constants import (
  OBJECT_BODY,
  OBJECT_COLLISION_GEOM,
  SPIN_SPEED_END,
  SPIN_SPEED_START,
)


def build_tip_spin_observations(
  history_length: int,
  actuated_joint_names: tuple[str, ...],
  tip_body_names: tuple[str, ...],
  dr_param_geoms: tuple[str, ...],
  object_body: str = OBJECT_BODY,
  object_collision_geom: str = OBJECT_COLLISION_GEOM,
  with_priv_info: bool = False,
  critic_history_length: int | None = None,
  joint_pos_noise: float = 0.06,
) -> dict[str, ObservationGroupCfg]:
  """Build the policy (blind proprioception) and critic (privileged) groups.

  The policy group contains **no object state and no exteroception** — see the
  package docstring. Every term is derivable from joint encoders alone, so
  deployment needs no camera, no AprilTag and no arm forward kinematics.

  ``actuated_joint_names`` restricts the joint-angle term to the 16 driven joints.
  Gaia20 has 20 joints, but the 4 non-thumb ``joint_4`` are MJCF equality
  polynomials of ``joint_3``: unreadable on hardware (deploy reconstructs them
  with the same polynomial) and pure redundancy for the policy.

  ``with_priv_info`` adds a third group for the HORA tasks — the extrinsics the
  stage-1 actor is allowed to see and the stage-2 conv has to reproduce. Off by
  default, so the five non-HORA tasks are bit-identical.

  ``critic_history_length`` decouples the critic's window from the policy's;
  ``None`` (the default) keeps them equal, which is what every existing task
  does. The HORA tasks need a 30-frame window on the ACTOR side and nothing of
  the sort on the critic's, which already sees privileged state directly.
  Letting both grow costs 2.05 GB of rollout buffer at 4096 envs x 40 steps
  (MEASURED: critic 556 -> 3131 dims) for information the value function does not
  need, so those tasks pin the critic back to the shared 5.
  """
  actuated_cfg = SceneEntityCfg("robot", joint_names=actuated_joint_names)
  if critic_history_length is None:
    critic_history_length = history_length

  policy_terms = {
    "noisy_joint_angles": ObservationTermCfg(
      func=mdp.joint_pos_limit_normalized,
      params={"asset_cfg": actuated_cfg},
      noise=Unoise(n_min=-joint_pos_noise, n_max=joint_pos_noise),
      history_length=history_length,
    ),
    "qpos_error": ObservationTermCfg(
      func=mdp.joint_pos_target_error,
      history_length=history_length,
    ),
    "action_history": ObservationTermCfg(
      func=mdp.previous_raw_action,
      history_length=history_length,
    ),
  }

  critic_terms = {
    # Clean mirrors of the policy terms.
    "joint_angles": ObservationTermCfg(
      func=mdp.joint_pos_limit_normalized,
      params={"asset_cfg": actuated_cfg},
      history_length=critic_history_length,
    ),
    "qpos_error": ObservationTermCfg(
      func=mdp.joint_pos_target_error,
      history_length=critic_history_length,
    ),
    "action_history": ObservationTermCfg(
      func=mdp.previous_raw_action,
      history_length=critic_history_length,
    ),
    # Privileged: full joint state (all 20, mimic joints included).
    "true_joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      history_length=critic_history_length,
    ),
    "true_joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      history_length=critic_history_length,
    ),
    "fingertip_positions": ObservationTermCfg(
      func=mdp.body_pos_rel,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=tip_body_names),
        "offset": (0.0, 0.0, 0.5),
      },
      scale=5.0,
      history_length=critic_history_length,
    ),
    # Privileged: object state in the palm frame (exact in sim, no calibration).
    "object_pos_in_palm": ObservationTermCfg(func=mdp.object_pos_in_palm),
    "object_rot_6d_in_palm": ObservationTermCfg(func=mdp.object_rot_6d_in_palm),
    "object_linvel": ObservationTermCfg(
      func=mdp.root_lin_vel_w,
      params={"asset_cfg": SceneEntityCfg("object")},
    ),
    "object_angvel": ObservationTermCfg(
      func=mdp.root_ang_vel_w,
      params={"asset_cfg": SceneEntityCfg("object")},
    ),
    # Task progress: [spin/target, target, cos_tilt]. Includes the curriculum
    # target because it moves -- otherwise the critic cannot explain why the same
    # physical spin rate earns different reward at different training stages.
    "spin_progress": ObservationTermCfg(
      func=mdp.spin_progress,
      params={
        "curriculum_term": "spin_speed",
        "default_target_speed": SPIN_SPEED_START,
      },
    ),
    "tip_contact": ObservationTermCfg(func=mdp.tip_contact_summary),
    "pert_dir": ObservationTermCfg(func=mdp.perturbation_direction),
    "pert_velocity": ObservationTermCfg(func=mdp.perturbation_velocity),
    "cage_counter": ObservationTermCfg(
      func=mdp.cage_counter_progress,
      params={"max_outside_steps": 10},
    ),
    "dr_params": ObservationTermCfg(
      func=mdp.dr_params_privileged,
      params={
        "robot_cfg": SceneEntityCfg(
          "robot",
          geom_names=dr_param_geoms,
          actuator_names=(".*",),
          joint_names=(".*",),
        ),
        "object_cfg": SceneEntityCfg(
          "object",
          body_names=(object_body,),
          geom_names=(object_collision_geom,),
        ),
      },
    ),
    # Wrist orientation: lets the critic account for the +/-10 deg pitch DR that the
    # blind policy cannot observe.
    "palm_rot_6d": ObservationTermCfg(
      func=mdp.palm_rot_6d_w,
      params={"asset_cfg": SceneEntityCfg("robot")},
    ),
  }

  groups = {
    "policy": ObservationGroupCfg(
      terms=policy_terms,
      concatenate_terms=True,
      enable_corruption=True,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  if with_priv_info:
    # HORA's extrinsics: what the physics is, as opposed to where the hand is.
    #
    # 9 dims = object position in the palm frame (3) + the DR parameter ratios
    # (6: friction, object mass, kp, kd, dof damping, object size).
    #
    # Deliberately NOT the ``critic`` group, though it is richer. Six of its
    # terms are history-stacked, so ~480 of its 556 dims are proprioception the
    # actor ALREADY sees through ``policy``. Feeding that to ``env_mlp`` would
    # make the latent a function of proprioception, and stage 2 -- whose whole
    # job is to recover the latent FROM proprioception -- would then have
    # nothing left to learn. HORA's premise is that the latent encodes what
    # proprioception cannot reveal, and these 9 dims are that set.
    #
    # Object velocity and orientation are also left out: both are inferable
    # from the contact history the stage-2 conv sees, so including them makes
    # stage 2 easier without making stage 1 better.
    #
    # No history and no corruption: this is ground truth by construction, and it
    # exists only during training.
    groups["priv_info"] = ObservationGroupCfg(
      terms={
        "object_pos_in_palm": ObservationTermCfg(func=mdp.object_pos_in_palm),
        "dr_params": ObservationTermCfg(
          func=mdp.dr_params_privileged,
          params={
            "robot_cfg": SceneEntityCfg(
              "robot",
              geom_names=dr_param_geoms,
              actuator_names=(".*",),
              joint_names=(".*",),
            ),
            "object_cfg": SceneEntityCfg(
              "object",
              body_names=(object_body,),
              geom_names=(object_collision_geom,),
            ),
          },
        ),
      },
      concatenate_terms=True,
      enable_corruption=False,
    )

  return groups


def build_tip_spin_sensors(
  tip_collision_geoms: tuple[str, ...],
  proximal_object_contact_bodies: tuple[str, ...],
  distal_object_contact_bodies: tuple[str, ...],
  finger_collision_geoms: tuple[str, ...],
  palm_subtree_body: str,
  object_body: str = OBJECT_BODY,
  object_collision_geom: str = OBJECT_COLLISION_GEOM,
) -> tuple[SensorCfg, ...]:
  """Build the 4 contact sensors this task actually consumes.

  - ``tip_object_contact``   -> ``tip_slide_penalty``, ``object_airborne_penalty``,
    ``fingertip_contact_count``, ``tip_contact_summary``
  - ``palm_object_found``    -> ``palm_detach_reward``, ``object_airborne_penalty``
  - ``distal_finger_object_found`` -> ``palm_detach_reward``
  - ``finger_collision``     -> ``finger_self_collision_penalty``, its metric
  """
  tip_object_contact = ContactSensorCfg(
    name="tip_object_contact",
    primary=ContactMatch(mode="geom", pattern=tip_collision_geoms, entity="robot"),
    secondary=ContactMatch(mode="geom", pattern=object_collision_geom, entity="object"),
    # ``normal`` is required by PadContactReward to tell a pad ("指面") contact from
    # a back-of-finger one -- brushing the object with the back of a finger is not
    # holding it.
    fields=("found", "force", "normal"),
    reduce="mindist",
    num_slots=1,
  )
  palm_object_found = ContactSensorCfg(
    name="palm_object_found",
    primary=ContactMatch(
      mode="body", pattern=proximal_object_contact_bodies, entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern=object_body, entity="object"),
    fields=("found",),
    reduce="mindist",
    num_slots=1,
  )
  distal_finger_object_found = ContactSensorCfg(
    name="distal_finger_object_found",
    primary=ContactMatch(
      mode="body", pattern=distal_object_contact_bodies, entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern=object_body, entity="object"),
    fields=("found",),
    reduce="mindist",
    num_slots=1,
  )
  finger_collision = ContactSensorCfg(
    name="finger_collision",
    primary=ContactMatch(mode="geom", pattern=finger_collision_geoms, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=palm_subtree_body, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=5,
  )
  return (
    tip_object_contact,
    palm_object_found,
    distal_finger_object_found,
    finger_collision,
  )


def build_tip_spin_actions(
  action_scale: float = 0.70,
  ema_alpha: float = 0.5,
  warmup_time_s: float = 0.4,
  max_target_delta: float | list[float] | tuple[float, ...] | None = None,
) -> dict[str, ActionTermCfg]:
  """Joint-position offsets around the calibrated grasp, EMA-smoothed.

  Same action term as reorient (and the same interface the real hand driver
  expects: absolute joint targets). ``action_scale`` is the per-joint travel in
  radians at |action| = 1; the nailong is much smaller than the 54 mm cube, so
  this is the first thing to reduce if the policy flings the object.

  To slow the hand WITHOUT shrinking the travel, use ``ema_alpha`` (rate of
  approach) and ``max_target_delta`` (hard per-step ceiling) instead -- see the
  ``JointPositionOffsetEMAActionCfg`` docstring for why the three are not
  interchangeable.
  """
  return {
    "joint_pos": mdp.JointPositionOffsetEMAActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      action_scale=action_scale,
      ema_alpha=ema_alpha,
      warmup_time_s=warmup_time_s,
      max_target_delta=max_target_delta,
    )
  }


def build_tip_spin_events(
  contact_params_palm_thumb_geoms: tuple[str, ...],
  contact_params_finger_geoms: tuple[str, ...],
  robot_friction_geoms: tuple[str, ...],
  reset_joint_position_range: dict[str, tuple[float, float]],
  object_body: str = OBJECT_BODY,
  object_collision_geom: str = OBJECT_COLLISION_GEOM,
  wrist_pitch_range: tuple[float, float] = (-0.17453, 0.17453),
  object_spin_range: tuple[float, float] = (-3.14159, 3.14159),
  object_tilt_range: tuple[float, float] = (0.0, 0.17453),
  object_pos_noise: float = 0.002,
  object_local_axis: str | tuple[float, float, float] | None = None,
  axis_frame: str = "object",
  encoder_bias_range: float = 0.03,
  object_friction_range: tuple[float, float] = (0.6, 1.4),
  object_friction_op: str = "scale",
  robot_friction_range: tuple[float, float] = (0.7, 1.3),
  effort_limit_range: tuple[float, float] | None = None,
  kp_range: tuple[float, float] = (0.75, 1.5),
  kd_range: tuple[float, float] = (0.5, 2.0),
  grasp_cache_file: str | None = None,
  ) -> dict[str, EventTermCfg]:
  """Build event-driven reset, interval-disturbance and startup-DR events.

  Insertion order matters: ``reset_hand_and_object_coupled`` runs first
  (``EventManager.apply`` iterates in dict order) and must NOT be accompanied by
  reorient's ``reset_robot_pose`` / ``reset_object_pose``, either of which would
  overwrite the carried object pose.

  Two deliberate differences from reorient's DR set:

  - **No ``object_size``.** ``dr.geom_size``'s bound-recompute raises
    ``ValueError`` on non-primitive geoms, and the nailong's collision shape is a
    mesh -- keeping it would crash at startup, not silently no-op. Cost: no
    object-scale DR (mjlab cannot swap meshes per world). Compensated with wider
    mass/COM ranges.
  - **``object_friction`` added.** Measured on the compiled model: hand geoms are
    ``friction=0.7 priority=1`` and the nailong is ``friction=1.0 priority=1``.
    Equal priority means MuJoCo takes the element-wise **max**, so the effective
    coefficient is pinned at 1.0 and reorient's ``robot_friction`` event cannot
    influence hand<->object contact at all. Friction is the actual mechanism of
    in-hand spin, so randomizing the object's side is essential. ``geom_friction``
    only touches axis 0 (sliding) by default; torsional/rolling are dead for a
    condim=3 object<->hand contact regardless. ``object_friction_op`` chooses
    ``"abs"`` (``ranges`` is an ABSOLUTE μ interval, needed for line-contact
    objects like the cylinder that must out-grip the rubber hand's 0.7 — the
    baked sliding friction is overwritten every episode) over the default
    ``"scale"`` (multiply the baked sliding, fine for point-contact objects;
    also what the non-HORA ``_tip_z`` baseline uses).
  """
  events = {
    # --- resets (order-sensitive; coupled reset first) ---
    "reset_hand_and_object_coupled": EventTermCfg(
      func=mdp.reset_hand_and_object_coupled,
      mode="reset",
      params={
        "pitch_range": wrist_pitch_range,
        "spin_range": object_spin_range,
        "tilt_range": object_tilt_range,
        "pos_noise": object_pos_noise,
        "spin_local_axis": object_local_axis,
        "axis_frame": axis_frame,
        "grasp_cache_file": grasp_cache_file,
        "robot_cfg": SceneEntityCfg("robot"),
        "object_cfg": SceneEntityCfg("object"),
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_within_limits_range,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "position_range": reset_joint_position_range,
        "velocity_range": {},
        "use_default_offset": True,
        "operation": "abs",
      },
    ),
    "reset_spin_state": EventTermCfg(func=mdp.reset_spin_state, mode="reset"),
    "reset_object_disturbance_force": EventTermCfg(
      func=mdp.reset_disturbance_caches, mode="reset"
    ),
    "reset_joint_acc_cache": EventTermCfg(func=mdp.reset_joint_acc_cache, mode="reset"),
    # --- interval disturbance ---
    "object_disturbance_force": EventTermCfg(
      func=mdp.apply_velocity_disturbance,
      mode="interval",
      interval_range_s=(0.6, 1.8),
      params={
        "min_speed": 0.05,
        "max_speed": 0.15,
        "warmup_time_s": 3.0,
        "warmup_frac": 0.05,
        "rampup_frac": 0.80,
        "adaptive_curriculum_term": "adaptive_episode",
      },
    ),
    # --- startup domain randomization ---
    "object_friction": EventTermCfg(
      mode="startup",
      func=mdp.dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("object", geom_names=(object_collision_geom,)),
        "operation": object_friction_op,
        "ranges": object_friction_range,
      },
    ),
    "object_com": EventTermCfg(
      mode="startup",
      func=mdp.dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("object", body_names=(object_body,)),
        "operation": "add",
        "ranges": (-0.004, 0.004),
      },
    ),
    "object_mass": EventTermCfg(
      mode="startup",
      func=mdp.randomize_body_mass_and_inertia,
      params={
        "asset_cfg": SceneEntityCfg("object", body_names=(object_body,)),
        "scale_range": (0.4, 1.8),
      },
    ),
    "robot_friction": EventTermCfg(
      mode="startup",
      func=mdp.dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=robot_friction_geoms),
        "operation": "scale",
        "ranges": robot_friction_range,
      },
    ),
    "contact_params_palm_thumb": EventTermCfg(
      mode="startup",
      func=mdp.randomize_contact_params,
      params={
        "robot_cfg": SceneEntityCfg(
          "robot", geom_names=contact_params_palm_thumb_geoms
        ),
        "solref_timeconst_range": (1.0, 2.0),
        "solref_dampratio_range": (0.8, 1.2),
        "solimp_width_range": (2.0, 5.0),
        "solimp_dmin_range": (0.5, 1.0),
      },
    ),
    "contact_params_fingers": EventTermCfg(
      mode="startup",
      func=mdp.randomize_contact_params,
      params={
        "robot_cfg": SceneEntityCfg("robot", geom_names=contact_params_finger_geoms),
        "solref_timeconst_range": (1.0, 2.0),
        "solref_dampratio_range": (0.8, 1.2),
        "solimp_width_range": (1.0, 2.0),
        "solimp_dmin_range": (0.5, 1.0),
      },
    ),
    "pd_gains": EventTermCfg(
      mode="startup",
      func=mdp.dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": kp_range,
        "kd_range": kd_range,
        "distribution": "log_uniform",
        "operation": "scale",
      },
    ),
    "robot_dof_damping": EventTermCfg(
      mode="startup",
      func=mdp.dr.dof_damping,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        "operation": "scale",
        "distribution": "log_uniform",
        "ranges": (0.3, 3.0),
      },
    ),
    "robot_dof_armature": EventTermCfg(
      mode="startup",
      func=mdp.dr.dof_armature,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        "operation": "scale",
        "ranges": (0.75, 1.3),
      },
    ),
    "robot_dof_frictionloss": EventTermCfg(
      mode="startup",
      func=mdp.dr.dof_frictionloss,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        "operation": "scale",
        "ranges": (0.5, 2.0),
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=mdp.randomize_encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        # +/-0.03 rad (1.7 deg), widened from 0.01. A real encoder carries a
        # fixed calibration offset that the policy never observes; the obs-level
        # Unoise(+/-0.06) models per-step noise, which is a different failure and
        # does not train tolerance to a persistent bias. Bias magnitude is
        # tunable via ``encoder_bias_range``.
        "bias_range": (-encoder_bias_range, encoder_bias_range),
      },
    ),
    "robot_link_inertia": EventTermCfg(
      mode="startup",
      func=mdp.randomize_body_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "scale_range": (0.4, 1.5),
      },
    ),
    "robot_link_mass": EventTermCfg(
      mode="startup",
      func=mdp.dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "operation": "scale",
        "ranges": (0.4, 1.5),
      },
    ),
  }

  # --- torque (effort-limit) randomization, opt-in --------------------------
  # Randomizes the hand actuators' effort limit (forcerange) per episode with a
  # log-uniform multiplier, so the policy must hold down a hand that is sometimes
  # at its nominal torque and sometimes 3x stronger. This is "扭矩随机化" --
  # ``dr.effort_limits`` scales ``actuator_forcerange`` around whatever the loaded
  # hand model authored (the tendon XML's values), i.e. it centers on the model,
  # exactly parallel to how ``pd_gains`` already randomizes stiffness.
  #
  # OFF by default (``None``): the shipped nailong chains and the ball/cube +Z
  # baselines were trained without it and must stay byte-identical. Only the
  # ball/cube HORA chain opts in by passing ``effort_limit_range`` through
  # ``spin_hora_config.SPIN_HAND_TORQUE_RANGE``.
  if effort_limit_range is not None:
    events["effort_limits"] = EventTermCfg(
      mode="startup",
      func=mdp.dr.effort_limits,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "effort_limit_range": effort_limit_range,
        "distribution": "log_uniform",
        "operation": "scale",
      },
    )

  # With a grasp cache the sampled q20 replaces the default+noise joint reset;
  # keeping ``reset_robot_joints`` would overwrite the sampled pose (it runs after
  # the coupled reset). Drop it only in that case.
  if grasp_cache_file is not None:
    events.pop("reset_robot_joints", None)

  return events


def build_tip_spin_rewards(
  tip_site_names: tuple[str, ...],
  cage_escape_bodies: tuple[str, ...],
  actuated_joint_names: tuple[str, ...] = (".*",),
  spin_direction: float = 1.0,
  object_local_axis: str | tuple[float, float, float] | None = None,
  axis_frame: str = "object",
  rate_mode: str = "step",
  default_target_speed: float = SPIN_SPEED_START,
  torque_weight: float = -12.0,
  hand_pose_weight: float = -0.5,
  cage_margin: float = 0.03,
  finger_collision_weight: float = -0.25,
  object_held_weight: float = 2.0,
  airborne_weight: float = -10.0,
  pad_contact_weight: float = 3.0,
  spin_rate_weight: float = 60.0,
  spin_wobble_weight: float = -0.3,
  cage_escape_weight: float = -4.0,
  action_rate_weight: float = -0.05,
  action_jerk_scale: float = 1.0,
  work_weight: float = 0.0,
  overspeed_slope: float = 0.0,
  overspeed_reference: float | None = None,
  align_gate_weight: float = 0.0,
  lift_gate_weight: float = 0.0,
  lift_gate_clear_z: float = 0.085,
  palm_distance_weight: float = 0.0,
  palm_clear_z: float = 0.05,
  fingertip_drop_weight: float = 0.0,
  fingertip_floor_z: float = 0.085,
  object_z_palm_x_weight: float = 0.0,
  object_z_palm_x_margin: float = 0.35,
  object_z_palm_x_upright_bound: float = 0.61,
  axis_align_weight: float = 6.0,
  object_linvel_weight: float = -3.0,
  tip_slide_weight: float = -0.15,
) -> dict[str, RewardTermCfg]:
  """Build the reward group. Values below are per-step (weight x value x dt).

  Steady state at target speed is roughly +0.7/step, spin-dominated.

  ``torque_weight`` is hyperparameter #1: Gaia20's ``forcerange`` is only
  0.15-0.65 N.m, and spinning costs more torque than slow reorientation. At
  reorient's -24.0 a plausible raw value of 3.0 gives -1.8/step, which exceeds the
  maximum spin reward and teaches the policy to freeze. Watch
  ``torque_saturation_ratio`` and the relative term magnitudes early on; drop to
  -6.0 if the torque term exceeds ~60 % of the spin term.

  ``cage_margin`` is 0.03, not reorient's 0.01. The cage AABB is built from body
  **origins**, which exclude the fingertip geometry the object actually rests on.
  Measured at reset: the nailong sits ~10 mm beyond the +x face of the 0.01-margin
  box, so 100 % of episodes were flagged outside at t=0 and ``cage_drop``
  terminated every episode at exactly step 10. At 0.03 the containment is 0 % outside
  with zero excess across 256 resets. This is a fingertip-grasp property, not a
  grasp-quality problem -- reorient's cube is enveloped closer to the palm.

  ``finger_collision_weight`` is -0.25, not reorient's -1.0. Measured: the
  calibrated nailong pinch holds ~1.7 finger-finger contacts at t=0 and they
  persist, whereas reorient's grasp opens out to 0 within 20 steps. At -1.0 that is
  a constant ~-0.1/step tax the policy cannot escape without abandoning the grasp
  it is supposed to maintain -- a fixed bias, not a learning signal. Self-collision
  is still worth discouraging (it wears real hardware), just not at a weight that
  competes with the task.

  ``cage_escape_weight`` is -20.0, not reorient's -300.0. MEASURED in a 40-iteration
  smoke run: at -300 the term peaks at -69/step against a maximum spin reward of
  +1.5/step (46x). Episode reward was dominated by ``cage_escape`` at -19.9 versus
  ``spin_rate`` at +0.13, and the policy learned only "do not drop it" -- survival
  collapsed from 235 to 21 steps and never recovered, with tilt pinned at ~69 deg.
  Reorient affords -300 because its own reward scale is ~10x larger (weight 25
  orientation alignment plus 11.4 hold escalation); copying the weight without
  rescaling to this task's magnitudes was the error. At -20 the drop penalty still
  peaks near -4.6/step (~3x the max spin reward) -- firmly discouraging, but no
  longer the only gradient visible.

  ``action_rate_weight`` is -0.05, not -0.5. Same smoke run: the term reached -1.7
  per episode, >10x ``spin_rate``, while ``action_delta_rms`` sat at 0.68 on a +/-1
  action range. The policy was thrashing AND being dominated by the smoothness
  penalty rather than by the task.

  ``cage_escape_weight`` -8.0 and ``object_held_weight`` 4.0 replace the earlier
  -20.0 / 0.5 pair. MEASURED over the 1000-iteration run: ``cage_escape`` sat at a
  flat -1.32 per episode from iteration 100 to 999 -- it never fell, i.e. the policy
  never learned to reduce it, so it acted as a constant unavoidable cost rather
  than a gradient. Meanwhile ``object_held`` contributed only +0.043, ~30x smaller,
  despite the term itself being well-formed (verified: 0.99 at reset, decaying
  smoothly as the grasp degrades). The 40:1 punish-to-reward asymmetry made
  "don't drop" overwhelmingly dominant over "hold well while spinning", and the
  policy converged to a compromise where fast-spinning episodes died quickly and
  long-lived ones barely rotated (whole-population 0.52 rad/s versus 0.145 rad/s
  among episodes surviving past 200 steps). Rebalancing to 2:1 keeps dropping
  clearly bad while making a good grasp actively worth holding.

  ``overspeed_slope`` defaults to 0, i.e. the reward saturates at +1 and every
  rate above the curriculum target pays the same. That makes the target a floor
  rather than a setpoint, which is fine when the goal is "spin as fast as it can
  hold" and wrong when a specific speed is wanted -- MEASURED, the released
  policies run at 2.26 (+Z) and 2.77 (+Y) rad/s against a 2.0 endpoint, so the
  ceiling stops binding well before the end of training. The ``_slow`` variants
  set it to 1.0.

  ``overspeed_reference`` is the rad/s that penalty is measured against, and is
  the curriculum ENDPOINT, not its live target. Tying it to the live target makes
  the cap ratchet up with the curriculum and punish the very exploration the
  curriculum exists to elicit -- MEASURED, 19 iterations into a +Y_slow run the
  policy turned 0.88 rad/s against a target still at its 0.3 floor and
  ``spin_rate`` sat at -3.2, the largest term in the set and negative.
  """
  return {
    # --- task ---
    "spin_rate": RewardTermCfg(
      func=mdp.SpinRateReward,
      weight=spin_rate_weight,
      params={
        "object_cfg": SceneEntityCfg("object"),
        "robot_cfg": SceneEntityCfg("robot", body_names=(".*_palm_link",)),
        "curriculum_term": "spin_speed",
        "default_target_speed": default_target_speed,
        "direction": spin_direction,
        "object_local_axis": object_local_axis,
        # "object" = spin the object's own body axis (historical); "palm" = spin
        # the palm frame's own axis -- used by the ball, where the body axes of a
        # sphere carry no physical meaning.
        "axis_frame": axis_frame,
        "rate_mode": rate_mode,
        "overspeed_slope": overspeed_slope,
        "overspeed_reference": overspeed_reference,
        "align_gate_weight": align_gate_weight,
        "lift_gate_weight": lift_gate_weight,
        "lift_gate_clear_z": lift_gate_clear_z,
      },
    ),
    # Keep the object riding the fingertip orbit, clear of the palm cup. The
    # binary no_palm gates (object_held/pad_contact) only withhold a bonus once
    # the palm is touched, giving no gradient in the "settling onto the palm"
    # regime; this is the continuous counterpart and is off by default so the
    # nailong configuration is untouched. weight is 0 -> RewardManager skips it.
    "palm_distance": RewardTermCfg(
      func=mdp.palm_distance_penalty,
      weight=palm_distance_weight,
      params={
        "robot_cfg": SceneEntityCfg("robot", body_names=(".*_palm_link",)),
        "object_cfg": SceneEntityCfg("object"),
        "clear_z": palm_clear_z,
      },
    ),
    # Ball-not-dropping cliff: floor_z cuts the measured resting orbit with
    # margin, so this is 0 across the whole ride band until the object
    # centre drops out of the fingertip support funnel and ramps to 1 at the palm
    # plane -- a "the ball fell off the fingertips" cost, distinct from
    # palm_distance (a soft lift off the palm cup that acts right at the orbit).
    # Off by default; the ball task enables it with a negative weight.
    "fingertip_drop": RewardTermCfg(
      func=mdp.fingertip_drop_penalty,
      weight=fingertip_drop_weight,
      params={
        "robot_cfg": SceneEntityCfg("robot", body_names=(".*_palm_link",)),
        "object_cfg": SceneEntityCfg("object"),
        "floor_z": fingertip_floor_z,
      },
    ),
    # The ball's explicit "spin about own +Z, +Z parallel to palm +X" orientation
    # constraint. Off by default (weight 0.0 -> RewardManager skips it); the ball
    # HORA chain enables it. Anchors the spin axis to palm +X directly, unlike
    # axis_align which anchors to the default grasp's body vector -- the two only
    # coincide once the reset pose already points +Z along palm +X.
    "object_z_palm_x": RewardTermCfg(
      func=mdp.object_z_palm_x_alignment,
      weight=object_z_palm_x_weight,
      params={
        "robot_cfg": SceneEntityCfg("robot", body_names=(".*_palm_link",)),
        "object_cfg": SceneEntityCfg("object"),
        "upright_bound": object_z_palm_x_upright_bound,  # ~35 deg，由配置传入
        "margin": object_z_palm_x_margin,
        "require_spin": True,
      },
    ),
    "axis_align": RewardTermCfg(
      func=mdp.spin_axis_alignment,
      weight=axis_align_weight,
      params={"upright_bound": 0.35, "margin": 2.79, "require_spin": True},
    ),
    # Fingertip-held bonus. Uses the tip_spin variant rather than reorient's
    # palm_detach_reward: the latter reads found[:, 0] (first primary body only),
    # while num_slots is per-primary so `found` has one column per body. This task
    # depends on the distinction -- "held on >=2 fingertips, clear of the palm" is
    # exactly the configuration a spin gait needs.
    "object_held": RewardTermCfg(
      func=mdp.object_held_reward,
      weight=object_held_weight,
      params={"min_tips": 2, "require_spin": True},
    ),
    # Contact CONTINUITY: at least two fingers must be touching with their pads at
    # every instant. object_held only asks that the object be off the palm and on
    # some distal link; this additionally requires the contacts be pad contacts and
    # that there be two of them, which is the weakest condition under which the
    # object's orientation stays controllable while a third finger repositions.
    "pad_contact": RewardTermCfg(
      func=mdp.PadContactReward,
      weight=pad_contact_weight,
      params={
        "sensor_cfg": SceneEntityCfg("tip_object_contact"),
        "min_pads": 2,
        "cos_threshold": 0.5,
        "require_spin": True,
      },
    ),
    # --- anti-exploit / stability ---
    # -30, not -6. MEASURED on the 1500-iteration policy: while airborne it still
    # collects spin reward +0.227/step against an airborne cost of only -0.105/step,
    # i.e. throwing the object NETS +0.12/step. Losing all contact was profitable,
    # just less profitable than holding (+0.79), so the policy learned a throw-and-
    # catch gait: 3.3 regrasps per 100 steps with zero-contact flights averaging 20+
    # steps, of which only 56 % are caught (585 recoveries vs 464 deaths). Every
    # death had exactly 0.00 fingertips in contact -- the object is genuinely
    # dropped, not wrongly terminated. -30 makes flight strictly unprofitable
    # (spin cannot exceed 1.5/step by construction).
    "airborne": RewardTermCfg(func=mdp.object_airborne_penalty, weight=airborne_weight),
    "object_linvel": RewardTermCfg(
      func=mdp.object_linvel_penalty, weight=object_linvel_weight
    ),
    "spin_wobble": RewardTermCfg(
      func=mdp.spin_axis_wobble_penalty, weight=spin_wobble_weight
    ),
    # --- regularization (reused from reorient) ---
    "hand_pose": RewardTermCfg(func=mdp.hand_pose_penalty, weight=hand_pose_weight),
    "action_rate": RewardTermCfg(
      func=mdp.action_rate_combined,
      weight=action_rate_weight,
      params={"jerk_scale": action_jerk_scale},
    ),
    "torque": RewardTermCfg(func=mdp.torque_penalty, weight=torque_weight),
    # HORA's largest penalty (-2.0 against a 1.0 rotate reward); ours is off by
    # default so enabling it is one measured experiment rather than a silent
    # change to a tuned configuration. See ``joint_work_penalty``.
    "work": RewardTermCfg(
      func=mdp.joint_work_penalty,
      weight=work_weight,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=actuated_joint_names)},
    ),
    "tip_slide": RewardTermCfg(
      func=mdp.tip_slide_penalty,
      weight=tip_slide_weight,
      params={
        "robot_cfg": SceneEntityCfg("robot", site_names=tip_site_names),
        "sensor_cfg": SceneEntityCfg("tip_object_contact"),
        "contact_threshold": 0.0,
      },
    ),
    "finger_collision": RewardTermCfg(
      func=mdp.finger_self_collision_penalty,
      weight=finger_collision_weight,
      params={"sensor_cfg": SceneEntityCfg("finger_collision")},
    ),
    # Weight must stay non-zero: cage_drop termination reads the counter this
    # term maintains, and RewardManager skips zero-weight terms.
    "cage_escape": RewardTermCfg(
      func=mdp.CageEscapePenalty,
      weight=cage_escape_weight,
      params={
        "robot_cfg": SceneEntityCfg("robot", body_names=cage_escape_bodies),
        "margin": cage_margin,
      },
    ),
  }


def build_tip_spin_terminations(
  tip_over_deg: float = 0.0,
) -> dict[str, TerminationTermCfg]:
  """Time-out plus cage escape, and optionally a tip-over termination.

  ``tip_over_deg`` defaults to 0.0 = disabled, keeping the historical behaviour
  described below. See ``mdp.terminations.object_tipped_over`` for why a threshold
  near 75 deg does not contradict this reasoning.

  The reward already removes the tumble optimum without a cliff (``spin`` decays
  as ``cos(tilt)``, exactly 0 at 90 deg). A hard tilt termination would instead be an
  early-training cliff: the object *will* tilt 40-60 deg repeatedly for the first
  thousand-odd iterations, and terminating there truncates rollouts to ~30 steps
  and starves the recovery data that ``axis_align`` needs to be learnable.
  """
  terms = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "cage_drop": TerminationTermCfg(
      func=mdp.cage_drop,
      params={"max_outside_steps": 10},
    ),
  }
  if tip_over_deg > 0.0:
    terms["tip_over"] = TerminationTermCfg(
      func=mdp.object_tipped_over,
      params={"max_tilt_deg": float(tip_over_deg)},
    )
  return terms


def build_tip_spin_curriculum(
  speed_start: float = SPIN_SPEED_START,
  speed_end: float = SPIN_SPEED_END,
  adaptive_target_steps: int = 70,
) -> dict[str, CurriculumTermCfg]:
  """Spin-speed curriculum plus the reused adaptive-episode disturbance schedule.

  ``adaptive_episode`` must exist: ``object_disturbance_force`` references it by
  name, and without it the disturbance silently runs at full scale from step 0.
  ``adaptive_target_steps`` must stay below the episode length (now 100 steps) --
  above ``max_episode_length`` the target is unreachable, ``early_drop`` is always
  true, and the curriculum decays monotonically to its floor. 70 also sits above
  the ~44-step survival the last run plateaued at, so it stays a stretch goal.
  """
  return {
    "spin_speed": CurriculumTermCfg(
      func=mdp.spin_speed_curriculum,
      params={
        "speed_start": speed_start,
        "speed_end": speed_end,
        "speed_step": 0.1,
        # 0.72, not 0.85. MEASURED: achieved_ratio_ema plateaus at ~0.789, so a
        # 0.85 gate is never cleared -- the curriculum promoted once in 600
        # iterations and not at all in 1000, leaving the target pinned near its
        # 0.5 floor while the 2.0 endpoint stayed unreachable. The ratio is a
        # noisy population statistic, not a hard capability bound, so demanding
        # 85 % of target before advancing is stricter than the signal supports.
        "promote_ratio": 0.72,
        "demote_ratio": 0.45,
        "ema_alpha": 0.01,
        "cooldown_calls": 2000,
        "min_episode_steps": 40,
      },
    ),
    "adaptive_episode": CurriculumTermCfg(
      func=mdp.adaptive_episode_curriculum,
      params={
        "target_steps": adaptive_target_steps,
        "inc_rate": 0.1,
        "dec_rate": 0.2,
        "min_scale": 0.05,
        "drop_gamma": 1.0,
      },
    ),
    "spin_stats": CurriculumTermCfg(func=mdp.spin_progress_stats),
  }


def build_tip_spin_metrics(
  palm_body_names: tuple[str, ...],
) -> dict[str, MetricsTermCfg]:
  """Build the metrics group: spin progress plus reused smoothness diagnostics."""
  return {
    # --- task-specific ---
    "spin_rate_rad_s": MetricsTermCfg(func=mdp.spin_rate_rad_s),
    "spin_rate_abs": MetricsTermCfg(func=mdp.spin_rate_abs),
    "total_revolutions": MetricsTermCfg(func=mdp.total_revolutions),
    "object_tilt_deg": MetricsTermCfg(func=mdp.object_tilt_deg),
    "object_z_palm_x_tilt_deg": MetricsTermCfg(
      func=mdp.object_z_palm_x_tilt_deg,
      params={
        "robot_cfg": SceneEntityCfg("robot", body_names=palm_body_names),
        "object_cfg": SceneEntityCfg("object"),
      },
    ),
    # --- reused diagnostics ---
    "action_delta_rms": MetricsTermCfg(func=mdp.action_delta_rms),
    "action_jerk_rms": MetricsTermCfg(func=mdp.action_jerk_rms),
    "cage_escape_frequency": MetricsTermCfg(func=mdp.cage_escape_frequency),
    "fingertip_contact_count": MetricsTermCfg(
      func=mdp.fingertip_contact_count,
      params={"sensor_cfg": SceneEntityCfg("tip_object_contact")},
    ),
    "torque_saturation_ratio": MetricsTermCfg(
      func=mdp.torque_saturation_ratio,
      params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",))},
    ),
    "joint_acceleration_rms": MetricsTermCfg(
      func=mdp.joint_acceleration_rms,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "joint_vel_rms": MetricsTermCfg(
      func=mdp.joint_vel_rms,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "object_height_above_palm": MetricsTermCfg(
      func=mdp.cube_height_above_palm,
      params={"robot_cfg": SceneEntityCfg("robot", body_names=palm_body_names)},
    ),
    "object_distance_to_palm": MetricsTermCfg(
      func=mdp.cube_distance_to_palm,
      params={"robot_cfg": SceneEntityCfg("robot", body_names=palm_body_names)},
    ),
    "finger_collision_frequency": MetricsTermCfg(
      func=mdp.finger_collision_frequency,
      params={"sensor_cfg": SceneEntityCfg("finger_collision")},
    ),
    "survival_steps": MetricsTermCfg(func=mdp.cube_survival_steps),
  }
