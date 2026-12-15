# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Term-group builders for the pose_reach task.

``pose_reach_env_cfg.make_pose_reach_env_cfg`` calls these ``build_*`` functions
to assemble a ``ManagerBasedRlEnvCfg``. Splitting the per-group construction
out of the env-cfg keeps the top-level assembly file small and makes
individual term groups easy to inspect, override, or unit-test.

Robot-binding note: this module owns the full pose_reach task design,
including decisions that conceptually belong at the robot-binding layer
(``config/<robot>/env_cfgs.py``):

- 8 contact sensors (``build_pose_reach_sensors``) — patterns include
  the hardcoded ``right_palm_link`` subtree filter for ``finger_collision``.
  The 8th, ``grasp_wrench_contact``, backs the POISE ``Q_t`` grasp-quality
  metric (and later the Eq. 9 reward); it is deliberately *not* merged into
  ``tip_object_contact``, whose ``num_slots``=5 / ``reduce="mindist"`` layout
  is pinned by other consumers.
- The ``object_held`` reward and the boosted ``finger_collision`` weight.
- The 2-group startup contact_params DR split, grouped by hand anatomy:
  ``contact_params_palm_thumb`` for the 5 geoms of the continuous
  silicone-pad compliance zone (palm + entire thumb: link2_col,
  link2_softbody, link3, link4), and ``contact_params_fingers`` for the
  12 geoms of the rigid grasping fingers (fingers 2-5, link2-4). Width
  × (2.0, 5.0) on the soft-pad group, width × (1.0, 2.0) on the fingers
  group; both events carry solimp_dmin_range=(0.5, 1.0). The thumb
  fingertip's link4 mesh belongs in the soft-pad zone with the rest of
  the thumb, not in a separate fingertip bucket.

The Gaia20 Hand right-hand asset is therefore baked in here. A second
robot binding (e.g. left hand) would need either a parallel terms module
or an explicit override at the binding site.
"""

from __future__ import annotations

from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, SensorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from stella_reorientation.tasks.pose_reach import mdp
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (
  GAIAPRO_POSE_REACH_OBJECT_MASS_KG,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  TRAINED_FAMILY,
  family_of,
)
from stella_reorientation.tasks.pose_reach.config.pose_reach_config import (
  ACTION_EMA_ALPHA,
  ACTION_RATE_WEIGHT,
  ACTION_SCALE,
  ACTION_WARMUP_S,
  CAGE_ESCAPE_MARGIN_M,
  CAGE_ESCAPE_WEIGHT,
  CUBE_POS_NOISE_HALFWIDTH,
  CURRICULUM_MIN_SAMPLES,
  CURRICULUM_SUCCESS_RATE,
  CURRICULUM_WARMUP_WINDOWS,
  CURRICULUM_WINDOW_STEPS,
  DISTURBANCE_INTERVAL_S,
  DISTURBANCE_MAX_SPEED,
  DISTURBANCE_MIN_SPEED,
  DISTURBANCE_RAMPUP_FRAC,
  DISTURBANCE_WARMUP_FRAC,
  DISTURBANCE_WARMUP_S,
  DOF_ARMATURE_RANGE,
  DOF_DAMPING_RANGE,
  DOF_FRICTIONLOSS_RANGE,
  ENCODER_BIAS_RANGE,
  FINGER_SOLIMP_WIDTH_RANGE,
  GOAL_COMPLETION_WEIGHT,
  GOAL_MIN_HANDLE_OFF_WRIST_Z_DEG,
  GOAL_POS_NOISE_HALFWIDTH,
  GOAL_RESAMPLING_TIME_RANGE,
  GOAL_SWITCH_DELAY,
  GOAL_SWITCH_TIMEOUT_S,
  JOINT_ANGLE_NOISE_HALFWIDTH,
  LINK_INERTIA_RANGE,
  LINK_MASS_RANGE,
  MIN_GOAL_INTERVAL_S,
  OBJECT_COM_RANGE,
  OBJECT_MASS_RANGE,
  OBJECT_SIZE_RANGE,
  OBS_INJECTION_PROB,
  ORI_ERROR_NOISE_STD,
  PAD_SOLIMP_WIDTH_RANGE,
  PALM_CONTACT_WEIGHT,
  PD_KD_RANGE,
  PD_KP_RANGE,
  POS_SUCCESS_THRESHOLD_M,
  POSE_REACH_WEIGHT,
  POWER_WEIGHT,
  RESET_OBJECT_POS_NOISE,
  RESET_PITCH_RANGE,
  ROBOT_FRICTION_RANGE,
  ROBOT_GEOM_SIZE_RANGE,
  SOLIMP_DMIN_RANGE,
  SOLREF_DAMPRATIO_RANGE,
  SOLREF_TIMECONST_RANGE,
  SUCCESS_HOLD_STEPS,
  SUCCESS_THRESHOLD_RAD,
  TORQUE_WEIGHT,
)
from stella_reorientation.tasks.pose_reach.mdp.cage import CAGE_DROP_MAX_OUTSIDE_STEPS
from stella_reorientation.tasks.pose_reach.mdp.commands import InHandPoseReachCommandCfg
from stella_reorientation.tasks.pose_reach.mdp.event_impl.grasp_cache import (
  cache_manifest_expectations,
  validate_qualified_cache,
)

# The object entity's name, from the registry rather than a literal. The scene
# built by the env cfg must contain this entity; ``active_object.get_active_object_layout``
# is what fails loudly if it does not.
_TRAINED_FAMILY = family_of(TRAINED_FAMILY)
_OBJECT_ENTITY = _TRAINED_FAMILY.entity_name

#: Standard gravity, for turning the trained object's mass into the weight that
#: ``palm_contact``'s ``force_ref_n`` is expressed in. Only ever multiplied by a
#: mass to make a force scale, so the exact value is not load-bearing -- it is
#: spelled out rather than folded into a literal so the reader can see that the
#: penalty's unit is "the object's own weight", not newtons-in-the-abstract.
_STANDARD_GRAVITY = 9.81


def build_pose_reach_observations(
  history_length: int,
  tip_body_names: tuple[str, ...],
  dr_param_geoms: tuple[str, ...],
) -> dict[str, ObservationGroupCfg]:
  """Build policy and critic observation groups."""
  policy_terms = {
    "noisy_joint_angles": ObservationTermCfg(
      func=mdp.joint_pos_limit_normalized,
      noise=Unoise(
        n_min=-JOINT_ANGLE_NOISE_HALFWIDTH, n_max=JOINT_ANGLE_NOISE_HALFWIDTH
      ),
      history_length=history_length,
    ),
    "qpos_error": ObservationTermCfg(
      func=mdp.joint_pos_target_error,
      history_length=history_length,
    ),
    # Absolute cube position in tag frame (not a delta from a reference).
    "cube_pos_in_tag": ObservationTermCfg(
      func=mdp.cube_pos_in_tag,
      params={"injection_prob": OBS_INJECTION_PROB},
      noise=Unoise(
        n_min=-CUBE_POS_NOISE_HALFWIDTH, n_max=CUBE_POS_NOISE_HALFWIDTH
      ),
      history_length=history_length,
    ),
    # The two goal-error observations carry their noise *inside* the term
    # rather than through the `noise=` model, because the noise has to follow
    # the curriculum's stage and `NoiseModel.__call__(data)` never sees the env.
    # Full-range values are unchanged (0.05 std / 0.008 half-width, the numbers
    # the noise model used to apply); early stages get proportionally less, so
    # the error the stage is about stays above the noise floor. See
    # `mdp.observations.goal_rot_err_6d`.
    "cube_ori_error": ObservationTermCfg(
      func=mdp.goal_rot_err_6d,
      params={
        "command_name": "pose_reach_command",
        "injection_prob": OBS_INJECTION_PROB,
        "noise_std": ORI_ERROR_NOISE_STD,
      },
      history_length=history_length,
    ),
    "goal_pos_err_in_tag": ObservationTermCfg(
      func=mdp.goal_pos_err_in_tag,
      params={
        "command_name": "pose_reach_command",
        "injection_prob": OBS_INJECTION_PROB,
        "noise_halfwidth": GOAL_POS_NOISE_HALFWIDTH,
      },
      history_length=history_length,
    ),
    "action_history": ObservationTermCfg(
      func=mdp.previous_raw_action,
      history_length=history_length,
    ),
  }

  critic_terms = {
    "joint_angles": ObservationTermCfg(
      func=mdp.joint_pos_limit_normalized,
      history_length=history_length,
    ),
    "qpos_error": ObservationTermCfg(
      func=mdp.joint_pos_target_error,
      history_length=history_length,
    ),
    "cube_pos_in_tag": ObservationTermCfg(
      func=mdp.cube_pos_in_tag,
      history_length=history_length,
    ),
    "cube_ori_error": ObservationTermCfg(
      func=mdp.goal_rot_err_6d,
      params={"command_name": "pose_reach_command"},
      history_length=history_length,
    ),
    "goal_pos_err_in_tag": ObservationTermCfg(
      func=mdp.goal_pos_err_in_tag,
      params={"command_name": "pose_reach_command"},
      history_length=history_length,
    ),
    "action_history": ObservationTermCfg(
      func=mdp.previous_raw_action,
      history_length=history_length,
    ),
    # Privileged observations
    "true_joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      history_length=history_length,
    ),
    "true_joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      history_length=history_length,
    ),
    "fingertip_positions": ObservationTermCfg(
      func=mdp.body_pos_rel,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=tip_body_names),
        "offset": (0.0, 0.0, 0.5),
      },
      scale=5.0,
      history_length=history_length,
    ),
    "cube_pos_in_tag_clean": ObservationTermCfg(
      func=mdp.cube_pos_in_tag,
    ),
    "cube_ori_error_clean": ObservationTermCfg(
      func=mdp.goal_rot_err_6d,
      params={"command_name": "pose_reach_command"},
    ),
    "goal_pos_err_clean": ObservationTermCfg(
      func=mdp.goal_pos_err_in_tag,
      params={"command_name": "pose_reach_command"},
    ),
    "cube_linvel": ObservationTermCfg(func=mdp.root_lin_vel_w),
    "cube_angvel": ObservationTermCfg(func=mdp.root_ang_vel_w),
    "pert_dir": ObservationTermCfg(
      func=mdp.perturbation_direction,
    ),
    "pert_velocity": ObservationTermCfg(
      func=mdp.perturbation_velocity,
    ),
    "state_progress": ObservationTermCfg(
      func=mdp.command_state_progress,
      params={"command_name": "pose_reach_command"},
    ),
    "cage_counter": ObservationTermCfg(
      func=mdp.cage_counter_progress,
      # The shared drop threshold, not a literal that can drift from it: this
      # critic feature is the counter *normalized by what counts as a drop*, so
      # a mismatch would quietly rescale the input rather than break a shape.
      params={"max_outside_steps": CAGE_DROP_MAX_OUTSIDE_STEPS},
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
      },
    ),
    "palm_rot_6d": ObservationTermCfg(
      func=mdp.palm_rot_6d_w,
      params={"asset_cfg": SceneEntityCfg("robot")},
    ),
  }

  return {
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


def build_pose_reach_sensors(
  tip_collision_geoms: tuple[str, ...],
  tip_body_names: tuple[str, ...],
  undesired_object_contact_bodies: tuple[str, ...],
  proximal_object_contact_bodies: tuple[str, ...],
  distal_object_contact_bodies: tuple[str, ...],
  finger_collision_geoms: tuple[str, ...],
  hand_contact_geoms: tuple[str, ...],
) -> tuple[SensorCfg, ...]:
  """Build the 8 contact sensors required by the pose_reach task.

  Hardcoded Gaia20 Hand right-hand: ``finger_collision`` filters against
  the ``right_palm_link`` subtree.
  """
  # The object side is matched by BODY, not by the collision geom's name. It used
  # to be ``mode="geom"`` with ``collision_geom_name``, which silently ignored
  # every other geom the object has: name matching is ``re.fullmatch``
  # (``mjlab/utils/lab_api/string.py``), and ``ContactSensorCfg.secondary_policy``
  # defaults to ``"first"``, so a third geom is neither matched nor reported --
  # it just under-counts. The hammer has three collision geoms.
  #
  # This is a real behaviour change, not a rename: on the two-geom hammer the old
  # pattern saw the handle hull and was blind to ``hammer_head``, so a fingertip
  # resting on the head read as "not touching". It now counts. Terms that index
  # this sensor (fingertip contact, object_held) and the grasp-quality cone that
  # ``grasp_wrench_contact`` feeds both change scale where the head is involved.
  tip_object_contact = ContactSensorCfg(
    name="tip_object_contact",
    primary=ContactMatch(mode="geom", pattern=tip_collision_geoms, entity="robot"),
    secondary=ContactMatch(
      mode="body", pattern=_TRAINED_FAMILY.body_name, entity=_OBJECT_ENTITY
    ),
    fields=("found", "force"),
    reduce="mindist",
    num_slots=1,
  )
  palm_object_contact = ContactSensorCfg(
    name="palm_object_contact",
    primary=ContactMatch(mode="body", pattern=".*_palm_link", entity="robot"),
    secondary=ContactMatch(
      mode="body", pattern=_TRAINED_FAMILY.body_name, entity=_OBJECT_ENTITY
    ),
    fields=("force",),
    reduce="netforce",
    num_slots=1,
  )
  # Used by object_held, with distal_finger_object_found: the cube counts as held
  # if EITHER is touching, so a palm-supported grasp is a grasp.
  palm_object_found = ContactSensorCfg(
    name="palm_object_found",
    primary=ContactMatch(
      mode="body",
      pattern=proximal_object_contact_bodies,
      entity="robot",
    ),
    secondary=ContactMatch(
      mode="body", pattern=_TRAINED_FAMILY.body_name, entity=_OBJECT_ENTITY
    ),
    fields=("found",),
    reduce="mindist",
    num_slots=1,
  )
  distal_finger_object_found = ContactSensorCfg(
    name="distal_finger_object_found",
    primary=ContactMatch(
      mode="body",
      pattern=distal_object_contact_bodies,
      entity="robot",
    ),
    secondary=ContactMatch(
      mode="body", pattern=_TRAINED_FAMILY.body_name, entity=_OBJECT_ENTITY
    ),
    fields=("found",),
    reduce="mindist",
    num_slots=1,
  )
  undesired_object_contact = ContactSensorCfg(
    name="undesired_object_contact",
    primary=ContactMatch(
      mode="body", pattern=undesired_object_contact_bodies, entity="robot"
    ),
    secondary=ContactMatch(
      mode="body", pattern=_TRAINED_FAMILY.body_name, entity=_OBJECT_ENTITY
    ),
    fields=("force",),
    reduce="netforce",
    num_slots=1,
  )
  robot_contact = ContactSensorCfg(
    name="robot_contact",
    primary=ContactMatch(mode="body", pattern=tip_body_names, entity="robot"),
    fields=("force",),
    reduce="netforce",
    num_slots=1,
  )
  finger_collision = ContactSensorCfg(
    name="finger_collision",
    primary=ContactMatch(mode="geom", pattern=finger_collision_geoms, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="right_palm_link", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=5,
  )
  # Per-contact wrench geometry for POISE Eq. (8)-(9)'s grasp-quality margin.
  #
  # A separate sensor rather than an extension of ``tip_object_contact``, even
  # though both see hand-vs-object contacts, because the two want incompatible
  # reductions. ``tip_object_contact`` is ``mindist`` with one slot per fingertip
  # and other terms index it positionally against the five tip sites; switching
  # it to ``maxforce`` would silently re-point every one of those indices at
  # "whichever contact happens to be strongest" instead of "that finger". The
  # duplication is the cheaper mistake.
  #
  # ``maxforce`` is the only reduction that keeps per-contact wrenches: ``none``
  # leaves the slot order unspecified, and ``netforce`` collapses each primary to
  # a single net wrench -- losing the individual ray directions the cone is built
  # from, which is precisely what this term needs.
  #
  # ``global_frame`` stays False on purpose. In this mjlab version
  # ``_transform_to_global_frame`` builds its rotation as
  # ``[tangent, cross(normal, tangent), normal]`` *columns* and applies it to a
  # contact-frame force whose first component is the normal -- permuting the axes.
  # The wrench reconstruction in ``mdp/grasp_quality.py`` rebuilds the world
  # frame from the unit vectors itself, which is both correct and independent of
  # that code path.
  #
  # Object side by BODY for the same reason as ``tip_object_contact`` above: a
  # geom-scoped pattern sees only the geom it names, and this object has three.
  grasp_wrench_contact = ContactSensorCfg(
    name="grasp_wrench_contact",
    primary=ContactMatch(mode="geom", pattern=hand_contact_geoms, entity="robot"),
    secondary=ContactMatch(
      mode="body", pattern=_TRAINED_FAMILY.body_name, entity=_OBJECT_ENTITY
    ),
    fields=("found", "force", "pos", "normal", "tangent"),
    reduce="maxforce",
    num_slots=1,
  )
  return (
    tip_object_contact,
    palm_object_contact,
    palm_object_found,
    distal_finger_object_found,
    undesired_object_contact,
    robot_contact,
    finger_collision,
    grasp_wrench_contact,
  )


def build_pose_reach_actions(
  reset_reference: bool = False,
) -> dict[str, ActionTermCfg]:
  """Build the action term group.

  Args:
    reset_reference: read the zero-action pose from what this episode's reset
      wrote instead of from ``default_joint_pos``. Required by any cache whose
      rows were **not** sampled inside ``ACTION_SCALE`` of the default pose --
      i.e. anything from an external search such as the lightning route -- since
      without it those rows are uncommandable and the grasp collapses after
      warm-up with no error. See ``JointPositionOffsetEMAAction``. Off by default
      so the collector's own rows keep the semantics they were validated under.
  """
  return {
    "joint_pos": mdp.JointPositionOffsetEMAActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      action_scale=ACTION_SCALE,
      ema_alpha=ACTION_EMA_ALPHA,
      warmup_time_s=ACTION_WARMUP_S,
      reset_reference=reset_reference,
    )
  }


def build_pose_reach_commands(
  base_body_patterns: tuple[str, ...],
) -> dict[str, CommandTermCfg]:
  """Build the command term group.

  ``base_body_patterns`` is the derived half of the goal sampler's workspace test:
  a goal position must not intersect the fixed base. It is threaded from the
  binding layer for the same reason ``cage_escape_bodies`` is -- the answer is a
  property of the hand, and a default here would silently reshape the goal
  distribution. The other half, the box the goal centre must land in, is a
  literal in :mod:`...mdp.goal_sampling` and is deliberately not threaded.
  """
  return {
    "pose_reach_command": InHandPoseReachCommandCfg(
      # Render-time ghost geometry, not an object reference -- the command reads
      # the held object through the accessor and never names an entity.
      visual_mesh_name=(
        f"{_OBJECT_ENTITY}/{_TRAINED_FAMILY.visual_mesh_name}"
      ),
      base_body_patterns=base_body_patterns,
      resampling_time_range=GOAL_RESAMPLING_TIME_RANGE,
      # POISE Sec. V-A, fixed at every curriculum stage: 10 deg / 10 mm, held for
      # N = 20 consecutive steps. Deliberately not derived from the stage limits
      # -- see ``InHandPoseReachCommandCfg.success_threshold``. The values live in
      # ``config/pose_reach_config.py`` §1, which is also where the reason the
      # eval side keeps its own copies is written down.
      success_threshold=SUCCESS_THRESHOLD_RAD,
      pos_success_threshold=POS_SUCCESS_THRESHOLD_M,
      success_hold_steps=SUCCESS_HOLD_STEPS,
      # POISE Sec. III: reached -> "A new target is *then* sampled without
      # resetting the hand-object state". No dwell. 2 is the smallest value that
      # lets Eq. (7)'s 45 be read, because the reward sees ``success_achieved`` a
      # step late and ``window_timer`` is already 1 on the success step. The old
      # 20 paid a second full ``0.5 * s_t`` phase against a goal that had not
      # moved -- see ``InHandPoseReachCommandCfg.goal_switch_delay``.
      goal_switch_delay=GOAL_SWITCH_DELAY,
      # Off (0.0): POISE Sec. III retires a target by *reaching* it, never by
      # outliving it. On at 5.0 s 2026-09-22..09-24 for the reason recorded on
      # ``InHandPoseReachCommandCfg.goal_switch_timeout`` -- read that before
      # turning it back on, it also carries what to watch for.
      goal_switch_timeout=GOAL_SWITCH_TIMEOUT_S,
      min_goal_interval=MIN_GOAL_INTERVAL_S,
      # The trained family's own handle axis, or None for a handleless object.
      # Threaded from the family rather than defaulted here for the same reason
      # as ``base_body_patterns``: it decides what a goal may ask for, and a
      # value hard-coded in the generic builder would silently apply (or
      # silently not apply) when the trained object changes.
      handle_axis_local=_TRAINED_FAMILY.handle_axis_local,
      min_handle_off_wrist_z_deg=GOAL_MIN_HANDLE_OFF_WRIST_Z_DEG,
      debug_vis=False,
    )
  }


def build_pose_reach_events(
  robot_friction_geoms: tuple[str, ...],
  robot_geom_size_geoms: tuple[str, ...],
  contact_params_palm_thumb_geoms: tuple[str, ...],
  contact_params_finger_geoms: tuple[str, ...],
  reset_joint_position_range: dict[str, tuple[float, float]] | None,
  grasp_cache_file: str | None = None,
  cache_validation: str | None = None,
  defer_cache_validation: bool = False,
) -> dict[str, EventTermCfg]:
  """Build all event terms (resets, intervals, startup DR).

  Args:
    grasp_cache_file: the collected diverse-grasp cache G for whichever family
      the scene builds (``cache/<stem>_n<N>.npy``, see
      ``mdp.event_impl.grasp_cache``). When given, the whole initial state -- robot
      root, joints and cube pose -- comes from a sampled row of G instead of the
      three independent resets below, and those three are dropped: leaving them in
      would re-randomize the cube's attitude and the joints *after* the sampled
      grasp was written, which is exactly the unvalidated initial state the cache
      exists to remove. ``None`` (no cache collected) keeps the historical resets
      untouched.
    cache_validation: ``None`` trusts the cache's contents (row width only), which
      is right for a cache this repo's collector wrote. ``"qualified"`` /
      ``"paper_screened"`` additionally require a manifest beside the ``.npy`` and
      verify it against the asset being built -- see
      ``mdp.event_impl.grasp_cache.cache_manifest_expectations``. The check runs
      **here**, while the cfg
      is being assembled, and not only at the first reset: an untrusted cache is
      exactly the case where failing before the scene compiles is worth more than
      failing after.
    defer_cache_validation: skip the check above and let it land at the first
      reset instead (``get_grasp_cache_state`` runs the identical call there, once
      per env). It exists for exactly one caller -- the task registration in
      ``config/gaiapro_hand/__init__.py``, which builds cfgs at **import** time.
      Without it, a shipped cache that fails this check makes the whole package
      unimportable, and that takes out ``scripts/validate_lightning_paper_gate.py``
      too: the one script that can produce the manifest being asked for. Which is
      the failure the ``cache_provenance_settings`` docstring already worries about
      for the missing-manifest case, reintroduced by a *stale* one. Nothing is
      weakened by deferring: the same call, with the same arguments, still guards
      the first reset, and no training step can happen before it.
  """
  if reset_joint_position_range is None:
    reset_joint_position_range = {
      ".*_joint1": (-0.3, -0.1),
      ".*_joint2": (0.0, 0.0),
      ".*_joint3": (-0.3, -0.1),
      ".*_joint4": (-0.3, -0.1),
    }

  events = {
    "reset_robot_pose": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "pitch": RESET_PITCH_RANGE,
        },
        "asset_cfg": SceneEntityCfg("robot"),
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
    "reset_object_pose": EventTermCfg(
      func=mdp.reset_object_orientation,
      mode="reset",
      params={"pos_noise": RESET_OBJECT_POS_NOISE},
    ),
    "object_disturbance_force": EventTermCfg(
      func=mdp.apply_velocity_disturbance,
      mode="interval",
      # A hold needs ``success_hold_steps`` = 20 consecutive steps = 1.0 s
      # (20 Hz control: ``decimation`` x ``timestep`` = 0.05 s whatever the
      # physics step) with the object inside 10 deg /
      # 10 mm, and a kick displaces it several mm at any speed in range (the
      # 0.05 m/s floor alone is 2.5 mm per step, and the velocity persists until
      # friction damps it). So the *shortest* gap between two kicks has to exceed
      # the hold window, or no draw can fit a hold between kicks -- the previous
      # (0.6, 1.8) s had a 0.6 s floor against a 1.0 s window, which is the one
      # arrangement a hold-based criterion cannot survive. This event is ours and
      # not the paper's, so the value is a design choice rather than a
      # reproduction; but it changes reachability at every stage, so runs either
      # side of it are not comparable.
      interval_range_s=DISTURBANCE_INTERVAL_S,
      params={
        "min_speed": DISTURBANCE_MIN_SPEED,
        "max_speed": DISTURBANCE_MAX_SPEED,
        "warmup_time_s": DISTURBANCE_WARMUP_S,
        "warmup_frac": DISTURBANCE_WARMUP_FRAC,
        "rampup_frac": DISTURBANCE_RAMPUP_FRAC,
        # No ``adaptive_curriculum_term``: the disturbance-strength curriculum it
        # named was removed with the rest of the non-paper curricula, so
        # ``adaptive_scale`` is 1.0 and the speed ramp is the global one. See
        # ``build_pose_reach_curriculum``.
      },
    ),
    "reset_object_disturbance_force": EventTermCfg(
      func=mdp.reset_disturbance_caches,
      mode="reset",
    ),
    "reset_joint_acc_cache": EventTermCfg(
      func=mdp.reset_joint_acc_cache,
      mode="reset",
    ),
    # Domain randomization (startup)
    "object_com": EventTermCfg(
      mode="startup",
      func=mdp.dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg(
          _OBJECT_ENTITY, body_names=(_TRAINED_FAMILY.body_name,)
        ),
        "operation": "add",
        "ranges": OBJECT_COM_RANGE,
      },
    ),
    "robot_friction": EventTermCfg(
      mode="startup",
      func=mdp.dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot",
          geom_names=robot_friction_geoms,
        ),
        "operation": "scale",
        "ranges": ROBOT_FRICTION_RANGE,
      },
    ),
    "robot_geom_size": EventTermCfg(
      mode="startup",
      func=mdp.randomize_geom_size_uniform,
      params={
        # randomize_geom_size_uniform rejects mesh geoms; restrict to the 10 primitive capsules.
        "asset_cfg": SceneEntityCfg(
          "robot",
          geom_names=robot_geom_size_geoms,
        ),
        "scale_range": ROBOT_GEOM_SIZE_RANGE,
      },
    ),
    # 2-group contact DR: thumb+palm (soft 2-5mm) vs fingers 2-5 (rigid 1-2mm).
    "contact_params_palm_thumb": EventTermCfg(
      mode="startup",
      func=mdp.randomize_contact_params,
      params={
        "robot_cfg": SceneEntityCfg(
          "robot",
          geom_names=contact_params_palm_thumb_geoms,
        ),
        "solref_timeconst_range": SOLREF_TIMECONST_RANGE,
        "solref_dampratio_range": SOLREF_DAMPRATIO_RANGE,
        # 2-5 mm soft-zone: the lower end overlaps the finger event's
        # max so a worn pad behaves like a stiff finger.
        "solimp_width_range": PAD_SOLIMP_WIDTH_RANGE,
        "solimp_dmin_range": SOLIMP_DMIN_RANGE,
      },
    ),
    "contact_params_fingers": EventTermCfg(
      mode="startup",
      func=mdp.randomize_contact_params,
      params={
        "robot_cfg": SceneEntityCfg(
          "robot",
          geom_names=contact_params_finger_geoms,
        ),
        "solref_timeconst_range": SOLREF_TIMECONST_RANGE,
        "solref_dampratio_range": SOLREF_DAMPRATIO_RANGE,
        "solimp_width_range": FINGER_SOLIMP_WIDTH_RANGE,
        "solimp_dmin_range": SOLIMP_DMIN_RANGE,
      },
    ),
    "object_mass": EventTermCfg(
      mode="startup",
      func=mdp.randomize_body_mass_and_inertia,
      params={
        "asset_cfg": SceneEntityCfg(
          _OBJECT_ENTITY, body_names=(_TRAINED_FAMILY.body_name,)
        ),
        "scale_range": OBJECT_MASS_RANGE,
      },
    ),
    "pd_gains": EventTermCfg(
      mode="startup",
      func=mdp.dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": PD_KP_RANGE,
        "kd_range": PD_KD_RANGE,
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
        "ranges": DOF_DAMPING_RANGE,
      },
    ),
    "robot_dof_armature": EventTermCfg(
      mode="startup",
      func=mdp.dr.dof_armature,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        "operation": "scale",
        "ranges": DOF_ARMATURE_RANGE,
      },
    ),
    "robot_dof_frictionloss": EventTermCfg(
      mode="startup",
      func=mdp.dr.dof_frictionloss,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        "operation": "scale",
        "ranges": DOF_FRICTIONLOSS_RANGE,
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=mdp.randomize_encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        "bias_range": ENCODER_BIAS_RANGE,
      },
    ),
    "robot_link_inertia": EventTermCfg(
      mode="startup",
      func=mdp.randomize_body_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "scale_range": LINK_INERTIA_RANGE,
      },
    ),
    "robot_link_mass": EventTermCfg(
      mode="startup",
      func=mdp.dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "operation": "scale",
        "ranges": LINK_MASS_RANGE,
      },
    ),
  }

  # Object size DR is registered only for primitive-collision families, and this
  # is a hard requirement rather than a nicety: ``randomize_geom_size_uniform``
  # rewrites ``geom_size`` and then calls mjlab's ``_recompute_geom_bounds``, which
  # **raises** on a mesh geom ("dr.geom_size only supports primitive geom types").
  # Registering it unconditionally for the hammer aborts env construction.
  #
  # Guarding beats registering-and-hoping for a second reason: on a mesh geom the
  # write would be inert anyway (GJK reads ``geom.vert``), so an unguarded event
  # would advertise a randomization that reaches nothing. A mesh family varies size
  # by being built at a different ``size_scale`` -- ``shape_families``' "frozen BPS"
  # row -- not by DR.
  if _TRAINED_FAMILY.is_primitive_collision:
    events["object_size"] = EventTermCfg(
      mode="startup",
      func=mdp.randomize_geom_size_uniform,
      params={
        "asset_cfg": SceneEntityCfg(
          _OBJECT_ENTITY, geom_names=(_TRAINED_FAMILY.collision_geom_name,)
        ),
        "scale_range": OBJECT_SIZE_RANGE,
      },
    )

  # A grasp cache replaces all three resets at once (see the docstring): the
  # sampled row carries the joints and the object pose together, and carrying the
  # object through the wrist pitch is what keeps a validated grasp a grasp.
  if grasp_cache_file is not None:
    for key in ("reset_robot_pose", "reset_robot_joints", "reset_object_pose"):
      events.pop(key, None)
    params: dict[str, object] = {"cache_file": grasp_cache_file}
    if cache_validation is not None:
      manifest_expectations = cache_manifest_expectations(_TRAINED_FAMILY)
      if defer_cache_validation:
        evidence = "deferred, checked on the first reset"
      else:
        manifest = validate_qualified_cache(
          grasp_cache_file,
          mode=cache_validation,
          **manifest_expectations,
        )
        evidence = (
          "no manifest"
          if manifest is None
          else f"{manifest['row_count']} rows, "
          f"evidence={manifest['qualification_evidence_id']!r}"
        )
      print(
        f"[gaiapro] grasp cache G: {grasp_cache_file} validated as "
        f"{cache_validation!r}: {evidence}"
      )
      params["cache_validation"] = cache_validation
      params["manifest_expectations"] = manifest_expectations
    events["reset_grasp_from_cache"] = EventTermCfg(
      mode="reset",
      func=mdp.reset_grasp_from_cache,
      params=params,
    )

  return events


def build_pose_reach_rewards(
  cage_escape_bodies: tuple[str, ...],
) -> dict[str, RewardTermCfg]:
  """Build the reward term group.

  POISE Eq. (10), one term per summand::

    r_t = r^pose + r^goal + 0.05 * r^grasp - 80 * d_t
          - 0.10 ||tau||^2 - 0.15 (tau^T qdot)^2

  with the two dense terms registered at ``DENSE_REWARD_SCALE`` rather than the
  1.0 the paper's coefficient-free writing implies (``mdp/rewards.py`` carries
  the measured consequences). Every registered term is one summand: ``r^pose``
  is Eq. (3)-(5), ``r^goal`` is Eq. (7), ``d_t`` is the flat drop indicator, and
  the last two are the raw torque and power terms. Eq. (8)-(9)'s ``r^grasp`` is
  the one remaining stage; until it lands the sum is Eq. (10) minus its 0.05
  term.

  **One registered term is not a summand and is not in the paper**:
  ``palm_contact`` (``-0.5`` on the normalised palm-face/cube force). It is a
  reversal of this docstring's own rule and is argued rather than assumed --
  ``mdp/rewards.py`` carries the full case, and the load-bearing half of it is that
  a counterweight is only honest if the resets agree with it: pricing palm contact
  while every episode starts cradled on the palm charges a constant tax for the
  initial state. That is why the matching change is in the grasp collector's
  acceptance gate (``grasp_gen_env_cfgs._grasp_gate``'s ``min_palm_frame_x``) and
  why the grasp cache ``G`` must be re-collected before this term means anything.
  The gate used to pair its own ceiling against this term's reference force, number
  to number; since 2026-09-24 it asks a geometric question instead, so what holds
  the two together now is the intent rather than an arithmetic relation.

  **Four terms retired here, none of them in the paper.** They were inherited
  wholesale from ``tasks/reorient``'s MJX reward::

  ====================  =======  ==========================================
  ``hand_pose``         -0.20    L2 pull to the default joint pose
  ``tip_slide``         -0.30    contact-gated fingertip/object relative speed
  ``finger_collision``  -1.00    count of finger-finger contacts
  ``torque``            -24.0    normalised ``sum((tau/tau_max)^2)``
  ====================  =======  ==========================================

  Three of them have no counterpart in Eq. (10) and go. ``torque`` is not
  retired but *rewritten*: the paper does penalise effort, in a different form
  (raw ``||tau||^2``) at a different weight, and ``power`` is added beside it.
  The weights are the paper's literals; ``mdp/rewards.py`` records the probe
  measurements that justify leaving them that small rather than re-deriving
  them for this hand, and why the old ``-24`` could not simply be scaled.

  **A fifth, ``action_rate`` (-1.00, first + second difference of the raw
  action), was retired with those four and is now back** -- under its own name,
  at ``ACTION_RATE_WEIGHT`` (-0.2), read from a different function. The paragraph
  that used to end this docstring argued it was "the one to watch", and it was
  right about the mechanism and wrong about the timescale, so it is kept here
  corrected rather than deleted: under the sampler's iid exploration noise
  ``E[(a-a_prev)^2] = 2 sigma^2`` and ``E[(a-2a_prev+a_prev_prev)^2] = 6 sigma^2``,
  so it is a levy on exploration and removing it *releases* ``sigma``. What was
  not appreciated is that nothing else in this reward set opposes ``sigma`` at
  all: every run since long enough to show it has drifted up and never once
  returned (0.385 at 09-22 -> 4.233 at 10-09 -> 7.535 at 10-10 -> 14.288 at
  10-13 -> 103.948 at 10-14), while the short runs that looked stable were simply
  killed early. The -1.0 it is restored *without* is a measured value too: at 21
  joints it is 42 per step, more than twice the rest of the reward combined, and
  the 09-21 runs carrying it pinned ``sigma`` to 0.065 against a ``min_std`` of
  0.05. See ``ACTION_RATE_WEIGHT`` for the arithmetic behind -0.2 and
  :func:`mdp.action_rate_penalty` for why a ``log_std`` ceiling was rejected.

  **What each remaining deletion costs.** ``hand_pose`` and ``tip_slide`` were
  small and redundant with the pose reward's own gradients. ``finger_collision``
  was a real signal -- its *sensor* and its training metric survive, so the
  diagnostic is not lost, only its reward. The action smoothing
  (``JointPositionOffsetEMAAction``) is untouched by any of this, and
  **``Mean action std`` remains the first curve to read in training**.

  **Seven terms retired in the previous stage, in one commit, and why none
  could go alone.** Six
  of them were the old 6D alignment reward and the seventh was the hold ramp:

  ===========================  ====  =========================================
  ``orientation_alignment``    25.0  -> Eq. (3)'s ``exp(-e_R/30deg)``
  ``orientation_close_bonus``  15.0  -> Eq. (4)-(6)'s laddered translation half
  ``position_alignment``       25.0
  ``position_close_bonus``     15.0
  ``hold_escalation``          11.4  -> Eq. (7)'s ``45 * c_t``
  ``object_held``               0.5  -> Eq. (7)'s "retained" conjunct
  ``fingertip_contact``         5.0  -> nothing; see below
  ===========================  ====  =========================================

  The alignment quartet has to move together because the two halves of each pair
  are a wide recovery basin and a narrow precision one, both of which saturate
  at the *same* error scale as the new exponential. Registering the exponential
  beside them would pay twice for the same error and leave the old terms'
  dead-band in place at a lower weight, which is a worse configuration than
  either one alone. ``hold_escalation`` is the same argument against a different
  term: it paid up to 11.4 * 20 = 228 per success cycle, so the episode's whole
  economics -- reach the goal vs. stay in the window -- is the ratio between it
  and Eq. (7)'s 45, and that ratio is only the paper's if both are replaced
  together.

  **``fingertip_contact`` retires with no successor, deliberately.** It existed
  to oppose ``object_held``'s palm-support loophole: measured over the
  1200-iteration run, ``palm_touching`` was true 99.5 % of the time while the
  fingertip count fell 0.887 -> 0.217. Eq. (8)'s ``Q_t`` closes that loophole
  structurally rather than by a counterweight -- it scores whether the contact
  set can *resist a wrench in both directions*, which a cube lolling on an open
  palm cannot do on the axis the palm alone pushes along. It lands in a later
  stage, so until then nothing opposes the loophole; that is the cost of doing
  Eq. (8) properly rather than by proxy, and it is why the stages are ordered.

  **``object_held``'s *function* stays even though its registration goes.** The
  grasp collector's acceptance gate calls ``mdp.object_held_reward`` directly
  (``config/gaiapro_hand/grasp_gen_env_cfgs.py``), and the cache it produces is
  what the policy trains from, so the predicate is very much alive.

  **``cage_escape`` is registered first, and is named for its test rather than
  its payment.** It now pays Eq. (10)'s flat ``-80 * d_t`` where it used to pay
  a ramp that grew with time-outside, at -300; it stays registered because the
  counter it publishes is shared state -- ``cage_drop`` terminates on it and
  ``goal_completion_reward`` reads its complement -- so ``__init__`` raises on a
  zero weight. Registration order matters for the same reason:
  ``goal_completion_reward`` must read the counter after this term updates it.
  """
  return {
    # --- Eq. (10)'s d_t: the drop indicator, and the counter s_t reads -------
    "cage_escape": RewardTermCfg(
      func=mdp.CageEscapePenalty,
      weight=CAGE_ESCAPE_WEIGHT,
      params={
        "robot_cfg": SceneEntityCfg("robot", body_names=cage_escape_bodies),
        "margin": CAGE_ESCAPE_MARGIN_M,
      },
    ),

    # --- Eq. (3)-(7) ---------------------------------------------------------
    # Both weights come from ``pose_reach_config`` §2 (10.0 each), a deliberate
    # departure from the weight 1.0 Eq. (10)'s coefficient-free writing implies.
    # The scale is on *both* terms, so Eq. (5)'s 1/6 : 1/4 and Eq. (7)'s
    # 0.5 : 45 are still the paper's; what moves is every ratio between these two
    # and the penalties registered below, which stay at their literals.
    # ``mdp/rewards.py`` carries the measured table, including the one to watch
    # -- the palm tax's relative strength.
    "pose_reach": RewardTermCfg(
      func=mdp.pose_reach_reward,
      weight=POSE_REACH_WEIGHT,
      params={"command_name": "pose_reach_command"},
    ),
    "goal_completion": RewardTermCfg(
      func=mdp.goal_completion_reward,
      weight=GOAL_COMPLETION_WEIGHT,
      params={"command_name": "pose_reach_command"},
    ),

    # --- Eq. (10)'s effort terms --------------------------------------------
    # Weights are the paper's literals, *not* a re-derivation for this hand:
    # `mdp/rewards.py` holds the probe measurements and the argument. `torque`
    # is the raw `sum(tau^2)` and `power` is `(tau . qdot)^2`; the old -24 was
    # on a normalised torque and is not comparable to either.
    "torque": RewardTermCfg(
      func=mdp.torque_penalty,
      weight=TORQUE_WEIGHT,
    ),
    "power": RewardTermCfg(
      func=mdp.power_penalty,
      weight=POWER_WEIGHT,
    ),

    # --- Not Eq. (10): this task's own palm-contact penalty -------------------
    # The one registered term the paper does not have; ``mdp/rewards.py`` argues
    # why (short version: Eq. (8)'s ``Q_t`` is measured at 0.014-0.038 here
    # against a 0.05 weight, so it cannot price a palm-supported cube) and what it
    # costs. This binding owns two things the function cannot know:
    #
    # * ``force_ref_n`` is the weight of the cube *actually being trained*, read
    #   from the grasp constants rather than hardcoded, so re-tuning mass in
    #   ``pose_editor`` re-scales the penalty to "the palm is carrying the whole
    #   cube" instead of silently shifting what 1.0 means.
    # * ``sensor_cfg`` names ``palm_object_contact`` -- the palm *face* only.
    #   ``palm_object_found`` is the trap here: its name suggests the palm but its
    #   primary includes every finger's proximal phalanx, and charging those would
    #   penalise the fingertip-and-finger-root pinch this task is asking for.
    "palm_contact": RewardTermCfg(
      func=mdp.palm_contact_penalty,
      weight=PALM_CONTACT_WEIGHT,
      params={
        "sensor_cfg": SceneEntityCfg("palm_object_contact"),
        "force_ref_n": GAIAPRO_POSE_REACH_OBJECT_MASS_KG * _STANDARD_GRAVITY,
      },
    ),
    # --- Not Eq. (10), and the second term restored after the purge ----------
    # Registered **last** on purpose: it reads only the action history, holds no
    # state another term reads, and ordering it here keeps it clear of
    # ``cage_escape``/``goal_completion``, whose order *is* load-bearing.
    "action_rate": RewardTermCfg(
      func=mdp.action_rate_penalty,
      weight=ACTION_RATE_WEIGHT,
    ),
  }


def build_pose_reach_terminations() -> dict[str, TerminationTermCfg]:
  """Build the termination term group."""
  return {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "cage_drop": TerminationTermCfg(
      func=mdp.cage_drop,
      # Shared with the reward side on purpose: Eq. (7)'s "retained" conjunct is
      # this predicate's complement, so a literal here that drifted from
      # ``CageEscapePenalty`` would reward the last instant of losing the object.
      params={"max_outside_steps": CAGE_DROP_MAX_OUTSIDE_STEPS},
    ),
    # Not a task constraint -- a survival net. ``cage_drop`` needs 10
    # consecutive outside-the-cage steps but a flung object reaches the floor in
    # 3.8, so nothing terminates the env before the impact NaNs it, and an
    # unrecovered NaN kills the whole run inside ``rsl_rl``'s ``check_nan``.
    # See ``mdp.terminations.nan_detection`` for the measurements.
    "nan_detection": TerminationTermCfg(func=mdp.nan_detection),
  }


def build_pose_reach_curriculum() -> dict[str, CurriculumTermCfg]:
  """Build the curriculum term group.

  **One term, and it is the paper's.** Two others were removed here:

  * ``success_curriculum`` scored goal reaches per env and wrote a running float
    to ``env._pose_reach_success_curriculum``. Nothing read it back -- the stage
    limits come from ``AdaptiveGoalCurriculum`` via ``get_goal_limits`` -- so it
    was a log line, not a curriculum.
  * ``adaptive_episode`` drove the *disturbance* strength rather than the goal
    difficulty: it scaled ``object_disturbance_force``'s speed up while episodes
    survived past ``target_steps = 800`` and down when they ended early. Two
    things were wrong with keeping it. It is not the paper's, and with
    ``episode_length_s`` going 50 -> 20 the episode is 400 steps, so its 800-step
    target is unreachable by construction and the term would have decayed to its
    ``min_scale`` floor of 0.05 and pinned there -- training against 5 % of the
    intended disturbance while the log showed a curriculum that looked like it
    was working. ``apply_velocity_disturbance`` still reads
    ``adaptive_curriculum_term``; the event no longer names one, so its
    ``adaptive_scale`` is a constant 1.0 and the disturbance follows the global
    training-progress ramp alone.
  """
  return {
    # POISE Sec. IV-C. A *class* term on purpose: only class-based terms are
    # instantiated with a ``reset`` hook and keep state across episodes
    # (``manager_base.py:138``, ``curriculum_manager.py:128``), and the
    # per-family limits are per-run state. It also refuses to construct unless
    # the command term publishes the per-bucket counters it reads.
    mdp.GOAL_CURRICULUM_TERM: CurriculumTermCfg(
      func=mdp.AdaptiveGoalCurriculum,
      params={
        "command_name": "pose_reach_command",
        "success_rate_threshold": CURRICULUM_SUCCESS_RATE,
        "stage_window_steps": CURRICULUM_WINDOW_STEPS,
        # 45x the ~44 control steps per rung that ``PoseReach_GoalExpiry2``
        # averaged while it climbed the whole range in 20 iterations and pinned
        # the task at 180 deg. An earlier version of this comment called the
        # ladder "~900 iterations, never the bottleneck"; the 2026-10-02 run
        # measured 50/50/50/50/450/2250 iterations for the 5/15/25/35/45/55/65
        # deg rungs, so a window is a *floor* on a rung's cost -- what a rung
        # actually costs is however long the policy takes to earn 0.4 on it.
        "min_boundary_samples": CURRICULUM_MIN_SAMPLES,
        # Both are overrides of the ladder's opening rung, in the log's units
        # (``mdp.DEFAULT_*`` derive them from ``goal_sampling``). They exist so a
        # resume can start where the run left off instead of at 5 deg; they are
        # spelled out here rather than left to the term's defaults because the
        # CLI override layer only rewrites keys that already exist
        # (``override_utils._set_child``), so a param nobody passes is a param
        # nobody can set.
        "rot_limit_start_deg": mdp.DEFAULT_ROT_LIMIT_START_DEG,
        "trans_limit_start_mm": mdp.DEFAULT_TRANS_LIMIT_START_MM,
        # Windows after a process start that are measured and then thrown away.
        # Not the same kind of knob as the two above: it does not move the ladder,
        # it decides what counts as evidence for moving it. See
        # ``AdaptiveGoalCurriculum`` -- the first window of a process measures
        # ~0.45 against ~0.17 everywhere else, and it was the only window that
        # ever cleared the 0.40 gate, so every restart bought a rung.
        "warmup_windows": CURRICULUM_WARMUP_WINDOWS,
      },
    ),
  }


def build_pose_reach_metrics(
  hand_contact_geoms: tuple[str, ...] = (".*palm.*", ".*finger.*_col"),
) -> dict[str, MetricsTermCfg]:
  """Build the metrics term group.

  Note (per-world-mesh mjlab): ``MetricsTermCfg.reduce`` is not exposed; all
  metrics are averaged over ``step_count``. Metrics that used to be
  ``reduce="last"`` (``cube_survival_steps``, ``goal_reach_count``) therefore
  report a per-episode mean of the underlying counter instead of its final
  value — still a monotonic training signal, just scaled by ~(N+1)/(2N).

  Args:
    hand_contact_geoms: geoms whose friction ``grasp_quality`` reads. Must be
      the same set the friction DR randomizes (the binding passes the identical
      tuple to both) — a hand geom that is *not* in the list keeps its XML
      friction, so including it here would silently inflate ``mu`` and widen the
      friction cone.
  """
  return {
    "action_delta_rms": MetricsTermCfg(func=mdp.action_delta_rms),
    "action_jerk_rms": MetricsTermCfg(func=mdp.action_jerk_rms),
    "cage_escape_frequency": MetricsTermCfg(func=mdp.cage_escape_frequency),
    "fingertip_contact_count": MetricsTermCfg(
      func=mdp.fingertip_contact_count,
      params={"sensor_cfg": SceneEntityCfg("tip_object_contact")},
    ),
    # The raw newtons behind ``Episode_Reward/palm_contact``, which saturates at
    # 1.0 and so cannot distinguish "grazing" from "carrying". Read it against the
    # cube's own weight (0.49 N at 50 g): tens of mN is a graze, ~0.5 N means the
    # palm is holding the cube up. This is the column that says whether the policy
    # is actually manipulating on the fingers.
    "palm_contact_force": MetricsTermCfg(
      func=mdp.palm_contact_force,
      params={"sensor_cfg": SceneEntityCfg("palm_object_contact")},
    ),
    # POISE Eq. (8)'s Q_t. Logged from S0 on, before any reward reads it: it is
    # the only reading that can falsify f_sat / the object-size normalization /
    # the cone convention without training first (see the probe script). On a
    # reset step it uses the previous episode's Q*, which is wrong but bounded --
    # the term that *rewards* Q_t gates itself with a per-env step counter.
    "grasp_quality": MetricsTermCfg(
      func=mdp.grasp_quality,
      params={
        "robot_cfg": SceneEntityCfg("robot", geom_names=hand_contact_geoms),
        "sensor_cfg": SceneEntityCfg("grasp_wrench_contact"),
      },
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
    "cube_height_above_palm": MetricsTermCfg(
      func=mdp.cube_height_above_palm,
      params={"robot_cfg": SceneEntityCfg("robot", body_names=(".*_palm_link",))},
    ),
    "finger_collision_frequency": MetricsTermCfg(
      func=mdp.finger_collision_frequency,
      params={"sensor_cfg": SceneEntityCfg("finger_collision")},
    ),
    "cube_survival_steps": MetricsTermCfg(func=mdp.cube_survival_steps),
    "success_interval": MetricsTermCfg(
      func=mdp.success_interval,
      params={"command_name": "pose_reach_command"},
    ),
    "goal_reach_count": MetricsTermCfg(
      func=mdp.curriculum_progress,
      params={"command_name": "pose_reach_command"},
    ),
    # Step-averaged pose tracking. The ``Metrics/pose_reach_command/*`` group
    # publishes only from ``CommandTerm.reset``, so it is a snapshot at the
    # instant episodes end and reads worse than the policy is; these five are
    # averaged over steps like every other metric here. See the section comment
    # in ``mdp/metrics.py``.
    "pose_ori_error_deg": MetricsTermCfg(
      func=mdp.pose_ori_error_deg,
      params={"command_name": "pose_reach_command"},
    ),
    "pose_pos_error_mm": MetricsTermCfg(
      func=mdp.pose_pos_error_mm,
      params={"command_name": "pose_reach_command"},
    ),
    "in_tolerance_frac": MetricsTermCfg(
      func=mdp.in_tolerance_frac,
      params={"command_name": "pose_reach_command"},
    ),
    "within_tol_run": MetricsTermCfg(
      func=mdp.within_tol_run,
      params={"command_name": "pose_reach_command"},
    ),
    "pose_success_rate": MetricsTermCfg(
      func=mdp.pose_success_rate,
      params={"command_name": "pose_reach_command"},
    ),
  }
