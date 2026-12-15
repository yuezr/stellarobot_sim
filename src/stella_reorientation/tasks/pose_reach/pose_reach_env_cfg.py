# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""PoseReach environment configuration for Gaia20 Hand.

This module is a thin assembler: ``make_pose_reach_env_cfg`` calls the
per-group ``build_*`` helpers in :mod:`stella_reorientation.tasks.pose_reach.pose_reach_terms`
and wires them into a single :class:`ManagerBasedRlEnvCfg`. The task design
(sensors, rewards, DR events, play-mode overrides) lives in
``pose_reach_terms``; robot-specific entity bindings live in
``config/<robot>/env_cfgs.py``.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from stella_reorientation.tasks.pose_reach.config.pose_reach_config import (
  DECIMATION,
  NCONMAX,
  NJMAX,
  PHYSICS_TIMESTEP,
  PLAY_ENV_SPACING,
  PLAY_EPISODE_LENGTH_S,
  PLAY_NUM_ENVS,
  SCENE_EXTENT,
  SOLVER_ITERATIONS,
  SOLVER_LS_ITERATIONS,
  TRAIN_ENV_SPACING,
  TRAIN_EPISODE_LENGTH_S,
  VIEWER_AZIMUTH,
  VIEWER_DISTANCE,
  VIEWER_ELEVATION,
)
from stella_reorientation.tasks.pose_reach.pose_reach_terms import (
  build_pose_reach_actions,
  build_pose_reach_commands,
  build_pose_reach_curriculum,
  build_pose_reach_events,
  build_pose_reach_metrics,
  build_pose_reach_observations,
  build_pose_reach_rewards,
  build_pose_reach_sensors,
  build_pose_reach_terminations,
)

# Obs history window (5 policy + 5 critic shared terms + 3 privileged terms)
_HISTORY_LENGTH = 3

TIP_BODY_NAMES = (".*_finger[1-5]_link4",)

TIP_COLLISION_GEOMS = (".*_finger[1-5]_link4_col",)

UNDESIRED_OBJECT_CONTACT_BODIES = (
  ".*_palm_link",
  ".*_finger1_link1",
  ".*_finger2_link1",
  ".*_finger2_link2",
  ".*_finger2_link3",
  ".*_finger3_link1",
  ".*_finger3_link2",
  ".*_finger3_link3",
  ".*_finger4_link1",
  ".*_finger4_link2",
  ".*_finger4_link3",
  ".*_finger5_link1",
  ".*_finger5_link2",
)

# Events removed in play (evaluation) mode so the policy is exercised against
# nominal physics rather than the training-time randomization / disturbance
# schedule. Names not present in the current cfg are tolerated via
# ``pop(name, None)``.
_PLAY_DISABLED_EVENTS = frozenset(
  {
    "object_velocity_disturbance",
    "object_disturbance_force",
    "reset_object_disturbance_force",
    "object_com",
    "robot_friction",
    "friction_curriculum_event",
    "robot_geom_size",
    "geom_size_curriculum_event",
    "contact_params_palm_thumb",
    "contact_params_fingers",
    "object_size",
    "object_mass",
    "pd_gains",
    "robot_dof_damping",
    "robot_dof_armature",
    "robot_dof_frictionloss",
    "encoder_bias",
    "robot_link_inertia",
    "robot_link_mass",
  }
)


def make_pose_reach_env_cfg(
  play: bool = False,
  num_envs: int = 8192,
  tip_body_names: tuple[str, ...] = TIP_BODY_NAMES,
  tip_collision_geoms: tuple[str, ...] = TIP_COLLISION_GEOMS,
  undesired_object_contact_bodies: tuple[str, ...] = UNDESIRED_OBJECT_CONTACT_BODIES,
  proximal_object_contact_bodies: tuple[str, ...] = (
    ".*_palm_link",
    ".*_finger.*_link[12]",
  ),
  distal_object_contact_bodies: tuple[str, ...] = (".*_finger.*_link[34]",),
  finger_collision_geoms: tuple[str, ...] = (".*finger.*_col",),
  hand_contact_geoms: tuple[str, ...] = (".*palm.*", ".*finger.*_col"),
  robot_friction_geoms: tuple[str, ...] = (".*palm_.*", ".*finger.*_col"),
  robot_geom_size_geoms: tuple[str, ...] = (r".*finger[1-5]_link[2-3]_col",),
  contact_params_palm_thumb_geoms: tuple[str, ...] = (
    "right_palm_collision",
    "right_finger1_link2_col",
    "right_finger1_link2_softbody_col",
    "right_finger1_link3_col",
    "right_finger1_link4_col",
  ),
  contact_params_finger_geoms: tuple[str, ...] = (r".*finger[2-5]_link[2-4]_col",),
  dr_param_geoms: tuple[str, ...] = (".*palm_.*", ".*finger.*_col"),
  cage_escape_bodies: tuple[str, ...] = (
    ".*_palm_link",
    ".*_finger.*_link[1-4]",
  ),
  base_object_clearance_bodies: tuple[str, ...] = (".*_palm_link",),
  reset_joint_position_range: dict[str, tuple[float, float]] | None = None,
  grasp_cache_file: str | None = None,
  cache_validation: str | None = None,
  defer_cache_validation: bool = False,
  action_reset_reference: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create PoseReach task configuration.

  Args:
    play: If True, switch to evaluation defaults (small num_envs, longer
      episode, debug viz, no policy obs noise, all startup DR / interval
      disturbance events stripped, curriculum cleared).
    num_envs: Parallel-env count for the training scene. Ignored when
      ``play=True`` (play mode forces a tiny scene).
    grasp_cache_file: optional path to the diverse stable-grasp cache G; every
      reset then starts from a sampled, pre-validated grasp instead of the single
      tuned one. See ``build_pose_reach_events``.
    cache_validation: ``None`` trusts G (row width only); ``"qualified"`` /
      ``"paper_screened"`` additionally require and verify a manifest beside it.
      Use it for any cache this repo did not collect -- see
      ``build_pose_reach_events``.
    defer_cache_validation: hold the manifest check back until the first reset.
      Only for building the cfgs the task registry publishes at import time -- see
      ``build_pose_reach_events``.
    action_reset_reference: whether a zero action means "hold the pose this
      episode's reset wrote" rather than "return to the default pose". Must be on
      for a cache whose rows lie outside one ``action_scale`` of the default,
      which is everything an external search produces; must match between
      training and play, since it redefines what the policy's output means. See
      ``build_pose_reach_actions``.
    base_object_clearance_bodies: bodies a *goal* pose must keep the object clear
      of (the fixed base). Distinct from ``cage_escape_bodies``, which asks the
      opposite question -- where the object may *not* be dragged during the
      episode -- and which is *not* the goal workspace's outer envelope: that
      envelope used to be derived from ``cage_escape_bodies`` and is now the
      literal box in ``mdp/goal_sampling.py``.
  """
  observations = build_pose_reach_observations(
    history_length=_HISTORY_LENGTH,
    tip_body_names=tip_body_names,
    dr_param_geoms=dr_param_geoms,
  )
  actions = build_pose_reach_actions(reset_reference=action_reset_reference)
  commands = build_pose_reach_commands(
    base_body_patterns=base_object_clearance_bodies,
  )
  events = build_pose_reach_events(
    robot_friction_geoms=robot_friction_geoms,
    robot_geom_size_geoms=robot_geom_size_geoms,
    contact_params_palm_thumb_geoms=contact_params_palm_thumb_geoms,
    contact_params_finger_geoms=contact_params_finger_geoms,
    reset_joint_position_range=reset_joint_position_range,
    grasp_cache_file=grasp_cache_file,
    cache_validation=cache_validation,
    defer_cache_validation=defer_cache_validation,
  )
  rewards = build_pose_reach_rewards(cage_escape_bodies=cage_escape_bodies)
  terminations = build_pose_reach_terminations()
  curriculum = build_pose_reach_curriculum()
  metrics = build_pose_reach_metrics(hand_contact_geoms=hand_contact_geoms)
  sensors = build_pose_reach_sensors(
    tip_collision_geoms=tip_collision_geoms,
    tip_body_names=tip_body_names,
    undesired_object_contact_bodies=undesired_object_contact_bodies,
    proximal_object_contact_bodies=proximal_object_contact_bodies,
    distal_object_contact_bodies=distal_object_contact_bodies,
    finger_collision_geoms=finger_collision_geoms,
    hand_contact_geoms=hand_contact_geoms,
  )

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=num_envs,
      env_spacing=TRAIN_ENV_SPACING,
      extent=SCENE_EXTENT,
      sensors=sensors,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",
      distance=VIEWER_DISTANCE,
      elevation=VIEWER_ELEVATION,
      azimuth=VIEWER_AZIMUTH,
    ),
    sim=SimulationCfg(
      nconmax=NCONMAX,
      njmax=NJMAX,
      mujoco=MujocoCfg(
        timestep=PHYSICS_TIMESTEP,
        iterations=SOLVER_ITERATIONS,
        ls_iterations=SOLVER_LS_ITERATIONS,
      ),
    ),
    decimation=DECIMATION,
    # POISE Sec. V-A: 400 control steps = 20 s at 20 Hz. Was 50 s.
    #
    # Not a free parameter, because ``Episode_Reward/*`` is normalized by
    # ``max_episode_length_s`` -- so any run before this change reports every
    # per-episode reward on a 50 s base and cannot be compared to one after it.
    episode_length_s=TRAIN_EPISODE_LENGTH_S,
  )

  if play:
    cfg.scene.num_envs = PLAY_NUM_ENVS
    cfg.scene.env_spacing = PLAY_ENV_SPACING
    # Longer than training on purpose: a play run is for watching whether a goal
    # is reachable at all, and the 20 s training horizon keeps cutting the trial
    # off mid-pursuit. 3x is a watchability choice, not a constraint -- with
    # ``goal_switch_timeout`` at 0 a play episode holds exactly one goal, so a
    # longer one only gives that goal more time.
    cfg.episode_length_s = PLAY_EPISODE_LENGTH_S
    cfg.commands["pose_reach_command"].debug_vis = True
    cfg.observations["policy"].enable_corruption = False
    for key in _PLAY_DISABLED_EVENTS:
      cfg.events.pop(key, None)
    cfg.curriculum.clear()

  return cfg
