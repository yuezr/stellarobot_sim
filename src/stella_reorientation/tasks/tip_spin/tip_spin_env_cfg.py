# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Environment assembly for the tip-spin task.

Thin assembler, matching ``reorient_env_cfg.py``: calls the ``build_*`` helpers in
``tip_spin_terms`` and wires them into one ``ManagerBasedRlEnvCfg``. Task design
lives in ``tip_spin_terms``; robot/object bindings live in
``config/<robot>/env_cfgs.py``.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from stella_reorientation.tasks.tip_spin.tip_spin_constants import (
  DECIMATION,
  EPISODE_LENGTH_S,
  HISTORY_LENGTH,
  OBJECT_BODY,
  OBJECT_COLLISION_GEOM,
  PHYSICS_TIMESTEP,
  SPIN_SPEED_END,
)
from stella_reorientation.tasks.tip_spin.tip_spin_terms import (
  build_tip_spin_actions,
  build_tip_spin_curriculum,
  build_tip_spin_events,
  build_tip_spin_metrics,
  build_tip_spin_observations,
  build_tip_spin_rewards,
  build_tip_spin_sensors,
  build_tip_spin_terminations,
)

# Stripped in play mode so the policy is evaluated against nominal physics rather
# than the training-time randomization schedule. ``pop(name, None)`` tolerates
# absent names.
_PLAY_DISABLED_EVENTS = frozenset(
  {
    "object_disturbance_force",
    "reset_object_disturbance_force",
    "object_friction",
    "object_com",
    "object_mass",
    "robot_friction",
    "contact_params_palm_thumb",
    "contact_params_fingers",
    "pd_gains",
    "robot_dof_damping",
    "robot_dof_armature",
    "robot_dof_frictionloss",
    "effort_limits",
    "encoder_bias",
    "robot_link_inertia",
    "robot_link_mass",
  }
)


def make_tip_spin_env_cfg(
  play: bool = False,
  num_envs: int = 4096,
  history_length: int = HISTORY_LENGTH,
  physics_timestep: float = PHYSICS_TIMESTEP,
  decimation: int = DECIMATION,
  solver: str = "newton",
  solver_iterations: int = 10,
  actuated_joint_names: tuple[str, ...] = (".*",),
  tip_site_names: tuple[str, ...] = (".*_tip",),
  tip_body_names: tuple[str, ...] = (".*_link_4",),
  tip_collision_geoms: tuple[str, ...] = (".*_link_4_col",),
  proximal_object_contact_bodies: tuple[str, ...] = (".*_palm_link", ".*_link_[12]"),
  distal_object_contact_bodies: tuple[str, ...] = (".*_link_[34]",),
  finger_collision_geoms: tuple[str, ...] = (".*_link_[1-4]_col",),
  palm_subtree_body: str = "right_palm_link",
  palm_body_names: tuple[str, ...] = (".*_palm_link",),
  robot_friction_geoms: tuple[str, ...] = (".*_col",),
  contact_params_palm_thumb_geoms: tuple[str, ...] = (".*_thumb_.*_col",),
  contact_params_finger_geoms: tuple[str, ...] = (".*_link_[2-4]_col",),
  dr_param_geoms: tuple[str, ...] = (".*_col",),
  cage_escape_bodies: tuple[str, ...] = (".*_palm_link", ".*_link_[1-4]"),
  object_body: str = OBJECT_BODY,
  object_collision_geom: str = OBJECT_COLLISION_GEOM,
  reset_joint_position_range: dict[str, tuple[float, float]] | None = None,
  wrist_pitch_range: tuple[float, float] = (-0.17453, 0.17453),
  object_spin_range: tuple[float, float] = (-3.14159, 3.14159),
  object_tilt_range: tuple[float, float] = (0.0, 0.17453),
  object_pos_noise: float = 0.002,
  joint_pos_noise: float = 0.06,
  encoder_bias_range: float = 0.03,
  object_friction_range: tuple[float, float] = (0.6, 1.4),
  object_friction_op: str = "scale",
  robot_friction_range: tuple[float, float] = (0.7, 1.3),
  effort_limit_range: tuple[float, float] | None = None,
  kp_range: tuple[float, float] = (0.75, 1.5),
  kd_range: tuple[float, float] = (0.5, 2.0),
  action_scale: float = 0.70,
  ema_alpha: float = 0.5,
  max_target_delta: float | list[float] | tuple[float, ...] | None = None,
  spin_direction: float = 1.0,
  object_local_axis: str | tuple[float, float, float] | None = None,
  axis_frame: str = "object",
  rate_mode: str = "step",
  spin_speed_end: float = SPIN_SPEED_END,
  overspeed_slope: float = 0.0,
  align_gate_weight: float = 0.0,
  lift_gate_weight: float = 0.0,
  lift_gate_clear_z: float = 0.085,
  torque_weight: float = -12.0,
  spin_rate_weight: float = 60.0,
  hand_pose_weight: float = -0.5,
  work_weight: float = 0.0,
  palm_distance_weight: float = 0.0,
  palm_clear_z: float = 0.05,
  fingertip_drop_weight: float = 0.0,
  fingertip_floor_z: float = 0.085,
  object_z_palm_x_weight: float = 0.0,
  object_z_palm_x_margin: float = 0.35,
  object_z_palm_x_upright_bound: float = 0.61,
  axis_align_weight: float = 6.0,
  finger_collision_weight: float = -0.25,
  object_held_weight: float = 2.0,
  airborne_weight: float = -10.0,
  pad_contact_weight: float = 3.0,
  spin_wobble_weight: float = -0.3,
  cage_escape_weight: float = -4.0,
  cage_margin: float = 0.03,
  action_rate_weight: float = -0.05,
  action_jerk_scale: float = 1.0,
  object_linvel_weight: float = -3.0,
  tip_slide_weight: float = -0.15,
  tip_over_deg: float = 0.0,
  with_priv_info: bool = False,
  critic_history_length: int | None = None,
  grasp_cache_file: str | None = None,
  ) -> ManagerBasedRlEnvCfg:
  """Create the tip-spin task configuration.

  Args:
    play: evaluation defaults — tiny scene, debug viz, no obs corruption, all
      randomization/disturbance events stripped, curriculum cleared and the spin
      target pinned to ``spin_speed_end`` so evaluation runs at full speed.
    num_envs: parallel env count for training (ignored when ``play=True``).
    history_length: observation history window in control steps. The most likely
      knob to need raising for a blind policy — see ``tip_spin_constants``.
    physics_timestep: physics step in seconds. ``PHYSICS_TIMESTEP`` (2.5 ms) is
      enough for the nailong and the low-speed curriculum rungs, but the
      spin-chain objects at the top speed rung overshoot contact impulses and
      randomly diverge to NaN; they pass 1.25 ms. ``decimation`` must scale in
      step so the control rate stays 20 Hz (dt = timestep × decimation = 50 ms),
      which leaves ``ema_alpha`` and ``history_length`` unaffected.
    decimation: physics steps per control step; see ``physics_timestep``.
    solver: MuJoCo constraint solver. ``"newton"`` (default) is what every
      released checkpoint was trained under, but it diverges to NaN on degenerate
      edge contacts (a cylinder's terminal rims scraping the hand mesh). ``"cg"``
      (conjugate-gradient Newton) is the only other solver the mjwarp GPU backend
      implements (PGS is unsupported) and is more robust to the ill-conditioned
      contact systems that trip newton -- see ``SPIN_SOLVER`` in
      ``spin_hora_config``.
    solver_iterations: solver iteration budget. newton/cg both count (outer)
      Newton iterations at the same order of convergence, so 10 serves cg exactly
      as it has served newton in every shipped checkpoint. ``SPIN_SOLVER_ITERATIONS``
      keeps cg at 10 too -- MuJoCo's default 100 is a safety bound, not a cg
      requirement, and at 4096 envs it stalls the rollout before iter 0.
    action_scale: per-joint travel in radians at |action| = 1.
    ema_alpha: how fast the joint target approaches the commanded pose. Lower is
      slower WITHOUT reducing reachable travel, unlike ``action_scale``.
    max_target_delta: hard per-step ceiling on target motion, rad. ``None``
      disables it — the setting every shipped checkpoint was trained under.
    spin_direction: ``+1`` spins right-handed about ``object_local_axis``.
    object_local_axis: which axis to spin about -- a label ("+Z", "+X", "-Y", ...)
      or an explicit vector. Defaults to +Z, the task's original setting. This
      selects the axis for the reward, the anti-tumble tilt measurement AND the
      reset's free-spin symmetry, which must all agree or the task is silently
      inconsistent.
    axis_frame: the frame ``object_local_axis`` is expressed in. ``"object"``
      (default) = the object's own body axis, mapped into the palm frame at the
      carrying pose -- the historical behaviour, untouched. ``"palm"`` = the
      palm frame's own axis directly (ball: palm +Z), so the commanded axis IS
      the palm normal rather than an arbitrary object body axis (irrelevant for a
      sphere). The palm frame is the hand root frame (right_palm_link is the
      root body at identity), so palm +Z is (0, 0, 1).
    spin_speed_end: top of the spin-speed curriculum, rad/s. Also what play mode
      pins the target to, so lowering it lowers BOTH the trained and the
      evaluated speed.
    overspeed_slope: how steeply the spin reward falls off above the target rate.
      0 = saturate at +1, the historical behaviour.
    with_priv_info: emit a third ``priv_info`` observation group holding the
      extrinsics a HORA stage-1 actor conditions on. Off by default so the
      non-HORA tasks are unchanged; see ``build_tip_spin_observations``.
    critic_history_length: the critic's own history window. ``None`` keeps it
      equal to ``history_length``, which is what every non-HORA task does.

  The remaining tuple arguments are robot-geometry patterns, supplied by the
  robot binding in ``config/<robot>/env_cfgs.py``. The defaults here are loose
  and intended to be overridden.
  """
  if reset_joint_position_range is None:
    # Tight jitter AROUND the calibrated grasp -- not reorient's (-0.3, -0.1),
    # which deliberately opens the hand. The whole task premise is starting from a
    # working grasp.
    reset_joint_position_range = {".*": (-0.05, 0.05)}

  observations = build_tip_spin_observations(
    history_length=history_length,
    actuated_joint_names=actuated_joint_names,
    tip_body_names=tip_body_names,
    dr_param_geoms=dr_param_geoms,
    object_body=object_body,
    object_collision_geom=object_collision_geom,
    with_priv_info=with_priv_info,
    critic_history_length=critic_history_length,
    joint_pos_noise=joint_pos_noise,
  )
  sensors = build_tip_spin_sensors(
    tip_collision_geoms=tip_collision_geoms,
    proximal_object_contact_bodies=proximal_object_contact_bodies,
    distal_object_contact_bodies=distal_object_contact_bodies,
    finger_collision_geoms=finger_collision_geoms,
    palm_subtree_body=palm_subtree_body,
    object_body=object_body,
    object_collision_geom=object_collision_geom,
  )
  actions = build_tip_spin_actions(
    action_scale=action_scale,
    ema_alpha=ema_alpha,
    max_target_delta=max_target_delta,
  )
  events = build_tip_spin_events(
    contact_params_palm_thumb_geoms=contact_params_palm_thumb_geoms,
    contact_params_finger_geoms=contact_params_finger_geoms,
    robot_friction_geoms=robot_friction_geoms,
    reset_joint_position_range=reset_joint_position_range,
    object_body=object_body,
    object_collision_geom=object_collision_geom,
    wrist_pitch_range=wrist_pitch_range,
    object_spin_range=object_spin_range,
    object_tilt_range=object_tilt_range,
    object_pos_noise=object_pos_noise,
    object_local_axis=object_local_axis,
    axis_frame=axis_frame,
    encoder_bias_range=encoder_bias_range,
    object_friction_range=object_friction_range,
    object_friction_op=object_friction_op,
    robot_friction_range=robot_friction_range,
    effort_limit_range=effort_limit_range,
    kp_range=kp_range,
    kd_range=kd_range,
    grasp_cache_file=grasp_cache_file,
    )
  rewards = build_tip_spin_rewards(
    tip_site_names=tip_site_names,
    cage_escape_bodies=cage_escape_bodies,
    actuated_joint_names=actuated_joint_names,
    spin_direction=spin_direction,
    object_local_axis=object_local_axis,
    axis_frame=axis_frame,
    rate_mode=rate_mode,
    spin_rate_weight=spin_rate_weight,
    torque_weight=torque_weight,
    hand_pose_weight=hand_pose_weight,
    work_weight=work_weight,
    palm_distance_weight=palm_distance_weight,
    palm_clear_z=palm_clear_z,
    fingertip_drop_weight=fingertip_drop_weight,
    fingertip_floor_z=fingertip_floor_z,
    object_z_palm_x_weight=object_z_palm_x_weight,
    object_z_palm_x_margin=object_z_palm_x_margin,
    object_z_palm_x_upright_bound=object_z_palm_x_upright_bound,
    axis_align_weight=axis_align_weight,
    finger_collision_weight=finger_collision_weight,
    object_held_weight=object_held_weight,
    airborne_weight=airborne_weight,
    pad_contact_weight=pad_contact_weight,
    spin_wobble_weight=spin_wobble_weight,
    cage_escape_weight=cage_escape_weight,
    cage_margin=cage_margin,
    action_rate_weight=action_rate_weight,
    action_jerk_scale=action_jerk_scale,
    object_linvel_weight=object_linvel_weight,
    tip_slide_weight=tip_slide_weight,
    overspeed_slope=overspeed_slope,
    align_gate_weight=align_gate_weight,
    lift_gate_weight=lift_gate_weight,
    lift_gate_clear_z=lift_gate_clear_z,
    # The cap is the curriculum ENDPOINT, deliberately fixed. See
    # ``SpinRateReward.__init__`` for what happens when it tracks the live target.
    overspeed_reference=spin_speed_end,
  )
  terminations = build_tip_spin_terminations(tip_over_deg=tip_over_deg)
  curriculum = build_tip_spin_curriculum(speed_end=spin_speed_end)
  metrics = build_tip_spin_metrics(palm_body_names=palm_body_names)

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=num_envs,
      env_spacing=0.75,
      extent=0.8,
      sensors=sensors,
    ),
    observations=observations,
    actions=actions,
    commands={},  # no goal pose: the spin axis is derived from the palm frame
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",
      distance=0.5,
      elevation=-18.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      # Raised from reorient's 180/1500: this task collides the hand's collision
      # meshes against the nailong's convex hull rather than a box, so more
      # contacts are active simultaneously. (Buffer size alone does not fix the
      # solver divergence -- see PHYSICS_TIMESTEP in tip_spin_constants.)
      nconmax=512,
      njmax=4000,
      mujoco=MujocoCfg(
        timestep=physics_timestep,
        solver=solver,
        iterations=solver_iterations,
        ls_iterations=20,
      ),
    ),
    decimation=decimation,
    episode_length_s=EPISODE_LENGTH_S,
  )

  if play:
    cfg.scene.num_envs = 4
    cfg.scene.env_spacing = 0.5
    cfg.episode_length_s = 60.0
    cfg.observations["policy"].enable_corruption = False
    for key in _PLAY_DISABLED_EVENTS:
      cfg.events.pop(key, None)
    cfg.curriculum.clear()
    # With the curriculum cleared, get_curriculum_value() falls through to the
    # default -- pin it to this cfg's top speed so play evaluates the final task.
    # Must be ``spin_speed_end``, NOT the module constant: a task configured for a
    # lower ceiling would otherwise be evaluated against 2.0 rad/s, reporting it as
    # failing to reach a target it was never asked to reach.
    cfg.rewards["spin_rate"].params["default_target_speed"] = spin_speed_end
    cfg.observations["critic"].terms["spin_progress"].params["default_target_speed"] = (
      spin_speed_end
    )

  return cfg
