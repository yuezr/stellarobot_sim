# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 + nailong binding for the tip-spin task."""

from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg

# The single authoritative source for the ball's START grasp. ``pose_editor``'s
# C key saves exactly this file; when no ``grasp_file`` override is passed, the
# ball env config reads THIS npy, so a grasp tuned in pose_editor changes what
# TRAINING starts from with no code edit. A missing file raises loudly.
_DEFAULT_BALL_GRASP_NPY = (
  Path(__file__).resolve().parents[6] / "cache" / "agility_ball_initial_state.npy"
)

# The cube's START grasp. Same npy convention as the ball: pose_editor's C key
# saves exactly this file, and the cube env config reads it by default (a missing
# file raises). See ``gaia20_cube_tip_spin_env_cfg``.
_DEFAULT_CUBE_GRASP_NPY = (
  Path(__file__).resolve().parents[6] / "cache" / "cube_initial_state.npy"
)

# The cylinder's (圆柱) START grasp. Same npy convention: pose_editor's C key
# saves exactly this file, and the env config reads it by default (missing
# raises). See ``gaia20_cylinder_tip_spin_env_cfg``.
_DEFAULT_CYLINDER_GRASP_NPY = (
  Path(__file__).resolve().parents[6] / "cache" / "cylinder_initial_state.npy"
)

# The dodecahedron's (十二面体) START grasp. Same npy convention: pose_editor's
# C key saves exactly this file, and the env config reads it by default (missing
# raises). See ``gaia20_dodecahedron_tip_spin_env_cfg``.
_DEFAULT_DODECAHEDRON_GRASP_NPY = (
  Path(__file__).resolve().parents[6] / "cache" / "dodecahedron_initial_state.npy"
)

# The strawberry's (草莓) START grasp. Same npy convention: pose_editor's C key
# saves exactly this file, and the env config reads it by default (missing
# raises). See ``gaia20_strawberry_tip_spin_env_cfg``.
_DEFAULT_STRAWBERRY_GRASP_NPY = (
  Path(__file__).resolve().parents[6] / "cache" / "strawberry_initial_state.npy"
)

from stella_reorientation.assets.objects.inhand_object.agility_ball_cfg import (
  get_agility_ball_cfg,
)
from stella_reorientation.assets.objects.inhand_object.cube_cfg import (
  get_cube_cfg,
)
from stella_reorientation.assets.objects.inhand_object.cylinder_cfg import (
  get_cylinder_cfg,
)
from stella_reorientation.assets.objects.inhand_object.dodecahedron_cfg import (
  get_dodecahedron_cfg,
)
from stella_reorientation.assets.objects.inhand_object.nailong_cfg import (
  NAILONG_DEFAULT_MASS_KG,
  get_nailong_object_cfg,
)
from stella_reorientation.assets.objects.inhand_object.strawberry_cfg import (
  get_strawberry_cfg,
)
from stella_reorientation.assets.objects.inhand_object.spin_object import (
  grasp_cache_npy,
)
from stella_reorientation.assets.objects.inhand_object.nailong_grasp_constants import (
  NAILONG_V2_OBJECT_INIT_STATE,
  NAILONG_V2_ROBOT_INIT_STATE,
  NAILONG_V4_OBJECT_INIT_STATE,
  NAILONG_V4_ROBOT_INIT_STATE,
  NAILONG_V4_SIZE_SCALE,
)
from stella_reorientation.assets.robots.gaiahand20_right import get_gaia20_hand_cfg
from stella_reorientation.tasks.tip_spin.config.gaia20_hand.gaia20_nailong_constants import (
  GAIA20_ACTUATED_JOINT_NAMES,
  GAIA20_CAGE_ESCAPE_BODIES,
  GAIA20_CONTACT_PARAMS_FINGER_GEOMS,
  GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS,
  GAIA20_DISTAL_OBJECT_CONTACT_BODIES,
  GAIA20_FINGER_COLLISION_GEOMS,
  GAIA20_PALM_BODY_NAMES,
  GAIA20_PALM_SUBTREE_BODY,
  GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES,
  GAIA20_RESET_JOINT_POSITION_RANGE,
  GAIA20_ROBOT_CONTACT_GEOMS,
  GAIA20_TIP_BODY_NAMES,
  GAIA20_TIP_COLLISION_GEOMS,
  GAIA20_TIP_SITE_NAMES,
  NAILONG_OBJECT_INIT_STATE,
  NAILONG_ROBOT_INIT_STATE,
)
from stella_reorientation.tasks.tip_spin.tip_spin_constants import (
  DECIMATION,
  PHYSICS_TIMESTEP,
  SPIN_SPEED_END,
)
from stella_reorientation.tasks.tip_spin.tip_spin_env_cfg import make_tip_spin_env_cfg


def gaia20_nailong_tip_spin_env_cfg(
  play: bool = False,
  num_envs: int = 4096,
  history_length: int | None = None,
  action_scale: float = 0.70,
  ema_alpha: float = 0.5,
  max_target_delta: float | list[float] | tuple[float, ...] | None = None,
  spin_direction: float = 1.0,
  spin_axis: str | tuple[float, float, float] = "+Z",
  spin_speed_end: float = SPIN_SPEED_END,
  overspeed_slope: float = 0.0,
  friction_scale: float = 1.0,
  grasp_version: str = "v4",
  grasp_file: str | None = None,
  rate_mode: str = "step",
  wrist_pitch_range: tuple[float, float] | None = None,
  hand_coupling: str = "equality",
  with_priv_info: bool = False,
  critic_history_length: int | None = None,
) -> ManagerBasedRlEnvCfg:
  """Create a Gaia20 nailong spin task about ``spin_axis`` of the object.

  The hand and object initial states are the verified calibrated grasp, so the
  episode starts from a working grip; the coupled reset event then randomizes the
  wrist pitch while carrying the object along to preserve it.

  ``spin_axis`` selects which of the object's OWN body axes to spin about. The
  v4 grasp and every tuned constant here were measured for ``"+Z"``; the object
  is 4.5 x 6.2 x 7.8 cm, so +Z is its LONG axis and spinning about it leaves the
  finger envelope nearly unchanged through a revolution. About +X or +Y the long
  axis sweeps through the fingers instead, which is a materially harder problem
  -- expect the curriculum bounds and episode length to need their own values
  rather than these.

  The four speed/friction knobs below all default to the shipped +Y/+Z values, so
  an unparameterized call reproduces those tasks exactly. See
  ``tip_spin_slow_constants`` for the ``_slow`` variants' measured settings.

  ``friction_scale`` uniformly scales the object's sliding/torsional/rolling
  friction. The nailong is authored at mu 1.6, which was calibrated to make the
  v4 grasp hold rather than measured off the physical object; ``0.8`` models a
  less grippy real object. Note the object's friction is what governs
  hand<->object contact entirely -- hand and object geoms share ``priority=1``
  and MuJoCo combines equal-priority friction by element-wise max, with the hand
  at 0.7.

  ``hand_coupling`` selects the joint_3 -> joint_4 linkage model, ``"equality"``
  (the polynomial every released checkpoint was trained on) or ``"tendon"`` (a
  contact-driven DOF on a soft spring, modelling the physical hand's
  under-actuated linkage). MEASURED, the two put joint_4 up to 14 deg apart at
  large joint_3, so a policy does NOT transfer between them.

  ``with_priv_info`` adds the HORA extrinsics observation group.
  """
  kwargs = {}
  if history_length is not None:
    kwargs["history_length"] = history_length
  # Stage 2: the wrist is randomized again. Stage 1 pinned it at -60 deg so the
  # four-finger grasp change would be the only variable; that comparison is done
  # (objective 0.1335 -> 0.2346).
  #
  # Two prechecks before re-enabling it, both measured:
  #   * Carry fidelity -- with wrist +/-10 deg and nothing else randomized, the
  #     object's pose in the palm frame matches the nominal grasp to 0.000 mm and
  #     0.00 deg, so it rides the wrist exactly. The only orientation error comes
  #     from the deliberate own-Z spin and tilt.
  #   * Passive hold cost -- zero-action median life is 97.5 steps at the fixed
  #     wrist and 139.0 with wrist randomization alone (mean 130.9 vs 131.6), i.e.
  #     the wrist perturbation itself is nearly free. Full stage-2 randomization
  #     retains 84.6% of baseline hold, the loss coming from the own-Z spin, which
  #     changes which face the fingers grip and is deliberate diversity.
  if wrist_pitch_range is None:
    # (-30 deg, +45 deg) about the nominal -60, i.e. the wrist spans -90..-15.
    # This is the MEASURED safe span for the v4 grasp: passive hold is the full
    # 10 s test window at -90/-75/-60/-45/-30/-15 with 2-4 fingers still free to
    # leave the grasp. 0 deg is excluded because it is the one angle that fails
    # (8.65 s, ZERO free fingers) -- covering it needs a grasp tuned there, not a
    # wider range here.
    #
    # Widened from +/-10 deg because wrist pitch is what varies the GRAVITY
    # direction in the palm frame, and a policy that handles many gravity
    # directions is the prerequisite for one model covering several mounting
    # angles. The spin axis itself is palm-fixed and unaffected.
    wrist_pitch_range = (-0.52360, 0.78540)
  kwargs["wrist_pitch_range"] = wrist_pitch_range

  cfg = make_tip_spin_env_cfg(
    play=play,
    num_envs=num_envs,
    actuated_joint_names=GAIA20_ACTUATED_JOINT_NAMES,
    tip_site_names=GAIA20_TIP_SITE_NAMES,
    tip_body_names=GAIA20_TIP_BODY_NAMES,
    tip_collision_geoms=GAIA20_TIP_COLLISION_GEOMS,
    proximal_object_contact_bodies=GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES,
    distal_object_contact_bodies=GAIA20_DISTAL_OBJECT_CONTACT_BODIES,
    finger_collision_geoms=GAIA20_FINGER_COLLISION_GEOMS,
    palm_subtree_body=GAIA20_PALM_SUBTREE_BODY,
    palm_body_names=GAIA20_PALM_BODY_NAMES,
    robot_friction_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    contact_params_palm_thumb_geoms=GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS,
    contact_params_finger_geoms=GAIA20_CONTACT_PARAMS_FINGER_GEOMS,
    dr_param_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    cage_escape_bodies=GAIA20_CAGE_ESCAPE_BODIES,
    reset_joint_position_range=GAIA20_RESET_JOINT_POSITION_RANGE,
    action_scale=action_scale,
    ema_alpha=ema_alpha,
    max_target_delta=max_target_delta,
    spin_direction=spin_direction,
    object_local_axis=spin_axis,
    spin_speed_end=spin_speed_end,
    overspeed_slope=overspeed_slope,
    rate_mode=rate_mode,
    with_priv_info=with_priv_info,
    critic_history_length=critic_history_length,
    **kwargs,
  )

  # Object size is part of the grasp, not a free knob: the v4 joint angles only
  # close correctly around a 2.15x nailong. MEASURED on the authored size, no
  # finger can leave the grasp (retracting thumb/index/middle drops the object
  # within 0.16 s, ring/little carry no load at all), so there is no finger free
  # to release-reposition-reengage -- the cycle a sustained gait needs. At 2.15x
  # four of five fingers can leave while the rest hold for the full 10 s test.
  # A hand-tuned candidate straight from pose_editor takes precedence, so a
  # grasp can be MEASURED before it earns a place in nailong_grasp_constants.
  grasp = None
  if grasp_file is not None:
    from stella_reorientation.assets.objects.inhand_object.nailong_grasp_io import (
      load_grasp_file,
    )

    grasp = load_grasp_file(grasp_file)

  if grasp is not None:
    size_scale = grasp["size_scale"]
  else:
    size_scale = NAILONG_V4_SIZE_SCALE if grasp_version == "v4" else 1.0
  cfg.scene.entities = {
    "robot": get_gaia20_hand_cfg(coupling=hand_coupling),
    "object": get_nailong_object_cfg(
      mass_kg=NAILONG_DEFAULT_MASS_KG,
      size_scale=size_scale,
      friction_scale=friction_scale,
    ),
  }
  # The saved START grasp. The coupled reset event derives the hand->object carry
  # transform from exactly these two states, so they must be set together.
  if grasp is not None:
    cfg.scene.entities["robot"].init_state = grasp["robot_init_state"]
    cfg.scene.entities["object"].init_state = grasp["object_init_state"]
  elif grasp_version == "v4":
    cfg.scene.entities["robot"].init_state = NAILONG_V4_ROBOT_INIT_STATE
    cfg.scene.entities["object"].init_state = NAILONG_V4_OBJECT_INIT_STATE
  elif grasp_version == "v2":
    cfg.scene.entities["robot"].init_state = NAILONG_V2_ROBOT_INIT_STATE
    cfg.scene.entities["object"].init_state = NAILONG_V2_OBJECT_INIT_STATE
  else:
    cfg.scene.entities["robot"].init_state = NAILONG_ROBOT_INIT_STATE
    cfg.scene.entities["object"].init_state = NAILONG_OBJECT_INIT_STATE
  cfg.viewer.body_name = GAIA20_PALM_SUBTREE_BODY

  return cfg


def gaia20_nailong_tip_z_env_cfg(**kwargs) -> ManagerBasedRlEnvCfg:
  """The original spin-about-+Z configuration.

  Kept as a named entry point rather than folded into the general function: it is
  what the shipped checkpoint, the 60+ existing runs under
  ``logs/rsl_rl/gaia20_nailong_tip_z/`` and the documented reproduce command all
  refer to. ``spin_axis`` is fixed here so it cannot be overridden by accident.

  ``action_scale`` defaults to 0.70. MEASURED (random actions, 256 envs): survival
  under full-amplitude actions is 1.81 s at scale 0.5, 2.05 s at 0.3 and 2.60 s at
  0.15 -- monotonic, because the nailong is far smaller and lighter than the 54 mm
  cube reorient was tuned for. The 0.32 -> 0.70 direction is supported; the claim
  that 0.70 is specifically optimal is not (each step was inside the noise floor,
  see ``docs/tasks/gaia20-nailong-tip-z-findings.md``).
  """
  if "spin_axis" in kwargs:
    raise TypeError(
      "gaia20_nailong_tip_z_env_cfg is the +Z task by definition; use "
      "gaia20_nailong_tip_spin_env_cfg(spin_axis=...) for another axis"
    )
  # Same reasoning, one level down: this entry point is what the shipped +Z
  # checkpoint and every existing run under logs/rsl_rl/gaia20_nailong_tip_z/
  # refer to, and neither the tendon linkage nor an extra observation group is
  # compatible with those weights. Changing them here would silently redefine
  # what "the +Z task" means.
  for name in ("hand_coupling", "with_priv_info"):
    if name in kwargs:
      raise TypeError(
        f"gaia20_nailong_tip_z_env_cfg does not accept {name!r}: it is the "
        "shipped +Z task, whose checkpoints were trained under the equality "
        "linkage with no priv_info group. Use "
        f"gaia20_nailong_tip_spin_env_cfg({name}=...) instead."
      )
  return gaia20_nailong_tip_spin_env_cfg(spin_axis="+Z", **kwargs)


def gaia20_agility_ball_tip_spin_env_cfg(
  play: bool = False,
  grasp_cache_file: str | None = None,
  use_grasp_cache: bool = True,
  num_envs: int = 4096,
  history_length: int | None = None,
  action_scale: float = 0.70,
  ema_alpha: float = 0.5,
  max_target_delta: float | list[float] | tuple[float, ...] | None = None,
  spin_direction: float = 1.0,
  spin_axis: str | tuple[float, float, float] = "+Z",
  axis_frame: str = "object",
  spin_speed_end: float = SPIN_SPEED_END,
  overspeed_slope: float = 0.0,
  align_gate_weight: float = 0.0,
  lift_gate_weight: float = 0.0,
  lift_gate_clear_z: float = 0.085,
  physics_timestep: float = PHYSICS_TIMESTEP,
  decimation: int = DECIMATION,
  solver: str = "newton",
  solver_iterations: int = 10,
  # Spin/torque rebalancing for the ball retrain. Defaults stay at the shared
  # values (60 / -12) so the named +Z entry and the nailong are untouched; the
  # HORA ball chain overrides both via spin_hora_extra_kwargs().
  spin_rate_weight: float = 60.0,
  torque_weight: float = -12.0,
  friction_scale: float = 1.0,
  grasp_file: str | None = None,
  rate_mode: str = "step",
  wrist_pitch_range: tuple[float, float] | None = None,
  # Object-orientation disturbance at reset: a random tip of magnitude uniform in
  # this range (radians), about a random WORLD axis perpendicular to the object's
  # current spin axis (see ``reset_hand_and_object_coupled``). Tipping the axis
  # does NOT move the spin axis itself -- it is the one degree of freedom through
  # which the object's "+Z vs palm +X" tilt can vary each reset without breaking
  # the grasp. The HORA ball chain raises the default 0-10 deg to 0-30 deg so
  # every reset starts from a differently-tilted grasp rather than the single
  # nominal tilt baked into the npy.
  object_tilt_range: tuple[float, float] = (0.0, 0.17453),
  object_spin_range: tuple[float, float] = (-3.14159, 3.14159),
  object_pos_noise: float = 0.002,
  joint_pos_noise: float = 0.06,
  encoder_bias_range: float = 0.03,
  object_friction_range: tuple[float, float] = (0.6, 1.4),
  object_friction_op: str = "scale",
  robot_friction_range: tuple[float, float] = (0.7, 1.3),
  hand_coupling: str = "tendon",
  with_priv_info: bool = False,
  critic_history_length: int | None = None,
  # Hand actuator rescale (see get_gaia20_hand_cfg): stiffness = kp, force =
  # actuator effort limit (forcerange). 1.0 = the authored tendon hand unchanged;
  # the HORA ball chain raises both to 5.0 via spin_hora_extra_kwargs().
  hand_stiffness_scale: float = 1.0,
  hand_force_scale: float = 1.0,
  effort_limit_range: tuple[float, float] | None = None,
  kp_range: tuple[float, float] = (0.75, 1.5),
  kd_range: tuple[float, float] = (0.5, 2.0),
  palm_distance_weight: float = -1.0,
  # SOFT LIFT line, measured 2026-08-22: the ball's resting orbit in palm frame
  # is z = median 0.0987 / p95 0.1026 m (real training env, same palm-frame
  # measure as this penalty). 0.090 sits ~9 mm BELOW the median, so the penalty
  # is a gentle floor against sinking into the palm -- the ball rides the
  # natural fingertip orbit tax-free and only pays gradient when it drops toward
  # the cup. It stays below the orbit (not an active push): 0.105+ is beyond the
  # measured passive-hold envelope (ball starts falling at 0.105-0.140 in
  # zero-action capture tests).
  palm_clear_z: float = 0.09,
  # Ball-not-dropping cliff, ON by default for the ball only (make_tip_spin_env_cfg
  # defaults it to weight 0.0 so every other task is untouched). floor_z 0.085 cuts
  # the measured resting orbit with margin (ball palm-frame z: median 0.0987 / p95
  # 0.1026, measured 2026-08-22), so the term is 0 while the ball rides the cage
  # and ramps to -6/step by the palm plane once the centre sinks below the tips --
  # "the ball fell off the fingertips". See fingertip_drop_penalty in the mdp.
  fingertip_drop_weight: float = -6.0,
  fingertip_floor_z: float = 0.085,
  # Object +Z aligned to palm +X (the "spin about own +Z, that +Z parallel to
  # palm +X" constraint). OFF by default here so the named +Z baseline and any
  # pre-existing ball task are untouched; the HORA ball chain enables it via
  # spin_hora_extra_kwargs(). See object_z_palm_x_alignment in the mdp.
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
  hand_pose_weight: float = -0.5,
  work_weight: float = 0.0,
  ) -> ManagerBasedRlEnvCfg:
  """Create a Gaia20 agility-ball spin task about ``spin_axis`` of the object.

  Parallel to ``gaia20_nailong_tip_spin_env_cfg`` for the 敏捷球 (agility ball).
  Differs in exactly four ways:

  * **The object** is the ball at its real authored size (``AGILITY_BALL_SIZE_SCALE``
    1.0) with the MEASURED 50 g mass, not the 2.15x nailong. The ball passes the
    grasp-acceptance gate at its real size (10 s passive hold with free fingers),
    so no upscaling is needed — the sphere to give the fingers somewhere to push.
  * **The accepted grasp** comes from ``agility_ball_grasp_constants`` (hand
    tuned in ``pose_editor --object agility_ball``, ACCEPTED by
    ``check_grasp``): the hand at R_y(-40°), the 16 driven joints caging the
    ball, and the object upright just above the fingertips.
  * **The collision geom** is ``"agility_ball"`` (the object's geoms are named
    after the object, unlike the nailong). Threaded through the term builders so
    contact sensing and the friction/mass DR events address the right geom.
  * **The palm-away penalty is ON by default** (``palm_distance_weight=-1.0``,
    ``palm_clear_z=0.080``) — the nailong defaults it off (weight 0.0). It keeps
    the object riding the fingertip orbit instead of settling into the palm cup.
    The clear line is measured: the ball's resting orbit is palm-frame z=+0.089,
    so 0.080 is a floor just below it (reject sinking, no lift tax at the natural
    orbit). See ``palm_distance_penalty`` in the tip_spin mdp for the exact
    measure.
  * **A dedicated fingertip-drop cliff is ON by default**
    (``fingertip_drop_weight=-6.0``, ``fingertip_floor_z=0.085``): once the ball
    centre sinks below the tip support line (0.085, ~1.4 cm under the measured
    resting orbit median 0.0987), it is falling off the fingertips and the term
    ramps to -1 at the palm plane -- the "ball must not drop" requirement.
    ``make_tip_spin_env_cfg`` defaults it to weight 0.0, so the nailong and every
    other task are untouched.
  * **``axis_frame`` switches the commanded axis from the object to the palm
    frame.** For a sphere the object's body axes are meaningless (its default
    pose is arbitrary), so the ball chain commands ``axis_frame="palm"`` and the
    spin axis IS the palm +Z normal. Default stays ``"object"`` here so the
    named ``gaia20_agility_ball_tip_z_env_cfg`` and older checkpoints keep their
    exact axis.

  ``grasp_file`` accepts a ``pose_editor`` ``.npy`` saved via its ``c`` key: the
  hand joint angles, hand y-angle, and object pose all override the constants,
  and the npy's size/mass are threaded into ``get_agility_ball_cfg`` so a whole
  candidate grip (including its tuned object scale/density) can be measured
  without a code edit. This mirrors the nailong's ``grasp_file``
  (``nailong_io``) but reads the ball's machine-readable ``.npy`` layout.

  **Default initial grasp** (``grasp_file=None``): read
  ``cache/agility_ball_initial_state.npy``, the npy ``pose_editor``'s C key
  saves. That file — NOT a hard-coded constant — is the single authoritative
  source for the ball's START grasp (hand joint angles + object pose + size +
  mass). Hand-tuning a grasp in ``pose_editor`` and saving it changes what
  TRAINING starts from, with no code edit. A missing npy raises loudly; the
  previous ``AGILITY_BALL_ROBOT_INIT_STATE`` / ``AGILITY_BALL_OBJECT_INIT_STATE``
  fallback was removed for exactly this reason.
  """
  kwargs = {}
  if history_length is not None:
    kwargs["history_length"] = history_length
  if wrist_pitch_range is None:
    # DELTA about the nominal -40 deg wrist. Not yet re-measured for the ball:
    # the carried span start at the same value the nailong v4 grasp uses is NOT
    # assumed here — the ball passes at its own -40 deg, so we keep the task
    # default +/-10 deg until a ``check_grasp --y-angle-deg`` sweep says more.
    # (A ball-specific safe span is a task-tuning knob, not a constant.)
    wrist_pitch_range = (-0.17453, 0.17453)
  kwargs["wrist_pitch_range"] = wrist_pitch_range
  # gen_grasp cache auto-resolve: gated by use_grasp_cache (spin_hora_config's
  # SPIN_USE_GRASP_CACHE flows here via the HORA chain) and never in play mode.
  if grasp_cache_file is None and use_grasp_cache and not play:
    _grasp_cache = grasp_cache_npy("agility_ball")
    if _grasp_cache is not None:
      grasp_cache_file = str(_grasp_cache)
  kwargs["grasp_cache_file"] = grasp_cache_file

  cfg = make_tip_spin_env_cfg(
    play=play,
    num_envs=num_envs,
    actuated_joint_names=GAIA20_ACTUATED_JOINT_NAMES,
    tip_site_names=GAIA20_TIP_SITE_NAMES,
    tip_body_names=GAIA20_TIP_BODY_NAMES,
    tip_collision_geoms=GAIA20_TIP_COLLISION_GEOMS,
    proximal_object_contact_bodies=GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES,
    distal_object_contact_bodies=GAIA20_DISTAL_OBJECT_CONTACT_BODIES,
    finger_collision_geoms=GAIA20_FINGER_COLLISION_GEOMS,
    palm_subtree_body=GAIA20_PALM_SUBTREE_BODY,
    palm_body_names=GAIA20_PALM_BODY_NAMES,
    robot_friction_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    contact_params_palm_thumb_geoms=GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS,
    contact_params_finger_geoms=GAIA20_CONTACT_PARAMS_FINGER_GEOMS,
    dr_param_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    cage_escape_bodies=GAIA20_CAGE_ESCAPE_BODIES,
    object_body="object",
    object_collision_geom="agility_ball",
    reset_joint_position_range=GAIA20_RESET_JOINT_POSITION_RANGE,
    action_scale=action_scale,
    ema_alpha=ema_alpha,
    max_target_delta=max_target_delta,
    spin_direction=spin_direction,
    object_local_axis=spin_axis,
    axis_frame=axis_frame,
    spin_speed_end=spin_speed_end,
    overspeed_slope=overspeed_slope,
    align_gate_weight=align_gate_weight,
    lift_gate_weight=lift_gate_weight,
    lift_gate_clear_z=lift_gate_clear_z,
    physics_timestep=physics_timestep,
    decimation=decimation,
    solver=solver,
    solver_iterations=solver_iterations,
    spin_rate_weight=spin_rate_weight,
    torque_weight=torque_weight,
    rate_mode=rate_mode,
    object_tilt_range=object_tilt_range,
    object_spin_range=object_spin_range,
    object_pos_noise=object_pos_noise,
    joint_pos_noise=joint_pos_noise,
    encoder_bias_range=encoder_bias_range,
    object_friction_range=object_friction_range,
    object_friction_op=object_friction_op,
    robot_friction_range=robot_friction_range,
    effort_limit_range=effort_limit_range,
    kp_range=kp_range,
    kd_range=kd_range,
    with_priv_info=with_priv_info,
    critic_history_length=critic_history_length,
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
    hand_pose_weight=hand_pose_weight,
    work_weight=work_weight,
    **kwargs,
  )
  # The DEFAULT start grasp now comes from a pose_editor ``.npy`` (the file its C key
  # saves), not from the two hard-coded constants below.  So hand-tuning a
  # grasp in pose_editor and pressing C changes what TRAINING starts from,
  # with no code edit. Pass ``grasp_file=None`` and a missing npy raises (the
  # alternative -- silently training on a constant that no longer matches the
  # newest grasp -- is worse).
  if grasp_file is None:
    grasp_file = str(_DEFAULT_BALL_GRASP_NPY)
    if not Path(grasp_file).is_file():
      raise FileNotFoundError(
        f"{_DEFAULT_BALL_GRASP_NPY} is gone; save the ball's start grasp from "
        "pose_editor with C, or pass grasp_file=<path> explicitly"
      )
  from stella_reorientation.assets.objects.inhand_object.agility_ball_grasp_io import (
    load_ball_grasp_file,
  )

  grasp = load_ball_grasp_file(grasp_file)

  mass_kg = grasp["mass_kg"]
  size_scale = grasp["size_scale"]
  cfg.scene.entities = {
    "robot": get_gaia20_hand_cfg(
      coupling=hand_coupling,
      stiffness_scale=hand_stiffness_scale,
      force_scale=hand_force_scale,
    ),
    "object": get_agility_ball_cfg(
      mass_kg=mass_kg,
      size_scale=size_scale,
      friction_scale=friction_scale,
    ),
  }
  # The coupled reset event derives the hand->object carry transform from exactly
  # these two states, so they must be set together.  ``load_ball_grasp_file``
  # never returns None (it either parses the npy or raises), so no guard.
  cfg.scene.entities["robot"].init_state = grasp["robot_init_state"]
  cfg.scene.entities["object"].init_state = grasp["object_init_state"]

  # The task cfg's ViewerConfig hardcodes origin_type=ASSET_BODY with
  # body_name="", so the offscreen renderer requires who the owner is here --
  # same line the nailong builder carries.
  cfg.viewer.body_name = GAIA20_PALM_SUBTREE_BODY

  return cfg


def gaia20_agility_ball_tip_z_env_cfg(**kwargs) -> ManagerBasedRlEnvCfg:
  """The spin-about-+Z task on the ball.

  Named entry point rather than folding into the general function, mirroring
  ``gaia20_nailong_tip_z_env_cfg``: it is what the shipped ball checkpoint and
  the dependency-facing reproduce command refer to. ``spin_axis`` is fixed here
  so it cannot be overridden by accident, and so is ``axis_frame`` -- that
  checkpoint and every run behind it were trained on the object-frame +Z, so a
  palm-frame spin axis would silently redefine what "the +Z task" means.
  """
  if "spin_axis" in kwargs:
    raise TypeError(
      "gaia20_agility_ball_tip_z_env_cfg is the +Z task by definition; use "
      "gaia20_agility_ball_tip_spin_env_cfg(spin_axis=...) for another axis"
    )
  if "axis_frame" in kwargs:
    raise TypeError(
      "gaia20_agility_ball_tip_z_env_cfg is the object-frame +Z task by "
      "definition (the shipped ball checkpoint was trained on it); use "
      "gaia20_agility_ball_tip_spin_env_cfg(axis_frame=...) to pick the frame"
    )
  return gaia20_agility_ball_tip_spin_env_cfg(spin_axis="+Z", **kwargs)


def gaia20_cube_tip_spin_env_cfg(
  play: bool = False,
  grasp_cache_file: str | None = None,
  use_grasp_cache: bool = True,
  num_envs: int = 4096,
  history_length: int | None = None,
  action_scale: float = 0.70,
  ema_alpha: float = 0.5,
  max_target_delta: float | list[float] | tuple[float, ...] | None = None,
  spin_direction: float = 1.0,
  spin_axis: str | tuple[float, float, float] = "+Z",
  axis_frame: str = "object",
  spin_speed_end: float = SPIN_SPEED_END,
  overspeed_slope: float = 0.0,
  align_gate_weight: float = 0.0,
  lift_gate_weight: float = 0.0,
  lift_gate_clear_z: float = 0.085,
  physics_timestep: float = PHYSICS_TIMESTEP,
  decimation: int = DECIMATION,
  solver: str = "newton",
  solver_iterations: int = 10,
  spin_rate_weight: float = 60.0,
  torque_weight: float = -12.0,
  friction_scale: float = 1.0,
  grasp_file: str | None = None,
  rate_mode: str = "step",
  wrist_pitch_range: tuple[float, float] | None = None,
  object_tilt_range: tuple[float, float] = (0.0, 0.17453),
  object_spin_range: tuple[float, float] = (-3.14159, 3.14159),
  object_pos_noise: float = 0.002,
  joint_pos_noise: float = 0.06,
  encoder_bias_range: float = 0.03,
  object_friction_range: tuple[float, float] = (0.6, 1.4),
  object_friction_op: str = "scale",
  robot_friction_range: tuple[float, float] = (0.7, 1.3),
  hand_coupling: str = "equality",
  with_priv_info: bool = False,
  critic_history_length: int | None = None,
  hand_stiffness_scale: float = 1.0,
  hand_force_scale: float = 1.0,
  effort_limit_range: tuple[float, float] | None = None,
  kp_range: tuple[float, float] = (0.75, 1.5),
  kd_range: tuple[float, float] = (0.5, 2.0),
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
  hand_pose_weight: float = -0.5,
  work_weight: float = 0.0,
) -> ManagerBasedRlEnvCfg:
  """Create a Gaia20 cube (方块) spin task about ``spin_axis`` of the object.

  The cube is the 54 mm / 120 g box from ``cube.xml`` retargeted for tip-spin
  (entity ``object``, body ``object``, collision geom ``cube`` at ``priority=1`` so
  the object's friction governs hand↔object contact exactly as the nailong and
  ball do). Spin is in the **object** frame (like the nailong, unlike the ball): the
  cube's own body axes are well-defined, so ``axis_frame="object"`` is the natural
  command frame and ``"+Z"`` is the authored orientation (identity rotation =>
  cube +Z == world +Z).

  **Same knob surface as the ball builder.** Every reward weight / DR range / delay /
  stiffness knob ``gaia20_agility_ball_tip_spin_env_cfg`` accepts is accepted here
  and forwarded to the shared ``make_tip_spin_env_cfg``, so the cube runs through
  the exact same HORA recipe as the ball (``spin_hora_config`` §7 picks which object;
  only ``axis_frame``/``spin_axis`` differ per object). The DEFAULTS here stay at the
  shared neutral values — the ball builder turns a few terms ON by default because a
  sphere needs them, but the cube's flat faces don't (mirroring the nailong), so the
  named ``gaia20_cube_tip_z`` entry is untouched and the HORA chain turns them on
  through its own kwargs.

  **The default grasp comes from ``cache/cube_initial_state.npy``** (the npy
  ``pose_editor``'s C key saves) — exactly like the ball. Hand-tuning the grasp in
  ``pose_editor --object cube`` and pressing C changes what TRAINING starts from,
  with no code edit; a missing npy raises loudly rather than falling back to a
  stale constant. ``grasp_file=<path>`` overrides the default location.

  ``friction_scale`` / ``wrist_pitch_range`` / ``hand_coupling`` follow the nailong
  builder's semantics: equal-priority friction (object mu 1.6 vs hand 0.7 -> max
  wins), and an equality joint_3→joint_4 linkage by default.
  """
  kwargs = {}
  if history_length is not None:
    kwargs["history_length"] = history_length
  if wrist_pitch_range is None:
    # Conservative ±10° until a cube-specific safe span is measured (the nailong's
    # ±(-30°, +45°) is specific to its v4 grasp, not assumed here).
    wrist_pitch_range = (-0.17453, 0.17453)
  kwargs["wrist_pitch_range"] = wrist_pitch_range
  # gen_grasp cache auto-resolve: gated by use_grasp_cache (spin_hora_config's
  # SPIN_USE_GRASP_CACHE flows here via the HORA chain) and never in play mode.
  if grasp_cache_file is None and use_grasp_cache and not play:
    _grasp_cache = grasp_cache_npy("cube")
    if _grasp_cache is not None:
      grasp_cache_file = str(_grasp_cache)
  kwargs["grasp_cache_file"] = grasp_cache_file

  cfg = make_tip_spin_env_cfg(
    play=play,
    num_envs=num_envs,
    actuated_joint_names=GAIA20_ACTUATED_JOINT_NAMES,
    tip_site_names=GAIA20_TIP_SITE_NAMES,
    tip_body_names=GAIA20_TIP_BODY_NAMES,
    tip_collision_geoms=GAIA20_TIP_COLLISION_GEOMS,
    proximal_object_contact_bodies=GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES,
    distal_object_contact_bodies=GAIA20_DISTAL_OBJECT_CONTACT_BODIES,
    finger_collision_geoms=GAIA20_FINGER_COLLISION_GEOMS,
    palm_subtree_body=GAIA20_PALM_SUBTREE_BODY,
    palm_body_names=GAIA20_PALM_BODY_NAMES,
    robot_friction_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    contact_params_palm_thumb_geoms=GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS,
    contact_params_finger_geoms=GAIA20_CONTACT_PARAMS_FINGER_GEOMS,
    dr_param_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    cage_escape_bodies=GAIA20_CAGE_ESCAPE_BODIES,
    object_body="object",
    object_collision_geom="cube",
    reset_joint_position_range=GAIA20_RESET_JOINT_POSITION_RANGE,
    action_scale=action_scale,
    ema_alpha=ema_alpha,
    max_target_delta=max_target_delta,
    spin_direction=spin_direction,
    object_local_axis=spin_axis,
    axis_frame=axis_frame,
    spin_speed_end=spin_speed_end,
    overspeed_slope=overspeed_slope,
    align_gate_weight=align_gate_weight,
    lift_gate_weight=lift_gate_weight,
    lift_gate_clear_z=lift_gate_clear_z,
    physics_timestep=physics_timestep,
    decimation=decimation,
    solver=solver,
    solver_iterations=solver_iterations,
    spin_rate_weight=spin_rate_weight,
    torque_weight=torque_weight,
    rate_mode=rate_mode,
    object_tilt_range=object_tilt_range,
    object_spin_range=object_spin_range,
    object_pos_noise=object_pos_noise,
    joint_pos_noise=joint_pos_noise,
    encoder_bias_range=encoder_bias_range,
    object_friction_range=object_friction_range,
    object_friction_op=object_friction_op,
    robot_friction_range=robot_friction_range,
    effort_limit_range=effort_limit_range,
    kp_range=kp_range,
    kd_range=kd_range,
    with_priv_info=with_priv_info,
    critic_history_length=critic_history_length,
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
    hand_pose_weight=hand_pose_weight,
    work_weight=work_weight,
    **kwargs,
  )

  # The DEFAULT start grasp comes from the pose_editor npy (the file its C key
  # saves), not from hard-coded constants — the same convention the ball uses.
  # The npy carries the object's size/mass too, so the whole grip (joint angles +
  # object pose + size + mass) is one source of truth. A missing npy raises.
  if grasp_file is None:
    grasp_file = str(_DEFAULT_CUBE_GRASP_NPY)
    if not Path(grasp_file).is_file():
      raise FileNotFoundError(
        f"{_DEFAULT_CUBE_GRASP_NPY} is gone; save the cube's start grasp from "
        "pose_editor with C (--object cube), or pass grasp_file=<path> explicitly"
      )
  from stella_reorientation.assets.objects.inhand_object.cube_grasp_io import (
    load_cube_grasp_file,
  )

  grasp = load_cube_grasp_file(grasp_file)

  mass_kg = grasp["mass_kg"]
  size_scale = grasp["size_scale"]
  cfg.scene.entities = {
    "robot": get_gaia20_hand_cfg(
      coupling=hand_coupling,
      stiffness_scale=hand_stiffness_scale,
      force_scale=hand_force_scale,
    ),
    "object": get_cube_cfg(
      mass_kg=mass_kg,
      size_scale=size_scale,
      friction_scale=friction_scale,
    ),
  }
  # The coupled reset event derives the hand->object carry transform from exactly
  # these two states, so they must be set together. ``load_cube_grasp_file`` never
  # returns None (it either parses the npy or raises), so no guard.
  cfg.scene.entities["robot"].init_state = grasp["robot_init_state"]
  cfg.scene.entities["object"].init_state = grasp["object_init_state"]

  cfg.viewer.body_name = GAIA20_PALM_SUBTREE_BODY
  return cfg


def gaia20_cube_tip_z_env_cfg(**kwargs) -> ManagerBasedRlEnvCfg:
  """The spin-about-+Z cube task (object frame), mirroring the nailong +Z entry.

  Named entry point so runs land under their own experiment directory and the
  axis cannot be overridden by accident. Consistent with
  ``gaia20_nailong_tip_z_env_cfg`` / ``gaia20_agility_ball_tip_z_env_cfg``.
  """
  if "spin_axis" in kwargs:
    raise TypeError(
      "gaia20_cube_tip_z_env_cfg is the +Z task by definition; use "
      "gaia20_cube_tip_spin_env_cfg(spin_axis=...) for another axis"
    )
  if "axis_frame" in kwargs:
    raise TypeError(
      "gaia20_cube_tip_z_env_cfg is the object-frame +Z task by definition; use "
      "gaia20_cube_tip_spin_env_cfg(axis_frame=...) to pick the frame"
    )
  return gaia20_cube_tip_spin_env_cfg(spin_axis="+Z", **kwargs)


def gaia20_dodecahedron_tip_spin_env_cfg(
  play: bool = False,
  grasp_cache_file: str | None = None,
  use_grasp_cache: bool = True,
  num_envs: int = 4096,
  history_length: int | None = None,
  action_scale: float = 0.70,
  ema_alpha: float = 0.5,
  max_target_delta: float | list[float] | tuple[float, ...] | None = None,
  spin_direction: float = 1.0,
  spin_axis: str | tuple[float, float, float] = "+Z",
  axis_frame: str = "object",
  spin_speed_end: float = SPIN_SPEED_END,
  overspeed_slope: float = 0.0,
  align_gate_weight: float = 0.0,
  lift_gate_weight: float = 0.0,
  lift_gate_clear_z: float = 0.085,
  physics_timestep: float = PHYSICS_TIMESTEP,
  decimation: int = DECIMATION,
  solver: str = "newton",
  solver_iterations: int = 10,
  spin_rate_weight: float = 60.0,
  torque_weight: float = -12.0,
  friction_scale: float = 1.0,
  grasp_file: str | None = None,
  rate_mode: str = "step",
  wrist_pitch_range: tuple[float, float] | None = None,
  object_tilt_range: tuple[float, float] = (0.0, 0.17453),
  object_spin_range: tuple[float, float] = (-3.14159, 3.14159),
  object_pos_noise: float = 0.002,
  joint_pos_noise: float = 0.06,
  encoder_bias_range: float = 0.03,
  object_friction_range: tuple[float, float] = (0.6, 1.4),
  object_friction_op: str = "scale",
  robot_friction_range: tuple[float, float] = (0.7, 1.3),
  hand_coupling: str = "equality",
  with_priv_info: bool = False,
  critic_history_length: int | None = None,
  hand_stiffness_scale: float = 1.0,
  hand_force_scale: float = 1.0,
  effort_limit_range: tuple[float, float] | None = None,
  kp_range: tuple[float, float] = (0.75, 1.5),
  kd_range: tuple[float, float] = (0.5, 2.0),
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
  hand_pose_weight: float = -0.5,
  work_weight: float = 0.0,
) -> ManagerBasedRlEnvCfg:
  """Create a Gaia20 dodecahedron (十二面体) spin task about ``spin_axis``.

  The dodecahedron is a regular 12-pentagon solid, 70 mm circumscribed-sphere
  diameter / 60 g (``dodecahedron_cfg.get_dodecahedron_cfg``, entity ``object``,
  body ``object``, collision geom ``dodecahedron`` at ``priority=1`` so the
  object's friction governs hand<->object contact exactly as nailong/cube/ball).
  Like the cube, its body axes are well-defined (12 faces), so
  ``axis_frame="object"`` and ``"+Z"`` are the natural command frame/axis
  (identity rotation => +Z == world +Z), and the non-HORA baseline uses the
  ``"equality"`` joint_3->joint_4 linkage — mirroring the cube.

  **Same knob surface as the cube/ball builders.** Every reward weight / DR range
  / delay / stiffness knob is forwarded to ``make_tip_spin_env_cfg``, so the
  dodecahedron runs the exact same HORA recipe (``spin_object`` axis + the shared
  ``spin_hora_extra_kwargs``). The DEFAULTS here stay at the shared neutral values
  (the HORA chain turns the recipe terms on through its own kwargs).

  **The default grasp comes from ``cache/dodecahedron_initial_state.npy``** (the
  npy ``pose_editor``'s C key saves) — same convention as ball/cube. A missing
  npy raises rather than falling back to a stale constant; ``grasp_file=<path>``
  overrides the default location.
  """
  kwargs = {}
  if history_length is not None:
    kwargs["history_length"] = history_length
  if wrist_pitch_range is None:
    # Conservative +/-10 deg until a dodecahedron-specific safe span is measured.
    wrist_pitch_range = (-0.17453, 0.17453)
  kwargs["wrist_pitch_range"] = wrist_pitch_range
  # gen_grasp cache auto-resolve: gated by use_grasp_cache (spin_hora_config's
  # SPIN_USE_GRASP_CACHE flows here via the HORA chain) and never in play mode.
  if grasp_cache_file is None and use_grasp_cache and not play:
    _grasp_cache = grasp_cache_npy("dodecahedron")
    if _grasp_cache is not None:
      grasp_cache_file = str(_grasp_cache)
  kwargs["grasp_cache_file"] = grasp_cache_file

  cfg = make_tip_spin_env_cfg(
    play=play,
    num_envs=num_envs,
    actuated_joint_names=GAIA20_ACTUATED_JOINT_NAMES,
    tip_site_names=GAIA20_TIP_SITE_NAMES,
    tip_body_names=GAIA20_TIP_BODY_NAMES,
    tip_collision_geoms=GAIA20_TIP_COLLISION_GEOMS,
    proximal_object_contact_bodies=GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES,
    distal_object_contact_bodies=GAIA20_DISTAL_OBJECT_CONTACT_BODIES,
    finger_collision_geoms=GAIA20_FINGER_COLLISION_GEOMS,
    palm_subtree_body=GAIA20_PALM_SUBTREE_BODY,
    palm_body_names=GAIA20_PALM_BODY_NAMES,
    robot_friction_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    contact_params_palm_thumb_geoms=GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS,
    contact_params_finger_geoms=GAIA20_CONTACT_PARAMS_FINGER_GEOMS,
    dr_param_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    cage_escape_bodies=GAIA20_CAGE_ESCAPE_BODIES,
    object_body="object",
    object_collision_geom="dodecahedron",
    reset_joint_position_range=GAIA20_RESET_JOINT_POSITION_RANGE,
    action_scale=action_scale,
    ema_alpha=ema_alpha,
    max_target_delta=max_target_delta,
    spin_direction=spin_direction,
    object_local_axis=spin_axis,
    axis_frame=axis_frame,
    spin_speed_end=spin_speed_end,
    overspeed_slope=overspeed_slope,
    align_gate_weight=align_gate_weight,
    lift_gate_weight=lift_gate_weight,
    lift_gate_clear_z=lift_gate_clear_z,
    physics_timestep=physics_timestep,
    decimation=decimation,
    solver=solver,
    solver_iterations=solver_iterations,
    spin_rate_weight=spin_rate_weight,
    torque_weight=torque_weight,
    rate_mode=rate_mode,
    object_tilt_range=object_tilt_range,
    object_spin_range=object_spin_range,
    object_pos_noise=object_pos_noise,
    joint_pos_noise=joint_pos_noise,
    encoder_bias_range=encoder_bias_range,
    object_friction_range=object_friction_range,
    object_friction_op=object_friction_op,
    robot_friction_range=robot_friction_range,
    effort_limit_range=effort_limit_range,
    kp_range=kp_range,
    kd_range=kd_range,
    with_priv_info=with_priv_info,
    critic_history_length=critic_history_length,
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
    hand_pose_weight=hand_pose_weight,
    work_weight=work_weight,
    **kwargs,
  )

  # The DEFAULT start grasp comes from the pose_editor npy (the file its C key
  # saves), not from hard-coded constants — the ball/cube convention. A missing
  # npy raises.
  if grasp_file is None:
    grasp_file = str(_DEFAULT_DODECAHEDRON_GRASP_NPY)
    if not Path(grasp_file).is_file():
      raise FileNotFoundError(
        f"{_DEFAULT_DODECAHEDRON_GRASP_NPY} is gone; save the dodecahedron's "
        "start grasp from pose_editor with C (--object dodecahedron), or pass "
        "grasp_file=<path> explicitly"
      )
  from stella_reorientation.assets.objects.inhand_object.dodecahedron_grasp_io import (
    load_dodecahedron_grasp_file,
  )

  grasp = load_dodecahedron_grasp_file(grasp_file)

  mass_kg = grasp["mass_kg"]
  size_scale = grasp["size_scale"]
  cfg.scene.entities = {
    "robot": get_gaia20_hand_cfg(
      coupling=hand_coupling,
      stiffness_scale=hand_stiffness_scale,
      force_scale=hand_force_scale,
    ),
    "object": get_dodecahedron_cfg(
      mass_kg=mass_kg,
      size_scale=size_scale,
      friction_scale=friction_scale,
    ),
  }
  # The coupled reset event derives the hand->object carry transform from exactly
  # these two states, so they must be set together. ``load_dodecahedron_grasp_file``
  # never returns None (it either parses the npy or raises), so no guard.
  cfg.scene.entities["robot"].init_state = grasp["robot_init_state"]
  cfg.scene.entities["object"].init_state = grasp["object_init_state"]

  cfg.viewer.body_name = GAIA20_PALM_SUBTREE_BODY
  return cfg


def gaia20_dodecahedron_tip_z_env_cfg(**kwargs) -> ManagerBasedRlEnvCfg:
  """The spin-about-+Z dodecahedron task (object frame), mirroring the cube +Z.

  Named entry point so runs land under their own experiment directory and the
  axis cannot be overridden by accident. Consistent with
  ``gaia20_cube_tip_z_env_cfg`` / ``gaia20_agility_ball_tip_z_env_cfg``.
  """
  if "spin_axis" in kwargs:
    raise TypeError(
      "gaia20_dodecahedron_tip_z_env_cfg is the +Z task by definition; use "
      "gaia20_dodecahedron_tip_spin_env_cfg(spin_axis=...) for another axis"
    )
  if "axis_frame" in kwargs:
    raise TypeError(
      "gaia20_dodecahedron_tip_z_env_cfg is the object-frame +Z task by "
      "definition; use gaia20_dodecahedron_tip_spin_env_cfg(axis_frame=...) to "
      "pick the frame"
    )
  return gaia20_dodecahedron_tip_spin_env_cfg(spin_axis="+Z", **kwargs)


def gaia20_strawberry_tip_spin_env_cfg(
  play: bool = False,
  grasp_cache_file: str | None = None,
  use_grasp_cache: bool = True,
  num_envs: int = 4096,
  history_length: int | None = None,
  action_scale: float = 0.70,
  ema_alpha: float = 0.5,
  max_target_delta: float | list[float] | tuple[float, ...] | None = None,
  spin_direction: float = 1.0,
  spin_axis: str | tuple[float, float, float] = "+Z",
  axis_frame: str = "object",
  spin_speed_end: float = SPIN_SPEED_END,
  overspeed_slope: float = 0.0,
  align_gate_weight: float = 0.0,
  lift_gate_weight: float = 0.0,
  lift_gate_clear_z: float = 0.085,
  physics_timestep: float = PHYSICS_TIMESTEP,
  decimation: int = DECIMATION,
  solver: str = "newton",
  solver_iterations: int = 10,
  spin_rate_weight: float = 60.0,
  torque_weight: float = -12.0,
  friction_scale: float = 1.0,
  grasp_file: str | None = None,
  rate_mode: str = "step",
  wrist_pitch_range: tuple[float, float] | None = None,
  object_tilt_range: tuple[float, float] = (0.0, 0.17453),
  object_spin_range: tuple[float, float] = (-3.14159, 3.14159),
  object_pos_noise: float = 0.002,
  joint_pos_noise: float = 0.06,
  encoder_bias_range: float = 0.03,
  object_friction_range: tuple[float, float] = (0.6, 1.4),
  object_friction_op: str = "scale",
  robot_friction_range: tuple[float, float] = (0.7, 1.3),
  hand_coupling: str = "equality",
  with_priv_info: bool = False,
  critic_history_length: int | None = None,
  hand_stiffness_scale: float = 1.0,
  hand_force_scale: float = 1.0,
  effort_limit_range: tuple[float, float] | None = None,
  kp_range: tuple[float, float] = (0.75, 1.5),
  kd_range: tuple[float, float] = (0.5, 2.0),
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
  hand_pose_weight: float = -0.5,
  work_weight: float = 0.0,
) -> ManagerBasedRlEnvCfg:
  """Create a Gaia20 strawberry (草莓) spin task about ``spin_axis``.

  The strawberry is a 60 mm-diameter / 60 g printable mesh (``strawberry_cfg``,
  entity ``object``, body ``object``, collision geom ``strawberry`` at
  ``priority=1``, so the object's friction governs hand<->object contact exactly
  as nailong/cube/ball/dodecahedron). Its body is a real base-to-tip strawberry
  (48.2 x 46.3 x 58.1 mm, height axis +Z), so ``axis_frame="object"`` and
  ``"+Z"`` (the height axis) are the starting command frame/axis, mirroring the
  cube/dodecahedron. The non-HORA baseline uses the ``"equality"``
  joint_3->joint_4 linkage.

  **Same knob surface as the cube/dodecahedron/ball builders.** Every reward
  weight / DR range / delay / stiffness knob is forwarded to
  ``make_tip_spin_env_cfg``, so the strawberry runs the exact same HORA recipe.
  The DEFAULTS here stay at the shared neutral values (the HORA chain turns the
  recipe terms on through its own kwargs).

  **The default grasp comes from ``cache/strawberry_initial_state.npy``** (the
  npy ``pose_editor``'s C key saves) — same convention as ball/cube/dodecahedron.
  A missing npy raises rather than falling back to a stale constant;
  ``grasp_file=<path>`` overrides the default location.
  """
  kwargs = {}
  if history_length is not None:
    kwargs["history_length"] = history_length
  if wrist_pitch_range is None:
    # Conservative +/-10 deg until a strawberry-specific safe span is measured.
    wrist_pitch_range = (-0.17453, 0.17453)
  kwargs["wrist_pitch_range"] = wrist_pitch_range
  # gen_grasp cache auto-resolve: gated by use_grasp_cache (spin_hora_config's
  # SPIN_USE_GRASP_CACHE flows here via the HORA chain) and never in play mode.
  if grasp_cache_file is None and use_grasp_cache and not play:
    _grasp_cache = grasp_cache_npy("strawberry")
    if _grasp_cache is not None:
      grasp_cache_file = str(_grasp_cache)
  kwargs["grasp_cache_file"] = grasp_cache_file

  cfg = make_tip_spin_env_cfg(
    play=play,
    num_envs=num_envs,
    actuated_joint_names=GAIA20_ACTUATED_JOINT_NAMES,
    tip_site_names=GAIA20_TIP_SITE_NAMES,
    tip_body_names=GAIA20_TIP_BODY_NAMES,
    tip_collision_geoms=GAIA20_TIP_COLLISION_GEOMS,
    proximal_object_contact_bodies=GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES,
    distal_object_contact_bodies=GAIA20_DISTAL_OBJECT_CONTACT_BODIES,
    finger_collision_geoms=GAIA20_FINGER_COLLISION_GEOMS,
    palm_subtree_body=GAIA20_PALM_SUBTREE_BODY,
    palm_body_names=GAIA20_PALM_BODY_NAMES,
    robot_friction_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    contact_params_palm_thumb_geoms=GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS,
    contact_params_finger_geoms=GAIA20_CONTACT_PARAMS_FINGER_GEOMS,
    dr_param_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    cage_escape_bodies=GAIA20_CAGE_ESCAPE_BODIES,
    object_body="object",
    object_collision_geom="strawberry",
    reset_joint_position_range=GAIA20_RESET_JOINT_POSITION_RANGE,
    action_scale=action_scale,
    ema_alpha=ema_alpha,
    max_target_delta=max_target_delta,
    spin_direction=spin_direction,
    object_local_axis=spin_axis,
    axis_frame=axis_frame,
    spin_speed_end=spin_speed_end,
    overspeed_slope=overspeed_slope,
    align_gate_weight=align_gate_weight,
    lift_gate_weight=lift_gate_weight,
    lift_gate_clear_z=lift_gate_clear_z,
    physics_timestep=physics_timestep,
    decimation=decimation,
    solver=solver,
    solver_iterations=solver_iterations,
    spin_rate_weight=spin_rate_weight,
    torque_weight=torque_weight,
    rate_mode=rate_mode,
    object_tilt_range=object_tilt_range,
    object_spin_range=object_spin_range,
    object_pos_noise=object_pos_noise,
    joint_pos_noise=joint_pos_noise,
    encoder_bias_range=encoder_bias_range,
    object_friction_range=object_friction_range,
    object_friction_op=object_friction_op,
    robot_friction_range=robot_friction_range,
    effort_limit_range=effort_limit_range,
    kp_range=kp_range,
    kd_range=kd_range,
    with_priv_info=with_priv_info,
    critic_history_length=critic_history_length,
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
    hand_pose_weight=hand_pose_weight,
    work_weight=work_weight,
    **kwargs,
  )

  # The DEFAULT start grasp comes from the pose_editor npy (the file its C key
  # saves), not from hard-coded constants — the ball/cube/dodecahedron convention.
  if grasp_file is None:
    grasp_file = str(_DEFAULT_STRAWBERRY_GRASP_NPY)
    if not Path(grasp_file).is_file():
      raise FileNotFoundError(
        f"{_DEFAULT_STRAWBERRY_GRASP_NPY} is gone; save the strawberry's start "
        "grasp from pose_editor with C (--object strawberry), or pass "
        "grasp_file=<path> explicitly"
      )
  from stella_reorientation.assets.objects.inhand_object.strawberry_grasp_io import (
    load_strawberry_grasp_file,
  )

  grasp = load_strawberry_grasp_file(grasp_file)

  mass_kg = grasp["mass_kg"]
  size_scale = grasp["size_scale"]
  cfg.scene.entities = {
    "robot": get_gaia20_hand_cfg(
      coupling=hand_coupling,
      stiffness_scale=hand_stiffness_scale,
      force_scale=hand_force_scale,
    ),
    "object": get_strawberry_cfg(
      mass_kg=mass_kg,
      size_scale=size_scale,
      friction_scale=friction_scale,
    ),
  }
  # The coupled reset event derives the hand->object carry transform from exactly
  # these two states, so they must be set together. ``load_strawberry_grasp_file``
  # never returns None (it either parses the npy or raises), so no guard.
  cfg.scene.entities["robot"].init_state = grasp["robot_init_state"]
  cfg.scene.entities["object"].init_state = grasp["object_init_state"]

  cfg.viewer.body_name = GAIA20_PALM_SUBTREE_BODY
  return cfg


def gaia20_strawberry_tip_z_env_cfg(**kwargs) -> ManagerBasedRlEnvCfg:
  """The spin-about-+Z strawberry task (object frame), mirroring the cube +Z.

  Named entry point so runs land under their own experiment directory and the
  axis cannot be overridden by accident. Consistent with
  ``gaia20_cube_tip_z_env_cfg`` / ``gaia20_dodecahedron_tip_z_env_cfg``.
  """
  if "spin_axis" in kwargs:
    raise TypeError(
      "gaia20_strawberry_tip_z_env_cfg is the +Z task by definition; use "
      "gaia20_strawberry_tip_spin_env_cfg(spin_axis=...) for another axis"
    )
  if "axis_frame" in kwargs:
    raise TypeError(
      "gaia20_strawberry_tip_z_env_cfg is the object-frame +Z task by "
      "definition; use gaia20_strawberry_tip_spin_env_cfg(axis_frame=...) to "
      "pick the frame"
    )
  return gaia20_strawberry_tip_spin_env_cfg(spin_axis="+Z", **kwargs)


def gaia20_cylinder_tip_spin_env_cfg(
  play: bool = False,
  grasp_cache_file: str | None = None,
  use_grasp_cache: bool = True,
  num_envs: int = 4096,
  history_length: int | None = None,
  action_scale: float = 0.70,
  ema_alpha: float = 0.5,
  max_target_delta: float | list[float] | tuple[float, ...] | None = None,
  spin_direction: float = 1.0,
  spin_axis: str | tuple[float, float, float] = "+Z",
  axis_frame: str = "object",
  spin_speed_end: float = SPIN_SPEED_END,
  overspeed_slope: float = 0.0,
  align_gate_weight: float = 0.0,
  lift_gate_weight: float = 0.0,
  lift_gate_clear_z: float = 0.085,
  physics_timestep: float = PHYSICS_TIMESTEP,
  decimation: int = DECIMATION,
  solver: str = "newton",
  solver_iterations: int = 10,
  spin_rate_weight: float = 60.0,
  torque_weight: float = -12.0,
  friction_scale: float = 1.0,
  grasp_file: str | None = None,
  rate_mode: str = "step",
  wrist_pitch_range: tuple[float, float] | None = None,
  object_tilt_range: tuple[float, float] = (0.0, 0.17453),
  object_spin_range: tuple[float, float] = (-3.14159, 3.14159),
  object_pos_noise: float = 0.002,
  joint_pos_noise: float = 0.06,
  encoder_bias_range: float = 0.03,
  object_friction_range: tuple[float, float] = (0.6, 1.4),
  object_friction_op: str = "scale",
  robot_friction_range: tuple[float, float] = (0.7, 1.3),
  hand_coupling: str = "equality",
  with_priv_info: bool = False,
  critic_history_length: int | None = None,
  hand_stiffness_scale: float = 1.0,
  hand_force_scale: float = 1.0,
  effort_limit_range: tuple[float, float] | None = None,
  kp_range: tuple[float, float] = (0.75, 1.5),
  kd_range: tuple[float, float] = (0.5, 2.0),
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
  hand_pose_weight: float = -0.5,
  work_weight: float = 0.0,
) -> ManagerBasedRlEnvCfg:
  """Create a Gaia20 cylinder (圆柱) spin task about ``spin_axis``.

  The cylinder is a d=60 mm / h=60 mm, 60 g printed hollow shell
  (``cylinder_cfg``, entity ``object``, body ``object``, collision geom
  ``cylinder`` at ``priority=1``). Its symmetry axis is its LOCAL Z, so
  ``axis_frame="object"`` and ``"+Z"`` command a ROLL about the cylinder's own
  axis — no curvature to resist it, unlike a cube/dodecahedron face. The
  non-HORA baseline uses the ``"equality"`` joint_3->joint_4 linkage, mirroring
  the cube/dodecahedron/strawberry.

  **Same knob surface as the cube/dodecahedron/strawberry/ball builders.** Every
  reward weight / DR range / delay / stiffness knob is forwarded to
  ``make_tip_spin_env_cfg``, so the cylinder runs the exact same HORA recipe
  (``spin_object`` axis + the shared ``spin_hora_extra_kwargs``). The DEFAULTS
  here stay at the shared neutral values (the HORA chain turns the recipe terms
  on through its own kwargs).

  **The default grasp comes from ``cache/cylinder_initial_state.npy``** (the npy
  ``pose_editor``'s C key saves) — same convention as ball/cube/dodecahedron/
  strawberry. A missing npy raises; ``grasp_file=<path>`` overrides the default.
  """
  kwargs = {}
  if history_length is not None:
    kwargs["history_length"] = history_length
  if wrist_pitch_range is None:
    # Conservative +/-10 deg until a cylinder-specific safe span is measured.
    wrist_pitch_range = (-0.17453, 0.17453)
  kwargs["wrist_pitch_range"] = wrist_pitch_range
  # gen_grasp cache auto-resolve: gated by use_grasp_cache (spin_hora_config's
  # SPIN_USE_GRASP_CACHE flows here via the HORA chain) and never in play mode.
  if grasp_cache_file is None and use_grasp_cache and not play:
    _grasp_cache = grasp_cache_npy("cylinder")
    if _grasp_cache is not None:
      grasp_cache_file = str(_grasp_cache)
  kwargs["grasp_cache_file"] = grasp_cache_file

  cfg = make_tip_spin_env_cfg(
    play=play,
    num_envs=num_envs,
    actuated_joint_names=GAIA20_ACTUATED_JOINT_NAMES,
    tip_site_names=GAIA20_TIP_SITE_NAMES,
    tip_body_names=GAIA20_TIP_BODY_NAMES,
    tip_collision_geoms=GAIA20_TIP_COLLISION_GEOMS,
    proximal_object_contact_bodies=GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES,
    distal_object_contact_bodies=GAIA20_DISTAL_OBJECT_CONTACT_BODIES,
    finger_collision_geoms=GAIA20_FINGER_COLLISION_GEOMS,
    palm_subtree_body=GAIA20_PALM_SUBTREE_BODY,
    palm_body_names=GAIA20_PALM_BODY_NAMES,
    robot_friction_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    contact_params_palm_thumb_geoms=GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS,
    contact_params_finger_geoms=GAIA20_CONTACT_PARAMS_FINGER_GEOMS,
    dr_param_geoms=GAIA20_ROBOT_CONTACT_GEOMS,
    cage_escape_bodies=GAIA20_CAGE_ESCAPE_BODIES,
    object_body="object",
    object_collision_geom="cylinder",
    reset_joint_position_range=GAIA20_RESET_JOINT_POSITION_RANGE,
    action_scale=action_scale,
    ema_alpha=ema_alpha,
    max_target_delta=max_target_delta,
    spin_direction=spin_direction,
    object_local_axis=spin_axis,
    axis_frame=axis_frame,
    spin_speed_end=spin_speed_end,
    overspeed_slope=overspeed_slope,
    align_gate_weight=align_gate_weight,
    lift_gate_weight=lift_gate_weight,
    lift_gate_clear_z=lift_gate_clear_z,
    physics_timestep=physics_timestep,
    decimation=decimation,
    solver=solver,
    solver_iterations=solver_iterations,
    spin_rate_weight=spin_rate_weight,
    torque_weight=torque_weight,
    rate_mode=rate_mode,
    object_tilt_range=object_tilt_range,
    object_spin_range=object_spin_range,
    object_pos_noise=object_pos_noise,
    joint_pos_noise=joint_pos_noise,
    encoder_bias_range=encoder_bias_range,
    object_friction_range=object_friction_range,
    object_friction_op=object_friction_op,
    robot_friction_range=robot_friction_range,
    effort_limit_range=effort_limit_range,
    kp_range=kp_range,
    kd_range=kd_range,
    with_priv_info=with_priv_info,
    critic_history_length=critic_history_length,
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
    hand_pose_weight=hand_pose_weight,
    work_weight=work_weight,
    **kwargs,
  )

  # The DEFAULT start grasp comes from the pose_editor npy (the file its C key
  # saves), not from hard-coded constants — the ball/cube/dodecahedron convention.
  # A missing npy raises.
  if grasp_file is None:
    grasp_file = str(_DEFAULT_CYLINDER_GRASP_NPY)
    if not Path(grasp_file).is_file():
      raise FileNotFoundError(
        f"{_DEFAULT_CYLINDER_GRASP_NPY} is gone; save the cylinder's "
        "start grasp from pose_editor with C (--object cylinder), or pass "
        "grasp_file=<path> explicitly"
      )
  from stella_reorientation.assets.objects.inhand_object.cylinder_grasp_io import (
    load_cylinder_grasp_file,
  )

  grasp = load_cylinder_grasp_file(grasp_file)

  mass_kg = grasp["mass_kg"]
  size_scale = grasp["size_scale"]
  cfg.scene.entities = {
    "robot": get_gaia20_hand_cfg(
      coupling=hand_coupling,
      stiffness_scale=hand_stiffness_scale,
      force_scale=hand_force_scale,
    ),
    "object": get_cylinder_cfg(
      mass_kg=mass_kg,
      size_scale=size_scale,
      friction_scale=friction_scale,
    ),
  }
  # The coupled reset event derives the hand->object carry transform from exactly
  # these two states, so they must be set together. ``load_cylinder_grasp_file``
  # never returns None (it either parses the npy or raises), so no guard.
  cfg.scene.entities["robot"].init_state = grasp["robot_init_state"]
  cfg.scene.entities["object"].init_state = grasp["object_init_state"]

  cfg.viewer.body_name = GAIA20_PALM_SUBTREE_BODY
  return cfg


def gaia20_cylinder_tip_z_env_cfg(**kwargs) -> ManagerBasedRlEnvCfg:
  """The spin-about-+Z cylinder task (object frame), mirroring the cube +Z.

  Named entry point so runs land under their own experiment directory and the
  axis cannot be overridden by accident. Consistent with
  ``gaia20_cube_tip_z_env_cfg`` / ``gaia20_dodecahedron_tip_z_env_cfg`` /
  ``gaia20_strawberry_tip_z_env_cfg``.
  """
  if "spin_axis" in kwargs:
    raise TypeError(
      "gaia20_cylinder_tip_z_env_cfg is the +Z task by definition; use "
      "gaia20_cylinder_tip_spin_env_cfg(spin_axis=...) for another axis"
    )
  if "axis_frame" in kwargs:
    raise TypeError(
      "gaia20_cylinder_tip_z_env_cfg is the object-frame +Z task by "
      "definition; use gaia20_cylinder_tip_spin_env_cfg(axis_frame=...) to "
      "pick the frame"
    )
  return gaia20_cylinder_tip_spin_env_cfg(spin_axis="+Z", **kwargs)
