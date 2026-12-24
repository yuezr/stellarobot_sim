# SPDX-License-Identifier: Apache-2.0
"""Passive, load-driven play in the two proximal axes of each Gaia20 finger.

The motor retains its original armature, servo and angle sensor. A coaxial
unactuated hinge on the same link lets the contact solver move the output
relative to that shaft. No command deadband is applied in this mode.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import partial

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from stella_reorientation.assets.robots.gaiahand20_right.tag_mount import (
  BASE_NAME,
  MESH_POS,
  MOUNT_JOINTS,
  Mount,
)
from stella_reorientation.tasks.reorient.mdp.event_utils import resolve_env_ids

# Relative widths for a sensitivity test, not measured hardware parameters.
FINGER_SCALES = {
  "thumb": 1.0,
  "index": 1.0,
  "middle": 0.75,
  "ring": 0.50,
  "little": 0.25,
}
ROOT_AXES = (1, 2)
PHYSICS_DT = 0.001
ORIGINAL_JOINTS = tuple(
  f"right_{finger}_joint_{i}" for finger in FINGER_SCALES for i in range(1, 5)
)
PLAY_JOINTS = tuple(f"play_{finger}_{i}" for finger in FINGER_SCALES for i in ROOT_AXES)


def gap_widths_deg(max_gap_deg: float) -> dict[str, float]:
  """Full stop-to-stop angular travel, measured at each joint (not at the tip)."""
  if not math.isfinite(max_gap_deg) or max_gap_deg < 0:
    raise ValueError("Maximum gap must be finite and nonnegative")
  return {finger: max_gap_deg * scale for finger, scale in FINGER_SCALES.items()}


def _spec_with_play(
  make_spec: Callable[[], mujoco.MjSpec], max_gap_deg: float, damping: float = 0.0
) -> mujoco.MjSpec:
  if not math.isfinite(damping) or damping < 0:
    raise ValueError("Passive hinge damping must be finite and nonnegative")
  spec = make_spec()
  for finger, width in gap_widths_deg(max_gap_deg).items():
    half = math.radians(width) / 2
    for axis in ROOT_AXES:
      name = f"right_{finger}_joint_{axis}"
      motor = spec.joint(name)
      if (
        motor is None
        or motor.type != mujoco.mjtJoint.mjJNT_HINGE
        or motor.armature <= 0
      ):
        raise ValueError(f"Expected a motor hinge with positive armature at {name}")
      # Keep the new name outside the actuator and joint-reset regexes.
      # MuJoCo's two-hinge backlash model: the link angle is motor + play.
      motor.parent.add_joint(
        name=f"play_{finger}_{axis}",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        pos=motor.pos,
        axis=motor.axis,
        armature=0.0,
        damping=damping,
        stiffness=0.0,
        frictionloss=0.0,
        limited=True,
        range=(-half, half),
        solref_limit=(2 * PHYSICS_DT, 1.0),
        solimp_limit=(0.99, 0.99, 0.001, 0.5, 2.0),
      )
  return spec


def _rotation(quat):
  mat = np.empty(9)
  q = np.array(quat, dtype=np.float64)
  mujoco.mju_quat2Mat(mat, q / np.linalg.norm(q))
  return mat.reshape(3, 3)


def _level_mount(cfg: ManagerBasedRlEnvCfg) -> None:
  """Put the CAD underside at z=0, preserving cube position in the palm."""
  robot, cube = cfg.scene.entities["robot"], cfg.scene.entities["object"]
  old = robot.init_state
  angle = math.radians(-105) / 2
  quat = (math.cos(angle), 0.0, math.sin(angle), 0.0)
  rotation = _rotation(quat)
  pos = np.array([0.0, 0.0, 0.125]) - rotation @ MESH_POS
  offset = _rotation(old.rot).T @ (np.array(cube.init_state.pos) - old.pos)
  robot.init_state = replace(old, pos=tuple(pos), rot=quat)
  cube.init_state = replace(cube.init_state, pos=tuple(pos + rotation @ offset))
  cfg.events["reset_robot_pose"].params["pose_range"] = {}


def configure_passive_play(
  cfg: ManagerBasedRlEnvCfg,
  max_gap_deg: float,
  *,
  mount: Mount | None = None,
  level: bool = False,
  damping: float = 0.0,
) -> None:
  """Add physical play to a fresh configuration, preserving the policy period."""
  gap_widths_deg(max_gap_deg)
  control_dt = cfg.sim.mujoco.timestep * cfg.decimation
  decimation = round(control_dt / PHYSICS_DT)
  if not math.isclose(decimation * PHYSICS_DT, control_dt):
    raise ValueError("Cannot preserve the policy period with this physics step")
  cfg.sim.mujoco.timestep = PHYSICS_DT
  cfg.decimation = decimation
  robot = cfg.scene.entities["robot"]
  if level:
    _level_mount(cfg)
  if max_gap_deg > 0:
    robot.spec_fn = partial(_spec_with_play, robot.spec_fn, max_gap_deg, damping)
  if mount is not None:
    robot.spec_fn = partial(mount.wrap, robot.spec_fn, PHYSICS_DT)
    cfg.viewer.body_name = BASE_NAME
    cfg.viewer.origin_type = cfg.viewer.OriginType.WORLD
    cfg.viewer.distance = 0.60
    cfg.viewer.elevation = -31.0
    cfg.viewer.azimuth = 54.0
    cfg.viewer.lookat = tuple(np.array(robot.init_state.pos) + (0.029, 0.0, 0.0))
    # Keep the training calibration at zero deflection. The virtual tag and
    # goal reference follow the stand, while grasp and drop follow the palm.
    cfg.commands["reorient_command"].palm_body_pattern = BASE_NAME
    for group in ("policy", "critic"):
      for name, term in cfg.observations[group].terms.items():
        if name in (
          "cube_pos_in_tag",
          "cube_ori_error",
          "cube_pos_in_tag_clean",
          "cube_ori_error_clean",
        ):
          term.params["robot_cfg"] = SceneEntityCfg("robot", body_names=(BASE_NAME,))
    cfg.observations["critic"].terms["palm_rot_6d"].params["asset_cfg"] = (
      SceneEntityCfg("robot", body_names=("right_palm_link",))
    )
  if max_gap_deg == 0 and (mount is None or mount.gap_deg == 0):
    return
  # New passive coordinates are physical state only. Select the original 20
  # channels in checkpoint order. qpos_error already uses the 16 actuator IDs.
  critic = cfg.observations["critic"].terms
  terms = (
    cfg.observations["policy"].terms["noisy_joint_angles"],
    critic["joint_angles"],
    critic["true_joint_pos"],
    critic["true_joint_vel"],
    cfg.rewards["hand_pose"],
    cfg.metrics["joint_acceleration_rms"],
    cfg.metrics["joint_vel_rms"],
  )
  for term in terms:
    term.params["asset_cfg"] = SceneEntityCfg(
      "robot", joint_names=ORIGINAL_JOINTS, preserve_order=True
    )
  critic["dr_params"].params["robot_cfg"].joint_names = ORIGINAL_JOINTS


@requires_model_fields("jnt_range")
def randomize_backlash(
  env, env_ids, asset_cfg: SceneEntityCfg, nominal_fraction: float
) -> None:
  """Resample physical stop limits only for the worlds starting an episode.

  Wear scales both stops symmetrically. All fingers share a wear level and
  retain their relative widths. The stand has an independent wear level.
  Zero-width stops approximate rigid coupling within the solver tolerance.
  """
  if not 0 <= nominal_fraction <= 1:
    raise ValueError("nominal_fraction must be between zero and one")
  ids = resolve_env_ids(env, env_ids)
  if not ids.numel():
    return
  robot = env.scene[asset_cfg.name]
  joints = robot.indexing.joint_ids[asset_cfg.joint_ids].long()
  limits = env.sim.model.jnt_range
  if limits.shape[0] != env.num_envs:
    raise RuntimeError("Backlash needs independent joint ranges in each world")
  # Always start with compiled limits, avoiding cumulative shrinkage at reset.
  maximum = env.sim.get_default_field("jnt_range")[joints]
  samples = torch.rand(ids.numel(), 3, device=env.device)
  worn = samples[:, 0:1] >= nominal_fraction
  scales = torch.cat(
    (
      samples[:, 1:2].expand(-1, len(PLAY_JOINTS)),
      samples[:, 2:3].expand(-1, len(MOUNT_JOINTS)),
    ),
    dim=1,
  )
  limits[ids[:, None], joints] = maximum * (scales * worn).unsqueeze(-1)
  if ids.numel() == env.num_envs:
    widths = torch.rad2deg(limits[:, joints, 1] - limits[:, joints, 0])
    print(
      f"[backlash] nominal={(widths[:, 0] == 0).sum().item()}/{env.num_envs}, "
      f"max full travel (deg) by finger and mount: "
      f"{widths.amax(dim=0)[::2].tolist()}",
      flush=True,
    )


def _mean_deflection_deg(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  angles = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  return torch.rad2deg(angles.abs().mean(dim=1))


# Trial joint drag in N m s/rad. No spring or additional command deadband.
PASSIVE_DRAG = 0.00025


def wear_limits(maximum, draws, nominal_fraction, *, fixed_width):
  """Full stroke per axis with unequal distances to the two stops.

  A shared wear component preserves correlations across the hand. Each
  finger and axis can deviate from it, with independent mounting wear.
  The zero pose must always be inside the clearance after reset.
  """
  if not 0 <= nominal_fraction <= 1:
    raise ValueError("Expected a fraction in [0, 1]")
  if maximum.shape != (12, 2) or draws.shape[1] != 29:
    raise ValueError("Expected ten passive axes and two mount axes")
  # 1 nominal draw, 1 shared draw, 5 finger draws, 10 axis draws,
  # 2 mount draws and 10 asymmetric splits.
  fingers = draws[:, 2:7].repeat_interleave(2, dim=1)
  scales = torch.cat(
    (
      0.55 * draws[:, 1:2] + 0.30 * fingers + 0.15 * draws[:, 7:17],
      draws[:, 17:19],
    ),
    dim=1,
  )
  if fixed_width:
    scales = torch.ones_like(scales)
  else:
    scales = scales * (draws[:, :1] >= nominal_fraction)
  half = maximum[:, 1] * scales
  center = torch.zeros_like(half)
  # Keep the specified full travel, splitting it 35:65 to 65:35.
  center[:, :10] = half[:, :10] * (draws[:, 19:] - 0.5) * 0.6
  return torch.stack((center - half, center + half), dim=-1)


@requires_model_fields("jnt_range")
def randomize_wear(
  env, env_ids, asset_cfg: SceneEntityCfg, nominal_fraction: float, fixed_width: bool
) -> None:
  ids = resolve_env_ids(env, env_ids)
  if not ids.numel():
    return
  robot = env.scene[asset_cfg.name]
  joints = robot.indexing.joint_ids[asset_cfg.joint_ids].long()
  limits = env.sim.model.jnt_range
  if limits.shape[0] != env.num_envs:
    raise RuntimeError("Expected per-world stop limits")
  if fixed_width:
    # The same evaluation world keeps its stop bias across resets. Use a
    # private generator so the original grasp and goal RNG streams are intact.
    if not hasattr(env, "_gaia20_wear_draws"):
      generator = torch.Generator(device=env.device).manual_seed(
        int(env.cfg.seed or 0) + 29001
      )
      env._gaia20_wear_draws = torch.rand(
        env.num_envs, 29, generator=generator, device=env.device
      )
    draws = env._gaia20_wear_draws[ids]
  else:
    draws = torch.rand(ids.numel(), 29, device=env.device)
  maximum = env.sim.get_default_field("jnt_range")[joints]
  limits[ids[:, None], joints] = wear_limits(
    maximum, draws, nominal_fraction, fixed_width=fixed_width
  )


def configure_backlash_training(
  cfg: ManagerBasedRlEnvCfg, *, play: bool = False, wear_v2: bool = False
) -> None:
  """Train on a mix of wear levels. Native play uses fixed 4° / 2° gaps."""
  configure_passive_play(
    cfg,
    4.0 if play else 6.0,
    mount=Mount(2.0),
    damping=PASSIVE_DRAG if wear_v2 else 0.0,
  )
  if wear_v2:
    cfg.events["backlash"] = EventTermCfg(
      mode="reset",
      func=randomize_wear,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=PLAY_JOINTS + MOUNT_JOINTS, preserve_order=True
        ),
        "nominal_fraction": 0.0 if play else 0.15,
        "fixed_width": play,
      },
    )
  for name, joints in (
    ("thumb_index_play_deg", PLAY_JOINTS[:4]),
    ("mount_tilt_deg", MOUNT_JOINTS),
  ):
    cfg.metrics[name] = MetricsTermCfg(
      func=_mean_deflection_deg,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=joints)},
    )
  if play:
    return
  # The virtual hinges are neither motor shafts nor encoder channels.
  for name in (
    "robot_dof_damping",
    "robot_dof_armature",
    "robot_dof_frictionloss",
    "encoder_bias",
  ):
    cfg.events[name].params["asset_cfg"] = SceneEntityCfg(
      "robot", joint_names=ORIGINAL_JOINTS, preserve_order=True
    )
  for name in ("robot_link_mass", "robot_link_inertia"):
    cfg.events[name].params["asset_cfg"] = SceneEntityCfg(
      "robot", body_names=(rf"(?!{BASE_NAME}$).*",)
    )
  if wear_v2:
    return
  cfg.events["backlash"] = EventTermCfg(
    mode="reset",
    func=randomize_backlash,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=PLAY_JOINTS + MOUNT_JOINTS, preserve_order=True
      ),
      "nominal_fraction": 0.15,
    },
  )
