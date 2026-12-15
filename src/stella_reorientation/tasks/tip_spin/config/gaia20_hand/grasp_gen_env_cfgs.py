# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Object-agnostic grasp collection env for the Gaia20 hand.

Collects a distribution of stable in-hand grasps around the tuned center grasp
(``cache/<object>_initial_state.npy``, the ``pose_editor`` C key) for ANY object
registered in ``spin_object.SPIN_OBJECTS`` — the one standardized collector
behind ``scripts/gen_grasp.py --object <name>``.

Per request the collector is **not bucketed**: one fixed ``size_scale`` read
from the npy (no per-scale caches), with the object orientation randomized
uniformly over SO(3) by default (a rim-sensitive object such as the cylinder
keeps its nominal carrying attitude instead — ``SpinObjectSpec.uniform_orientation``)
and the hand joints jittered around the center grasp.

The **acceptance test is the 5-condition gate**, scored in the SAME geometry the
policy sees: ① all five tips within ``proximity_threshold`` of the object
centre, ② >= ``min_contact_fingers`` fingertips in contact (reusing the tip_spin
``tip_object_contact`` wiring), ③ object world ``z`` above ``fall_height``,
④ object centre's palm-frame x above ``palm_clear_z`` (the
``palm_distance_penalty`` measure, NOT the old 0.40 m world-ish constant), plus
⑤ the fixed ``hold`` window: the env must ride out ``settle`` + ``hold`` steps
untouched (3 s of forward simulation).
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.envs.mdp.terminations import time_out
from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactSensorCfg, ContactMatch
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig
from mjlab.utils.lab_api.math import quat_apply_inverse

from stella_reorientation.assets.objects.inhand_object.npy_grasp_io import (
    load_npy_grasp_file,
)
from stella_reorientation.assets.objects.inhand_object.spin_object import (
    default_grasp_npy,
    get_spin_object,
)
from stella_reorientation.assets.robots.gaiahand20_right import get_gaia20_hand_cfg
from stella_reorientation.tasks.reorient.mdp.event_utils import resolve_env_ids
from stella_reorientation.tasks.tip_spin.config.gaia20_hand.gaia20_nailong_constants import (
    GAIA20_PALM_SUBTREE_BODY,
    GAIA20_TIP_BODY_NAMES,
)
from stella_reorientation.tasks.tip_spin.tip_spin_constants import (
    DECIMATION,
    PHYSICS_TIMESTEP,
)
from stella_reorientation.tasks.tip_spin import mdp
from stella_reorientation.utils.math import random_quat_uniform

# ═══════════════════════════════════════════════════════════════════
# global collection buffer
# ═══════════════════════════════════════════════════════════════════

_collected_rows: torch.Tensor | None = None
_target_count: int = 0
_output_name: str = "cache/grasps.npy"
_done: bool = False


def _get_buffers():
    return _collected_rows, _target_count, _output_name, _done


def _set_buffers(device, target_count, output_name):
    global _collected_rows, _target_count, _output_name, _done
    _collected_rows = torch.zeros((0, 31), dtype=torch.float32, device=device)
    _target_count = target_count
    _output_name = output_name
    _done = False


# ═══════════════════════════════════════════════════════════════════
# Event: jitter around the tuned center grasp
# ═══════════════════════════════════════════════════════════════════

def _reset_joints_for_grasp(
    env,
    env_ids,
    perturbation_scale: float = 0.20,
    center_joint_pos: list[float] | None = None,
) -> None:
    """Jitter the hand joints around the tuned center GRASP (default pose).

    ``center_joint_pos``, when given, is the 20-angle center in
    ``GAIA20_SIM_JOINT_NAMES_20`` order; otherwise the entity's own default
    (the grasp file's pose) is the center. Perturbation is a fraction of the
    soft joint range, clamped to the limits, same spirit as turnball's
    collector.
    """
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return

    asset = env.scene["robot"]
    soft_limits = asset.data.soft_joint_pos_limits[env_ids]
    lower = soft_limits[:, :, 0]
    upper = soft_limits[:, :, 1]

    full = asset.data.default_joint_pos[env_ids].clone()
    if center_joint_pos is not None:
        c = torch.tensor(
            center_joint_pos, device=env.device, dtype=torch.float32
        )
        full = c.unsqueeze(0).expand(len(env_ids), -1)

    half_range = (upper - lower) / 2.0
    low = torch.clamp(full - perturbation_scale * half_range, min=lower, max=upper)
    high = torch.clamp(full + perturbation_scale * half_range, min=lower, max=upper)
    joint_pos = low + torch.rand_like(low) * (high - low)
    joint_vel = torch.zeros_like(joint_pos)
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def _randomize_object_orientation(env, env_ids, uniform: bool = True) -> None:
    """Randomize the object's orientation uniformly on SO(3); position stays fixed.

    The object centre stays exactly at the tuned grasp position (its ``init_state``
    from ``cache/<object>_initial_state.npy``); only the attitude is sampled
    uniformly so the collection spans the full grasp-angle diversity around that
    grasp. The settle+hold window then decides which of those attitudes actually
    hold.

    ``uniform=False`` (rim-sensitive objects such as the cylinder — see
    ``SpinObjectSpec.uniform_orientation``) skips the reorientation entirely: the
    object keeps the nominal carrying attitude already restored by
    ``reset_scene_to_default``, and only the joint jitter varies. A tumbled
    start would force the object to re-orient through rim-scrape contacts the
    low-friction solver diverges on.
    """
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    if not uniform:
        return
    obj = env.scene["object"]
    # Read the centre from default_root_state, NOT root_link_pos_w: this event
    # runs during reset, before any mj_forward has recomputed xpos, so
    # root_link_pos_w still holds the *pre-reset* pose (the origin on a fresh
    # world) and writing that back would teleport the ball to the floor. The
    # freejoint qpos is absolute (default_root_state + env_origins), matching
    # what reset_scene_to_default just wrote.
    pos = obj.data.default_root_state[env_ids, :3].clone() + env.scene.env_origins[env_ids]
    quat = random_quat_uniform(len(env_ids), env.device)
    obj.write_root_link_pose_to_sim(
        torch.cat([pos, quat], dim=-1), env_ids=env_ids
    )


# ═══════════════════════════════════════════════════════════════════
# Event: save grasps that survived the whole hold window
# ═══════════════════════════════════════════════════════════════════

def _save_stable_grasp(env, env_ids, hand_y_deg: float, size_scale: float,
                       mass_kg: float, axis_idx: int) -> None:
    """Persist every env that held the full hold window (episode finished) to the buffer.

    Row layout matches ``pose_editor``'s C key so every row is directly loadable
    by ``load_ball_grasp_file``: [0:20] joint angles (GAIA20_SIM_JOINT_NAMES_20
    order), [20:23] object pos, [23:27] object quat wxyz, [27] hand_y_deg,
    [28] size_scale, [29] mass_kg, [30] axis_idx.
    """
    global _collected_rows, _done
    if _done:
        return
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    success = env_ids[
        env.episode_length_buf[env_ids] >= env.max_episode_length - 1
    ]
    if success.numel() == 0:
        return
    robot = env.scene["robot"]
    obj = env.scene["object"]
    # joint_pos: (K, 20) in XML order == GAIA20_SIM_JOINT_NAMES_20 order
    joint_pos = robot.data.joint_pos[success]
    quat = obj.data.root_link_quat_w[success]
    # LOCAL env-origin-relative position, matching the center npy [20:23]
    # semantics (pose_editor C key -> object_init_state is LOCAL). Storing world
    # here would bake each collector env's grid origin into its rows and teleport
    # the object on reset -- consume as LOCAL, write as LOCAL.
    pos = obj.data.root_link_pos_w[success] - env.scene.env_origins[success]
    k = success.numel()
    row = torch.cat(
        [
            joint_pos,
            pos,
            quat,
            torch.full(
                (k, 1), float(hand_y_deg), device=env.device, dtype=torch.float32
            ),
            torch.full(
                (k, 1), float(size_scale), device=env.device, dtype=torch.float32
            ),
            torch.full(
                (k, 1), float(mass_kg), device=env.device, dtype=torch.float32
            ),
            torch.full(
                (k, 1), float(axis_idx), device=env.device, dtype=torch.float32
            ),
        ],
        dim=-1,
    )
    _collected_rows = (
        torch.cat([_collected_rows, row], dim=0)
        if _collected_rows is not None
        else row
    )
    count = _collected_rows.shape[0]
    if count >= _target_count:
        os.makedirs(os.path.dirname(_output_name) or ".", exist_ok=True)
        np.save(_output_name, _collected_rows.cpu().numpy())
        _done = True
        print(f"\n[grasp_gen] Saved {count} grasps to {_output_name}")


# ═══════════════════════════════════════════════════════════════════
# Termination: the 5-condition grip-validity gate
# ═══════════════════════════════════════════════════════════════════

def _grasp_failure(
    env,
    proximity_threshold: float = 0.13,
    min_contact_fingers: int = 2,
    fall_height: float = 0.10,
    palm_clear_z: float = 0.075,
    settle_steps: int = 5,
) -> torch.Tensor:
    """Return ``True`` for envs whose grip broke any of the 5 conditions.

    The first ``settle_steps`` steps relax a looser threshold (the ball is still
    seating); after that every step must satisfy all four geometric/sensor gates
    or the env is flagged dead.

    ① each of the 5 fingertips (link_4) within ``proximity_threshold`` of the
      ball centre (max over tips, so *all* five must be close).
    ② at least ``min_contact_fingers`` fingertips touch the ball, via the same
      ``tip_object_contact`` sensor the policy reads.
    ③ the ball centre must stay above ``fall_height`` in the WORLD frame.
    ④ ball centre palm-frame x above ``palm_clear_z`` -- the *identical* palm
       normal (+X) vector the ``palm_distance_penalty`` reward computes.
    ⑤ the hold: the termination DOES NOT fire during the window; survival
      through the whole episode (settle+hold) is the acceptance.
    """
    robot = env.scene["robot"]
    obj = env.scene["object"]
    ep_len = env.episode_length_buf
    is_settling = ep_len < settle_steps

    # ① 5 link_4 tip bodies to ball centre
    tip_ids = robot.find_bodies(GAIA20_TIP_BODY_NAMES)[0]  # link_4 bodies
    tip_pos = robot.data.body_link_pos_w[:, tip_ids]  # (N,5,3)
    ball_pos = obj.data.root_link_pos_w  # (N,3)
    dists = torch.norm(tip_pos - ball_pos.unsqueeze(1), dim=-1)  # (N,5)
    max_tip_dist = dists.max(dim=-1).values
    cond1 = max_tip_dist < proximity_threshold

    # ② contact: same "tip_object_contact" sensor the reward stack reads.
    sensor = env.scene["tip_object_contact"]
    if sensor.data.found is None:
        found = torch.zeros(env.num_envs, device=env.device)
    else:
        found = (sensor.data.found > 0).float().sum(dim=-1)
    cond2 = found >= float(min_contact_fingers)

    # ③ world z
    cond3 = ball_pos[:, 2] > fall_height

    # ④ palm-frame x: the same body_link_pose_w measure ``palm_distance_penalty``
    #    uses (palm normal +X = quat_apply_inverse of the ball centre delta).
    palm_ids, _ = robot.find_bodies((".*_palm_link",))
    palm_pose = robot.data.body_link_pose_w[:, palm_ids[0]]  # (N,7) xyz+wxyz
    palm_pos = palm_pose[:, :3]
    palm_quat = palm_pose[:, 3:7]
    x_in_palm = quat_apply_inverse(palm_quat, ball_pos - palm_pos)[:, 0]
    cond4 = x_in_palm > palm_clear_z

    cond_settle = max_tip_dist < 0.15
    all_stable = torch.where(
        is_settling, cond_settle, cond1 & cond2 & cond3 & cond4
    )
    return ~all_stable


# ═══════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════

def gaia20_grasp_gen_env_cfg(
    object_name: str,
    num_envs: int = 8192,
    settle_steps: int = 5,
    hold_steps: int = 60,
    proximity_threshold: float = 0.13,
    min_contact_fingers: int = 2,
    fall_height: float = 0.10,
    palm_clear_z: float = 0.075,
    joint_perturbation_scale: float = 0.15,
    hand_coupling: str = "equality",
) -> ManagerBasedRlEnvCfg:
    """Object-agnostic grasp-collection environment (5-condition gate)."""
    spec = get_spin_object(object_name)
    grasp = load_npy_grasp_file(
        default_grasp_npy(object_name), robot_root_pos=spec.robot_root_pos
    )
    hand_y_deg = grasp["hand_y_deg"]
    size_scale = grasp["size_scale"]
    mass_kg = grasp["mass_kg"]
    axis_idx = grasp["axis_idx"]

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            num_envs=num_envs,
            env_spacing=0.75,
            extent=0.8,
            sensors=(
                ContactSensorCfg(
                    name="tip_object_contact",
                    primary=ContactMatch("geom", ".*_link_4_col", "robot"),
                    secondary=ContactMatch("geom", object_name, "object"),
                    fields=("found",),
                    reduce="mindist",
                    num_slots=1,
                ),
                ContactSensorCfg(
                    name="palm_object_found",
                    primary=ContactMatch(
                        "body", ".*_palm_link", "robot"
                    ),
                    secondary=ContactMatch("body", "object", "object"),
                    fields=("found",),
                    reduce="mindist",
                    num_slots=1,
                ),
                ContactSensorCfg(
                    name="distal_finger_object_found",
                    primary=ContactMatch(
                        "body", ".*_link_[34]", "robot"
                    ),
                    secondary=ContactMatch("body", "object", "object"),
                    fields=("found",),
                    reduce="mindist",
                    num_slots=1,
                ),
            ),
        ),
        observations={},
        actions={
            # zero action command -> target = default joints; the hand rides the
            # mid-nominal posture during the hold window (same action class the
            # tip-spin policy trains under).
            "joint_pos": mdp.JointPositionOffsetEMAActionCfg(
                entity_name="robot",
                actuator_names=(".*",),
                action_scale=0.70,
                ema_alpha=0.5,
            ),
        },
        commands={},
        events={
            "reset_scene_to_default": EventTermCfg(
                func=reset_scene_to_default, mode="reset"
            ),
            "jitter_joints_for_grasp": EventTermCfg(
                func=_reset_joints_for_grasp,
                mode="reset",
                params={
                    "perturbation_scale": joint_perturbation_scale,
                },
            ),
            "randomize_object_orientation": EventTermCfg(
                func=_randomize_object_orientation,
                mode="reset",
                params={"uniform": spec.uniform_orientation},
            ),
            "save_stable_grip": EventTermCfg(
                func=_save_stable_grasp,
                mode="reset",
                params={
                    "hand_y_deg": hand_y_deg,
                    "size_scale": size_scale,
                    "mass_kg": mass_kg,
                    "axis_idx": axis_idx,
                },
            ),
        },
        terminations={
            "grasp_failure": TerminationTermCfg(
                func=_grasp_failure,
                params={
                    "proximity_threshold": proximity_threshold,
                    "min_contact_fingers": min_contact_fingers,
                    "fall_height": fall_height,
                    "palm_clear_z": palm_clear_z,
                    "settle_steps": settle_steps,
                },
            ),
            "time_out": TerminationTermCfg(func=time_out, time_out=True),
        },
        rewards={},
        curriculum={},
        metrics={},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name=GAIA20_PALM_SUBTREE_BODY,
            distance=0.4,
            elevation=-18.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            # contact-heavy setting lifted from the tip-spin task (convex-hull
            # ball vs box); a mis-sized nconmax lets grasp contacts desync.
            nconmax=512,
            njmax=4000,
            mujoco=MujocoCfg(
                timestep=PHYSICS_TIMESTEP,
                iterations=10,
                ls_iterations=20,
            ),
        ),
        decimation=DECIMATION,
        # settle + 3s hold, at decimation*PHYSICS_TIMESTEP per control step
        episode_length_s=(settle_steps + hold_steps) * DECIMATION * PHYSICS_TIMESTEP,
    )

    # attach entities + init states from the loaded grasp file
    robot_cfg = get_gaia20_hand_cfg(coupling=hand_coupling)
    object_cfg = spec.factory(
        mass_kg=mass_kg,
        size_scale=size_scale,
    )
    robot_cfg.init_state = grasp["robot_init_state"]
    object_cfg.init_state = grasp["object_init_state"]
    cfg.scene.entities = {"robot": robot_cfg, "object": object_cfg}

    return cfg