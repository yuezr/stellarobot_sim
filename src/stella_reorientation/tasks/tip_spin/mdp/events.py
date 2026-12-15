# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Reset events for the tip-spin task.

The important one is :func:`reset_hand_and_object_coupled`, which replaces BOTH
of reorient's ``reset_robot_pose`` and ``reset_object_pose``. Registering either
of those alongside it would silently overwrite this event's work.

Why a single coupled event instead of two independent ones: the wrist is
randomized (pitch -60deg +/- 10deg) and the object must travel *with* it, or the
carefully calibrated grasp is destroyed on every reset. Reorient gets away with
two events because its cube is respawned with a uniformly random orientation
anyway — there is no grasp to preserve.

The object pose is computed **analytically** from the sampled hand quaternion.
It cannot be read back from the simulation: ``ManagerBasedRlEnv._reset_idx`` runs
``sim.reset`` -> ``scene.reset`` -> reset events with no ``sim.forward()`` in
between, so ``body_link_pose_w`` still holds pre-reset values while these events
execute.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_from_angle_axis,
  quat_from_euler_xyz,
  quat_mul,
  sample_uniform,
)


from stella_reorientation.tasks.reorient.mdp.event_utils import resolve_env_ids
from stella_reorientation.tasks.tip_spin.mdp.spin_axis import (
  carried_object_pose,
  hand_to_object_offsets,
  resolve_local_axis,
  spin_about_local_axis,
  target_axis_in_object_frame,
)
from stella_reorientation.tasks.tip_spin.mdp.spin_state import (
  get_tip_spin_state,
  reset_tip_spin_state,
)

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")


@dataclass(slots=True)
class GraspCacheState:
  """A loaded ``gen_grasp`` (N, 31) cache, attached to the env once (lazy)."""

  rows: torch.Tensor
  """(N, 31) float32 grasp rows on the env device — same layout as the pose_editor
  C-key npy: [0:20] q20, [20:23] object pos (local, env-origin-relative),
  [23:27] object quat (wxyz), then hand_y_deg / size_scale / mass_kg / axis_idx."""


def get_grasp_cache_state(env, cache_file: str) -> GraspCacheState:
  """Return (lazily creating) the grasp cache state attached to ``env``.

  The (N, 31) array is loaded from disk once and moved to the env device; the
  first reset pays the IO, later resets just index into the resident tensor.
  Mirrors ``get_tip_spin_state`` in ``mdp/spin_state.py``.
  """
  state = getattr(env, "_grasp_cache_state", None)
  if state is None:
    rows = torch.from_numpy(np.load(cache_file).astype(np.float32)).to(env.device)
    state = GraspCacheState(rows=rows)
    env._grasp_cache_state = state
  return state


def reset_hand_and_object_coupled(
  env,
  env_ids,
  pitch_range: tuple[float, float] = (-0.17453, 0.17453),
  spin_range: tuple[float, float] = (-math.pi, math.pi),
  tilt_range: tuple[float, float] = (0.0, 0.17453),
  pos_noise: float = 0.005,
  spin_local_axis: str | tuple[float, float, float] | None = None,
  axis_frame: str = "object",
  grasp_cache_file: str | None = None,
  robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
) -> None:
  """Randomize the wrist pitch and carry the object rigidly along with it.

  Args:
    env_ids: environments to reset.
    pitch_range: wrist pitch delta about the world/body Y axis, radians. Applied
      as a body-frame right-multiply; since Y-rotations commute this is exactly
      ``R_y(nominal + delta)``. Default +/- 10deg per the task's DR spec.
    spin_range: rotation about the object's OWN spin axis (``spin_local_axis``).
      The task is symmetric in this angle (the object is asked to spin about that
      very axis), so randomizing it is free data diversity. Set to
      ``(0.0, 0.0)`` to disable.

      This MUST use the same axis as the reward. Spinning about +Z while the task
      rewards rotation about +X is not a symmetry at all -- it points the target
      axis somewhere new on every reset and silently redefines the task.
    tilt_range: magnitude range (radians) of a small tip about a random axis
      perpendicular to the spin axis, applied in the WORLD frame. Default is
      0 to 10 deg. Unlike ``spin_range`` this is NOT a symmetry of the task: it
      moves the object's axis away from the target, so it becomes a genuine
      disturbance the policy must recover from. Applying it in the world frame,
      perpendicular to the CURRENT world spin axis, is what keeps the target axis
      fixed -- a body-frame tilt would rotate the axis itself.
    spin_local_axis: which axis the task spins about, as a label (``"+Z"``,
      ``"+X"``, ...) or a vector, in the frame selected by ``axis_frame``.
      Defaults to +Z.
    axis_frame: ``"object"`` = the object's own body axis (the historical
      behaviour); ``"palm"`` = the hand-root/palm frame's own axis directly --
      the ball commands palm +Z, which for a sphere is the physical rotation
      axis instead of an arbitrary body axis. Under ``"palm"`` both the free
      spin (step 3) and the tilt (step 4) are re-expressed about the object-body
      marker aligned with the palm axis at the carrying pose (see
      :func:`target_axis_in_object_frame`), so they remain exact symmetries of
      the reward's measurement rather than disturbances.
    pos_noise: uniform +/- box noise on the object position, metres. Keep small,
      a blind policy relies on the object position being near its nominal grasp pose
      -- the effective radius of that prior.
  """
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return

  n = env_ids.numel()
  robot = env.scene[robot_cfg.name]
  obj = env.scene[object_cfg.name]

  # Nominal grasp, straight from the two entities' configured init states. Re-derived
  # per call (a few quat ops) so there is no cache to invalidate and no hardcoded
  # constant to drift out of sync with the asset configs.
  hand_default = robot.data.default_root_state[env_ids]
  object_default = obj.data.default_root_state[env_ids]
  p_hand0, q_hand0 = hand_default[:, 0:3], hand_default[:, 3:7]
  q_obj0_default = object_default[:, 3:7]

  # Base grasp: the configured default pose, OR — when a gen_grasp cache is
  # active — a per-env row sampled from it (an already-validated, settled grasp).
  # The cache varies q20 and the object attitude (uniform SO(3)); hand root
  # y-angle, size and mass are the center constants, so the hand base stays
  # default and only the object base + joints come from the sampled row.
  if grasp_cache_file is not None:
    rows = get_grasp_cache_state(env, grasp_cache_file).rows
    idx = torch.randint(0, rows.shape[0], (n,), device=env.device)
    row = rows[idx]
    # The cache stores the object's LOCAL, env-origin-relative position — the
    # same frame as the center npy's [20:23] and ``default_root_state`` — so it
    # feeds ``hand_to_object_offsets`` directly alongside ``p_hand0``. Do NOT
    # add/subtract env_origins here: the collector already wrote the row in the
    # local frame (see ``_save_stable_grasp``).
    p_obj0 = row[:, 20:23]
    q_obj0 = row[:, 23:27]
    # Joints: write the sampled q20 now. ``reset_robot_joints`` is NOT registered
    # when a cache is active (build_tip_spin_events drops it), so nothing
    # overwrites these.
    robot.write_joint_state_to_sim(
      row[:, :20], torch.zeros_like(row[:, :20]), env_ids=env_ids
    )
  else:
    p_obj0 = object_default[:, 0:3]
    q_obj0 = object_default[:, 3:7]

  r_in_hand, q_in_hand = hand_to_object_offsets(p_hand0, q_hand0, p_obj0, q_obj0)

  # --- 1) hand: body-frame pitch delta ---
  zeros = torch.zeros(n, device=env.device)
  delta_pitch = sample_uniform(
    float(pitch_range[0]), float(pitch_range[1]), (n,), device=env.device
  )
  q_hand = quat_mul(q_hand0, quat_from_euler_xyz(zeros, delta_pitch, zeros))
  p_hand = p_hand0 + env.scene.env_origins[env_ids]

  # --- 2) object: rigidly carried by the (new) hand pose ---
  p_obj, q_obj = carried_object_pose(p_hand, q_hand, r_in_hand, q_in_hand)

  # --- 3) free rotation about the spin axis (task symmetry) ---
  if axis_frame not in ("object", "palm"):
    raise ValueError(f"axis_frame must be 'object' or 'palm', got {axis_frame!r}")
  axis_local = resolve_local_axis(spin_local_axis)
  axis_local_t = torch.tensor(axis_local, device=env.device, dtype=q_obj.dtype)
  if axis_frame == "palm":
    # Re-express the commanded axis (palm-frame) as the object-body MARKER that
    # aligns with it at the carrying pose. The marker is a frame-invariant of the
    # carried pose -- it does not move when the wrist pitch or the object's own
    # spin changes -- so this needs just the default states, and it is exactly
    # the marker SpinRateReward caches (the two must agree or the reset and the
    # reward are not symmetries of the same axis).
    axis_local_t = target_axis_in_object_frame(
      q_hand0, q_obj0_default, axis_local_t.expand(n, 3)
    )
  if spin_range[1] > spin_range[0]:
    psi = sample_uniform(
      float(spin_range[0]), float(spin_range[1]), (n,), device=env.device
    )
    q_obj = spin_about_local_axis(q_obj, psi, axis_local_t.expand(n, 3))

  # --- 4) small tip about a random world axis perpendicular to the spin axis ---
  # LEFT-multiplied, i.e. a world-frame rotation, so the target spin axis is
  # unaffected and this reads as a disturbance rather than a new task.
  #
  # The perpendicular is built against the object's CURRENT world spin axis, not
  # against world +Z. Those coincide only for the old v1/v2 grasps (object at
  # identity, axis +Z); for the shipped v4 grasp the axis is already tilted, and
  # for a +X or +Y task it is nowhere near world up. Using world +Z there would
  # put part of the "perpendicular" tilt ALONG the spin axis, i.e. quietly add a
  # random spin offset on top of step 3 instead of tilting.
  if tilt_range[1] > 0.0:
    axis_w = quat_apply(q_obj, axis_local_t.expand(n, 3))
    axis_w = axis_w / axis_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    lateral = torch.randn((n, 3), device=env.device)
    lateral = lateral - (lateral * axis_w).sum(-1, keepdim=True) * axis_w
    lateral = lateral / lateral.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    delta = sample_uniform(
      float(tilt_range[0]), float(tilt_range[1]), (n,), device=env.device
    )
    q_obj = quat_mul(quat_from_angle_axis(delta, lateral), q_obj)

  if pos_noise > 0.0:
    p_obj = p_obj + (torch.rand(n, 3, device=env.device) * 2.0 - 1.0) * float(pos_noise)

  # The hand is fixed-base, so mjlab auto-wrapped it in a mocap body; its pose is
  # driven through mocap_pos/mocap_quat rather than a freejoint.
  robot.write_mocap_pose_to_sim(torch.cat([p_hand, q_hand], dim=-1), env_ids=env_ids)
  obj.write_root_link_pose_to_sim(torch.cat([p_obj, q_obj], dim=-1), env_ids=env_ids)
  obj.write_root_link_velocity_to_sim(
    torch.zeros((n, 6), device=env.device), env_ids=env_ids
  )


def reset_spin_state(env, env_ids) -> None:
  """Invalidate the spin finite-difference cache and episode accumulators.

  Must run AFTER :func:`reset_hand_and_object_coupled` (dict insertion order) —
  though in practice it only clears counters, so the ordering requirement is soft.
  Without it, the first post-reset step would difference the new orientation
  against the previous episode's final orientation and report an enormous bogus
  spin rate.
  """
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return
  reset_tip_spin_state(get_tip_spin_state(env), env_ids)

