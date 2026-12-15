# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Sweep the nailong grasp across the wrist DR range, all angles in ONE scene.

Phase-1 validation for the ``gaia20_nailong_tip_z`` spin task. It answers one
question before any RL code is trusted:

    Under the planned domain randomization (hand pitch -60deg +/- 10deg, object
    rigidly carried so the grasp is preserved), does the saved calibrated grasp
    still hold the nailong for ~10 s **from the training reset state**?

That qualifier is the whole point. ``calibrate_grasp.py`` records its grasp via a
settle protocol -- open the fingers, place the object, close with
``overclose=0.25`` under **zero gravity**, then switch gravity on. The RL env does
none of that: it writes the joint pose, drops the object at the stored pose, and
gravity is live from step 0 (the action term merely holds ``default_joint_pos``
for ``warmup_time_s=0.4`` s). So the stored pose -- documented as the *settled*
pose -- may interpenetrate or leave a gap at t=0. This script reproduces the env's
reset exactly and measures what happens.

It builds N (hand + object) pairs into a single ``MjSpec`` spaced along +X, so
``--view`` shows every angle simulating side by side in one window with real
physics. The object placement calls
:func:`stella_reorientation.tasks.tip_spin.mdp.spin_axis.carried_object_pose` --
the same function the training reset event uses -- so this script doubles as an
integration test of that math.

Reads nothing but assets; writes nothing but stdout and an optional ``--json-out``.

Examples:
  # 21 envs (-70..-50 deg, 1 deg step), headless, table + PASS/FAIL per angle
  pixi run python scripts/tools/validate_tip_spin_grasp.py

  # watch them all at once
  pixi run python scripts/tools/validate_tip_spin_grasp.py --view

  # coarse + noisy: 5 angles x 8 random init jitters, is the grasp robust?
  pixi run python scripts/tools/validate_tip_spin_grasp.py \
      --angle-step 5 --pos-noise 0.005 --repeats 8

  # A/B the calibration protocol: does a zero-g caging warmup rescue it?
  pixi run python scripts/tools/validate_tip_spin_grasp.py --grip-warmup-s 0.15
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import torch

# calibrate_grasp lives in this directory; reuse its verified constants and the
# mimic-joint polynomial rather than re-deriving them.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibrate_grasp as cg  # noqa: E402
from stella_reorientation.assets.robots.gaiahand20_right.gaiahand20_right_cfg import (  # noqa: E402
  _get_spec as _get_hand_spec,
)
from stella_reorientation.assets.robots.gaiahand20_right.gaiahand20_right_cfg import (  # noqa: E402
  _resolve_gaia20_hand_xml,
)
from stella_reorientation.tasks.tip_spin.mdp.spin_axis import (  # noqa: E402
  carried_object_pose,
  hand_to_object_offsets,
  object_axis_in_hand_root,
)

_FINGERS = ("thumb", "index", "middle", "ring", "little")
_HAND_ROOT_POS = (0.0, 0.0, 0.5)
_GRAVITY = (0.0, 0.0, -9.81)
# Nominal wrist pitch of the saved grasp; the sweep is centred here.
_NOMINAL_Y_DEG = cg.USER_SEED["hand_y_deg"]


# --------------------------------------------------------------------------- #
# Scene assembly: N hand+object pairs in one model
# --------------------------------------------------------------------------- #
@dataclass
class SweepEnv:
  """Per-instance index bundle into the shared model."""

  index: int
  y_angle_deg: float
  hand_pos: np.ndarray  # world position of this instance's hand root
  joint_qpos_adr: np.ndarray  # (20,) qpos address per GAIA20_SIM_JOINT_NAMES_20
  act_ids: np.ndarray  # (16,) actuator ids, GAIA20_ACTION_JOINT_NAMES_16 order
  obj_qpos_adr: int  # freejoint qpos start (pos_xyz, quat_wxyz)
  obj_qvel_adr: int
  obj_geom_id: int
  link4_geom_ids: dict[str, int]
  # Filled during the run.
  pos0: np.ndarray | None = None
  quat0: np.ndarray | None = None
  axis_w: np.ndarray | None = None  # target spin axis in world for this instance
  hold_s: float = 0.0
  dropped_at: float = -1.0
  max_axis_tilt_deg: float = 0.0
  contact_hist: list[int] = field(default_factory=list)


@dataclass
class SweepScene:
  model: mujoco.MjModel
  data: mujoco.MjData
  envs: list[SweepEnv]
  raw_lower: np.ndarray  # (20,) joint limits, GAIA20_SIM_JOINT_NAMES_20 order
  raw_upper: np.ndarray


def _strip_visual(obj_spec: mujoco.MjSpec, object_name: str) -> None:
  """Drop the visual mesh from an object spec (in-memory only).

  Prefixed meshes are NOT deduplicated on attach, so 21 copies of the visual
  mesh would put millions of triangles in the render scene. The collision hull
  is what the physics uses; the visual is only cosmetic.

  ``object_name`` selects which visual-mesh naming convention to strip
  (``"nailong_visual"`` vs ``"agility_ball_visual"``).
  """
  visual = f"{object_name}_visual"
  for geom in list(obj_spec.geoms):
    if geom.name == visual:
      obj_spec.delete(geom)
  for mesh in list(obj_spec.meshes):
    if mesh.name == visual:
      obj_spec.delete(mesh)


def build_sweep_scene(
  angles_deg: list[float],
  mass_kg: float,
  sim_dt: float,
  spacing: float,
  with_visual: bool,
  object_name: str = "nailong",
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
  coupling: str = "equality",
) -> SweepScene:
  """Compile one model holding a hand+object per requested wrist angle.

  ``object_name`` selects the in-hand object from the shared registry
  (default ``"nailong"``); pass ``"agility_ball"`` for the ball.

  Mirrors ``calibrate_grasp.build_calib_scene``'s attach pattern, but N times
  with distinct prefixes. Each hand is rotated by its own ``R_y(angle)`` via the
  attach frame, exactly as the single-instance tool does, so per-instance
  geometry is identical to the calibration scene.

  ``coupling`` selects the joint_3 -> joint_4 linkage model. It defaults to
  ``"equality"`` so every existing caller is unchanged, and matters here because
  the grasp acceptance test is precisely a statement about the fingers: under a
  tendon linkage joint_4 is contact-driven rather than solved, which changes both
  how hard a finger squeezes and whether it can leave the grasp.
  """
  spec = mujoco.MjSpec()
  spec.option.timestep = sim_dt
  spec.option.gravity = list(_GRAVITY)

  for i, ang in enumerate(angles_deg):
    # A fresh child spec per instance: attaching the same spec object twice is
    # not supported.
    hand_spec = _get_hand_spec(_resolve_gaia20_hand_xml("right", coupling))
    while hand_spec.keys:
      hand_spec.delete(hand_spec.keys[0])
    hand_frame = spec.worldbody.add_frame()
    hand_frame.pos = np.array([i * spacing, 0.0, _HAND_ROOT_POS[2]])
    hand_frame.quat = np.array(cg.rot_y_quat(math.radians(ang)))
    spec.attach(hand_spec, prefix=f"h{i}/", frame=hand_frame)

    obj_spec = cg._resolve_object_cfg(
      object_name, mass_kg, size_scale, sliding_friction, friction_scale
    ).spec_fn()
    while obj_spec.keys:
      obj_spec.delete(obj_spec.keys[0])
    if not with_visual:
      _strip_visual(obj_spec, object_name)
    obj_frame = spec.worldbody.add_frame()
    spec.attach(obj_spec, prefix=f"o{i}/", frame=obj_frame)

    merged = dict(spec.assets) if spec.assets else {}
    for sub in (hand_spec, obj_spec):
      if sub.assets:
        merged.update(sub.assets)
    spec.assets = merged

  # Ground plane far below the grasps: drop detection / visual reference only.
  ground = spec.worldbody.add_geom()
  ground.name = "ground"
  ground.type = mujoco.mjtGeom.mjGEOM_PLANE
  ground.size = [10.0, 10.0, 0.1]
  ground.contype = 1
  ground.conaffinity = 1
  ground.group = 1

  model = spec.compile()
  data = mujoco.MjData(model)

  name_to_20 = {n: k for k, n in enumerate(cg.GAIA20_SIM_JOINT_NAMES_20)}
  del name_to_20  # only needed for the assertion below; kept explicit for clarity

  envs: list[SweepEnv] = []
  for i, ang in enumerate(angles_deg):
    joint_qpos_adr = np.array(
      [model.joint(f"h{i}/{n}").qposadr[0] for n in cg.GAIA20_SIM_JOINT_NAMES_20]
    )
    act_ids = np.array(
      [
        model.actuator(f"h{i}/{n}_actuator").id
        for n in cg.GAIA20_ACTION_JOINT_NAMES_16
      ]
    )
    obj_joint = model.joint(f"o{i}/object_freejoint")
    link4 = {}
    for f in _FINGERS:
      gid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, f"h{i}/right_{f}_link_4_col"
      )
      if gid >= 0:
        link4[f] = int(gid)
    envs.append(
      SweepEnv(
        index=i,
        y_angle_deg=ang,
        hand_pos=np.array([i * spacing, 0.0, _HAND_ROOT_POS[2]]),
        joint_qpos_adr=joint_qpos_adr,
        act_ids=act_ids,
        obj_qpos_adr=int(obj_joint.qposadr[0]),
        obj_qvel_adr=int(obj_joint.dofadr[0]),
        obj_geom_id=int(
          mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"o{i}/{object_name}"
          )
        ),
        link4_geom_ids=link4,
      )
    )

  # Joint limits, aligned to joint-NAME order (ids != qpos addresses because the
  # object freejoints are interleaved between the hands).
  jnt_ids = np.array(
    [model.joint(f"h0/{n}").id for n in cg.GAIA20_SIM_JOINT_NAMES_20]
  )
  raw_lower = model.jnt_range[jnt_ids, 0].copy()
  raw_upper = model.jnt_range[jnt_ids, 1].copy()

  return SweepScene(
    model=model, data=data, envs=envs, raw_lower=raw_lower, raw_upper=raw_upper
  )


# --------------------------------------------------------------------------- #
# Reset: reproduce the training env's reset exactly
# --------------------------------------------------------------------------- #
def _seed_qpos20(raw_lower: np.ndarray, raw_upper: np.ndarray) -> np.ndarray:
  """The saved 16-joint grasp, mimic-filled to 20 and clipped to limits."""
  idx = {n: i for i, n in enumerate(cg.GAIA20_SIM_JOINT_NAMES_20)}
  q = np.zeros(20, dtype=np.float64)
  for name, val in cg.USER_SEED["joint_pos"].items():
    q[idx[name]] = val
  q = cg._gaia20_fill_passive_joints(q)
  return np.clip(q, raw_lower, raw_upper)


def _nominal_carry_offsets() -> tuple[np.ndarray, np.ndarray]:
  """Object pose in the hand root frame, from the saved calibration constants.

  Uses the same decomposition the training reset event applies to
  ``default_root_state``, so both derive the grasp from one source of truth.
  """
  q_h0 = torch.tensor(
    cg.rot_y_quat(math.radians(_NOMINAL_Y_DEG)), dtype=torch.float64
  ).unsqueeze(0)
  p_h0 = torch.tensor(_HAND_ROOT_POS, dtype=torch.float64).unsqueeze(0)
  p_o0 = torch.tensor(cg.USER_SEED["object_pos"], dtype=torch.float64).unsqueeze(0)
  q_o0 = torch.tensor(cg.USER_SEED["object_quat"], dtype=torch.float64).unsqueeze(0)
  r_in_hand, q_in_hand = hand_to_object_offsets(p_h0, q_h0, p_o0, q_o0)
  return r_in_hand, q_in_hand


def _nominal_spin_axis_in_root() -> torch.Tensor:
  """Palm-frame spin axis, ``(1, 3)``. Evaluates to ``(0.86603, 0, 0.5)``."""
  q_h0 = torch.tensor(
    cg.rot_y_quat(math.radians(_NOMINAL_Y_DEG)), dtype=torch.float64
  ).unsqueeze(0)
  q_o0 = torch.tensor(cg.USER_SEED["object_quat"], dtype=torch.float64).unsqueeze(0)
  return object_axis_in_hand_root(q_h0, q_o0)


def reset_env(
  scene: SweepScene,
  env: SweepEnv,
  q20: np.ndarray,
  r_in_hand: torch.Tensor,
  q_in_hand: torch.Tensor,
  pos_noise: float,
  spin_angle_rad: float,
  rng: np.random.Generator,
) -> None:
  """Write one instance's reset state: joints at the seed, object carried.

  This is the training reset in miniature -- same carry math, same optional
  own-Z spin, same position jitter, zero velocity, no zero-gravity caging.
  """
  d = scene.data
  d.qpos[env.joint_qpos_adr] = q20

  q_hand = torch.tensor(
    cg.rot_y_quat(math.radians(env.y_angle_deg)), dtype=torch.float64
  ).unsqueeze(0)
  p_hand = torch.tensor(env.hand_pos, dtype=torch.float64).unsqueeze(0)
  p_obj, q_obj = carried_object_pose(p_hand, q_hand, r_in_hand, q_in_hand)

  if spin_angle_rad != 0.0:
    from stella_reorientation.tasks.tip_spin.mdp.spin_axis import spin_about_local_axis

    q_obj = spin_about_local_axis(
      q_obj, torch.tensor([spin_angle_rad], dtype=torch.float64)
    )

  p = p_obj[0].numpy().copy()
  if pos_noise > 0.0:
    p = p + (rng.random(3) * 2.0 - 1.0) * pos_noise

  a = env.obj_qpos_adr
  d.qpos[a : a + 3] = p
  d.qpos[a + 3 : a + 7] = q_obj[0].numpy()
  v = env.obj_qvel_adr
  d.qvel[v : v + 6] = 0.0


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def _object_pose(scene: SweepScene, env: SweepEnv) -> tuple[np.ndarray, np.ndarray]:
  a = env.obj_qpos_adr
  return (
    scene.data.qpos[a : a + 3].copy(),
    scene.data.qpos[a + 3 : a + 7].copy(),
  )


def _tip_contacts(scene: SweepScene, env: SweepEnv) -> int:
  """Count distinct fingertip (link_4) geoms touching this instance's object."""
  tips = set(env.link4_geom_ids.values())
  touching = set()
  for k in range(scene.data.ncon):
    c = scene.data.contact[k]
    g1, g2 = int(c.geom1), int(c.geom2)
    if g1 == env.obj_geom_id and g2 in tips:
      touching.add(g2)
    elif g2 == env.obj_geom_id and g1 in tips:
      touching.add(g1)
  return len(touching)


def _fingertip_centroid(scene: SweepScene, env: SweepEnv) -> np.ndarray:
  pts = [
    scene.data.geom_xpos[env.link4_geom_ids[f]]
    for f in ("thumb", "index", "middle")
    if f in env.link4_geom_ids
  ]
  return np.mean(pts, axis=0)


@dataclass
class AngleResult:
  y_angle_deg: float
  repeat: int
  hold_s: float
  dropped: bool
  disp_mm: float
  axis_tilt_deg: float
  max_axis_tilt_deg: float
  total_rot_deg: float
  spin_drift_deg: float
  tips_end: int
  tips_mean: float
  blew_up: bool
  # True when the run ended before ``hold_seconds`` (viewer closed / blow-up), so
  # ``hold_s`` is only a LOWER BOUND -- the grasp may well have survived longer.
  truncated: bool = False
  observed_s: float = 0.0

  @property
  def passed(self) -> bool:
    return (
      (not self.blew_up) and (not self.dropped) and self.max_axis_tilt_deg < 30.0
    )

  @property
  def conclusive(self) -> bool:
    """A verdict is only meaningful if it dropped, or we watched long enough."""
    return self.dropped or not self.truncated


def _axis_tilt_deg(object_quat: np.ndarray, axis_w: np.ndarray) -> float:
  """Angle (deg) between the object's own +Z and the target spin axis.

  This -- not the total quaternion error -- is the quantity that matters here.
  Total rotation conflates the object spinning about its own Z (the DESIRED
  motion, and free by task symmetry) with the object tipping over (the failure).
  It is also exactly what the ``axis_align`` reward term will measure.
  """
  from mjlab.utils.lab_api.math import quat_apply

  q = torch.tensor(object_quat, dtype=torch.float64).unsqueeze(0)
  z_local = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).unsqueeze(0)
  obj_z = quat_apply(q, z_local)[0].numpy()
  cos_t = float(np.dot(obj_z, axis_w) / (np.linalg.norm(axis_w) + 1e-12))
  return math.degrees(math.acos(max(-1.0, min(1.0, cos_t))))


def _spin_about_axis_deg(
  quat0: np.ndarray, quat1: np.ndarray, axis_w: np.ndarray
) -> float:
  """Net rotation (deg) of quat0->quat1 projected on a fixed world axis."""
  from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_inv, quat_mul

  q0 = torch.tensor(quat0, dtype=torch.float64).unsqueeze(0)
  q1 = torch.tensor(quat1, dtype=torch.float64).unsqueeze(0)
  aa = axis_angle_from_quat(quat_mul(q1, quat_inv(q0)))[0].numpy()
  return math.degrees(float(np.dot(aa, axis_w / (np.linalg.norm(axis_w) + 1e-12))))


def run_sweep(
  scene: SweepScene,
  hold_seconds: float,
  drop_margin: float,
  escape_radius: float,
  overclose: float,
  grip_warmup_s: float,
  pos_noise: float,
  spin_angles_rad: list[float],
  repeat: int,
  rng: np.random.Generator,
  viewer=None,
  realtime: bool = False,
) -> list[AngleResult]:
  """Reset every instance, hold a fixed grip, and record per-instance outcomes."""
  import time as _time

  model, data = scene.model, scene.data
  mujoco.mj_resetData(model, data)

  q20 = _seed_qpos20(scene.raw_lower, scene.raw_upper)
  r_in_hand, q_in_hand = _nominal_carry_offsets()

  for env, psi in zip(scene.envs, spin_angles_rad, strict=True):
    reset_env(scene, env, q20, r_in_hand, q_in_hand, pos_noise, psi, rng)

  mujoco.mj_forward(model, data)
  axis_in_root = _nominal_spin_axis_in_root()
  for env in scene.envs:
    env.pos0, env.quat0 = _object_pose(scene, env)
    # Palm-fixed spin axis rotated into world by THIS instance's wrist angle --
    # the same construction the reward term will use.
    q_hand = torch.tensor(
      cg.rot_y_quat(math.radians(env.y_angle_deg)), dtype=torch.float64
    ).unsqueeze(0)
    from mjlab.utils.lab_api.math import quat_apply

    env.axis_w = quat_apply(q_hand, axis_in_root)[0].numpy()
    env.hold_s = 0.0
    env.dropped_at = -1.0
    env.max_axis_tilt_deg = 0.0
    env.contact_hist = []

  # Fixed control for the whole run: the seed pose, optionally over-closed the
  # way calibrate_grasp does. overclose=0 (default) is the training-faithful case.
  ctrl16 = q20[
    [
      {n: i for i, n in enumerate(cg.GAIA20_SIM_JOINT_NAMES_20)}[n]
      for n in cg.GAIA20_ACTION_JOINT_NAMES_16
    ]
  ].copy()
  if overclose != 0.0:
    for i, name in enumerate(cg.GAIA20_ACTION_JOINT_NAMES_16):
      if name.endswith("joint_3"):
        ctrl16[i] += overclose
  act_lower = np.array(
    [
      scene.raw_lower[{n: i for i, n in enumerate(cg.GAIA20_SIM_JOINT_NAMES_20)}[n]]
      for n in cg.GAIA20_ACTION_JOINT_NAMES_16
    ]
  )
  act_upper = np.array(
    [
      scene.raw_upper[{n: i for i, n in enumerate(cg.GAIA20_SIM_JOINT_NAMES_20)}[n]]
      for n in cg.GAIA20_ACTION_JOINT_NAMES_16
    ]
  )
  ctrl16 = np.clip(ctrl16, act_lower, act_upper)

  def _write_ctrl() -> None:
    for env in scene.envs:
      data.ctrl[env.act_ids] = ctrl16

  dt = model.opt.timestep

  # Optional zero-gravity caging warmup (reproduces the calibration protocol so
  # the two can be A/B'd). Default 0 -> skipped entirely.
  if grip_warmup_s > 0.0:
    saved_g = model.opt.gravity.copy()
    model.opt.gravity[:] = 0.0
    for _ in range(max(1, int(round(grip_warmup_s / dt)))):
      _write_ctrl()
      mujoco.mj_step(model, data)
    model.opt.gravity[:] = saved_g
    mujoco.mj_forward(model, data)
    for env in scene.envs:
      env.pos0, env.quat0 = _object_pose(scene, env)

  n_steps = max(1, int(round(hold_seconds / dt)))
  blew_up = False
  observed_s = 0.0
  wall0 = _time.perf_counter()
  for step in range(n_steps):
    _write_ctrl()
    mujoco.mj_step(model, data)

    if not np.all(np.isfinite(data.qpos)):
      blew_up = True
      break

    t = (step + 1) * dt
    observed_s = t
    for env in scene.envs:
      pos, quat = _object_pose(scene, env)
      assert env.axis_w is not None
      env.max_axis_tilt_deg = max(
        env.max_axis_tilt_deg, _axis_tilt_deg(quat, env.axis_w)
      )
      env.contact_hist.append(_tip_contacts(scene, env))
      if env.dropped_at < 0.0:
        fell = (env.pos0[2] - pos[2]) > drop_margin
        escaped = (
          float(np.linalg.norm(pos - _fingertip_centroid(scene, env))) > escape_radius
        )
        if fell or escaped:
          env.dropped_at = t
        else:
          env.hold_s = t

    if viewer is not None:
      if not viewer.is_running():
        break
      viewer.sync()
      if realtime:
        lag = wall0 + t - _time.perf_counter()
        if lag > 0:
          _time.sleep(lag)

  results = []
  truncated = blew_up or observed_s < hold_seconds - 1e-9
  for env in scene.envs:
    pos, quat = _object_pose(scene, env)
    assert env.axis_w is not None and env.quat0 is not None and env.pos0 is not None
    dropped = env.dropped_at >= 0.0
    results.append(
      AngleResult(
        y_angle_deg=env.y_angle_deg,
        repeat=repeat,
        hold_s=env.dropped_at if dropped else env.hold_s,
        dropped=dropped,
        disp_mm=float(np.linalg.norm(pos - env.pos0) * 1000.0),
        axis_tilt_deg=_axis_tilt_deg(quat, env.axis_w),
        max_axis_tilt_deg=env.max_axis_tilt_deg,
        total_rot_deg=math.degrees(cg.quat_error_rad(env.quat0, quat)),
        spin_drift_deg=_spin_about_axis_deg(env.quat0, quat, env.axis_w),
        tips_end=env.contact_hist[-1] if env.contact_hist else 0,
        tips_mean=float(np.mean(env.contact_hist)) if env.contact_hist else 0.0,
        blew_up=blew_up,
        truncated=truncated and not dropped,
        observed_s=observed_s,
      )
    )
  return results


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_table(results: list[AngleResult], min_hold: float) -> None:
  print()
  print(
    f"{'angle':>7} {'rep':>4} {'hold_s':>7} {'drop':>5} {'disp_mm':>8} "
    f"{'axtilt':>7} {'maxaxt':>7} {'totrot':>7} {'spin':>8} "
    f"{'tips':>5} {'tipsavg':>8} {'':>6}"
  )
  print("-" * 90)
  for r in results:
    if not r.conclusive:
      verdict = "trunc"
    elif r.passed and r.hold_s >= min_hold:
      verdict = "PASS"
    else:
      verdict = "FAIL"
    hold = f"{r.hold_s:>7.2f}" if r.conclusive else f"{'>' + f'{r.observed_s:.2f}':>7}"
    print(
      f"{r.y_angle_deg:>7.1f} {r.repeat:>4d} {hold} "
      f"{'Y' if r.dropped else '.':>5} {r.disp_mm:>8.1f} "
      f"{r.axis_tilt_deg:>7.1f} {r.max_axis_tilt_deg:>7.1f} "
      f"{r.total_rot_deg:>7.1f} {r.spin_drift_deg:>8.1f} "
      f"{r.tips_end:>5d} {r.tips_mean:>8.2f} {verdict:>6}"
    )
  print()
  print(
    "  axtilt/maxaxt = angle between object +Z and the target spin axis "
    "(the real failure mode)"
  )
  print(
    "  totrot        = total rotation incl. spin about own Z (NOT a failure -- "
    "task symmetry)"
  )
  print(
    "  'trunc' / '>t' = run ended early (viewer closed); hold_s is a LOWER BOUND"
  )
  print(
    "  NOTE: ctrl is held CONSTANT (a do-nothing policy), so these are "
    "worst-case floors --"
  )
  print(
    "        a trained policy can regrip and is expected to hold far longer."
  )


def print_summary(results: list[AngleResult], min_hold: float) -> None:
  conclusive = [r for r in results if r.conclusive]
  ok = [r for r in conclusive if r.passed and r.hold_s >= min_hold]
  bad = [r for r in conclusive if not (r.passed and r.hold_s >= min_hold)]
  holds = np.array([r.hold_s for r in results])
  tilts = np.array([r.max_axis_tilt_deg for r in results])
  n_trunc = len(results) - len(conclusive)
  print()
  print("=" * 90)
  print(
    f"PASS {len(ok)}/{len(conclusive)} conclusive"
    + (f" ({n_trunc} truncated, excluded)" if n_trunc else "")
    + f"   (criterion: hold >= {min_hold}s, max axis-tilt < 30deg)"
  )
  print(
    f"hold_s        min={holds.min():.2f}  median={np.median(holds):.2f}  "
    f"max={holds.max():.2f}"
  )
  print(
    f"max axis-tilt min={tilts.min():.1f}  median={np.median(tilts):.1f}  "
    f"max={tilts.max():.1f}  (deg)"
  )
  if bad:
    angles = sorted({r.y_angle_deg for r in bad})
    print(f"FAILING angles: {', '.join(f'{a:.1f}' for a in angles)}")
    # The usable band matters more than the pass count: it sets the DR range.
    good_angles = sorted({r.y_angle_deg for r in ok})
    if good_angles:
      print(f"usable band   : {min(good_angles):.1f} .. {max(good_angles):.1f} deg")
  print("=" * 90)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--angle-min", type=float, default=_NOMINAL_Y_DEG - 10.0)
  p.add_argument("--angle-max", type=float, default=_NOMINAL_Y_DEG + 10.0)
  p.add_argument("--angle-step", type=float, default=1.0)
  p.add_argument("--object", default="nailong", choices=sorted(cg._OBJECT_FACTORIES))
  p.add_argument("--mass-kg", type=float, default=0.030)
  p.add_argument("--sim-dt", type=float, default=0.005)
  p.add_argument("--hold-seconds", type=float, default=10.0)
  p.add_argument("--min-hold", type=float, default=8.0)
  p.add_argument("--drop-margin", type=float, default=0.05)
  p.add_argument(
    "--escape-radius",
    type=float,
    default=0.10,
    help="object further than this from the thumb/index/middle tip centroid = lost",
  )
  p.add_argument("--spacing", type=float, default=0.35)
  p.add_argument(
    "--overclose",
    type=float,
    default=0.0,
    help="add to every joint_3 target; 0 = training-faithful, 0.25 = calibration protocol",
  )
  p.add_argument(
    "--grip-warmup-s",
    type=float,
    default=0.0,
    help="zero-gravity caging warmup; 0 = training-faithful (gravity live from t=0)",
  )
  p.add_argument("--pos-noise", type=float, default=0.0)
  p.add_argument(
    "--spin-noise",
    action="store_true",
    help="also randomize each object's rotation about its own Z (task symmetry DR)",
  )
  p.add_argument("--repeats", type=int, default=1)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--visual", dest="visual", action="store_true")
  p.add_argument("--no-visual", dest="visual", action="store_false")
  p.set_defaults(visual=False)
  p.add_argument("--view", action="store_true", help="open the native viewer")
  p.add_argument(
    "--realtime",
    action="store_true",
    help="throttle to wall-clock so --view plays at 1x speed",
  )
  p.add_argument(
    "--loop",
    action="store_true",
    help="with --view: keep re-running the sweep until the window is closed",
  )
  p.add_argument("--json-out", type=Path, default=None)
  args = p.parse_args()

  n = int(round((args.angle_max - args.angle_min) / args.angle_step)) + 1
  angles = [args.angle_min + i * args.angle_step for i in range(max(n, 1))]

  print(
    f"[build] {len(angles)} envs, angles {angles[0]:.1f}..{angles[-1]:.1f} deg "
    f"step {args.angle_step:.1f}, mass {args.mass_kg * 1000:.0f} g, "
    f"dt {args.sim_dt}, visual={'on' if args.visual else 'off'}"
  )
  print(
    f"[mode ] overclose={args.overclose} grip_warmup_s={args.grip_warmup_s} "
    f"-> {'CALIBRATION protocol' if (args.overclose or args.grip_warmup_s) else 'TRAINING-faithful reset'}"
  )
  scene = build_sweep_scene(
    angles_deg=angles,
    mass_kg=args.mass_kg,
    sim_dt=args.sim_dt,
    spacing=args.spacing,
    with_visual=args.visual,
    object_name=args.object,
  )
  print(
    f"[build] model: nq={scene.model.nq} nu={scene.model.nu} "
    f"ngeom={scene.model.ngeom} nmesh={scene.model.nmesh}"
  )

  rng = np.random.default_rng(args.seed)
  viewer = None
  if args.view:
    import mujoco.viewer

    viewer = mujoco.viewer.launch_passive(
      scene.model, scene.data, show_left_ui=False, show_right_ui=False
    )
    # Frame the whole row of instances rather than the default origin close-up,
    # and show collision geoms (group 3) since --no-visual strips the pretty mesh.
    span = max(len(angles) - 1, 0) * args.spacing
    viewer.cam.lookat[:] = [span * 0.5, 0.0, _HAND_ROOT_POS[2] + 0.1]
    viewer.cam.distance = max(0.6, span * 0.9 + 0.5)
    viewer.cam.azimuth = 90.0
    viewer.cam.elevation = -12.0
    viewer.opt.geomgroup[3] = 1
    if not args.visual:
      viewer.opt.geomgroup[1] = 1
    viewer.sync()

  all_results: list[AngleResult] = []
  try:
    rep = 0
    while True:
      spin_angles = [
        float(rng.uniform(-math.pi, math.pi)) if args.spin_noise else 0.0
        for _ in scene.envs
      ]
      res = run_sweep(
        scene,
        hold_seconds=args.hold_seconds,
        drop_margin=args.drop_margin,
        escape_radius=args.escape_radius,
        overclose=args.overclose,
        grip_warmup_s=args.grip_warmup_s,
        pos_noise=args.pos_noise,
        spin_angles_rad=spin_angles,
        repeat=rep,
        rng=rng,
        viewer=viewer,
        realtime=args.realtime,
      )
      all_results.extend(res)
      rep += 1
      if viewer is not None and not viewer.is_running():
        break
      # --loop replays indefinitely so the failure can be watched repeatedly;
      # otherwise stop after the requested repeat count.
      if not (args.loop and viewer is not None) and rep >= args.repeats:
        break
      if args.loop and viewer is not None:
        print(f"[loop ] replaying sweep (pass {rep}); close the window to stop")
  finally:
    if viewer is not None:
      viewer.close()

  print_table(all_results, args.min_hold)
  print_summary(all_results, args.min_hold)

  if args.json_out is not None:
    payload = {
      "config": vars(args) | {"json_out": str(args.json_out)},
      "results": [vars(r) for r in all_results],
    }
    args.json_out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"[out  ] wrote {args.json_out}")

  n_pass = sum(1 for r in all_results if r.passed and r.hold_s >= args.min_hold)
  return 0 if n_pass == len(all_results) else 1


if __name__ == "__main__":
  raise SystemExit(main())
