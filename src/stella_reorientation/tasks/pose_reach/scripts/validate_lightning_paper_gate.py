# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Qualify imported Lightning grasps with the current basic 2-second gate.

This command intentionally answers a narrow question:

1. Can the candidate be loaded into the current GaiaPro hammer PoseReach scene?
2. Is the handle at least 60 degrees away from the palm normal?
3. Is the initial maximum hand collision penetration at most 1 mm?
4. Does it survive 2 seconds of gravity and position control?
5. Is there no real ``cage_drop`` and is the object still touching the hand?

Long-horizon retention, disturbance robustness, force closure, contact counts,
drift, and angular velocity are recorded as diagnostics only. They do not reject
a candidate here. The output is a ``qualified`` cache for the current project
contract, not a claim of long-horizon or real-robot robustness.

Criterion 2 is a *shape* prior, not a stability one, and it is worth being plain
about what it does and does not buy. Measured over the 8092-candidate pool it
rejects 2889 rows and costs the qualified set 75 of 258, but among the rows that
qualify its angle is uncorrelated with this gate's own recorded velocities
(Spearman 0.078 against max angular speed, 0.009 against max linear speed) -- so
it does not predict which grasps tumble, and it would not have caught the rows
that do. What it rules out is the "handle pointing straight out of the palm"
family, which the 2 s gate was already rejecting on its own at 5-7x the rate of
the rest of the pool (0.57 % qualified at 0-10 degrees off the normal against
4.19 % at 70-80). Stating it here turns an accident of the physics into a
declared criterion.

This is the step that writes the training cache, and the only step that writes a
manifest. The two files go out together: the ``.npy`` beside ``--passed-cache``
and the ``.json`` next to it. Everything downstream keys on that pair -- see
``config/gaiapro_hand/env_cfgs.cache_provenance_settings``, which is what flips
the training path into validated mode once the manifest exists.

Two deliberate differences from the upstream prism version of this script:

* **Nothing is applied after the fact.** stella has no ``apply_modifications``
  post-load hook, so ``cache_validation`` is honoured while the env cfg is being
  assembled; the mode passed here takes effect immediately and the screening
  payload needs no hook to be read.
* **The gate drives candidates with the reset reference on.** Upstream left the
  reference at ``default_joint_pos`` and flipped it only for training, which made
  this gate a reachability filter: a row further from the default posture than
  one ``action_scale`` is uncommandable, so exactly the diverse grasps the
  lightning search exists to find would be rejected here, for a reason that says
  nothing about whether the grasp holds. What the gate should ask is "does this
  grasp survive when the hand is told to hold it", and that question is about the
  row -- so the reference moves to the row, the same way training will.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import stella_reorientation.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse
from scipy.spatial.transform import Rotation
from stella_reorientation.assets.objects.inhand_object.npy_grasp_io import (
  grasp_row_width,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.hammer_lightning_constants import (
  LIGHTNING_HAMMER_AXIS_IDX,
  LIGHTNING_HAMMER_FAMILY,
  LIGHTNING_HAMMER_HAND_Y_DEG,
  LIGHTNING_HAMMER_MASS_KG,
  LIGHTNING_HAMMER_MIN_HANDLE_PERPENDICULARITY_DEG,
  LIGHTNING_HAMMER_MIN_STABLE_HOLD_S,
  LIGHTNING_HAMMER_MIN_TIP_CONTACT_FRAC,
  LIGHTNING_HAMMER_MIN_TIP_CONTACTS,
  LIGHTNING_HAMMER_QUALIFICATION_EVIDENCE_ID,
  LIGHTNING_HAMMER_SIZE_SCALE,
  handle_perpendicularity_deg,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  TRAINED_FAMILY,
  family_of,
)
from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  active_collision_radius,
  read_active_root_ang_vel_w,
  read_active_root_lin_vel_w,
  read_active_root_pos_w,
)
from stella_reorientation.tasks.pose_reach.mdp.event_impl.grasp_cache import (
  cache_manifest_expectations,
)
from stella_reorientation.tasks.pose_reach.mdp.goal_sampling import (
  GOAL_BOX_MAX_M,
  GOAL_BOX_MIN_M,
  PROJECTION_LEGAL,
  PROJECTION_MOVED,
  get_goal_workspace,
  invalidate_goal_workspace,
  project_into_workspace,
)
from stella_reorientation.tasks.pose_reach.mdp.metrics import (
  fingertip_contact_count,
  grasp_quality,
  palm_contact_force,
)
from stella_reorientation.tasks.pose_reach.scripts import validate_lightning_import

_PROJECT_ROOT = Path(__file__).resolve().parents[5]
_JOINT_COUNT = 21
_ROW_WIDTH = grasp_row_width(_JOINT_COUNT)
_FAMILY_NAME = LIGHTNING_HAMMER_FAMILY
_QUALIFICATION_EVIDENCE_ID = LIGHTNING_HAMMER_QUALIFICATION_EVIDENCE_ID
_MIN_QUALIFICATION_HOLD_S = LIGHTNING_HAMMER_MIN_STABLE_HOLD_S


@dataclass(frozen=True)
class PaperGateConfig:
  input: Path
  output: Path = Path(".tmp/lightning-paper-gate.json")
  passed_cache: Path | None = None
  count: int | None = None
  steps: int | None = None
  max_initial_penetration_mm: float = 1.0
  min_handle_perpendicularity_deg: float = LIGHTNING_HAMMER_MIN_HANDLE_PERPENDICULARITY_DEG
  require_goal_box: bool = True
  min_tip_contacts: int = LIGHTNING_HAMMER_MIN_TIP_CONTACTS
  min_tip_contact_frac: float = LIGHTNING_HAMMER_MIN_TIP_CONTACT_FRAC
  wrist_pitch_range: tuple[float, float] = (0.0, 0.0)
  device: str | None = None
  seed: int = 0


def _repo_path(path: Path) -> Path:
  return path if path.is_absolute() else _PROJECT_ROOT / path


def _base_frame_poses(arrays: dict[str, np.ndarray]) -> np.ndarray:
  """Object poses in the hand base frame, built from the arrays the cache stores.

  The 32-column cache's ``[21:24]``/``[24:28]`` columns hold the *world* pose, and
  ``reset_grasp_from_cache`` reproduces it against a hand root carrying the row's
  wrist angle. So the frame an orientation criterion has to read is
  ``inv(world_from_hand_base) @ pose``: that is the pair the reset actually
  writes into the sim, and measuring anything else would let the criterion and
  the cache disagree. The npz happens to also carry ``source_object_pose`` --
  upstream's own copy of this same pose -- which is useful for cross-checking and
  wrong to screen on, because it is the one form the cache never contains.
  """
  world_from_base = np.asarray(arrays["world_from_hand_base"], dtype=np.float64)
  poses = np.tile(np.eye(4, dtype=np.float64), (len(arrays["q_rad"]), 1, 1))
  poses[:, :3, 3] = np.asarray(arrays["object_pos_m"], dtype=np.float64)
  # scipy takes xyzw; the npz stores wxyz, as the whole repo does.
  poses[:, :3, :3] = Rotation.from_quat(
    np.asarray(arrays["object_quat_wxyz"], dtype=np.float64)[:, [1, 2, 3, 0]]
  ).as_matrix()
  return np.einsum("ij,njk->nik", np.linalg.inv(world_from_base), poses)


def _device(requested: str | None) -> str:
  return requested or ("cuda:0" if torch.cuda.is_available() else "cpu")


def _cache_row(
  q_rad: np.ndarray, object_pos_m: np.ndarray, object_quat_wxyz: np.ndarray
) -> np.ndarray:
  """One row of the 32-column cache, in the layout the resets read.

  The four trailing constants are not part of a search result and come from
  ``hammer_lightning_constants``; ``axis_idx`` is a tip_spin column that survived
  into the shared layout and is unused by pose_reach.
  """
  row = np.zeros(_ROW_WIDTH, dtype=np.float32)
  row[:_JOINT_COUNT] = q_rad
  row[_JOINT_COUNT : _JOINT_COUNT + 3] = object_pos_m
  row[_JOINT_COUNT + 3 : _JOINT_COUNT + 7] = object_quat_wxyz
  row[_JOINT_COUNT + 7] = LIGHTNING_HAMMER_HAND_Y_DEG
  row[_JOINT_COUNT + 8] = LIGHTNING_HAMMER_SIZE_SCALE
  row[_JOINT_COUNT + 9] = LIGHTNING_HAMMER_MASS_KG
  row[_JOINT_COUNT + 10] = LIGHTNING_HAMMER_AXIS_IDX
  return row


def _has_hand_contact(env: ManagerBasedRlEnv) -> bool:
  """Whether the hand is touching the object right now.

  Three readings, any of which counts: the contact sensor's slot table, the
  fingertip contact count metric, and the palm force. The question this answers
  ("is it still in the hand") is coarse on purpose -- a candidate that has left
  the hand drops to zero on all three.
  """
  sensor = env.scene["grasp_wrench_contact"]
  found = getattr(sensor.data, "found", None)
  if found is not None and bool(torch.any(found[0] > 0).item()):
    return True
  return float(fingertip_contact_count(env)[0].item()) > 0.0 or float(
    palm_contact_force(env)[0].item()
  ) > 1e-7


def _palm_frame_object_origin(env: ManagerBasedRlEnv) -> torch.Tensor:
  """``(num_envs, 3)`` object origin in the palm frame.

  The palm frame is the same one the goal box is expressed in, so this is the
  single derivation the box screen and the workspace screen both read --
  ``project_into_workspace`` takes a palm-frame point, and re-deriving it a
  second way for the box would be a second thing to keep in sync.
  """
  command = env.command_manager.get_term("pose_reach_command")
  robot = env.scene["robot"]
  palm_ids, _ = robot.find_bodies(command.cfg.palm_body_pattern)
  palm_pose = robot.data.body_link_pose_w[:, int(palm_ids[0])]
  return quat_apply_inverse(
    palm_pose[:, 3:7], read_active_root_pos_w(env) - palm_pose[:, :3]
  )


def _inside_goal_box(env: ManagerBasedRlEnv) -> bool:
  """Whether the object's origin sits inside the task's goal box.

  A purely positional screen, and a *stricter* one than
  :func:`_start_is_repairable` rather than a cheaper spelling of it: the repair
  pulls an out-of-box anchor back in, so a candidate can be repairable and
  still sit outside. Measured over the 172 mm pool, the two disagree in both
  directions -- 963 of the 967 in-box candidates are repairable (4 are not),
  and 4273 of the 10145 out-of-box ones are, so the box keeps 8.7 % of the pool
  where the workspace screen keeps 47.1 %.

  Worth being explicit about what this buys, because it is not "a better
  grasp": nothing in the training path requires box membership, and every
  out-of-box candidate that passes the workspace screen is usable -- its goals
  are simply drawn from a repaired anchor. Requiring membership trades those
  rows for a guarantee that no goal in the batch needed repairing.
  """
  pos = _palm_frame_object_origin(env)[0]
  box_min = torch.as_tensor(GOAL_BOX_MIN_M, device=pos.device, dtype=pos.dtype)
  box_max = torch.as_tensor(GOAL_BOX_MAX_M, device=pos.device, dtype=pos.dtype)
  return bool(((pos >= box_min) & (pos <= box_max)).all().item())


def _start_is_repairable(env: ManagerBasedRlEnv) -> bool:
  """Whether the task's own repair can turn this row into a legal goal.

  The collector's fourth acceptance condition, which this gate did not have.
  A goal is drawn as an *offset from where the object already is*, so an anchor
  the repair cannot fix cannot be escaped by redrawing -- the draw budget moves
  the offset, not the origin. ``project_into_workspace`` returns an unrepairable
  point **bitwise**, so such a row reaches training intact and every goal drawn
  from it inherits the violation.

  The cap is left at its default on purpose: ``radius + base_margin`` is exactly
  what ``InHandPoseReachCommandCfg.max_goal_projection_m = None`` resolves to, so
  the verdict means "training can use this pose" rather than "this pose is legal"
  -- the same substitution the collector made when it stopped demanding box
  membership outright.

  Measured consequence of *not* having this: with the 312-row lightning cache
  **20.3 %** of goals landed outside the goal box (median overshoot 56 mm), all
  of it real rather than float noise, and ``anchor_projection_cap_blocked_frac``
  in training read the same 0.18. The collector's cache reads 0.8 %, and all of
  that 0.8 % is 4e-11 m of float error.
  """
  command = env.command_manager.get_term("pose_reach_command")
  # Rebuilt per candidate: the collector rotates env 0 through a different row
  # every episode, which moves env 0's thumb, and the thumb is half the base
  # soup. Same reason ``_snapshot_candidate`` invalidates there.
  invalidate_goal_workspace(env)
  workspace = get_goal_workspace(
    env,
    base_body_patterns=command.cfg.base_body_patterns,
    palm_body_pattern=command.cfg.palm_body_pattern,
  )
  pos_palm = _palm_frame_object_origin(env)
  _, verdict = project_into_workspace(
    pos_palm, active_collision_radius(env), workspace
  )
  reachable = (verdict == PROJECTION_LEGAL) | (verdict == PROJECTION_MOVED)
  return bool(reachable[0].item())


def _mean(values: list[float]) -> float:
  return float(sum(values) / len(values)) if values else float("nan")


def _hold_fraction(tip_values: list[float], min_tips: int) -> float:
  """Fraction of the hold in which at least ``min_tips`` fingertips were touching.

  The per-step reading, not the mean: ``tip_contact_mean >= 1`` is also satisfied
  by a grasp that has two fingertips on for half the hold and none for the other
  half, which is a different object -- it is one that slipped out and back. This
  mirrors the collector's second condition
  (``COLLECTOR_MIN_TIP_CONTACTS`` / ``COLLECTOR_TIP_CONTACT_FRAC``), so a row this
  gate passes is a row the collector would have passed.
  """
  if not tip_values:
    return 0.0
  return sum(1 for value in tip_values if value + 1e-9 >= min_tips) / len(tip_values)


def _write_passed_cache(
  path: Path,
  rows: list[np.ndarray],
  *,
  hold_duration_s: float,
  max_initial_penetration_mm: float,
  min_handle_perpendicularity_deg: float,
  min_tip_contacts: int,
  min_tip_contact_frac: float,
) -> None:
  """Write the cache and the manifest that binds it to the asset.

  The asset-side fields come from
  :func:`...mdp.event_impl.grasp_cache.cache_manifest_expectations`, the same
  call the training path validates against -- if the writer kept its own copy,
  the first symptom of a disagreement would be the gate's own output refusing to
  load.
  """
  path.parent.mkdir(parents=True, exist_ok=True)
  payload = np.asarray(rows, dtype=np.float32)
  if payload.ndim != 2 or payload.shape[0] < 1 or payload.shape[1] != _ROW_WIDTH:
    raise ValueError(f"qualified {_FAMILY_NAME} cache has unexpected shape {payload.shape}")
  np.save(path, payload, allow_pickle=False)
  expectations = cache_manifest_expectations(family_of(TRAINED_FAMILY))
  metadata = {
    "schema_version": 1,
    "family_name": _FAMILY_NAME,
    "asset_key": _FAMILY_NAME,
    "collision_mesh_sha256": expectations["collision_mesh_sha256"],
    "joint_count": _JOINT_COUNT,
    "row_width": _ROW_WIDTH,
    "row_count": int(payload.shape[0]),
    "payload_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "size_scale": expectations["size_scale"],
    "mass_kg": expectations["mass_kg"],
    "qualification_status": "qualified",
    "qualification_evidence_id": _QUALIFICATION_EVIDENCE_ID,
    "qualified_row_count": int(payload.shape[0]),
    "min_stable_hold_s": float(hold_duration_s),
    "max_initial_penetration_m": float(max_initial_penetration_mm) / 1000.0,
    "min_handle_perpendicularity_deg": float(min_handle_perpendicularity_deg),
    "min_tip_contacts": int(min_tip_contacts),
    "min_tip_contact_frac": float(min_tip_contact_frac),
  }
  path.with_suffix(path.suffix + ".json").write_text(
    json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
  )


def run(cfg: PaperGateConfig) -> int:
  input_path = _repo_path(cfg.input).resolve(strict=True)
  output_path = _repo_path(cfg.output)
  arrays = validate_lightning_import.load_imported_arrays(input_path)
  total = int(arrays["q_rad"].shape[0])
  count = total if cfg.count is None else min(total, int(cfg.count))
  if count < 1:
    raise ValueError("count must select at least one candidate")
  if cfg.max_initial_penetration_mm < 0.0:
    raise ValueError("max_initial_penetration_mm must be nonnegative")
  if not 0.0 <= cfg.min_handle_perpendicularity_deg <= 90.0:
    raise ValueError("min_handle_perpendicularity_deg must lie within [0, 90]")
  if cfg.min_tip_contacts < 1:
    raise ValueError("min_tip_contacts must be at least 1")
  if not 0.0 <= cfg.min_tip_contact_frac <= 1.0:
    raise ValueError("min_tip_contact_frac must lie within [0, 1]")
  # Static, and per-candidate, so it is computed once for the whole pool rather
  # than inside the loop: no model, no env, no torch.
  handle_angles = handle_perpendicularity_deg(_base_frame_poses(arrays))

  device = _device(cfg.device)
  static_model = validate_lightning_import.build_model()
  first_row = _cache_row(
    arrays["q_rad"][0], arrays["object_pos_m"][0], arrays["object_quat_wxyz"][0]
  )
  output_path.parent.mkdir(parents=True, exist_ok=True)

  results: list[dict[str, Any]] = []
  passed_rows: list[np.ndarray] = []
  with tempfile.TemporaryDirectory(prefix="pose-reach-paper-gate-") as tmp:
    cache_path = Path(tmp) / "screening_rows.npy"
    np.save(cache_path, first_row[None], allow_pickle=False)
    env_cfg = gaiapro_hand_pose_reach_env_cfg(
      play=True,
      num_envs=1,
      grasp_cache_file=str(cache_path),
      cache_validation="paper_screened",
      # The row can sit anywhere the hand can reach, so the reference has to be
      # the row. Derived from the manifest's presence everywhere else; named
      # here because the screening payload has no manifest to derive it from.
      action_reset_reference=True,
    )
    env_cfg.scene.num_envs = 1
    env_cfg.auto_reset = False
    env_cfg.seed = cfg.seed
    env_cfg.events["reset_grasp_from_cache"].params["wrist_pitch_range"] = tuple(
      cfg.wrist_pitch_range
    )
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    try:
      env.reset()
      state = getattr(env, "_grasp_cache_state", None)
      if state is None:
        raise RuntimeError("screening cache state was not initialized after reset")
      term = env.action_manager.get_term("joint_pos")
      control_steps = int(cfg.steps or round(_MIN_QUALIFICATION_HOLD_S / float(env.step_dt)))
      if control_steps < 1:
        raise ValueError("steps must be positive")
      hold_duration_s = control_steps * float(env.step_dt)
      if hold_duration_s + 1e-9 < _MIN_QUALIFICATION_HOLD_S:
        raise ValueError(
          f"steps must cover at least {_MIN_QUALIFICATION_HOLD_S} seconds for "
          f"{_FAMILY_NAME} qualification"
        )
      print(
        f"[lightning-paper-gate] candidates={count}/{total} device={device} "
        f"steps={control_steps} control_dt={env.step_dt:.4f}s "
        f"penetration<={cfg.max_initial_penetration_mm:.3f}mm "
        f"handle>={cfg.min_handle_perpendicularity_deg:.1f}deg-off-palm-normal "
        f"tips>={cfg.min_tip_contacts} for >={cfg.min_tip_contact_frac:.2f} of hold"
      )

      for index in range(count):
        static = validate_lightning_import.measure_candidate(
          static_model, arrays, index
        )
        initial = {
          "max_initial_penetration_m": float(
            max(
              static["max_hand_object_penetration_m"],
              static["max_hand_hand_penetration_m"],
            )
          ),
          "hand_object_penetration_m": float(static["max_hand_object_penetration_m"]),
          "hand_hand_penetration_m": float(static["max_hand_hand_penetration_m"]),
          "joint_limits_valid": bool(static["joint_limits"]["valid"]),
          "initial_contact_count": int(static["hand_object_contact_count"]),
          "initial_contacting_fingers": static["contacting_fingers"],
        }
        handle_angle_deg = float(handle_angles[index])
        result: dict[str, Any] = {
          "candidate": index,
          "source_index": int(arrays.get("source_index", np.arange(total))[index]),
          "initial": initial,
          # Recorded for every candidate, not only the passing ones: it is the
          # number the threshold is compared against, so a reader can re-screen
          # the pool at a different angle without re-running the gate.
          "handle_angle_deg": handle_angle_deg,
          "classification": "load_error",
          "steps_observed": 0,
        }
        if not initial["joint_limits_valid"]:
          result["classification"] = "load_error"
          result["failure_reason"] = "joint_limit_error"
          results.append(result)
          continue
        # Cheapest screen, and the only one that never touches the env: it is a
        # property of the pose alone. Sits before penetration so a row that fails
        # both is reported against the criterion that would have to change first.
        if handle_angle_deg + 1e-9 < cfg.min_handle_perpendicularity_deg:
          result["classification"] = "handle_not_perpendicular"
          result["failure_reason"] = "handle_too_parallel_to_palm_normal"
          results.append(result)
          continue
        if (
          initial["max_initial_penetration_m"]
          > cfg.max_initial_penetration_mm / 1000.0
        ):
          result["classification"] = "initial_penetration"
          result["failure_reason"] = "initial_penetration"
          results.append(result)
          continue

        try:
          state.rows = torch.as_tensor(
            _cache_row(
              arrays["q_rad"][index],
              arrays["object_pos_m"][index],
              arrays["object_quat_wxyz"][index],
            )[None],
            device=env.device,
            dtype=torch.float32,
          )
          env.reset()
          # Positional, so it needs no workspace rebuild -- and it sits before
          # the workspace screen so a row that fails both is reported against
          # the criterion that would have to change first.
          if cfg.require_goal_box and not _inside_goal_box(env):
            result["classification"] = "outside_goal_box"
            result["failure_reason"] = "object_origin_outside_goal_box"
            results.append(result)
            print(
              f"[lightning-paper-gate] candidate={index} "
              "outside_goal_box steps=0"
            )
            continue
          if not _start_is_repairable(env):
            result["classification"] = "unrepairable_anchor"
            result["failure_reason"] = "anchor_not_repairable"
            results.append(result)
            print(
              f"[lightning-paper-gate] candidate={index} "
              "unrepairable_anchor steps=0"
            )
            continue
          q_cmd = torch.as_tensor(
            arrays.get("q_cmd_rad", arrays["q_rad"])[index][None],
            device=env.device,
            dtype=torch.float32,
          )
          action = term.command_to_action(q_cmd)
          tip_values: list[float] = []
          palm_values: list[float] = []
          quality_values: list[float] = []
          linear_values: list[float] = []
          angular_values: list[float] = []
          cage_drop = False
          timeout = False
          final_contact = _has_hand_contact(env)
          for step in range(control_steps):
            _, _, terminated, truncated, _ = env.step(action)
            tip_values.append(float(fingertip_contact_count(env)[0].item()))
            palm_values.append(float(palm_contact_force(env)[0].item()))
            quality_values.append(float(grasp_quality(env)[0].item()))
            linear_values.append(float(read_active_root_lin_vel_w(env)[0].norm().item()))
            angular_values.append(
              float(read_active_root_ang_vel_w(env)[0].norm().item())
            )
            final_contact = _has_hand_contact(env)
            if bool(env.reset_terminated[0].item()):
              cage_drop = True
              result["drop_step"] = step + 1
              break
            if bool(env.reset_time_outs[0].item()):
              timeout = True
              break
            if bool(terminated[0].item()) or bool(truncated[0].item()):
              break

          result.update(
            {
              "steps_observed": len(tip_values),
              "cage_drop": cage_drop,
              "timeout": timeout,
              "final_hand_contact": final_contact,
              "tip_contact_mean": _mean(tip_values),
              "tip_contact_frac": _hold_fraction(tip_values, cfg.min_tip_contacts),
              "palm_force_mean_N": _mean(palm_values),
              "grasp_quality_mean": _mean(quality_values),
              "max_linear_speed_m_s": max(linear_values, default=float("nan")),
              "max_angular_speed_rad_s": max(angular_values, default=float("nan")),
            }
          )
          if cage_drop:
            result["classification"] = "cage_drop"
            result["failure_reason"] = "cage_drop"
          elif len(tip_values) < control_steps:
            result["classification"] = "runtime_error"
            result["failure_reason"] = "terminated_before_required_hold"
          elif not final_contact:
            result["classification"] = "no_final_contact"
            result["failure_reason"] = "no_final_hand_contact"
          elif result["tip_contact_frac"] + 1e-9 < cfg.min_tip_contact_frac:
            # Last, so a row that also dropped or left the hand is reported
            # against the criterion that would have to change first.
            result["classification"] = "insufficient_tip_contact"
            result["failure_reason"] = (
              f"fewer_than_{cfg.min_tip_contacts}_fingertips_for_"
              f"{cfg.min_tip_contact_frac}_of_hold"
            )
          else:
            result["classification"] = "qualified"
            passed_rows.append(
              _cache_row(
                arrays["q_rad"][index],
                arrays["object_pos_m"][index],
                arrays["object_quat_wxyz"][index],
              )
            )
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not abort the batch
          result["classification"] = "load_error"
          result["failure_reason"] = f"{type(exc).__name__}: {exc}"
        results.append(result)
        print(
          f"[lightning-paper-gate] candidate={index} "
          f"{result['classification']} steps={result['steps_observed']}"
        )
    finally:
      env.close()

  counts: dict[str, int] = {}
  for result in results:
    label = str(result["classification"])
    counts[label] = counts.get(label, 0) + 1
  report = {
    "stage": f"gaiapro_{_FAMILY_NAME}_basic_qualification_gate",
    "qualification_status": "qualified" if passed_rows else "not_qualified",
    "training_cache_eligible": bool(passed_rows),
    "qualification_evidence_id": _QUALIFICATION_EVIDENCE_ID,
    "source_artifact": str(input_path),
    "candidate_count": len(results),
    "counts": counts,
    "criteria": {
      "loads_current_gaiapro_pose_reach": True,
      "max_initial_penetration_mm": float(cfg.max_initial_penetration_mm),
      "minimum_hold_duration_s": _MIN_QUALIFICATION_HOLD_S,
      "hold_duration_s": hold_duration_s,
      "action_reference": "episode_reset_pose",
      "reject_cage_drop": True,
      "require_final_hand_contact": True,
      "require_repairable_anchor": True,
      "require_goal_box_membership": bool(cfg.require_goal_box),
      "min_handle_perpendicularity_deg": float(cfg.min_handle_perpendicularity_deg),
      "min_tip_contacts": int(cfg.min_tip_contacts),
      "min_tip_contact_frac": float(cfg.min_tip_contact_frac),
      "diagnostics_only": [
        "long_horizon_retention",
        "wrist_pitch_variants",
        "external_disturbance",
        "force_closure",
        "drift",
        "angular_velocity",
      ],
    },
    "results": results,
  }
  output_path.write_text(
    json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
  )
  if cfg.passed_cache is not None and passed_rows:
    _write_passed_cache(
      _repo_path(cfg.passed_cache),
      passed_rows,
      hold_duration_s=hold_duration_s,
      max_initial_penetration_mm=cfg.max_initial_penetration_mm,
      min_handle_perpendicularity_deg=cfg.min_handle_perpendicularity_deg,
      min_tip_contacts=cfg.min_tip_contacts,
      min_tip_contact_frac=cfg.min_tip_contact_frac,
    )
  print(f"[lightning-paper-gate] counts={counts}")
  print(f"[lightning-paper-gate] report={output_path}")
  if cfg.passed_cache is not None:
    print(
      f"[lightning-paper-gate] passed_cache={_repo_path(cfg.passed_cache)} "
      f"rows={len(passed_rows)}"
    )
  return 0


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--input", type=Path, required=True)
  parser.add_argument("--output", type=Path, default=Path(".tmp/lightning-paper-gate.json"))
  parser.add_argument("--passed-cache", type=Path, default=None)
  parser.add_argument("--count", type=int, default=None)
  parser.add_argument("--steps", type=int, default=None)
  parser.add_argument("--max-initial-penetration-mm", type=float, default=1.0)
  parser.add_argument(
    "--min-handle-perpendicularity-deg",
    type=float,
    default=LIGHTNING_HAMMER_MIN_HANDLE_PERPENDICULARITY_DEG,
    help=(
      "Minimum angle, degrees, between the hammer's handle and the palm normal "
      "(the hand base frame's x). 90 is a handle lying in the palm plane; 0 is a "
      "handle pointing straight out of the palm face. Lowering this below the "
      "manifest floor will write a cache the training path then refuses to load."
    ),
  )
  parser.add_argument(
    "--wrist-pitch-range",
    type=float,
    nargs=2,
    metavar=("LO", "HI"),
    default=(0.0, 0.0),
    help=(
      "Wrist pitch delta range (rad) the hold is screened in. Default (0, 0) "
      "isolates the grasp: it asks whether the row holds with the wrist exactly "
      "where the row put it. Pass the range the training reset actually samples "
      "(see reset_grasp_from_cache) to certify the rows a policy will really "
      "start from -- a row can hold at (0, 0) and be lost once the wrist turns."
    ),
  )
  parser.add_argument(
    "--require-goal-box",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
      "Require the object's origin to sit inside the task's goal box (the palm-"
      "frame box goals are drawn in). On by default. Stricter than the "
      "workspace screen and independent of it: the repair pulls an out-of-box "
      "anchor back in, so a repairable row can still be out of box (over the "
      "172 mm pool the box keeps 8.7 %% where the workspace screen keeps "
      "47.1 %%). --no-require-goal-box pages the whole repairable set, which is "
      "what a threshold re-derivation wants."
    ),
  )
  parser.add_argument(
    "--min-tip-contacts",
    type=int,
    default=LIGHTNING_HAMMER_MIN_TIP_CONTACTS,
    help=(
      "How many fingertips count as a grasp for the contact screen. The "
      "collector's COLLECTOR_MIN_TIP_CONTACTS is the same 2."
    ),
  )
  parser.add_argument(
    "--min-tip-contact-frac",
    type=float,
    default=LIGHTNING_HAMMER_MIN_TIP_CONTACT_FRAC,
    help=(
      "Fraction of the hold that must carry --min-tip-contacts fingertips. The "
      "collector's COLLECTOR_TIP_CONTACT_FRAC is the same 0.5. Set 0.0 to "
      "disable the screen; without it the gate cannot tell a grasp from an "
      "object lying on the palm, and roughly half of every set it passes is the "
      "latter."
    ),
  )
  parser.add_argument("--device", type=str, default=None)
  parser.add_argument("--seed", type=int, default=0)
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  return run(
    PaperGateConfig(
      input=args.input,
      output=args.output,
      passed_cache=args.passed_cache,
      count=args.count,
      steps=args.steps,
      max_initial_penetration_mm=args.max_initial_penetration_mm,
      require_goal_box=args.require_goal_box,
      min_handle_perpendicularity_deg=args.min_handle_perpendicularity_deg,
      min_tip_contacts=args.min_tip_contacts,
      min_tip_contact_frac=args.min_tip_contact_frac,
      wrist_pitch_range=tuple(args.wrist_pitch_range),
      device=args.device,
      seed=args.seed,
    )
  )


if __name__ == "__main__":
  raise SystemExit(main())
