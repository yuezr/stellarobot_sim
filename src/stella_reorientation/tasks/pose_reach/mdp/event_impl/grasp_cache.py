# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Reset pose_reach from the diverse stable-grasp cache G.

``scripts/gen_grasp_pose_reach.py`` collects rows that each survived a 3 s hold
under gravity -- one (hand joints, cube pose) pair per row. This module is the
consumer: :func:`reset_grasp_from_cache` samples one row per env and writes the
three things that together define the initial state.

Why a single event instead of patching the three inherited resets: pose_reach's
``reset_robot_pose`` / ``reset_robot_joints`` / ``reset_object_pose`` are
independent, and the object's is a *uniformly random* reorientation that does not
follow the hand. Between them they produce an initial (joints, cube) pair that was
never validated as a grasp, which is what the cache exists to replace.
``build_pose_reach_events`` pops all three when a cache is active, so nothing
overwrites this event's work -- and this event writes the robot root itself rather
than relying on event ordering.

The object pose is computed **analytically** from the row and the sampled wrist
delta. It cannot be read back from the simulation: ``ManagerBasedRlEnv._reset_idx``
runs ``sim.reset`` -> ``scene.reset`` -> reset events with no ``sim.forward()`` in
between, so ``body_link_pose_w`` still holds pre-reset values while these events
execute.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_conjugate,
  quat_from_euler_xyz,
  quat_mul,
  sample_uniform,
)

from stella_reorientation.assets.objects.inhand_object.npy_grasp_io import (
  grasp_row_slices,
)
from stella_reorientation.assets.robots.Gaiapro_Right.joint_names import (
  GAIA_PRO_SIM_JOINT_NAMES_21,
)
from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  clear_active_root_velocity,
  write_active_root_pose,
)
from stella_reorientation.tasks.pose_reach.mdp.event_utils import resolve_env_ids

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


@dataclass(slots=True)
class GraspCacheState:
  """A loaded ``gen_grasp_pose_reach`` cache, attached to the env once (lazy)."""

  rows: torch.Tensor
  """``(N, n_joints + 11)`` float32 grasp rows on the env device, in the
  ``npy_grasp_io`` layout: ``[0:n]`` joints, then cube pos (LOCAL, relative to the
  env origin), cube quat wxyz, hand_y_deg, size_scale, mass_kg, axis_idx."""

  n_joints: int
  """Joint count the rows were written with -- 21 for GaiaPro."""

  cache_file: str = ""
  """Path this state was loaded from. Recorded so a later call that demands
  validation can tell whether this load already satisfied it."""

  cache_validation: str | None = None
  """The mode this state was loaded under; ``None`` means unvalidated."""


#: Cache validation modes. ``None`` is the historical behaviour: only the row
#: width is checked, and the contents are trusted because a collector inside this
#: repo wrote them. ``"paper_screened"`` and ``"qualified"`` demand a manifest
#: next to the ``.npy`` (see ``validate_qualified_cache``) -- they exist because a
#: cache produced by an **external** search carries no such provenance, and a
#: mis-framed or tampered file would otherwise train silently.
CACHE_VALIDATION_MODES = (None, "paper_screened", "qualified")

_MANIFEST_SCHEMA_VERSION = 1
_MANIFEST_FIELDS = (
  "schema_version",
  "family_name",
  "asset_key",
  "collision_mesh_sha256",
  "joint_count",
  "row_width",
  "row_count",
  "payload_sha256",
  "size_scale",
  "mass_kg",
  "qualification_status",
  "qualification_evidence_id",
  "qualified_row_count",
  "min_stable_hold_s",
  "max_initial_penetration_m",
  "min_handle_perpendicularity_deg",
  "min_tip_contacts",
  "min_tip_contact_frac",
)
#: The thresholds the gate applies, re-checked here. A cache that *claims*
#: weaker ones than the gate actually enforced must not load. Literals rather
#: than imports, so loading a cache does not pull the hammer asset in; the gate
#: takes its copies from ``hammer_lightning_constants``, which is where a change
#: to any of these has to start.
_MIN_STABLE_HOLD_S = 2.0
_MAX_INITIAL_PENETRATION_M = 0.001
_MIN_HANDLE_PERPENDICULARITY_DEG = 60.0
_MIN_TIP_CONTACTS = 2
_MIN_TIP_CONTACT_FRAC = 0.5


def _sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def cache_manifest_expectations(family) -> dict[str, Any]:
  """The manifest fields a cache for ``family`` must agree with.

  Kept here as *the* place that decides what a manifest has to match, so the
  writer (``validate_lightning_paper_gate``) and the reader
  (:func:`validate_qualified_cache`) cannot drift apart -- a disagreement between
  them would show up as "the gate's own output will not load".
  """
  from stella_reorientation.assets.objects.inhand_object import hammer_cfg

  if family.name != "hammer":
    raise ValueError(
      f"no cache manifest contract for family {family.name!r}; the lightning "
      "route is implemented for the hammer. Add its digest/mass/size entry here "
      "rather than letting an unvalidated family load."
    )
  return {
    "family_name": family.name,
    "collision_mesh_sha256": hammer_cfg.hammer_collision_mesh_digest(),
    "size_scale": float(hammer_cfg.HAMMER_SIZE_SCALE),
    "mass_kg": float(hammer_cfg.HAMMER_DEFAULT_MASS_KG),
  }


def validate_qualified_cache(
  cache_file: str | Path,
  *,
  family_name: str,
  n_joints: int = len(GAIA_PRO_SIM_JOINT_NAMES_21),
  mode: str,
  collision_mesh_sha256: str,
  size_scale: float,
  mass_kg: float,
) -> dict[str, Any]:
  """Check a cache (and, where required, its manifest) before anything is loaded.

  Two tiers, and the difference is only about the *manifest* -- the payload is
  checked the same way in both, because the payload is what the resets will
  actually read:

  * ``"qualified"`` -- the training mode. A manifest must exist beside the
    ``.npy``, must match the asset about to be built field by field, must hash
    the exact bytes on disk, and must claim the gate's own thresholds. This is
    the mode that makes "the file changed after it was qualified" and "this cache
    belongs to another asset" build-time errors.
  * ``"paper_screened"`` -- the mode the gate itself runs in. The manifest is
    **optional**: the gate drives candidates through a throwaway ``.npy`` in a
    temp directory that by construction cannot have one yet, so requiring it here
    would make the one script able to produce a manifest the only script that
    cannot run. When a manifest *is* present it is still checked in full.

  Args:
    collision_mesh_sha256 / size_scale / mass_kg: the values the **scene about to
      be built** has. Passing them in rather than reading them here is what makes
      this a check of agreement rather than a check of self-consistency: a
      manifest can always agree with itself.

  Returns the parsed manifest, or ``None`` in ``"paper_screened"`` mode with no
  manifest on disk.

  Raises:
    ValueError: on a missing (in ``"qualified"``), malformed, or disagreeing
      manifest, or on a payload whose rows are not a cache for this asset.
  """
  if mode not in ("paper_screened", "qualified"):
    raise ValueError(
      f"unknown cache validation mode {mode!r}; expected one of "
      f"{CACHE_VALIDATION_MODES[1:]}"
    )
  path = Path(cache_file)
  manifest_path = path.with_suffix(path.suffix + ".json")
  manifest: dict[str, Any] | None
  if not manifest_path.is_file():
    if mode == "qualified":
      raise ValueError(
        f"{path}: cache validation mode 'qualified' requires a manifest at "
        f"{manifest_path.name}, which does not exist. Either write the cache with "
        "scripts/validate_lightning_paper_gate.py (it emits one) or pass "
        "cache_validation=None to trust the file."
      )
    manifest = None
  else:
    try:
      loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
      raise ValueError(f"{manifest_path}: cannot read manifest: {exc}") from exc
    if not isinstance(loaded, dict):
      raise ValueError(f"{manifest_path}: manifest must be a JSON object")
    manifest = loaded

  if manifest is not None:
    missing = [field for field in _MANIFEST_FIELDS if field not in manifest]
    if missing:
      raise ValueError(f"{manifest_path}: manifest is missing fields {missing}")
    unexpected = sorted(set(manifest) - set(_MANIFEST_FIELDS))
    if unexpected:
      raise ValueError(
        f"{manifest_path}: manifest has unexpected fields {unexpected}. The field "
        "set is exact so that a manifest written for a different schema cannot "
        "half-match this one."
      )

  def _disagree(field: str, expected: Any, got: Any) -> ValueError:
    return ValueError(
      f"{manifest_path}: {field} is {got!r} but the scene being built has "
      f"{expected!r}. This cache was not produced for this asset."
    )

  width = int(n_joints) + 11

  # Everything that can be checked without parsing the payload is checked
  # *before* it is parsed. The hash in particular: a payload that no longer
  # matches its manifest has to say so, and if ``np.load`` got there first the
  # report would be numpy's, about a corrupt header, which is a different and
  # much less actionable sentence than "this cache changed after it was
  # qualified".
  if manifest is not None:
    if manifest["schema_version"] != _MANIFEST_SCHEMA_VERSION:
      raise ValueError(
        f"{manifest_path}: schema_version {manifest['schema_version']!r}, expected "
        f"{_MANIFEST_SCHEMA_VERSION}"
      )
    if manifest["family_name"] != family_name:
      raise _disagree("family_name", family_name, manifest["family_name"])
    if manifest["asset_key"] != family_name:
      raise _disagree("asset_key", family_name, manifest["asset_key"])
    if manifest["collision_mesh_sha256"] != collision_mesh_sha256:
      raise _disagree(
        "collision_mesh_sha256", collision_mesh_sha256, manifest["collision_mesh_sha256"]
      )
    if int(manifest["joint_count"]) != int(n_joints):
      raise _disagree("joint_count", int(n_joints), manifest["joint_count"])
    if int(manifest["row_width"]) != width:
      raise _disagree("row_width", width, manifest["row_width"])
    if not np.isclose(
      float(manifest["size_scale"]), float(size_scale), atol=1e-9, rtol=0.0
    ):
      raise _disagree("size_scale", float(size_scale), manifest["size_scale"])
    if not np.isclose(
      float(manifest["mass_kg"]), float(mass_kg), atol=1e-12, rtol=0.0
    ):
      raise _disagree("mass_kg", float(mass_kg), manifest["mass_kg"])

    payload_sha256 = _sha256_file(path)
    if manifest["payload_sha256"] != payload_sha256:
      raise ValueError(
        f"{path}: payload_sha256 is {manifest['payload_sha256']} but the file "
        f"hashes to {payload_sha256}. The cache changed after it was qualified -- "
        "re-run scripts/validate_lightning_paper_gate.py."
      )

  try:
    rows = np.load(path, allow_pickle=False)
  except (OSError, ValueError) as exc:
    raise ValueError(f"{path}: cannot load grasp cache: {exc}") from exc
  if rows.ndim != 2 or rows.shape[1] != width or rows.shape[0] < 1:
    raise ValueError(
      f"{path}: expected a non-empty (N, {width}) grasp cache for a {n_joints}-joint "
      f"hand, got shape {tuple(rows.shape)}"
    )
  if not np.issubdtype(rows.dtype, np.number) or not np.isfinite(rows).all():
    raise ValueError(f"{path}: grasp cache rows must be finite numeric data")

  # The per-row constants, checked on the *rows* and not only on the manifest:
  # the manifest is metadata, these three are what the reset will act on, and a
  # cache assembled by concatenating someone else's rows shows up here first.
  cols = grasp_row_slices(n_joints)
  for column, expected in (("size_scale", size_scale), ("mass_kg", mass_kg)):
    if not np.allclose(
      rows[:, cols[column]], float(expected), rtol=0.0, atol=1e-7
    ):
      raise ValueError(
        f"{path}: row column {column!r} does not match the scene's {expected!r}"
      )
  if not np.allclose(
    np.linalg.norm(rows[:, cols["object_quat"]], axis=-1), 1.0, rtol=0.0, atol=1e-4
  ):
    raise ValueError(f"{path}: object quaternions must be normalized")

  if manifest is None:
    return None

  # The remaining checks need the payload's actual shape.
  if int(manifest["row_count"]) != int(rows.shape[0]):
    raise _disagree("row_count", int(rows.shape[0]), manifest["row_count"])

  status = manifest["qualification_status"]
  if mode == "qualified":
    if status != "qualified":
      raise ValueError(
        f"{manifest_path}: qualification_status is {status!r}, but mode "
        "'qualified' loads only a fully qualified cache."
      )
    if int(manifest["qualified_row_count"]) != int(rows.shape[0]):
      raise _disagree(
        "qualified_row_count", int(rows.shape[0]), manifest["qualified_row_count"]
      )
    evidence = manifest["qualification_evidence_id"]
    if not isinstance(evidence, str) or not evidence.strip():
      raise ValueError(
        f"{manifest_path}: qualification_evidence_id must name the run that "
        "qualified this cache; an empty one defeats the field's only purpose."
      )
    if float(manifest["min_stable_hold_s"]) + 1e-9 < _MIN_STABLE_HOLD_S:
      raise ValueError(
        f"{manifest_path}: min_stable_hold_s is {manifest['min_stable_hold_s']}, "
        f"below the {_MIN_STABLE_HOLD_S} s the gate applies."
      )
    if float(manifest["max_initial_penetration_m"]) > _MAX_INITIAL_PENETRATION_M + 1e-12:
      raise ValueError(
        f"{manifest_path}: max_initial_penetration_m is "
        f"{manifest['max_initial_penetration_m']}, above the "
        f"{_MAX_INITIAL_PENETRATION_M} m the gate applies."
      )
    if (
      float(manifest["min_handle_perpendicularity_deg"]) + 1e-9
      < _MIN_HANDLE_PERPENDICULARITY_DEG
    ):
      raise ValueError(
        f"{manifest_path}: min_handle_perpendicularity_deg is "
        f"{manifest['min_handle_perpendicularity_deg']}, below the "
        f"{_MIN_HANDLE_PERPENDICULARITY_DEG} deg the gate applies."
      )
    if int(manifest["min_tip_contacts"]) < _MIN_TIP_CONTACTS:
      raise ValueError(
        f"{manifest_path}: min_tip_contacts is {manifest['min_tip_contacts']}, "
        f"below the {_MIN_TIP_CONTACTS} fingertips the gate applies."
      )
    if float(manifest["min_tip_contact_frac"]) + 1e-9 < _MIN_TIP_CONTACT_FRAC:
      raise ValueError(
        f"{manifest_path}: min_tip_contact_frac is "
        f"{manifest['min_tip_contact_frac']}, below the {_MIN_TIP_CONTACT_FRAC} "
        "of the hold the gate applies."
      )
  elif status not in ("qualified", "paper_screened"):
    raise ValueError(
      f"{manifest_path}: qualification_status is {status!r}, which is not "
      "loadable even in 'paper_screened' mode."
    )
  return manifest


def get_grasp_cache_state(
  env,
  cache_file: str | Path,
  n_joints: int = len(GAIA_PRO_SIM_JOINT_NAMES_21),
  cache_validation: str | None = None,
  manifest_expectations: dict[str, Any] | None = None,
) -> GraspCacheState:
  """Return (lazily creating) the grasp cache state attached to ``env``.

  The array is loaded from disk once and moved to the env device; the first reset
  pays the IO, later resets just index into the resident tensor. Mirrors
  ``tip_spin/mdp/events.get_grasp_cache_state``.

  Args:
    cache_validation: ``None`` checks nothing but the row width -- the historical
      behaviour, correct for a cache the in-repo collector wrote. ``"qualified"``
      / ``"paper_screened"`` additionally verify the payload and, in
      ``"qualified"``, a manifest that must exist; see
      :func:`validate_qualified_cache`. The hardcoded ``None`` default is
      deliberate: a caller that wants the guarantee has to name it.
    manifest_expectations: ``{"family_name", "collision_mesh_sha256",
      "size_scale", "mass_kg"}`` for the asset the scene builds; see
      :func:`cache_manifest_expectations`. Required when ``cache_validation`` is
      set.

  Raises:
    ValueError: the file's row width does not match ``n_joints``, or
      ``cache_validation`` is set and the manifest disagrees. A wrong-hand cache
      would otherwise read 21 plausible joint angles out of a 20-joint row and
      then build the cube pose out of the leftovers.
  """
  state = getattr(env, "_grasp_cache_state", None)
  if state is None:
    if cache_validation is not None:
      if manifest_expectations is None:
        raise ValueError(
          f"cache_validation={cache_validation!r} needs manifest_expectations "
          "(see cache_manifest_expectations) so the manifest can be checked "
          "against the asset the scene is about to build."
        )
      manifest = validate_qualified_cache(
        cache_file,
        n_joints=n_joints,
        mode=cache_validation,
        **manifest_expectations,
      )
      evidence = "no manifest" if manifest is None else (
        f"{manifest['row_count']} rows, "
        f"evidence={manifest['qualification_evidence_id']!r}"
      )
      print(
        f"[gaiapro] grasp cache {Path(cache_file).name} validated as "
        f"{cache_validation!r}: {evidence}"
      )
    rows = torch.from_numpy(np.load(cache_file).astype(np.float32)).to(env.device)
    width = int(n_joints) + 11
    if rows.ndim != 2 or rows.shape[1] != width:
      raise ValueError(
        f"{cache_file}: expected an (N, {width}) grasp cache for a {n_joints}-joint "
        f"hand, got shape {tuple(rows.shape)}. Re-collect it with "
        f"scripts/gen_grasp_pose_reach.py."
      )
    state = GraspCacheState(rows=rows, n_joints=int(n_joints))
    state.cache_file = str(cache_file)
    state.cache_validation = cache_validation
    env._grasp_cache_state = state
  elif cache_validation is not None and state.cache_validation is None:
    # The state is attached to the env, not to the call, so a cache loaded
    # earlier without validation would otherwise satisfy this request silently --
    # the worst possible outcome, since the caller asked precisely because it
    # does not trust the file.
    raise ValueError(
      f"{cache_file}: this env already loaded {state.cache_file!r} without "
      f"validation, so cache_validation={cache_validation!r} cannot be honoured. "
      "Load the validated cache first."
    )
  return state


def write_hand_root_pose(
  robot,
  pose: torch.Tensor,
  env_ids: torch.Tensor,
) -> None:
  """Place the hand base, through whichever API its base type answers to.

  GaiaPro is a **fixed-base mocap** entity: its world pose lives in the mocap
  fields, and ``write_root_link_pose_to_sim`` answers one with
  ``ValueError: Cannot write root pose for fixed-base entity.`` mjlab's own
  ``reset_root_state_uniform`` branches exactly this way, and warns in its
  docstring that without such a call a fixed-base robot **stacks at (0,0,0)** --
  which is how this collector first ran: every hand at the global origin, every
  cube out in its own env slot, and not one cube-hand contact in thousands of
  candidates.

  A floating-base hand (the test fakes' robot, and any future floating variant)
  takes the pose plus a zeroed velocity instead; mocap bodies have no root
  velocity to clear.
  """
  if getattr(robot, "is_fixed_base", False):
    robot.write_mocap_pose_to_sim(pose, env_ids=env_ids)
    return
  robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(
    torch.zeros((pose.shape[0], 6), device=pose.device, dtype=pose.dtype),
    env_ids=env_ids,
  )


def carry_object_with_hand(
  p_hand: torch.Tensor,
  q_hand_old: torch.Tensor,
  q_hand_new: torch.Tensor,
  p_obj: torch.Tensor,
  q_obj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Move the object as if it were welded to the hand, which just rotated.

  Returns the object pose after the hand went from ``q_hand_old`` to ``q_hand_new``
  about ``p_hand``, preserving the object's pose *in the hand's body frame*.

  The rotation the object actually undergoes is ``q_new * conj(q_old)``, i.e. the
  delta expressed in the world frame -- NOT the body-frame delta that was applied
  to the hand. The two coincide only when the hand's root rotation is a pure Y
  rotation (which it is for GaiaPro's tuned grasp, ``R_y(-90 deg)``), so writing
  the body-frame delta here would be right by accident and would silently break
  the moment the root gains a tilt. Computed properly, it holds for any root.
  """
  q_delta_world = quat_mul(q_hand_new, quat_conjugate(q_hand_old))
  return (
    p_hand + quat_apply(q_delta_world, p_obj - p_hand),
    quat_mul(q_delta_world, q_obj),
  )


def reset_grasp_from_cache(
  env,
  env_ids,
  cache_file: str | Path,
  wrist_pitch_range: tuple[float, float] = (-0.3491, 0.1745),
  pos_noise: float = 0.0,
  n_joints: int = len(GAIA_PRO_SIM_JOINT_NAMES_21),
  robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  cache_validation: str | None = None,
  manifest_expectations: dict[str, Any] | None = None,
) -> None:
  """Reset the hand AND the cube together from a sampled row of the cache G.

  Per env: sample a row, write its joints, put the hand root at the row's
  ``hand_y_deg``, draw a wrist pitch delta, and carry the cube rigidly through
  that delta so the validated grasp survives the wrist randomization.

  Args:
    cache_file: the ``cache/<stem>_n<N>.npy`` to sample from, collected on the
      same family the scene builds.
    wrist_pitch_range: body-frame pitch delta about the hand root, radians.
      Defaults to the range ``reset_robot_pose`` used, so the wrist keeps the
      randomization it had -- but now applied to hand and cube as one rigid body.
      ``(0.0, 0.0)`` disables it.
    pos_noise: uniform +/- box noise on the cube position, metres, applied after
      the carry. Keep small: the row's cube pose is the validated part.
    n_joints: joint count of the cache; must match the file or loading raises.
    cache_validation: ``None`` trusts the file (row width only); ``"qualified"``
      / ``"paper_screened"`` verify the manifest first. See
      :func:`get_grasp_cache_state`.
    manifest_expectations: the asset agreement the manifest must satisfy, for
      ``cache_validation`` modes; see :func:`cache_manifest_expectations`.
  """
  env_ids = resolve_env_ids(env, env_ids)
  if env_ids.numel() == 0:
    return

  n = env_ids.numel()
  robot = env.scene[robot_cfg.name]

  rows = get_grasp_cache_state(
    env,
    cache_file,
    n_joints=n_joints,
    cache_validation=cache_validation,
    manifest_expectations=manifest_expectations,
  ).rows
  cols = grasp_row_slices(n_joints)
  idx = torch.randint(0, rows.shape[0], (n,), device=env.device)
  row = rows[idx]

  # --- hand root: the row's own wrist angle, plus the pitch delta ---
  # The row's hand_y_deg is the ABSOLUTE root Y rotation (the same quantity
  # npy_grasp_io turns into robot_init_state.rot), not a delta from the default.
  # DEGREES: the column is named for it and the loader converts with
  # ``math.radians``, so the halving for the quaternion has to come after the
  # conversion. Taking the column as radians turns the tuned grasp's -90 into a
  # -90 *radian* root rotation, which is a different pose entirely.
  hand_y = torch.deg2rad(row[:, cols["hand_y_deg"]].reshape(-1))
  half = hand_y * 0.5
  q_hand_old = torch.stack(
    [torch.cos(half), torch.zeros_like(half), torch.sin(half), torch.zeros_like(half)],
    dim=-1,
  )
  delta_pitch = sample_uniform(
    float(wrist_pitch_range[0]),
    float(wrist_pitch_range[1]),
    (n,),
    device=env.device,
  )
  q_hand_new = quat_mul(
    q_hand_old, quat_from_euler_xyz(torch.zeros_like(delta_pitch), delta_pitch, torch.zeros_like(delta_pitch))
  )

  default_root_state = robot.data.default_root_state[env_ids]
  p_hand_local = default_root_state[:, 0:3]
  p_hand = p_hand_local + env.scene.env_origins[env_ids]

  robot.write_joint_state_to_sim(
    row[:, cols["joint_pos"]],
    torch.zeros((n, int(n_joints)), device=env.device),
    env_ids=env_ids,
  )
  write_hand_root_pose(robot, torch.cat([p_hand, q_hand_new], dim=-1), env_ids)

  # --- cube: carried by the wrist delta, in the env-local frame ---
  # Rows store the cube pose LOCAL to the env origin -- the same frame as
  # default_root_state -- so the offsets are taken against the local hand root and
  # env_origins is added exactly once, at the end.
  p_obj, q_obj = carry_object_with_hand(
    p_hand_local,
    q_hand_old,
    q_hand_new,
    row[:, cols["object_pos"]],
    row[:, cols["object_quat"]],
  )
  if pos_noise > 0.0:
    p_obj = p_obj + (
      torch.rand((n, 3), device=env.device) * 2.0 - 1.0
    ) * float(pos_noise)

  # Through the accessor: ``EntityData.write_root_pose`` is bound to one entity's
  # free-joint address, so on a mixed-family batch it would write every env's row
  # into one family's slot -- silently, since the shapes still line up.
  write_active_root_pose(
    env,
    torch.cat([p_obj + env.scene.env_origins[env_ids], q_obj], dim=-1),
    env_ids=env_ids,
  )
  clear_active_root_velocity(env, env_ids=env_ids)
