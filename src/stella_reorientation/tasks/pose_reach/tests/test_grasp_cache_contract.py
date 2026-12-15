# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract tests for the diverse stable-grasp cache G (collector and consumer).

pose_reach's resets used to build an initial state out of three independent
events -- a wrist pitch, a joint jitter, and a cube attitude drawn uniformly from
SO(3) that did not follow the hand. The resulting (joints, cube) pair was never
validated as a grasp, so episodes began mid-interpenetration and the only grasp
in existence was the single tuned one.

The cache replaces that with rows sampled from G: each row is one (joints, cube
pose) pair that held the cube under gravity and position control for 5 s. These
tests pin the two ends that have to agree for that to mean anything:

* the **row layout**, written by ``scripts/gen_grasp_pose_reach.py`` and read by
  ``reset_grasp_from_cache`` -- a one-column disagreement yields a plausible
  object pose built from the wrong numbers, which no shape check would catch;
* the **wrist randomization**, which must carry the cube rigidly with the hand
  rather than re-randomizing it, since that is the specific defect being fixed;
* the **collector's gate and snapshot**, which is what makes "stable" a measured
  claim instead of a hopeful one.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from fnmatch import fnmatch
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from stella_reorientation.assets.objects.inhand_object.hammer_cfg import (
  HAMMER_HANDLE_AXIS_LOCAL,
)
from stella_reorientation.assets.objects.inhand_object.npy_grasp_io import (
  grasp_row_slices,
  grasp_row_width,
  load_npy_grasp_file,
)
from stella_reorientation.assets.robots.Gaiapro_Right.joint_names import (
  GAIA_PRO_SIM_JOINT_NAMES_21,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand import (
  env_cfgs as env_cfgs,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand import (
  grasp_gen_env_cfgs as collector,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (
  GAIAPRO_POSE_REACH_OBJECT_MASS_KG,
  GAIAPRO_POSE_REACH_SIZE_SCALE,
  GRASP_CACHE_GLOB,
  GRASP_CACHE_STEM,
  grasp_cache_filename,
  resolve_grasp_cache,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.grasp_gen_env_cfgs import (
  _get_buffers,
  _grasp_gate,
  _required_tip_hits,
  _reset_episode,
  _sample_grasp_candidate,
  _save_stable_grasp,
  _set_buffers,
  get_commanded_joint_targets,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.hammer_lightning_constants import (
  handle_perpendicularity_deg,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  SHAPE_FAMILIES,
  TRAINED_FAMILY,
  family_of,
)
from stella_reorientation.tasks.pose_reach.mdp.actions import (
  JointPositionOffsetEMAActionCfg,
)
from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  get_active_object_layout,
)
from stella_reorientation.tasks.pose_reach.mdp.event_impl.grasp_cache import (
  cache_manifest_expectations,
  carry_object_with_hand,
  get_grasp_cache_state,
  reset_grasp_from_cache,
  write_hand_root_pose,
)
from stella_reorientation.tasks.pose_reach.pose_reach_terms import (
  build_pose_reach_events,
)
from stella_reorientation.tasks.pose_reach.tests.fakes import (
  FakeAsset,
  FakeScene,
  FakeSim,
  fake_active_shape_ids,
  read_fake_object_pose,
)

N_JOINTS = len(GAIA_PRO_SIM_JOINT_NAMES_21)
DEVICE = torch.device("cpu")
COLS = grasp_row_slices(N_JOINTS)

_HISTORICAL_RESETS = ("reset_robot_pose", "reset_robot_joints", "reset_object_pose")


# ── helpers ────────────────────────────────────────────────────────────────


def _rows(n: int, *, hand_y: float = -90.0) -> np.ndarray:
  """``n`` cache rows with recognisable, distinct per-row values."""
  out = np.zeros((n, grasp_row_width(N_JOINTS)), dtype=np.float32)
  for i in range(n):
    out[i, COLS["joint_pos"]] = np.arange(N_JOINTS) * 0.01 + i * 0.1
    out[i, COLS["object_pos"]] = (0.1 + i, 0.2, 0.3)
    out[i, COLS["object_quat"]] = (1.0, 0.0, 0.0, 0.0)
    out[i, COLS["hand_y_deg"]] = hand_y
    out[i, COLS["size_scale"]] = 1.0
    out[i, COLS["mass_kg"]] = 0.1
  return out


def _rot_y_quat(deg: float) -> torch.Tensor:
  """``(w, x, y, z)`` for a rotation of ``deg`` **degrees** about +Y.

  The same conversion ``npy_grasp_io._rot_y_quat`` makes of a row's
  ``hand_y_deg``; the column is named in degrees and a consumer that reads it as
  radians turns the tuned grasp's -90 into a different pose entirely.
  """
  half = torch.deg2rad(torch.tensor(deg)) * 0.5
  return torch.stack(
    [torch.cos(half), torch.zeros(()), torch.sin(half), torch.zeros(())]
  ).reshape(1, 4)


def _cache_env(num_envs: int, origins_z: float = 0.0) -> SimpleNamespace:
  """A fake env carrying the two entities ``reset_grasp_from_cache`` touches.

  The object side is reached exclusively through ``mdp.active_object``, which
  resolves the object's ``qpos`` addresses out of ``sim.mj_model`` and reads its
  state out of ``sim.data`` -- so the env needs a ``sim``, and one whose object
  half agrees with the scene's entity names. ``FakeSim`` installs exactly that.
  """
  scene = FakeScene(num_envs=num_envs, device=DEVICE)
  scene["robot"] = FakeAsset(
    num_envs=num_envs,
    geom_offset=0,
    body_offset=0,
    joint_offset=0,
    num_joints=N_JOINTS,
    device=DEVICE,
    # The real robot is a fixed-base mocap body, and the fake says so.
    fixed_base_mocap=True,
  )
  scene.env_origins = torch.zeros((num_envs, 3), device=DEVICE)
  scene.env_origins[:, 2] = origins_z
  return SimpleNamespace(
    scene=scene,
    sim=FakeSim(num_envs=num_envs, scene=scene, device=DEVICE),
    active_shape_ids=fake_active_shape_ids(num_envs),
    num_envs=num_envs,
    device=DEVICE,
  )


#: Palm-frame ``x`` that clears the gate's ``min_palm_frame_x``. Comfortably above
#: the 0.04 floor and near where the tuned grasp settles (~0.071 for the hammer),
#: so a test that says nothing about the cube's position is exercising "held off
#: the palm".
_PALM_X_SAFE = 0.08


def _set_palm_frame_x(env, x: torch.Tensor) -> None:
  """Place the palm so each env's cube reads ``x`` along the palm normal.

  The gate asks a **pose** question -- where the cube's centre sits in the palm
  frame -- so the fake has to supply the two things that question is answered
  from: the palm body's world pose and the cube's world position. Anchor the palm
  at the world origin with an identity orientation and the palm-frame coordinates
  of any body are simply its world coordinates, so ``x`` goes straight into the
  cube's ``xpos``.

  This is a fixture, not a model of the hand. It pins that the right axis of the
  right body is read; the geometry against a real compiled palm is exercised in
  ``test_goal_sampling_contract``, which builds the assembled scene.
  """
  num_envs = int(x.numel())
  pose = torch.zeros((num_envs, 1, 7), dtype=torch.float32, device=DEVICE)
  pose[:, :, 3] = 1.0  # identity quaternion, so palm frame == world frame
  robot = env.scene["robot"]
  robot.data.body_link_pose_w = pose
  robot.find_bodies = lambda pattern: ([0], ["body_0"])
  env.sim.data.xpos[:, 0, 0] = x.to(device=DEVICE, dtype=torch.float32)


def _set_found(
  env,
  held: torch.Tensor,
  n_tips: torch.Tensor,
  palm_frame_x: torch.Tensor | None = None,
) -> None:
  """Set the contact sensors and the palm-frame ``x`` the gate reads for one step.

  ``palm_frame_x`` is how far out along the palm normal the cube's centre sits, in
  metres, per env. It defaults to :data:`_PALM_X_SAFE` -- the cube's position is a
  third condition, separate from the hold and the fingertip tally this helper was
  written for, and a test about the tally should not silently also be a test about
  where the cube is. Tests that exercise that condition pass a value.
  """
  num_envs = held.numel()
  found = torch.zeros((num_envs, 5), dtype=torch.float32, device=DEVICE)
  for i, k in enumerate(n_tips.tolist()):
    found[i, :k] = 1.0
  palm = torch.zeros((num_envs, 3), dtype=torch.float32, device=DEVICE)
  palm[held, 0] = 1.0
  env.scene["tip_object_contact"] = SimpleNamespace(
    data=SimpleNamespace(found=found)
  )
  env.scene["palm_object_found"] = SimpleNamespace(data=SimpleNamespace(found=palm))
  env.scene["distal_finger_object_found"] = SimpleNamespace(
    data=SimpleNamespace(found=torch.zeros_like(palm))
  )
  if palm_frame_x is None:
    palm_frame_x = torch.full((num_envs,), _PALM_X_SAFE, device=DEVICE)
  _set_palm_frame_x(env, palm_frame_x)


def _gate_env(
  ep_len: torch.Tensor,
  held: torch.Tensor,
  n_tips: torch.Tensor,
  max_episode_length: int = 65,
  palm_frame_x: torch.Tensor | None = None,
) -> SimpleNamespace:
  """A fake env for the collector's gate, snapshot and saver."""
  env = _cache_env(ep_len.numel())
  env.episode_length_buf = ep_len
  env.max_episode_length = max_episode_length
  _set_found(env, held, n_tips, palm_frame_x=palm_frame_x)
  return env


def _seed_collector_buffers(num_envs: int, target_count: int = 100) -> None:
  _set_buffers(DEVICE, num_envs, target_count, "unused.npy")


# ── the collector cfg ──────────────────────────────────────────────────────


def test_the_collector_keeps_the_one_startup_event_it_depends_on() -> None:
  """The startup drop is by mode, and ``shape_sampler`` is not a randomizer.

  The collector strips startup events wholesale so a new randomizer cannot silently
  make its acceptance claim ("survived on nominal physics") false. That rule also
  takes ``shape_sampler``, which publishes ``env.active_shape_ids`` -- the thing
  every object accessor resolves through, including the collector's own reset
  (``active_default_root_state``). Without it the first reset raises
  ``AttributeError: env.active_shape_ids is not set``.

  That regression already happened once and survived a while: the shape-family
  refactor landed after the last collection and nothing re-ran the collector,
  because this failure is at collection time and no test built the collector cfg.
  Pinned as a cfg-level assertion for exactly that reason -- cheap enough to always
  run, and it fails at the right place when the next refactor reshuffles events.
  """
  cfg = collector.pose_reach_grasp_gen_env_cfg(num_envs=2)

  startup = {name: term for name, term in cfg.events.items() if term.mode == "startup"}
  assert set(startup) == {"shape_sampler"}, (
    "the collector's startup set changed: "
    f"{sorted(startup)}. Only the shape sampler is allowed to survive the "
    "by-mode drop -- every other startup event is DR, and running it would make "
    "'a row survived on nominal physics' untrue."
  )
  assert startup["shape_sampler"].params["families"] == (TRAINED_FAMILY,)


def test_the_collector_cfg_carries_the_palm_frame_floor_into_the_gate() -> None:
  """The cfg builder must forward ``min_palm_frame_x`` to the gate it registers.

  A parameter accepted by the builder and then dropped on the floor reads as a
  configured floor while the gate runs with its default -- the kind of silence
  that only shows up as a mystery acceptance rate.

  The gate's *frame* is forwarded too, and from the command term rather than from
  a literal: this ``x`` and the goal box's ``x`` are the same axis, so a gate
  reading a different body than the workspace rule would put the two conditions in
  two different frames and nothing else would say so.
  """
  training = gaiapro_hand_pose_reach_env_cfg(
    play=False, num_envs=2, use_grasp_cache=False
  )
  command_cfg = training.commands["pose_reach_command"]
  cfg = collector.pose_reach_grasp_gen_env_cfg(num_envs=2, min_palm_frame_x=0.09)

  gate = cfg.terminations["grasp_gate"]
  assert gate.params["min_palm_frame_x"] == 0.09
  assert gate.params["palm_body_pattern"] == command_cfg.palm_body_pattern
  assert gate.params["min_tip_contacts"] == 2


# ── the workspace condition (the gate's fourth) ────────────────────────────


def test_the_collector_judges_candidates_against_the_training_workspace() -> None:
  """The workspace rule has to be read out of the command term before it is cut.

  ``positions_are_admissible`` needs three body patterns -- the cage, the base and
  the palm -- and they live on the command term, which this builder empties a few
  lines in. A copy that is not pinned against its source is worse than no copy:
  the collector would go on accepting rows against a hand the policy does not
  train on, and nothing would say so.

  Same failure shape as ``shape_sampler`` (see
  ``test_the_collector_keeps_the_one_startup_event_it_depends_on``): a term dropped
  wholesale takes something the acceptance statement depends on with it, silently,
  because nobody runs the collector in CI.
  """
  training = gaiapro_hand_pose_reach_env_cfg(
    play=False, num_envs=2, use_grasp_cache=False
  )
  command_cfg = training.commands["pose_reach_command"]
  cfg = collector.pose_reach_grasp_gen_env_cfg(num_envs=2)

  assert cfg.commands == {}, "the command term is stripped, as it must be"
  params = cfg.terminations["grasp_gate"].params["workspace_params"]
  assert params["base_body_patterns"] == command_cfg.base_body_patterns
  assert params["palm_body_pattern"] == command_cfg.palm_body_pattern
  # The region half is no longer threaded at all: it is the literal box in
  # ``mdp.goal_sampling``, so there is no pattern for a binding layer to drift on.
  assert "cage_body_patterns" not in params


def test_the_collector_and_the_task_repair_at_the_same_cap() -> None:
  """``_start_is_repairable`` is only sound while both sides cap the move alike.

  The collector accepts a candidate when ``project_into_workspace`` can repair it,
  and the task repairs the anchor with the same function. They agree only because
  both leave ``max_step_m`` unset: training threads
  ``InHandPoseReachCommandCfg.max_goal_projection_m``, whose shipped value is
  ``None`` (= ``radius + base_margin``), and the collector passes nothing. Set that
  field to a float for an experiment and the collector silently keeps accepting
  anchors the experiment would refuse -- a superset, so nothing breaks loudly. This
  pins the agreement rather than leaving it to a comment on either side.
  """
  training = gaiapro_hand_pose_reach_env_cfg(
    play=False, num_envs=2, use_grasp_cache=False
  )
  cap = training.commands["pose_reach_command"].max_goal_projection_m
  assert cap is None, (
    f"the task now repairs anchors with an explicit {cap} m cap, so the collector's "
    "``_start_is_repairable`` -- which passes nothing and takes the "
    "``radius + base_margin`` default -- would accept a different set"
  )
  # And the collector really does take that default, rather than hard-coding a cap
  # of its own that happens to agree today. Parsed rather than grepped: the
  # docstring discusses ``max_step_m`` at length and must not trip this.
  tree = ast.parse(textwrap.dedent(inspect.getsource(collector._start_is_repairable)))
  named = [
    kw.arg
    for node in ast.walk(tree)
    if isinstance(node, ast.Call)
    for kw in node.keywords
  ]
  assert "max_step_m" not in named, (
    "``_start_is_repairable`` now names ``max_step_m``; the assertion above no "
    "longer covers it -- pin the two caps against each other directly"
  )


def _workspace_stub(verdict: torch.Tensor):
  """Stand in for ``_start_is_repairable``, whose geometry needs a compiled hand.

  ``verdict`` is per env; the stub picks out the ones it was asked about, the way
  the real function does. The real thing reads ``robot.find_bodies`` and
  ``body_link_pose_w``, which the fake env has no version of; the geometry itself is
  exercised against a real env in ``test_goal_sampling_contract``. What these tests
  pin is the wiring: that the verdict reaches the termination and the saver at all,
  and where.
  """

  def stub(env, idx, workspace_params):
    assert verdict.numel() == env.num_envs, (
      f"the stub was handed a {verdict.numel()}-entry verdict for a "
      f"{env.num_envs}-env batch; it is indexed by env, so a short one silently "
      f"judges the wrong envs when the snapshotting subset is not a prefix"
    )
    return verdict[idx]

  return stub


def test_an_inadmissible_snapshot_is_killed_on_the_spot(monkeypatch) -> None:
  """The workspace verdict is a property of the pose, so it acts at the snapshot.

  Waiting for the saver would waste the rest of a 5 s window on a candidate whose
  row is already known to be unusable -- and it is only knowable *at* the snapshot,
  since that is the pose the row records.
  """
  _seed_collector_buffers(num_envs=2)
  env = _gate_env(
    ep_len=torch.tensor([5, 5]),
    held=torch.tensor([True, True]),
    n_tips=torch.tensor([2, 2]),
  )
  monkeypatch.setattr(
    collector,
    "_start_is_repairable",
    _workspace_stub(torch.tensor([True, False])),
  )

  failed = _grasp_gate(env, settle_steps=5, hold_steps=60, workspace_params={})

  assert failed.tolist() == [False, True], (
    "only the candidate outside the workspace may be terminated, and on the "
    "snapshot step rather than later in the window"
  )
  assert collector._candidate_valid.tolist() == [True, False]


def test_an_inadmissible_candidate_is_never_committed(monkeypatch) -> None:
  """...and surviving the window cannot rescue it: the saver reads the same flag."""
  _seed_collector_buffers(num_envs=2)
  env = _gate_env(
    ep_len=torch.tensor([5, 5]),
    held=torch.tensor([True, True]),
    n_tips=torch.tensor([2, 2]),
  )
  monkeypatch.setattr(
    collector,
    "_start_is_repairable",
    _workspace_stub(torch.tensor([True, False])),
  )
  _grasp_gate(env, settle_steps=5, hold_steps=60, workspace_params={})

  # Both ride out the window from here; only the admissible one is a row.
  collector._tip_hits[:] = 30
  env.episode_length_buf[:] = 65
  _save_stable_grasp(env, None, hold_steps=60, tip_contact_frac=0.5)

  collected, _, _, _, _, _ = _get_buffers()
  assert collected is not None
  assert collected.shape[0] == 1


def test_the_workspace_verdict_only_touches_the_snapshotting_envs(monkeypatch) -> None:
  """Episodes are staggered, so a step snapshots a handful of envs, not all of them.

  The verdict is computed for those few and has to be aligned back onto the whole
  batch before the gate can mask it. Getting that wrong is a shape error at 4096
  envs, but only once the envs have actually desynchronised -- every env snapshots
  together on the very first episode, which is exactly when a bug like this hides.
  Verified against the real collector: it is the first staggered step that raises.
  """
  _seed_collector_buffers(num_envs=4)
  env = _gate_env(
    ep_len=torch.tensor([5, 6, 5, 6]),
    held=torch.tensor([True, True, True, True]),
    n_tips=torch.tensor([2, 2, 2, 2]),
  )
  monkeypatch.setattr(
    collector,
    "_start_is_repairable",
    # One entry per env, and the inadmissible one sits at index 2 -- off the front
    # of the snapshotting subset. A stub that returned a bare two-entry verdict
    # would pass the two tests above and misjudge this one.
    _workspace_stub(torch.tensor([True, True, False, True])),
  )

  # Stand in for the earlier steps this synthetic call skips: every env was
  # snapshotted at its own fifth step and is still valid. Seeded True rather than
  # left as ``_set_buffers``'s all-False, so that "env 3 was wrongly invalidated"
  # is a failure instead of a value it could not have differed from.
  collector._candidate_valid[:] = True

  failed = _grasp_gate(env, settle_steps=5, hold_steps=60, workspace_params={})

  assert failed.tolist() == [False, False, True, False], (
    "only env 2 is snapshotting and inadmissible; the envs already past their "
    "snapshot must not be re-judged by a verdict that was never about them"
  )
  assert collector._candidate_valid.tolist() == [True, True, False, True]


def test_the_workspace_condition_is_skipped_when_none_is_threaded() -> None:
  """A direct caller exercising the hold conditions must be unaffected.

  Every other test in this file calls ``_grasp_gate`` without a workspace, and so
  does any future caller that only wants the gate's three hold conditions. The
  fourth is opt-in by parameter, not a silent new default.
  """
  _seed_collector_buffers(num_envs=2)
  env = _gate_env(
    ep_len=torch.tensor([5, 5]),
    held=torch.tensor([True, True]),
    n_tips=torch.tensor([2, 2]),
  )

  failed = _grasp_gate(env, settle_steps=5, hold_steps=60)

  assert failed.tolist() == [False, False]
  assert collector._candidate_valid.tolist() == [True, True]


def _drive_window(
  env,
  *,
  settle_steps: int,
  hold_steps: int,
  held=lambda step, n: torch.ones(n, dtype=torch.bool, device=DEVICE),
  n_tips=lambda step, n: torch.full((n,), 2, dtype=torch.long, device=DEVICE),
  palm_frame_x=lambda step, n: torch.full(
    (n,), _PALM_X_SAFE, dtype=torch.float32, device=DEVICE
  ),
  min_tip_contacts: int = 2,
  tip_contact_frac: float = 0.5,
  min_palm_frame_x: float = 0.04,
):
  """Run the gate over a whole episode, one step at a time.

  ``step`` is the episode step the gate sees (1-based, as ``episode_length_buf``
  is before it is zeroed). Returns the first step each env was killed on, or
  ``None`` if it rode out the window.

  The defaults are the shipped ones, so a test that says nothing about a condition
  is exercising the configuration the collector actually runs: 2 fingertips, a
  0.04 m palm-frame floor, and a cube held clear of the palm.
  """
  n = env.num_envs if hasattr(env, "num_envs") else env.scene.env_origins.shape[0]
  death = [None] * n
  for step in range(1, settle_steps + hold_steps + 1):
    env.episode_length_buf[:] = step
    _set_found(
      env, held(step, n), n_tips(step, n), palm_frame_x=palm_frame_x(step, n)
    )
    failed = _grasp_gate(
      env,
      settle_steps=settle_steps,
      hold_steps=hold_steps,
      min_tip_contacts=min_tip_contacts,
      tip_contact_frac=tip_contact_frac,
      min_palm_frame_x=min_palm_frame_x,
    )
    for i in failed.nonzero(as_tuple=False).flatten().tolist():
      if death[i] is None:
        death[i] = step
  return death


# ── row layout ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("n_joints", (20, 21))
def test_row_slices_tile_the_row_without_gaps(n_joints: int) -> None:
  """Every column belongs to exactly one field, in the documented order.

  An overlap or a gap shifts the object pose and the trailing scalars by a
  column, which still produces a well-shaped array -- the collector and the
  consumer would simply disagree about what each number means.
  """
  cols = grasp_row_slices(n_joints)
  covered: list[int] = []
  for name in (
    "joint_pos",
    "object_pos",
    "object_quat",
    "hand_y_deg",
    "size_scale",
    "mass_kg",
    "axis_idx",
  ):
    field = cols[name]
    assert field.step is None
    covered.extend(range(field.start, field.stop))
  assert sorted(covered) == list(range(grasp_row_width(n_joints)))


def test_collector_row_layout_round_trips_through_the_grasp_loader(tmp_path) -> None:
  """A row written through ``grasp_row_slices`` reads back through the loader.

  This is the real contract: the collector writes rows with the slices, but the
  tuning path (and anything re-reading a one-row cache as a grasp file) parses
  them with ``load_npy_grasp_file``, which positions every field from the joint
  count alone.
  """
  row = np.zeros(grasp_row_width(N_JOINTS), dtype=np.float32)
  row[COLS["joint_pos"]] = np.arange(N_JOINTS) * 0.01
  row[COLS["object_pos"]] = (0.1, 0.2, 0.3)
  row[COLS["object_quat"]] = (0.5, 0.5, 0.5, 0.5)
  row[COLS["hand_y_deg"]] = -90.0
  row[COLS["size_scale"]] = 1.25
  row[COLS["mass_kg"]] = 0.1
  row[COLS["axis_idx"]] = 2.0
  path = tmp_path / "row.npy"
  np.save(path, row)

  grasp = load_npy_grasp_file(
    path, robot_root_pos=(0.0, 0.0, 0.5), sim_joint_names=GAIA_PRO_SIM_JOINT_NAMES_21
  )

  assert grasp["object_init_state"].pos == pytest.approx((0.1, 0.2, 0.3))
  assert grasp["object_init_state"].rot == pytest.approx((0.5, 0.5, 0.5, 0.5))
  assert grasp["hand_y_deg"] == pytest.approx(-90.0)
  assert grasp["size_scale"] == pytest.approx(1.25)
  assert grasp["mass_kg"] == pytest.approx(0.1)
  assert grasp["axis_idx"] == 2
  joints = list(grasp["robot_init_state"].joint_pos.items())
  assert len(joints) == N_JOINTS
  # Order is the file's, not the dict's: the first key is thumb_joint_1 and the
  # values march by the 0.01 the row was filled with.
  assert joints[0][0] == ".*_thumb_joint_1"
  assert joints[0][1] == pytest.approx(0.0)
  assert joints[-1][1] == pytest.approx((N_JOINTS - 1) * 0.01)


# ── cache resolution ───────────────────────────────────────────────────────


def test_resolve_grasp_cache_picks_the_largest_n(tmp_path) -> None:
  for n in (5, 20000, 7):
    (tmp_path / f"{GRASP_CACHE_STEM}_n{n}.npy").touch()
  resolved = resolve_grasp_cache(tmp_path)
  assert resolved is not None
  assert resolved.name == f"{GRASP_CACHE_STEM}_n20000.npy"


def test_resolve_grasp_cache_is_none_without_a_cache(tmp_path) -> None:
  assert resolve_grasp_cache(tmp_path) is None


def test_resolve_grasp_cache_survives_an_unparseable_suffix(tmp_path) -> None:
  """A stray ``_n``-suffixed file must not outrank a real one, nor take training down."""
  (tmp_path / f"{GRASP_CACHE_STEM}_n20000.npy").touch()
  (tmp_path / f"{GRASP_CACHE_STEM}_nbackup.npy").touch()
  resolved = resolve_grasp_cache(tmp_path)
  assert resolved is not None
  assert resolved.name == f"{GRASP_CACHE_STEM}_n20000.npy"


def test_resolve_grasp_cache_ignores_every_other_familys_cache(tmp_path) -> None:
  """A cache is only valid for the family it was collected on -- prove the search

  knows that. ``reset_grasp_from_cache`` writes the row's **object pose** onto
  whatever the scene built, so replaying the cube's 20 000 rows onto a 140 mm
  hammer puts the object at a cube grasp on every reset: the hand closes on air
  and the run trains from a dropped object, with nothing reporting why. It is a
  silent failure, and it is the one that actually happened the day the hammer
  replaced the cube as ``TRAINED_FAMILY`` -- the cache on disk was the cube's.

  Written against the registry rather than against a filename, so it keeps its
  meaning when the trained family moves again: every other family's glob is laid
  down in the cache dir, and the trained family must not see any of them.
  """
  others = [f for f in SHAPE_FAMILIES if f.name != TRAINED_FAMILY]
  assert others, "an empty registry would make this test vacuous"
  for family in others:
    (tmp_path / family.cache_glob.replace("*", "20000")).touch()

  assert resolve_grasp_cache(tmp_path) is None


def test_the_collected_cache_is_found_under_the_trained_familys_name(tmp_path) -> None:
  """One stem, two ends: what the collector writes is what the resolver globs.

  The pair is what a cache *is* -- the collector's output name is never read back
  by the collector, so a drift between the two ends is invisible until a fresh
  training run quietly falls back to the single tuned grasp instead of the
  distribution someone spent a GPU-hour collecting.

  The stem is also checked against ``shape_families``' ``cache_glob`` -- not for
  equality (the trained cube's cache predates per-family naming and legitimately
  has no suffix), but for **overlap**: no name the trained family can produce may
  be matched by another family's glob, or a cache becomes readable by two
  families and the isolation above stops holding.
  """
  names = [grasp_cache_filename(TRAINED_FAMILY, 20000), GRASP_CACHE_STEM + "_n1.npy"]
  for family in SHAPE_FAMILIES:
    if family.name == TRAINED_FAMILY:
      continue
    assert not any(fnmatch(name, family.cache_glob) for name in names), (
      f"a {TRAINED_FAMILY} cache named {names[0]} also matches {family.name}'s "
      f"glob {family.cache_glob!r}"
    )

  # The round trip: the name the collector writes is matched by the glob the
  # resolver searches, and it comes back out.
  name = grasp_cache_filename(TRAINED_FAMILY, 7)
  assert fnmatch(name, GRASP_CACHE_GLOB)
  (tmp_path / name).touch()
  resolved = resolve_grasp_cache(tmp_path)
  assert resolved is not None and resolved.name == name


# ── event wiring ───────────────────────────────────────────────────────────


def _events(grasp_cache_file=None):
  return build_pose_reach_events(
    robot_friction_geoms=(".*palm_.*",),
    robot_geom_size_geoms=(".*finger[1-5]_link[2-3]_col",),
    contact_params_palm_thumb_geoms=("right_palm_collision",),
    contact_params_finger_geoms=(".*finger[2-5]_link[2-4]_col",),
    reset_joint_position_range=None,
    grasp_cache_file=grasp_cache_file,
  )


def test_no_cache_keeps_the_historical_resets() -> None:
  """The fallback path must stay byte-for-byte the old behaviour.

  ``cache/*.npy`` is gitignored, so CI and every fresh checkout take this branch
  -- it is the one that has to keep working, not the one that gets exercised.
  """
  events = _events(None)
  for key in _HISTORICAL_RESETS:
    assert key in events
  assert "reset_grasp_from_cache" not in events


def test_cache_replaces_all_three_resets() -> None:
  """Leaving any one of them in would re-randomize the sampled grasp.

  ``reset_object_pose`` in particular runs after the cache event in dict order and
  would overwrite the cube attitude with a fresh uniform draw -- reinstating
  exactly the unvalidated (joints, cube) pair the cache exists to remove.
  """
  events = _events("cache/cube_grasps_gaiapro_n100.npy")
  for key in _HISTORICAL_RESETS:
    assert key not in events
  assert events["reset_grasp_from_cache"].mode == "reset"
  assert (
    events["reset_grasp_from_cache"].params["cache_file"]
    == "cache/cube_grasps_gaiapro_n100.npy"
  )


# ── consumer ───────────────────────────────────────────────────────────────


def test_reset_from_cache_writes_the_row_onto_hand_and_cube(tmp_path) -> None:
  """One row, one env: every write is checked against the numbers it came from.

  A single env on purpose. The reset draws a row *per env independently*, so a
  multi-row cache would need the test to know which row each env drew -- it can
  only assert against row ``i`` for env ``i`` if the draw happens to be the
  identity, which it usually is not.
  """
  path = tmp_path / "g.npy"
  np.save(path, _rows(1))
  row = torch.tensor(_rows(1))
  env = _cache_env(num_envs=1, origins_z=0.5)
  env.scene["robot"].data.default_root_state[:, 0:3] = torch.tensor(
    (1.0, 2.0, 0.5)
  )

  reset_grasp_from_cache(env, None, path, wrist_pitch_range=(0.0, 0.0))

  robot = env.scene["robot"]
  written_joints = robot.last_written_joint_state
  assert written_joints is not None
  # Joints: the row's, untouched by the wrist randomization.
  assert torch.allclose(written_joints[0], row[:, COLS["joint_pos"]])
  assert torch.all(written_joints[1] == 0.0)

  # Hand root: the default pose plus this env's origin, at the row's Y angle.
  hand_pose = robot.last_written_mocap_pose
  assert hand_pose is not None
  assert torch.allclose(hand_pose[0][:, :3], torch.tensor([[1.0, 2.0, 1.0]]))
  assert torch.allclose(robot.data.mocap_pos[:, 0, :], torch.tensor([[1.0, 2.0, 1.0]]))
  assert torch.allclose(
    hand_pose[0][:, 3:7], _rot_y_quat(-90.0), atol=1e-6
  )

  # Cube: the row's pose plus the origin -- LOCAL in, LOCAL out, one origin added.
  # Read out of qpos at the held family's own address rather than off a recorded
  # call: the accessor's whole job is picking that address, so a fake that
  # reported the last call it saw would pass with the address wrong.
  obj_pose = read_fake_object_pose(env)
  assert torch.allclose(
    obj_pose[:, :3], row[:, COLS["object_pos"]] + torch.tensor((0.0, 0.0, 0.5))
  )
  assert torch.allclose(obj_pose[:, 3:7], row[:, COLS["object_quat"]])
  layout = get_active_object_layout(env)
  assert torch.all(env.sim.data.qvel[:, layout.v_adr[layout.shape_ids[0]]] == 0.0)


def test_wrist_pitch_carries_the_cube_rigidly(tmp_path) -> None:
  """The point of the carry: the cube keeps its pose *in the hand's frame*.

  The historical reset pitched the wrist and left the cube where it was, which
  tore the grasp apart before the episode began. Here the relative pose must be
  invariant, whatever the pitch.
  """
  path = tmp_path / "g.npy"
  np.save(path, _rows(1))
  rows = torch.tensor(_rows(1))
  env = _cache_env(num_envs=1)
  env.scene["robot"].data.default_root_state[:, 0:3] = torch.tensor((1.0, 2.0, 0.5))

  reset_grasp_from_cache(env, None, path, wrist_pitch_range=(0.6, 0.6))

  hand_pos = torch.tensor([[1.0, 2.0, 0.5]])
  q_old = _rot_y_quat(-90.0)  # the row's hand_y_deg, in degrees
  q_new = env.scene["robot"].last_written_mocap_pose[0][:, 3:7]
  # The pitch really happened.
  assert not torch.allclose(q_new, q_old)

  obj_pos = read_fake_object_pose(env)[:, :3]
  offset_new = quat_apply_inverse(q_new, obj_pos - hand_pos)
  offset_old = quat_apply_inverse(q_old, rows[:, COLS["object_pos"]] - hand_pos)
  assert torch.allclose(offset_new, offset_old, atol=1e-5)
  # ... and the attitude turned with the hand by the same rotation.
  obj_quat = read_fake_object_pose(env)[:, 3:7]
  expected_quat = carry_object_with_hand(
    hand_pos, q_old, q_new, rows[:, COLS["object_pos"]], rows[:, COLS["object_quat"]]
  )[1]
  assert torch.allclose(obj_quat, expected_quat, atol=1e-5)


def test_hand_root_pose_is_written_through_the_mocap_api() -> None:
  """A fixed-base hand takes its pose on ``mocap_pos``/``mocap_quat``, not qpos.

  Both the collector and ``reset_grasp_from_cache`` place the hand every reset,
  and the two APIs are not interchangeable: mjlab raises on a root-pose write to
  a fixed-base entity, and a version of this code that fell back to it put every
  hand at the world origin while its cube sat out in its own env slot -- 25 cm
  away at the first grid spacing, which the collector measured as *zero* contacts
  on every candidate for thousands of episodes. The write has to go to mocap.
  """
  env = _cache_env(num_envs=2, origins_z=0.5)
  robot = env.scene["robot"]
  pose = torch.tensor(
    [[1.0, 2.0, 0.5, 1.0, 0.0, 0.0, 0.0], [3.0, 4.0, 0.5, 1.0, 0.0, 0.0, 0.0]]
  )

  write_hand_root_pose(robot, pose, torch.tensor([0, 1]))

  assert torch.allclose(robot.data.mocap_pos[:, 0, :], pose[:, :3])
  assert torch.allclose(robot.data.mocap_quat[:, 0, :], pose[:, 3:7])
  # A floating-base hand (a different hand asset) keeps the root-state path.
  floating = FakeAsset(
    num_envs=2, geom_offset=0, body_offset=0, joint_offset=0, device=DEVICE
  )
  write_hand_root_pose(floating, pose, torch.tensor([0, 1]))
  assert torch.allclose(floating.data.root_link_pose_w, pose)
  with pytest.raises(ValueError, match="fixed-base"):
    robot.write_root_link_pose_to_sim(pose, env_ids=torch.tensor([0, 1]))


def test_wrong_hand_cache_is_rejected(tmp_path) -> None:
  """A 20-joint cache read as 21 would slice real joints and invent a cube pose."""
  path = tmp_path / "g.npy"
  wide = np.zeros((2, grasp_row_width(20)), dtype=np.float32)
  np.save(path, wide)
  env = _cache_env(num_envs=2)

  with pytest.raises(ValueError, match="expected an \\(N, 32\\) grasp cache"):
    reset_grasp_from_cache(env, None, path)


# ── collector ──────────────────────────────────────────────────────────────


def _sampling_env(num_envs: int = 2) -> SimpleNamespace:
  env = _cache_env(num_envs)
  robot = env.scene["robot"]
  robot.data.default_joint_pos[:] = 0.0
  robot.data.soft_joint_pos_limits[:] = torch.tensor((-1.0, 1.0))
  term = SimpleNamespace(cfg=SimpleNamespace(action_scale=0.5))
  env.action_manager = SimpleNamespace(get_term=lambda name: term)
  return env


def test_candidate_sampling_is_commandable_by_one_constant_action() -> None:
  """Every sampled pose must be reachable by a single action within ``[-1, 1]``.

  Otherwise the hold window would test a pose the constant action cannot hold,
  and the row would record a state the collector never validated.
  """
  _seed_collector_buffers(num_envs=64)
  env = _sampling_env(num_envs=64)
  for _ in range(5):
    _sample_grasp_candidate(env, None, joint_perturb=0.15)

  q_cmd = get_commanded_joint_targets()
  assert q_cmd is not None
  delta = (q_cmd - env.scene["robot"].data.default_joint_pos) / 0.5
  assert torch.all(delta.abs() <= 1.0)
  assert torch.allclose(
    env.scene["robot"].last_written_joint_state[0], q_cmd
  )


def test_candidate_sampling_clamps_jitter_to_the_action_reach() -> None:
  """A perturbation larger than ``action_scale`` is trimmed, not silently tested."""
  _seed_collector_buffers(num_envs=64)
  env = _sampling_env(num_envs=64)
  _sample_grasp_candidate(env, None, joint_perturb=5.0)
  q_cmd = get_commanded_joint_targets()
  assert q_cmd is not None
  assert torch.all((q_cmd - env.scene["robot"].data.default_joint_pos).abs() <= 0.5 + 1e-6)


def test_required_tip_hits_is_a_ceiling_of_the_fraction() -> None:
  """The threshold is the smallest hit count that *reaches* the fraction."""
  assert _required_tip_hits(60, 0.5) == 30
  assert _required_tip_hits(60, 1.0) == 60
  assert _required_tip_hits(60, 0.0) == 0
  # 0.51 x 60 = 30.6: 30 steps is short of the fraction, 31 is not.
  assert _required_tip_hits(60, 0.51) == 31


def test_gate_accepts_a_candidate_that_keeps_a_fingertip_on_the_cube() -> None:
  """The measured shape of this task's own grasp: held, with one fingertip.

  The tuned grasp carry exactly one fingertip at the snapshot and only
  occasionally two, so a per-step multi-finger rule rejects the very grasp the
  cache is meant to contain. One fingertip for half the window is the criterion
  those measurements support.
  """
  _seed_collector_buffers(num_envs=1)
  env = _gate_env(
    ep_len=torch.tensor([1]), held=torch.tensor([True]), n_tips=torch.tensor([2])
  )
  death = _drive_window(
    env, settle_steps=5, hold_steps=60, n_tips=lambda step, n: torch.full((n,), 2)
  )
  assert death == [None]
  assert int(collector._tip_hits[0]) == 60
  assert int(collector._hold_steps[0]) == 60
  assert bool(collector._candidate_valid[0])


def test_gate_kills_a_cube_resting_on_an_open_palm() -> None:
  """The case the fingertip rule exists for: held, but nothing gripping it.

  ``object_held`` counts palm contact, so a candidate that never gets a finger
  on the cube passes it at every single step. The kill is also early -- once the
  remaining steps cannot supply the missing hits the outcome is settled, and the
  candidate does not deserve the rest of the window.

  The cube is held clear of the palm here on purpose, so this stays a test *of the
  fingertip tally*: down on the palm it would die on the first strict step and the
  early-kill arithmetic this asserts would never run. The cube-position condition
  has its own tests below.
  """
  _seed_collector_buffers(num_envs=1)
  env = _gate_env(
    ep_len=torch.tensor([1]), held=torch.tensor([True]), n_tips=torch.tensor([0])
  )
  death = _drive_window(
    env, settle_steps=5, hold_steps=60, n_tips=lambda step, n: torch.zeros(n, dtype=torch.long)
  )
  # 30 hits are required and none are coming: the gate can give up as soon as
  # fewer than 30 steps remain, i.e. on the 31st step of the hold. A window that
  # simply ran to the end would report 65.
  assert death == [5 + 31]
  assert not bool(collector._candidate_valid[0])


def test_gate_kills_a_cube_the_palm_is_carrying() -> None:
  """The condition the fingertip tally cannot express.

  Three fingertips on the cube and the hold intact at every step, so both of the
  older conditions pass -- but the cube's centre sits 0.02 m out along the palm
  normal, which is where a 43 mm cube resting on the palm face sits. A finger
  resting on a cube the palm is holding up is exactly the state a fingertip count
  reads as a grasp.

  Killed on the first strict step, not at the end: the condition is per-step, so
  there is nothing to tally and no reason to burn the window. That step is
  ``ep_len == settle_steps`` -- the palm stops being excused one step before the
  tally starts counting (``ep_len > settle_steps``), which is the stricter of the
  two boundaries and is what the dead-on-arrival case below pins.
  """
  _seed_collector_buffers(num_envs=1)
  env = _gate_env(
    ep_len=torch.tensor([1]),
    held=torch.tensor([True]),
    n_tips=torch.tensor([3]),
    palm_frame_x=torch.tensor([0.02]),
  )
  death = _drive_window(
    env,
    settle_steps=5,
    hold_steps=60,
    palm_frame_x=lambda step, n: torch.full((n,), 0.02),
  )
  assert death == [5]
  assert not bool(collector._candidate_valid[0])


def test_gate_one_dip_onto_the_palm_is_enough_to_kill() -> None:
  """Per-step, not a fraction of the window -- the asymmetry with the tally.

  A candidate that keeps the cube clear of the palm for 59 of the 60 hold steps
  and lets it settle onto the palm on one of them still dies: a cube resting on a
  surface that cannot manipulate it is not a transient to be averaged away, it is
  the state the reward prices. Contrast
  ``test_gate_accepts_exactly_the_required_fraction_and_no_less``, where an
  intermittent fingertip count is tolerated by design.
  """
  _seed_collector_buffers(num_envs=1)
  env = _gate_env(
    ep_len=torch.tensor([1]), held=torch.tensor([True]), n_tips=torch.tensor([3])
  )
  death = _drive_window(
    env,
    settle_steps=5,
    hold_steps=60,
    palm_frame_x=lambda step, n: torch.where(
      torch.tensor(step == 35), torch.full((n,), 0.02), torch.full((n,), _PALM_X_SAFE)
    ),
  )
  assert death == [35]
  assert not bool(collector._candidate_valid[0])


def test_gate_accepts_a_cube_just_clear_of_the_palm() -> None:
  """The threshold is a threshold, not "the cube must be out at the fingertips".

  A fingertip grasp that lets the cube settle deeper toward the palm heel is a
  real grasp, and 0.045 m against the shipped 0.04 m floor is clear of it. Pinned
  because a threshold read as a target would reject this candidate -- the
  reference itself settles near 0.071, so the whole acceptance rate depends on the
  floor being a floor.

  The 5 mm of daylight is the point: this candidate sits *below* every draw of the
  tuned grasp, which is exactly the class the floor was lowered to admit on
  2026-10-12.
  """
  _seed_collector_buffers(num_envs=1)
  env = _gate_env(
    ep_len=torch.tensor([1]),
    held=torch.tensor([True]),
    n_tips=torch.tensor([2]),
    palm_frame_x=torch.tensor([0.045]),
  )
  death = _drive_window(
    env,
    settle_steps=5,
    hold_steps=60,
    palm_frame_x=lambda step, n: torch.full((n,), 0.045),
  )
  assert death == [None]
  assert bool(collector._candidate_valid[0])


def test_gate_is_loose_about_the_cube_position_while_settling() -> None:
  """The grace period covers this condition too, and stops at the boundary.

  A candidate seating under its command may legitimately still have the cube down
  on the palm for a step; judging it there would reject candidates for a transient
  of the *command*, which is the same argument the fingertip grace makes. The
  window that matters starts at ``ep_len == settle_steps``.
  """
  _seed_collector_buffers(num_envs=1)
  env = _gate_env(
    ep_len=torch.tensor([4]),
    held=torch.tensor([True]),
    n_tips=torch.tensor([2]),
    palm_frame_x=torch.tensor([0.01]),
  )
  assert not bool(_grasp_gate(env, settle_steps=5, hold_steps=60)[0])
  env.episode_length_buf[:] = 5
  _set_found(
    env,
    torch.ones(1, dtype=torch.bool),
    torch.full((1,), 2, dtype=torch.long),
    palm_frame_x=torch.tensor([0.01]),
  )
  assert bool(_grasp_gate(env, settle_steps=5, hold_steps=60)[0])


def test_gate_raises_when_no_body_matches_the_palm_pattern() -> None:
  """Fail loudly, for the same reason the fingertip sensor does.

  Without a palm body there is no frame to express the cube's position in, and an
  unmatched pattern would otherwise reach ``int(palm_ids[0])`` and die on an
  ``IndexError`` from a list that has nothing to do with the mistake. A gate that
  cannot read this condition would accept every palm cradle, so a silent pass is
  worse here than a crash.
  """
  _seed_collector_buffers(num_envs=1)
  env = _gate_env(
    ep_len=torch.tensor([1]), held=torch.tensor([True]), n_tips=torch.tensor([2])
  )
  env.scene["robot"].find_bodies = lambda pattern: ([], [])
  with pytest.raises(RuntimeError, match="palm_body_pattern"):
    _grasp_gate(env, settle_steps=5, hold_steps=60)


def test_gate_accepts_exactly_the_required_fraction_and_no_less() -> None:
  """Half the window is enough; one step short of half is not.

  The first hold step is episode step 6, so env 0 gets contact on 30 of the 60
  hold steps and env 1 on 29. Env 1 is not killed before the end -- with 29 hits
  in hand there is still one step left that could make it 30 -- so this also
  pins that the early kill never fires one step too soon.
  """
  _seed_collector_buffers(num_envs=2)
  env = _gate_env(
    ep_len=torch.tensor([1, 1]),
    held=torch.tensor([True, True]),
    n_tips=torch.tensor([0, 0]),
  )

  def tips(step: int, n: int) -> torch.Tensor:
    hold_step = step - 5  # 1 on the first step the gate tallies
    # 2 or 0, not 1 or 0: the shipped threshold is ``min_tip_contacts = 2``.
    return torch.tensor([hold_step <= 30, hold_step <= 29], dtype=torch.long)[:n] * 2

  death = _drive_window(env, settle_steps=5, hold_steps=60, n_tips=tips)
  assert death == [None, 65]
  assert int(collector._tip_hits[0]) == 30
  assert int(collector._tip_hits[1]) == 29
  assert bool(collector._candidate_valid[0])
  assert not bool(collector._candidate_valid[1])


def test_gate_rejects_a_cube_that_is_dropped() -> None:
  _seed_collector_buffers(num_envs=1)
  env = _gate_env(
    ep_len=torch.tensor([10]), held=torch.tensor([False]), n_tips=torch.tensor([0])
  )
  assert bool(_grasp_gate(env, settle_steps=5)[0])


def test_gate_is_loose_during_settling_but_not_about_dropping() -> None:
  """Fingertips are not required while seating; contact still is."""
  _seed_collector_buffers(num_envs=2)
  env = _gate_env(
    ep_len=torch.tensor([1, 1]),
    held=torch.tensor([True, False]),
    n_tips=torch.tensor([0, 0]),
  )
  failed = _grasp_gate(env, settle_steps=5)
  assert not bool(failed[0])
  assert bool(failed[1])


def test_candidate_is_snapshotted_at_the_settle_boundary(tmp_path) -> None:
  """The row is the *settled* state, read from the live sim -- not the command.

  A saver reading the sim during the reset would see the next episode's sample
  (or the untouched default), so the snapshot has to happen while the episode
  that earned it is still on the sim.
  """
  _seed_collector_buffers(num_envs=2)
  env = _gate_env(
    ep_len=torch.tensor([4, 5]),
    held=torch.tensor([True, True]),
    n_tips=torch.tensor([2, 2]),
  )
  # The joints and the cube the sim is actually in, which differ from the
  # command the collector sampled -- that is the whole point of measuring.
  env.scene["robot"].data.joint_pos[:] = torch.arange(N_JOINTS) * 0.02
  # The object pose is read through ``mdp.active_object``, which reads ``xpos``/
  # ``xquat`` -- the lagging derived state the snapshot deliberately keeps, not a
  # cached last-write. Writing the sim is therefore what "the sim is in this
  # state" means here; writing the entity's own buffer would test nothing.
  env.sim.data.xpos[:, 0] = torch.tensor((3.0, 4.0, 5.0))
  env.scene.env_origins[:, 2] = 0.5

  # Env 1 is on the boundary (5) and env 0 is still seating (4), so only env 1 is
  # captured -- the snapshot is the transition, not "every env, every step".
  _grasp_gate(env, settle_steps=5, hold_steps=60)
  assert int(collector._settled) == 1
  assert collector._candidate_valid.tolist() == [False, True]

  # Env 0 then rides out the same window without ever having been snapshotted --
  # a candidate that was sampled too late to have a settled state to record.
  # Surviving is not the same as having something to commit.
  for step in range(6, 66):
    env.episode_length_buf[:] = step
    _set_found(
      env,
      torch.ones(2, dtype=torch.bool),
      torch.full((2,), 2, dtype=torch.long),
    )
    _grasp_gate(env, settle_steps=5, hold_steps=60)
  assert collector._candidate_valid.tolist() == [False, True]
  assert int(collector._tip_hits[1]) == 60

  env.episode_length_buf[:] = env.max_episode_length
  _save_stable_grasp(env, None, hold_steps=60, tip_contact_frac=0.5)
  collected, target, _, done, episodes, settled = _get_buffers()
  assert settled == 1
  assert collected is not None
  assert collected.shape[0] == 1
  assert torch.allclose(
    collected[0, COLS["joint_pos"]], torch.arange(N_JOINTS) * 0.02
  )
  assert torch.allclose(
    collected[0, COLS["object_pos"]], torch.tensor((3.0, 4.0, 4.5))
  )
  assert collected[0, COLS["hand_y_deg"]] == pytest.approx(-90.0)
  # Both are echoed from the tuned grasp, so a re-tune carries into the rows
  # instead of being flattened to a collector default -- asserted against the
  # constants, not literals, for the same reason. (``size_scale`` used to be a
  # literal 1.0, which only passed because the 215 mm hammer's was 1.0 too.)
  assert collected[0, COLS["size_scale"]] == pytest.approx(
    GAIAPRO_POSE_REACH_SIZE_SCALE
  )
  assert collected[0, COLS["mass_kg"]] == pytest.approx(
    GAIAPRO_POSE_REACH_OBJECT_MASS_KG
  )
  assert not done
  assert episodes == 2


def test_saver_commits_only_candidates_that_survived(tmp_path) -> None:
  """Surviving the window and still being valid are both required."""
  _seed_collector_buffers(num_envs=3)
  env = _gate_env(
    ep_len=torch.tensor([1, 1, 1]),
    held=torch.tensor([True, True, True]),
    n_tips=torch.tensor([2, 2, 2]),
  )
  for step in range(1, 65):
    env.episode_length_buf[:] = step
    _set_found(
      env, torch.ones(3, dtype=torch.bool), torch.full((3,), 2, dtype=torch.long)
    )
    _grasp_gate(env, settle_steps=5, hold_steps=60)
  # All three reach the last step, but env 1 has let the cube go by then.
  env.episode_length_buf[:] = 65
  _set_found(
    env,
    torch.tensor([True, False, True]),
    torch.full((3,), 2, dtype=torch.long),
  )
  _grasp_gate(env, settle_steps=5, hold_steps=60)

  _save_stable_grasp(env, None, hold_steps=60, tip_contact_frac=0.5)
  collected, _, _, _, episodes, _ = _get_buffers()
  assert collected is not None
  assert collected.shape[0] == 2
  assert episodes == 3


def test_saver_re_checks_the_fingertip_fraction_before_committing() -> None:
  """The gate's early-kill arithmetic is not what decides the file.

  Two candidates ride out the whole window; one is a single step short of the
  fraction. The saver is the last place that can notice, and it is the function
  whose output is the cache, so it re-derives the threshold rather than trusting
  a window that happened not to be killed.
  """
  _seed_collector_buffers(num_envs=2)
  env = _gate_env(
    ep_len=torch.tensor([5, 5]),
    held=torch.tensor([True, True]),
    n_tips=torch.tensor([2, 2]),
  )
  _grasp_gate(env, settle_steps=5, hold_steps=60)  # snapshots both
  collector._tip_hits[:] = torch.tensor([29, 30])
  env.episode_length_buf[:] = 65

  _save_stable_grasp(env, None, hold_steps=60, tip_contact_frac=0.5)
  collected, _, _, _, _, _ = _get_buffers()
  assert collected is not None
  assert collected.shape[0] == 1


def test_saver_does_not_re_commit_a_stale_candidate() -> None:
  """A flag left over from one episode must not leak into the next."""
  _seed_collector_buffers(num_envs=1)
  env = _gate_env(
    ep_len=torch.tensor([5]),
    held=torch.tensor([True]),
    n_tips=torch.tensor([2]),
  )
  _grasp_gate(env, settle_steps=5, hold_steps=60)
  assert bool(collector._candidate_valid[0])

  # The episode dies early; a later reset must not offer the old snapshot again.
  env.episode_length_buf[:] = 20
  _save_stable_grasp(env, None, hold_steps=60, tip_contact_frac=0.5)
  assert not bool(collector._candidate_valid[0])
  env.episode_length_buf[:] = 65
  _save_stable_grasp(env, None, hold_steps=60, tip_contact_frac=0.5)
  collected, _, _, _, _, _ = _get_buffers()
  assert collected is not None
  assert collected.shape[0] == 0


def test_reset_commits_before_it_resamples() -> None:
  """The order inside the reset event is what makes the collection work.

  ``EventManager.apply`` runs reset terms in registration order, so registering
  the sampler and the saver as two events let the sampler clear the window tally
  before the saver read it -- thousands of episodes, every condition satisfied,
  zero grasps collected. The two now live in one function whose body fixes the
  order, and this pins it: after a reset, the row is already in the buffer and
  the tally that earned it has been cleared for the next candidate.
  """
  _seed_collector_buffers(num_envs=1)
  env = _sampling_env(num_envs=1)
  env.episode_length_buf = torch.tensor([5])
  env.max_episode_length = 65
  _set_found(
    env, torch.tensor([True]), torch.tensor([1], dtype=torch.long)
  )
  _grasp_gate(env, settle_steps=5, hold_steps=60)
  collector._tip_hits[:] = 30
  env.episode_length_buf[:] = 65

  _reset_episode(env, None, hold_steps=60, tip_contact_frac=0.5)

  collected, _, _, _, _, _ = _get_buffers()
  assert collected is not None
  assert collected.shape[0] == 1, "the finished episode must be committed"
  assert int(collector._tip_hits[0]) == 0, "the next candidate starts clean"
  assert int(collector._hold_steps[0]) == 0
  assert not bool(collector._candidate_valid[0])


# ── action term ────────────────────────────────────────────────────────────


def _action_term(
  num_envs: int = 2, warmup_time_s: float = 0.4, reset_reference: bool = False
):
  robot = FakeAsset(
    num_envs=num_envs,
    geom_offset=0,
    body_offset=0,
    joint_offset=0,
    num_joints=4,
    device=DEVICE,
  )
  robot.data.default_joint_pos[:] = 0.0
  robot.data.soft_joint_pos_limits[:] = torch.tensor((-1.5, 1.5))
  env = SimpleNamespace(
    scene={"robot": robot},
    num_envs=num_envs,
    device=DEVICE,
    episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
    step_dt=0.05,
  )
  cfg = JointPositionOffsetEMAActionCfg(
    entity_name="robot",
    actuator_names=(".*",),
    action_scale=0.5,
    ema_alpha=0.5,
    warmup_time_s=warmup_time_s,
    reset_reference=reset_reference,
  )
  return cfg.build(env), env, robot


def test_warmup_holds_the_pose_the_reset_wrote() -> None:
  """Warmup must not drag a sampled grasp back to the tuned pose.

  ``ManagerBasedRlEnv._reset_idx`` runs the reset events before the action
  manager's reset, so the joints present at reset ARE the episode's initial
  state. Holding the *default* instead would erase the cache's joint diversity
  within the first 8 control steps of every episode -- the cache would look
  installed and do nothing.
  """
  term, env, robot = _action_term(num_envs=2)
  robot.data.joint_pos[:] = torch.tensor((0.4, -0.2, 0.0, 0.1))

  term.reset(torch.tensor([0, 1]))
  term.process_actions(torch.zeros(2, 4))

  assert torch.allclose(
    term.processed_action, torch.tensor((0.4, -0.2, 0.0, 0.1)).expand(2, 4)
  )
  # ... and the default is what a fresh term (no reset yet) falls back to.
  fresh, _, _ = _action_term(num_envs=2)
  assert torch.all(fresh.processed_action == 0.0)


def _past_warmup(env, term, steps: int = 1, action: torch.Tensor | None = None) -> None:
  """Advance the clock past warmup, then step the term ``steps`` times.

  Once the episode is longer than the warmup window ``process_actions`` stops
  returning ``_warmup_target`` wholesale and starts applying the action to the
  reference, which is the behaviour these two branches differ in.
  """
  env.episode_length_buf[:] = int(term._warmup_time_s / env.step_dt) + steps
  if action is None:
    action = torch.zeros(env.num_envs, 4)
  for _ in range(steps):
    term.process_actions(action)


def test_reset_reference_keeps_a_row_the_default_cannot_reach() -> None:
  """A zero action must hold the sampled row, not walk back to the default pose.

  This is the whole reason the flag exists. ``process_actions`` clamps the action
  to +/-1, so the reachable set is ``reference +/- action_scale``: a row further
  than that from ``default_joint_pos`` is **uncommandable**, and nothing raises --
  the PD target simply heads elsewhere once warmup ends, and training reports it
  as a grasp that will not stay. An external search such as the lightning route
  has no reason to return rows near the hand's default posture, so the reference
  has to be the row.
  """
  row = torch.tensor((1.2, -0.2, 0.0, 0.1)).expand(2, 4)
  assert row.abs().max() > 0.5, "the fixture must be outside the default's reach"

  held, env, robot = _action_term(num_envs=2, reset_reference=True)
  robot.data.joint_pos[:] = row
  held.reset(torch.tensor([0, 1]))
  _past_warmup(env, held, steps=3)
  assert torch.allclose(held.processed_action, row), "the row must be held exactly"
  assert torch.all(held.command_to_action(row) == 0.0)

  # The same row under the historical reference: warmup still holds it (that part
  # is unconditional), then the target decays toward the default.
  drifted, env2, robot2 = _action_term(num_envs=2, reset_reference=False)
  robot2.data.joint_pos[:] = row
  drifted.reset(torch.tensor([0, 1]))
  _past_warmup(env2, drifted, steps=3)
  assert not torch.allclose(drifted.processed_action, row)
  assert drifted.processed_action.abs().max() < 0.2

  # ... and no *action* can reach it either: commanded to hold the row, the
  # out-of-reach joint saturates at +1 and the hand settles a whole action_scale
  # short of where the row put it. This is the failure that trains silently.
  best_effort = drifted.command_to_action(row)
  assert best_effort[0, 0] == 1.0, "the out-of-reach joint must saturate"
  _past_warmup(env2, drifted, steps=40, action=best_effort)
  assert drifted.processed_action[0, 0] == pytest.approx(0.5, abs=1e-6)
  assert drifted.processed_action[0, 0] != pytest.approx(row[0, 0], abs=1e-3)


def test_command_to_action_inverts_the_target_relation() -> None:
  """Feeding the action back through ``process_actions`` returns the pose.

  The pose the episode starts from, to be exact. ``process_actions`` ignores the
  action while warming up and holds ``_warmup_target`` instead, so the round trip
  is only the identity for a command equal to that hold pose -- which is precisely
  the case the collector relies on, and the reason it commands the pose it sampled
  rather than re-deriving one from the sim.
  """
  term, env, robot = _action_term(num_envs=2)
  target = torch.tensor((0.3, -0.25, 0.0, 0.45)).expand(2, 4)
  # What the reset events would have written for this episode.
  robot.data.joint_pos[:] = target

  term.reset(torch.tensor([0, 1]))
  term.process_actions(term.command_to_action(target))

  assert torch.allclose(term.processed_action, target, atol=1e-6)


# ---------------------------------------------------------------------------
# Play mode reaches the cache too (2026-10-13).
# ---------------------------------------------------------------------------


def test_play_resets_from_the_cache_like_training(monkeypatch) -> None:
  """Play must not open on an object that was never grasped.

  The no-cache reset is ``reset_object_pose``, whose object term is
  ``random_quat_uniform()`` -- the same draw ``test_cache_replaces_all_three_resets``
  is about, and in play nothing ran after it to undo it. So a play episode opened
  on a randomly *oriented* hammer sitting where the tuned grasp puts it, and
  physics took it from there: measured over 256 play resets, the object's attitude
  in the palm frame was uniform SO(3) (median pairwise angle 132.5 deg, 82 % of
  pairs past 90 deg) and it drifted 56 mm in five zero-action steps, against
  16.9 deg and 3.6 mm with the cache active. Every goal is anchored to that
  attitude, which is why play displayed goal poses -- handle parallel to the palm
  normal among them -- that the task cannot generate from a grasp.

  This pins the *search*, not just the event: ``play`` used to gate it, so a
  checkout with a cache still reached nothing.
  """
  fake = Path("cache/cube_grasps_gaiapro_hammer_n20000.npy")
  monkeypatch.setattr(env_cfgs, "resolve_grasp_cache", lambda *a, **k: fake)

  cfg = gaiapro_hand_pose_reach_env_cfg(play=True)

  for key in _HISTORICAL_RESETS:
    assert key not in cfg.events, f"{key} would re-randomize the sampled grasp"
  assert cfg.events["reset_grasp_from_cache"].params["cache_file"] == str(fake)


def test_play_can_still_opt_out_of_the_cache(monkeypatch) -> None:
  """``use_grasp_cache=False`` is the way back to the old play reset.

  Same branch ``test_no_cache_keeps_the_historical_resets`` pins at the builder
  level, reached through the environment cfg instead -- kept reachable on purpose,
  since it is the only way to make play start from the authored pose alone.
  """
  monkeypatch.setattr(
    env_cfgs, "resolve_grasp_cache", lambda *a, **k: Path("cache/never.npy")
  )

  cfg = gaiapro_hand_pose_reach_env_cfg(play=True, use_grasp_cache=False)

  for key in _HISTORICAL_RESETS:
    assert key in cfg.events
  assert "reset_grasp_from_cache" not in cfg.events


# ---------------------------------------------------------------------------
# Cache provenance, and the manifest the lightning route ships beside it
# (2026-10-13).
#
# A cache the in-repo collector wrote is trusted on its row width alone: the
# collector is the same process that will read it, and every row was measured to
# survive under the very control loop the reset hands it to. A cache produced by
# an **external** search has no such history -- a mis-framed candidate set is
# still 20000 plausible-looking rows -- so it arrives as a pair, and the second
# file is what anything downstream keys on. These tests pin that pairing: which
# file means which regime, and that tampering with either half is a build error
# rather than a training run that quietly learns nothing.
# ---------------------------------------------------------------------------


def _qualified_rows(n: int = 3) -> np.ndarray:
  """Rows that satisfy the per-row constants, unlike ``_rows``' placeholders.

  Two columns, both read from ``cache_manifest_expectations`` -- the same function
  the validator itself calls -- because the load path rejects a row whose
  ``size_scale`` or ``mass_kg`` disagrees with the asset being built. They are the
  *asset's* values, not the tuned npy's, and they move with the object: the
  ``size_scale`` column stopped being 1.0 on 2026-10-14, when the hammer went to
  the 172 mm ``画个锤子 v2`` (``HAMMER_SIZE_SCALE`` 0.99876). Reading them here
  rather than writing literals is what keeps the "good rows" good the next time
  the object changes.
  """
  rows = _rows(n)
  expectations = cache_manifest_expectations(family_of(TRAINED_FAMILY))
  rows[:, COLS["mass_kg"]] = expectations["mass_kg"]
  rows[:, COLS["size_scale"]] = expectations["size_scale"]
  return rows


def _write_cache(tmp_path: Path, rows: np.ndarray, name: str = "rows.npy") -> Path:
  """The payload alone. The caller writes the manifest if it wants one."""
  tmp_path.mkdir(parents=True, exist_ok=True)
  path = tmp_path / name
  np.save(path, rows, allow_pickle=False)
  return path


def _write_manifest(path: Path, rows: np.ndarray, **overrides) -> Path:
  """The manifest ``validate_lightning_paper_gate.py`` writes, minus the gate."""
  expectations = cache_manifest_expectations(family_of(TRAINED_FAMILY))
  manifest = {
    "schema_version": 1,
    "family_name": TRAINED_FAMILY,
    "asset_key": TRAINED_FAMILY,
    "collision_mesh_sha256": expectations["collision_mesh_sha256"],
    "joint_count": N_JOINTS,
    "row_width": grasp_row_width(N_JOINTS),
    "row_count": int(rows.shape[0]),
    "payload_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "size_scale": expectations["size_scale"],
    "mass_kg": expectations["mass_kg"],
    "qualification_status": "qualified",
    "qualification_evidence_id": "test-evidence",
    "qualified_row_count": int(rows.shape[0]),
    "min_stable_hold_s": 2.0,
    "max_initial_penetration_m": 0.001,
    "min_handle_perpendicularity_deg": 60.0,
    "min_tip_contacts": 2,
    "min_tip_contact_frac": 0.5,
  }
  manifest.update(overrides)
  sidecar = path.with_suffix(path.suffix + ".json")
  sidecar.write_text(json.dumps(manifest), encoding="utf-8")
  return sidecar


def _built(tmp_path: Path, rows: np.ndarray, **kwargs):
  """The shipped training cfg on ``rows``, with whatever overrides are asked for."""
  path = _write_cache(tmp_path, rows)
  if kwargs.pop("manifest", True):
    _write_manifest(path, rows, **kwargs.pop("manifest_overrides", {}))
  return gaiapro_hand_pose_reach_env_cfg(play=True, grasp_cache_file=str(path), **kwargs)


def test_a_manifest_less_cache_is_read_as_a_collector_cache(tmp_path: Path) -> None:
  """No manifest means the collector's regime, unchanged: no check, no reference move.

  Both halves matter. The hammer has a collector cache in use today and a
  lightning cache coming under the *same filename*, so a constant "qualified"
  could not be right for both; and flipping ``reset_reference`` without flipping
  the cache would reinterpret an already-trained policy's outputs.
  """
  rows = _qualified_rows()
  cfg = _built(tmp_path, rows, manifest=False)

  assert env_cfgs.cache_provenance_settings(str(tmp_path / "rows.npy")) == (None, False)
  assert "cache_validation" not in cfg.events["reset_grasp_from_cache"].params
  assert cfg.actions["joint_pos"].reset_reference is False


def test_a_manifest_bearing_cache_is_validated_and_moves_the_reference(
  tmp_path: Path,
) -> None:
  """The pair turns both on together, with nothing to remember at the call site."""
  rows = _qualified_rows()
  cfg = _built(tmp_path, rows)

  path = str(tmp_path / "rows.npy")
  assert env_cfgs.cache_provenance_settings(path) == ("qualified", True)
  params = cfg.events["reset_grasp_from_cache"].params
  assert params["cache_validation"] == "qualified"
  assert params["manifest_expectations"] == cache_manifest_expectations(
    family_of(TRAINED_FAMILY)
  )
  assert cfg.actions["joint_pos"].reset_reference is True


def test_qualified_without_a_manifest_refuses_to_build(tmp_path: Path) -> None:
  """Naming the mode is a promise about the file, and an empty one must fail."""
  rows = _qualified_rows()
  path = _write_cache(tmp_path, rows)

  with pytest.raises(ValueError, match="requires a manifest"):
    gaiapro_hand_pose_reach_env_cfg(
      play=True, grasp_cache_file=str(path), cache_validation="qualified"
    )


def test_the_gate_can_screen_a_payload_that_has_no_manifest_yet(
  tmp_path: Path,
) -> None:
  """``paper_screened`` is manifest-optional on purpose.

  The gate drives candidates through a throwaway ``.npy`` in a temp directory,
  which by construction cannot have a manifest until the gate itself writes one.
  Requiring it would make the one script able to produce a manifest the only
  script that cannot run.
  """
  rows = _qualified_rows()
  cfg = _built(tmp_path, rows, manifest=False, cache_validation="paper_screened")

  assert cfg.events["reset_grasp_from_cache"].params["cache_validation"] == (
    "paper_screened"
  )
  # ... and the payload is still checked, manifest or not. The manifest's own
  # mass_kg could agree while the rows carry something else, so what is asserted
  # here is the row column.
  screened = tmp_path / "screened"
  screened.mkdir()
  bad = _qualified_rows()
  bad[:, COLS["mass_kg"]] = 0.4
  with pytest.raises(ValueError, match="row column 'mass_kg'"):
    gaiapro_hand_pose_reach_env_cfg(
      play=True,
      grasp_cache_file=str(_write_cache(screened, bad)),
      cache_validation="paper_screened",
    )


def test_editing_the_payload_after_qualification_is_caught(tmp_path: Path) -> None:
  """The hash must be checked *before* the payload is parsed.

  A tampered file is not always unparseable -- a flipped bit inside the data
  region loads fine -- and when it is unparseable numpy's own complaint about a
  corrupt header is a much less actionable sentence than "this cache changed
  after it was qualified".
  """
  rows = _qualified_rows()
  path = _write_cache(tmp_path, rows)
  _write_manifest(path, rows)
  with path.open("r+b") as handle:
    handle.seek(-1, 2)
    handle.write(bytes([0xFF]))

  with pytest.raises(ValueError, match="payload_sha256"):
    gaiapro_hand_pose_reach_env_cfg(play=True, grasp_cache_file=str(path))


def test_a_manifest_for_another_asset_is_caught(tmp_path: Path) -> None:
  """A cache is bound to the geometry it was gated against, not to its name."""
  rows = _qualified_rows()
  with pytest.raises(ValueError, match="collision_mesh_sha256"):
    _built(
      tmp_path,
      rows,
      manifest_overrides={"collision_mesh_sha256": "0" * 64},
    )


def test_the_manifest_field_set_is_exact(tmp_path: Path) -> None:
  """Extra and missing fields both fail: a half-matching schema is not a schema.

  An extra field is the likelier of the two in practice -- a manifest written for
  a later schema still carries every field this one knows -- so it must not load
  on the strength of the overlap.
  """
  rows = _qualified_rows()
  with pytest.raises(ValueError, match="unexpected fields"):
    _built(tmp_path / "extra", rows, manifest_overrides={"extra": 1})

  missing = tmp_path / "missing"
  missing.mkdir()
  path = _write_cache(missing, rows)
  _write_manifest(path, rows)
  sidecar = path.with_suffix(path.suffix + ".json")
  manifest = json.loads(sidecar.read_text(encoding="utf-8"))
  manifest.pop("min_stable_hold_s")
  sidecar.write_text(json.dumps(manifest), encoding="utf-8")
  with pytest.raises(ValueError, match="missing fields"):
    gaiapro_hand_pose_reach_env_cfg(play=True, grasp_cache_file=str(path))

  # The same for the handle screen's threshold. Dropping it is what a cache
  # qualified *before* that criterion existed looks like, and it must be a build
  # error rather than a cache that quietly loads with no orientation guarantee.
  stale = tmp_path / "stale"
  stale.mkdir()
  stale_path = _write_cache(stale, rows)
  _write_manifest(stale_path, rows)
  stale_sidecar = stale_path.with_suffix(stale_path.suffix + ".json")
  stale_manifest = json.loads(stale_sidecar.read_text(encoding="utf-8"))
  stale_manifest.pop("min_handle_perpendicularity_deg")
  stale_sidecar.write_text(json.dumps(stale_manifest), encoding="utf-8")
  with pytest.raises(ValueError, match="missing fields"):
    gaiapro_hand_pose_reach_env_cfg(play=True, grasp_cache_file=str(stale_path))

  # And the contact screen's, added 2026-10-15. Same argument: a cache qualified
  # by the gate as it stood before that criterion existed carries no claim about
  # fingertips, and "no claim" must not read as "claim satisfied".
  tips = tmp_path / "tips"
  tips.mkdir()
  tips_path = _write_cache(tips, rows)
  _write_manifest(tips_path, rows)
  tips_sidecar = tips_path.with_suffix(tips_path.suffix + ".json")
  tips_manifest = json.loads(tips_sidecar.read_text(encoding="utf-8"))
  tips_manifest.pop("min_tip_contact_frac")
  tips_sidecar.write_text(json.dumps(tips_manifest), encoding="utf-8")
  with pytest.raises(ValueError, match="missing fields"):
    gaiapro_hand_pose_reach_env_cfg(play=True, grasp_cache_file=str(tips_path))


def test_a_cache_may_not_claim_weaker_gate_thresholds(tmp_path: Path) -> None:
  """The manifest is re-checked against the gate's own numbers, not trusted."""
  rows = _qualified_rows()
  with pytest.raises(ValueError, match="min_stable_hold_s"):
    _built(tmp_path, rows, manifest_overrides={"min_stable_hold_s": 0.5})
  with pytest.raises(ValueError, match="min_handle_perpendicularity_deg"):
    _built(
      tmp_path / "handle",
      rows,
      manifest_overrides={"min_handle_perpendicularity_deg": 30.0},
    )
  # The contact screen is the one whose weakening is *invisible* downstream: a
  # cache that admits palm rests trains exactly like a cache that does not, so
  # nothing but this check stands between a weakened manifest and a run whose
  # reset anchors are objects lying on the hand.
  with pytest.raises(ValueError, match="min_tip_contacts"):
    _built(tmp_path / "tips", rows, manifest_overrides={"min_tip_contacts": 1})
  with pytest.raises(ValueError, match="min_tip_contact_frac"):
    _built(
      tmp_path / "tipfrac", rows, manifest_overrides={"min_tip_contact_frac": 0.1}
    )


# ── the handle screen (2026-10-14) ─────────────────────────────────────────
#
# The lightning route's latest criterion, and the only one that constrains the
# object's *orientation* rather than its position: a handle pointing straight out
# of the palm face is a grip the fingers cannot close around. It is a shape
# prior, not a stability one -- over the 258 rows that passed the 2 s gate its
# rank correlation with the gate's own ``max_angular_speed_rad_s`` is 0.078, so
# nothing here should be read as "these grasps hold better".
#
# What is pinned is the measurement, not the number: the angle is taken from the
# pose the cache actually *stores*, so a frame mistake would show up as a screen
# that passes the wrong rows rather than as an exception.


def _pose_at_angle(angle_deg: float) -> np.ndarray:
  """A base-frame pose whose handle measures ``angle_deg`` off the palm normal.

  The handle is object-local +z, so rotating by ``theta`` about the base-frame y
  axis puts it at (sin theta, 0, cos theta) and the measured angle -- the arccos
  of its x component -- at exactly ``90 - theta``. Note where that leaves the two
  ends: ``_pose_at_angle(90)`` is the identity, because a handle lying along the
  base-frame z axis is already in the palm plane, and ``_pose_at_angle(0)`` is a
  90 degree rotation, the handle pointing straight out of the palm face.
  """
  theta = np.radians(90.0 - angle_deg)
  c, s = np.cos(theta), np.sin(theta)
  pose = np.eye(4, dtype=np.float64)
  pose[:3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
  return pose


def test_the_handle_axis_is_the_mesh_long_axis() -> None:
  """Pinned so a mesh re-orientation cannot quietly move the screen's target.

  ``HAMMER_HANDLE_AXIS_LOCAL`` is read off the visual mesh's bbox (49.94 x 31.14 x
  171.79 mm, the 172 mm extent being the handle). Swapping the mesh for one whose
  long axis is a different body axis would leave every *cached* object pose
  meaning something else, and this screen would then be measuring a direction
  perpendicular to the one it names. (The 2026-10-14 swap to the 172 mm
  ``画个锤子 v2.stl`` kept it: that mesh's PCA long axis is 0.35 deg off z.)
  """
  assert HAMMER_HANDLE_AXIS_LOCAL == (0.0, 0.0, 1.0)


def test_a_handle_along_the_palm_normal_measures_zero() -> None:
  """The degenerate case the screen exists to reject: the hammer points outward."""
  assert handle_perpendicularity_deg(_pose_at_angle(0.0)) == pytest.approx(
    0.0, abs=1e-9
  )


def test_a_handle_in_the_palm_plane_measures_ninety() -> None:
  """Both in-plane directions score 90, and the identity is one of them.

  ``np.eye(4)`` puts the handle along base-frame z, which is *in* the palm plane:
  reading the identity as "0 degrees" would be the natural mistake, and it would
  invert the screen.
  """
  for pose in (np.eye(4), _pose_at_angle(-90.0)):
    assert handle_perpendicularity_deg(pose) == pytest.approx(90.0, abs=1e-9)


def test_the_handle_screen_folds_the_sign_away() -> None:
  """Gripping the head end and gripping the butt end are the same grip.

  The object-local +z of a 172 mm part points at whichever end the mesh happened
  to be authored towards; which end the fingers close on is not something this
  criterion has an opinion about.
  """
  flipped = _pose_at_angle(70.0).copy()
  flipped[:3, :3] = flipped[:3, :3] @ np.diag([1.0, 1.0, -1.0])
  assert handle_perpendicularity_deg(flipped) == pytest.approx(
    handle_perpendicularity_deg(_pose_at_angle(70.0)), abs=1e-9
  )


def test_the_handle_screen_brackets_its_own_threshold() -> None:
  """60.0 passes and 59.9 does not -- the comparison the gate performs.

  The gate's own test is ``angle + 1e-9 < threshold``, so the boundary row has to
  survive the epsilon and the one below it must not; asserting the two angles
  alone would pass with either comparison.
  """
  at = float(handle_perpendicularity_deg(_pose_at_angle(60.0)))
  below = float(handle_perpendicularity_deg(_pose_at_angle(59.9)))
  assert at == pytest.approx(60.0, abs=1e-9)
  assert not at + 1e-9 < 60.0
  assert below + 1e-9 < 60.0


def test_the_handle_screen_reads_batches() -> None:
  """Row-wise over a batch, which is how the gate feeds it."""
  angles = handle_perpendicularity_deg(
    np.stack([_pose_at_angle(0.0), np.eye(4), _pose_at_angle(45.0)])
  )
  assert angles == pytest.approx([0.0, 90.0, 45.0], abs=1e-9)


def test_the_handle_screen_rejects_a_non_pose() -> None:
  """A (3, 3) rotation would broadcast into a wrong-but-plausible answer."""
  with pytest.raises(ValueError, match="4, 4"):
    handle_perpendicularity_deg(np.eye(3))


#: The last import of the upstream search, kept out of version control (it lives
#: under ``.tmp/`` and is several MB). The test below is the only one that needs
#: it, so it skips rather than adding a binary fixture to the repo.
_IMPORTED_NPZ = (
  Path(__file__).resolve().parents[5] / ".tmp" / "lh-8092-imported.npz"
)


def test_the_handle_screen_measures_the_pose_the_cache_stores() -> None:
  """The screen reads the stored columns, not the search's own pose field.

  ``lh-8092-imported.npz`` carries both: ``source_object_pose`` (what upstream
  reported) and the ``object_pos_m`` / ``object_quat_wxyz`` pair that is what the
  32-column cache actually writes and what ``reset_grasp_from_cache`` replays.
  The gate measures the latter. That is only equivalent if ``world_from_hand_base``
  really is the transform between the two frames, which is what this pins -- a
  wrong frame would screen one set of poses and train on another, and both would
  look like plausible grasps.
  """
  if not _IMPORTED_NPZ.exists():
    pytest.skip(f"{_IMPORTED_NPZ} not present (upstream import is not committed)")

  from stella_reorientation.tasks.pose_reach.scripts import (
    validate_lightning_paper_gate as gate,
  )

  arrays = dict(np.load(_IMPORTED_NPZ, allow_pickle=False))
  base = gate._base_frame_poses(arrays)
  source = np.asarray(arrays["source_object_pose"], dtype=np.float64)

  # 1e-6 m covers float32 storage of ~0.1 m positions and the quat -> matrix
  # round trip; the measured worst case over all 8092 rows is 8.9e-8.
  assert np.allclose(base, source, atol=1e-6, rtol=0.0)

  # ... and the quantity the screen thresholds on agrees, not just the matrices.
  assert np.allclose(
    handle_perpendicularity_deg(base),
    handle_perpendicularity_deg(source),
    atol=1e-3,
    rtol=0.0,
  )


def test_the_gate_writes_exactly_the_manifest_the_loader_requires(
  tmp_path: Path,
) -> None:
  """Writer and loader are one schema, checked without a gate run.

  The manifest is a strict whitelist in both directions, so a field the gate
  writes but the loader does not know -- or the reverse -- is the failure mode
  that costs a 20-minute re-screen to discover. The fixture above is hand-written
  and would happily agree with either side.
  """
  from stella_reorientation.tasks.pose_reach.mdp.event_impl.grasp_cache import (
    _MANIFEST_FIELDS,
  )
  from stella_reorientation.tasks.pose_reach.scripts import (
    validate_lightning_paper_gate as gate,
  )

  # ``rows`` is a sequence of 1-D rows, not an array of them: passing a (1, W)
  # array here is what makes the gate complain about a (1, 1, W) cache.
  row = np.zeros(gate._ROW_WIDTH, dtype=np.float32)
  path = tmp_path / "gated.npy"
  gate._write_passed_cache(
    path,
    [row],
    hold_duration_s=2.0,
    max_initial_penetration_mm=1.0,
    min_handle_perpendicularity_deg=60.0,
    min_tip_contacts=2,
    min_tip_contact_frac=0.5,
  )
  written = json.loads(path.with_suffix(".npy.json").read_text(encoding="utf-8"))
  assert set(written) == set(_MANIFEST_FIELDS)


def test_a_stale_cache_cannot_make_the_package_unimportable(tmp_path: Path) -> None:
  """The registration builds cfgs at import, so its check has to wait for the reset.

  This is not hypothetical: adding ``min_handle_perpendicularity_deg`` to the
  whitelist made the shipped manifest stale, and because
  ``config/gaiapro_hand/__init__.py`` builds both task cfgs **at import**, the
  whole package became unimportable -- taking out
  ``scripts/validate_lightning_paper_gate.py``, the one script that can write a
  manifest the check accepts. A repair tool locked out by the breakage it repairs.

  So the registration defers. ``_MANIFEST_FIELDS`` still being an exact whitelist
  is what keeps this test honest: the manifest below is stale in exactly that way.
  """
  rows = _qualified_rows()
  path = _write_cache(tmp_path, rows)
  _write_manifest(path, rows)
  sidecar = path.with_suffix(path.suffix + ".json")
  manifest = json.loads(sidecar.read_text(encoding="utf-8"))
  manifest.pop("min_handle_perpendicularity_deg")
  sidecar.write_text(json.dumps(manifest), encoding="utf-8")

  # Eager, as every other caller and every test above still gets.
  with pytest.raises(ValueError, match="missing fields"):
    gaiapro_hand_pose_reach_env_cfg(play=True, grasp_cache_file=str(path))

  # Deferred, and only the *verification* is deferred: whether a manifest exists
  # is knowable without trusting it, so the regime is still the qualified one.
  cfg = gaiapro_hand_pose_reach_env_cfg(
    play=True, grasp_cache_file=str(path), defer_cache_validation=True
  )
  params = cfg.events["reset_grasp_from_cache"].params
  assert params["cache_validation"] == "qualified"
  assert params["manifest_expectations"] == cache_manifest_expectations(
    family_of(TRAINED_FAMILY)
  )
  assert cfg.actions["joint_pos"].reset_reference is True

  # ... and the registration really does opt in, for every cfg it publishes.
  # Parsed rather than grepped: the comment beside those calls names the flag.
  registration = Path(__file__).resolve().parents[1] / "config/gaiapro_hand/__init__.py"
  tree = ast.parse(registration.read_text(encoding="utf-8"))
  calls = [
    node
    for node in ast.walk(tree)
    if isinstance(node, ast.Call)
    and getattr(node.func, "id", None) == "gaiapro_hand_pose_reach_env_cfg"
  ]
  assert len(calls) == 6, (
    "expected the three task registrations' six cfgs, found "
    f"{len(calls)}; a new one needs the flag too or the package can be bricked "
    "by the shipped cache"
  )
  for call in calls:
    kwarg = {kw.arg: kw.value for kw in call.keywords}.get("defer_cache_validation")
    assert isinstance(kwarg, ast.Constant) and kwarg.value is True


def test_a_deferred_cache_check_still_fires_at_the_first_reset(
  tmp_path: Path,
) -> None:
  """Deferring is only safe because the reset runs the identical call.

  ``get_grasp_cache_state`` validates on the first reset of each env and memoizes,
  so a cache that lies cannot reach a training step through the registered cfgs --
  it reaches the first ``env.reset()`` and stops there. That is the whole reason
  ``defer_cache_validation`` is not a hole, so it is pinned directly rather than
  left as a comment on the other side of the call.
  """
  rows = _qualified_rows()
  path = _write_cache(tmp_path, rows)
  _write_manifest(path, rows, min_handle_perpendicularity_deg=30.0)
  cfg = gaiapro_hand_pose_reach_env_cfg(
    play=True, grasp_cache_file=str(path), defer_cache_validation=True
  )
  params = cfg.events["reset_grasp_from_cache"].params

  # The arguments are the cfg's own, forwarded exactly as ``reset_grasp_from_cache``
  # forwards them -- the point is that the deferred failure really is reachable
  # from what the registration published, not that a check exists somewhere.
  # A real env is not needed to reach it: the check runs before the payload is
  # read, which is deliberate -- a cache that lies should say why, not fail later
  # on the shape of the columns it lied about.
  env = SimpleNamespace(device=DEVICE)
  with pytest.raises(ValueError, match="min_handle_perpendicularity_deg"):
    get_grasp_cache_state(
      env,
      params["cache_file"],
      n_joints=N_JOINTS,
      cache_validation=params["cache_validation"],
      manifest_expectations=params["manifest_expectations"],
    )


def test_the_hammer_mesh_digest_is_pinned() -> None:
  """The digest is a fingerprint of the three collision hulls, in metres.

  Pinned here so that a change to the handle or the head cannot be absorbed
  silently by regenerating a manifest: the number moving IS the signal that every
  cache gated against the old geometry is now unqualified.

  Re-pinned on 2026-10-14 when the trained mesh became the user's 172 mm
  ``画个锤子 v2.stl`` (digest ``09f5fc0d...`` on the 215 mm part it replaced).
  """
  assert cache_manifest_expectations(family_of(TRAINED_FAMILY)) == {
    "family_name": "hammer",
    "collision_mesh_sha256": (
      "1376fe2e28dc3d0f93d3ec89838b72f44c1047d787250bfea5010e2c832ac6f6"
    ),
    "size_scale": pytest.approx(0.998758, rel=1e-6),
    "mass_kg": 0.066,
  }
