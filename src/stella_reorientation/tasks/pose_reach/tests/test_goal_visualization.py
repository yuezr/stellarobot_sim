# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from stella_reorientation.tasks.pose_reach import mdp as pose_reach_mdp
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
  gaiapro_hand_pose_reach_env_cfg,
)
from stella_reorientation.tasks.pose_reach.mdp.command_visualization import (
  PoseReachCommandVisualization,
  draw_pose_reach_frame_triads,
  format_pose_reach_status_markdown,
  goal_vis_env_indices,
  pose_reach_status_color_rgba,
  update_pose_reach_status_markdown,
)
from stella_reorientation.tasks.pose_reach.tooling.scene_builder import set_goal_mocap


class _StubScene:
  def __init__(self, cube_pos: np.ndarray):
    self._cube_pos = np.array(cube_pos, dtype=np.float64)
    self.goal_mocap_id = 0
    self.data = SimpleNamespace(
      mocap_pos=np.zeros((1, 3), dtype=np.float64),
      mocap_quat=np.zeros((1, 4), dtype=np.float64),
    )

  @property
  def cube_pos(self) -> np.ndarray:
    return self._cube_pos.copy()


class _StubVisualizer:
  def __init__(self) -> None:
    self.frames = []

  def add_frame(
    self,
    *,
    position,
    rotation_matrix,
    scale,
    axis_radius,
    alpha,
    label,
    axis_colors=None,
  ) -> None:
    self.frames.append(
      {
        "position": position,
        "rotation_matrix": rotation_matrix,
        "scale": scale,
        "axis_radius": axis_radius,
        "alpha": alpha,
        "label": label,
        "axis_colors": axis_colors,
      }
    )


def test_set_goal_mocap_places_the_mocap_at_the_goal_not_above_the_cube():
  """The mocap carries the goal's position as well as its orientation.

  It used to be pinned to a fixed offset above the *live* cube, so the eval
  viewer showed an orientation-only goal -- and a policy's position error, once
  the task has one, would have been invisible in exactly the tool used to
  judge it.
  """
  scene = _StubScene(cube_pos=np.array([0.12, -0.07, 0.63], dtype=np.float64))
  goal_quat = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
  goal_pos = np.array([0.18, -0.02, 0.71], dtype=np.float64)

  # _StubScene is intentionally minimal and structurally compatible with SceneMetadata.
  set_goal_mocap(scene, goal_quat, goal_pos)  # type: ignore[arg-type]

  np.testing.assert_allclose(
    scene.data.mocap_pos[scene.goal_mocap_id],
    goal_pos,
  )
  np.testing.assert_allclose(scene.data.mocap_quat[scene.goal_mocap_id], goal_quat)


class _StubMjScene:
  """Minimal stand-in for a ``mujoco.MjvScene`` geom pool."""

  def __init__(self, maxgeom: int = 4) -> None:
    self.geoms = [SimpleNamespace() for _ in range(maxgeom)]
    self.ngeom = 0
    self.maxgeom = maxgeom


class _StubGhostVisualizer:
  def __init__(self) -> None:
    self.mj_model = SimpleNamespace()
    self.scn = _StubMjScene()
    self.frames = []
    self.spheres = []

  def add_frame(self, **kwargs) -> None:
    self.frames.append(kwargs)

  def add_sphere(self, *, center, radius, color, label) -> None:
    self.spheres.append({"center": center, "radius": radius, "label": label})


def test_ghost_is_drawn_at_the_goal_pose_not_above_the_object(monkeypatch):
  """The ghost's center is the goal position itself.

  Guards the G4 change: the ghost used to be a marker floating a fixed offset
  above the *live object*, which can only ever show a goal's orientation half --
  for a 6D goal whose position is as much of a target as its orientation, the
  marker has to sit where the goal is, or a policy's position failure is
  invisible in the viewer.
  """
  visualization = PoseReachCommandVisualization(mesh_name="object_cube_43/cube_mesh")
  visualization.ghost_mesh_id = 7  # skip the compiled-model mesh lookup
  monkeypatch.setattr(visualization, "_ensure_ghost_mesh", lambda mj_model: True)

  drawn_positions: list[np.ndarray] = []
  monkeypatch.setattr(
    mujoco,
    "mjv_initGeom",
    lambda geom, gtype, size, pos, mat, rgba: drawn_positions.append(np.array(pos)),
  )

  visualizer = _StubGhostVisualizer()
  goal_pos_w = torch.tensor(
    [[0.11, -0.02, 0.71], [0.30, 0.40, 0.50]], dtype=torch.float32
  )

  visualization.draw_debug_visuals(
    visualizer=visualizer,
    num_envs=2,
    palm_pose_w=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * 2),
    goal_pos_w=goal_pos_w,
    goal_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
    policy_status_for_env=lambda env_idx: (0.1, 0.002, True),
  )

  assert len(drawn_positions) == 2
  for env_idx, drawn in enumerate(drawn_positions):
    np.testing.assert_allclose(drawn, goal_pos_w[env_idx].numpy(), atol=1e-6)

  # The status sphere rides along with the ghost and reports both error halves.
  assert len(visualizer.spheres) == 2
  assert "pos_2.0mm" in visualizer.spheres[0]["label"]


def test_the_ghost_lands_where_the_renderer_draws_the_live_object():
  """The ghost's pose is the goal body pose *composed with the geom's own pose*.

  MuJoCo re-poses mesh assets at compile time: it rewrites a mesh's vertices into
  the mesh's own frame and hands the inverse back to every geom that references
  it. On the shipped hammer that compensation is a **90 deg rotation about the
  object's z axis plus a 52.45 mm shift**, so a ghost built from the raw mesh
  asset rendered a quarter turn and 52 mm away from the hammer it was a goal for
  -- and the viewer showed green for a pose the eye read as crossed. The cube's
  compensation is the identity, which is why nothing caught it for the whole cube
  era and the training object's change is what surfaced it.

  Pinned against ``mjv_updateScene`` rather than against the formula, so the
  oracle is MuJoCo itself: whatever the renderer does to the live object, the
  ghost has to match it.
  """
  from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
    TRAINED_FAMILY,
    family_of,
  )

  family = family_of(TRAINED_FAMILY)
  model = family.build().spec_fn().compile()
  mesh_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_MESH, family.visual_mesh_name
  )
  assert mesh_id >= 0, f"{family.visual_mesh_name!r} is not in the compiled model"
  visual_geom_id = next(
    geom
    for geom in range(model.ngeom)
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
    and model.geom_dataid[geom] == mesh_id
  )

  # Guard the premise, not just the conclusion. With an identity compensation the
  # composition is a no-op and this test passes for the bug it exists to catch.
  quat = np.asarray(model.geom_quat[visual_geom_id], dtype=np.float64)
  compensation_deg = np.degrees(2.0 * np.arccos(min(1.0, abs(quat[0]))))
  assert compensation_deg > 45.0, (
    f"the shipped {family.name!r}'s visual geom is back to a near-identity local "
    f"pose ({compensation_deg:.1f} deg), so composing it is a no-op and this test "
    "no longer exercises anything. If the compensation really is gone, say so in "
    "the docstring rather than leaving a vacuous green"
  )

  data = mujoco.MjData(model)
  data.qpos[:3] = (0.2, -0.1, 0.7)
  data.qpos[3:7] = (0.5, 0.5, 0.5, 0.5)  # non-identity, or a missing turn hides
  mujoco.mj_forward(model, data)
  body_id = model.geom_bodyid[visual_geom_id]

  # What the renderer does with the live object, at the pose the goal names.
  reference = mujoco.MjvScene(model, maxgeom=64)
  mujoco.mjv_updateScene(
    model,
    data,
    mujoco.MjvOption(),
    mujoco.MjvPerturb(),
    mujoco.MjvCamera(),
    mujoco.mjtCatBit.mjCAT_ALL,
    reference,
  )
  live = next(
    geom
    for geom in reference.geoms[: reference.ngeom]
    if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == visual_geom_id
  )

  visualization = PoseReachCommandVisualization(mesh_name=family.visual_mesh_name)
  visualizer = _StubGhostVisualizer()
  visualizer.mj_model = model
  visualizer.scn = mujoco.MjvScene(model, maxgeom=64)

  visualization.draw_debug_visuals(
    visualizer=visualizer,
    num_envs=1,
    palm_pose_w=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]),
    goal_pos_w=torch.as_tensor(np.array([data.xpos[body_id]]), dtype=torch.float32),
    goal_quat_w=torch.as_tensor(np.array([data.xquat[body_id]]), dtype=torch.float32),
    policy_status_for_env=lambda env_idx: (0.0, 0.0, True),
  )

  assert visualizer.scn.ngeom == 1
  ghost = visualizer.scn.geoms[0]
  np.testing.assert_allclose(ghost.pos, live.pos, atol=1e-5)
  np.testing.assert_allclose(
    np.asarray(ghost.mat).reshape(3, 3),
    np.asarray(live.mat).reshape(3, 3),
    atol=1e-5,
  )


def test_gaiapro_pose_reach_play_env_cfg_enables_debug_vis_only_for_play():
  train_cfg = gaiapro_hand_pose_reach_env_cfg(play=False)
  play_cfg = gaiapro_hand_pose_reach_env_cfg(play=True)

  assert train_cfg.commands["pose_reach_command"].debug_vis is False
  assert play_cfg.commands["pose_reach_command"].debug_vis is True


def test_format_pose_reach_status_markdown_shows_both_halves_and_success():
  got = format_pose_reach_status_markdown(
    ori_error_rad=np.pi / 6, pos_error_m=0.0071, success=True
  )

  assert "ori_error" in got
  assert "30.0 deg" in got
  assert "7.1 mm" in got
  assert "success" in got
  assert "True" in got


def test_pose_reach_status_color_rgba_maps_success_to_green_and_failure_to_red():
  assert pose_reach_status_color_rgba(True) == (0.2, 0.9, 0.2, 0.95)
  assert pose_reach_status_color_rgba(False) == (0.95, 0.2, 0.2, 0.95)


def test_goal_vis_env_indices_draws_all_envs_not_just_selected_env():
  assert goal_vis_env_indices(num_envs=4) == [0, 1, 2, 3]


def test_visualization_helpers_remain_reachable_via_mdp_reexports():
  assert pose_reach_mdp.goal_vis_env_indices(3) == [0, 1, 2]
  assert pose_reach_mdp.format_pose_reach_status_markdown is format_pose_reach_status_markdown


def test_update_pose_reach_status_markdown_clamps_env_selection():
  markdown = SimpleNamespace(content="")

  update_pose_reach_status_markdown(
    status_markdown=markdown,
    get_env_idx=lambda: 99,
    num_envs=2,
    policy_status_for_env=lambda env_idx: (np.pi / 3, 0.003, env_idx == 1),
  )

  assert "60.0 deg" in markdown.content
  assert "3.0 mm" in markdown.content
  assert "True" in markdown.content


def test_update_pose_reach_status_markdown_fast_returns_for_empty_envs():
  markdown = SimpleNamespace(content="unchanged")

  update_pose_reach_status_markdown(
    status_markdown=markdown,
    get_env_idx=lambda: 0,
    num_envs=0,
    policy_status_for_env=lambda env_idx: (_ for _ in ()).throw(
      AssertionError("should not run")
    ),
  )

  assert markdown.content == "unchanged"


def test_draw_pose_reach_frame_triads_adds_palm_and_tag_frames():
  visualizer = _StubVisualizer()
  palm_pose_w = torch.tensor(
    [[0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]],
    dtype=torch.float32,
  )

  draw_pose_reach_frame_triads(
    visualizer=visualizer,
    num_envs=1,
    palm_pose_w=palm_pose_w,
  )

  assert len(visualizer.frames) == 2
  assert visualizer.frames[0]["label"] == "palm_frame_env0"
  assert visualizer.frames[1]["label"] == "tag_frame_env0"


def test_visualization_adapter_owns_gui_refresh_state():
  visualization = PoseReachCommandVisualization(mesh_name="object_cube_43/cube_mesh")
  markdown = SimpleNamespace(content="")
  visualization.attach_status_targets(
    status_markdown=markdown,
    get_env_idx=lambda: 99,
  )

  visualization.update_status_gui(
    num_envs=2,
    policy_status_for_env=lambda env_idx: (np.pi / 4, 0.0, env_idx == 1),
  )

  assert "45.0 deg" in markdown.content
  assert "0.0 mm" in markdown.content
  assert "True" in markdown.content
