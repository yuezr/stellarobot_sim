# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_mul

from stella_reorientation.tasks.pose_reach.pose_reach_constants import (
  TAG_IN_PALM_POS,
  TAG_IN_PALM_QUAT_WXYZ,
)

if TYPE_CHECKING:
  import viser
  from mjlab.viewer.debug_visualizer import DebugVisualizer


_STATUS_VIS_X_OFFSET = 0.06
_STATUS_VIS_RADIUS = 0.012
_FRAME_TRIAD_LEN = 0.10
_FRAME_TRIAD_RADIUS = 0.005
_TAG_TRIAD_COLORS = (
  (0.0, 0.85, 0.85),
  (0.85, 0.0, 0.85),
  (0.9, 0.85, 0.0),
)
_GOAL_RGBA = np.array([1.0, 1.0, 1.0, 0.5], dtype=np.float32)
_GHOST_MESH_SIZE = np.array([0.030, 0.030, 0.030], dtype=np.float64)
_GHOST_MESH_LOOKUP_MISS = -1
_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def goal_vis_env_indices(num_envs: int) -> list[int]:
  """Draw pose_reach 3D goal/status markers for every environment."""
  return list(range(num_envs))


def pose_reach_status_color_rgba(success: bool) -> tuple[float, float, float, float]:
  """Color-code current policy status for visualization."""
  if success:
    return (0.2, 0.9, 0.2, 0.95)
  return (0.95, 0.2, 0.2, 0.95)


def format_pose_reach_status_markdown(
  ori_error_rad: float, pos_error_m: float, success: bool
) -> str:
  """Format current env pose_reach status for the Viser GUI.

  Both halves of the goal, so "success" cannot be read without seeing how far the
  position still is -- the criterion is a conjunction, and one number alone would
  make a position failure look like a rotation one.
  """
  ori_error_deg = float(np.degrees(ori_error_rad))
  pos_error_mm = float(pos_error_m) * 1e3
  return (
    "### PoseReach Policy Status\n"
    f"- ori_error: {ori_error_deg:.1f} deg\n"
    f"- pos_error: {pos_error_mm:.1f} mm\n"
    f"- success: {success}\n"
  )


def update_pose_reach_status_markdown(
  status_markdown,
  get_env_idx: Callable[[], int],
  num_envs: int,
  policy_status_for_env: Callable[[int], tuple[float, float, bool]],
) -> None:
  """Refresh the Viser markdown widget for the currently selected env."""
  if num_envs <= 0:
    return
  env_idx = int(np.clip(get_env_idx(), 0, num_envs - 1))
  ori_error_rad, pos_error_m, is_success = policy_status_for_env(env_idx)
  status_markdown.content = format_pose_reach_status_markdown(
    ori_error_rad=ori_error_rad,
    pos_error_m=pos_error_m,
    success=is_success,
  )


def _tag_pose_from_palm_pose(
  palm_pos_w: "torch.Tensor",
  palm_quat_w: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
  """Compose palm world pose with the public tag-in-palm rigid transform."""
  tag_in_palm_pos = torch.tensor(
    TAG_IN_PALM_POS,
    device=palm_pos_w.device,
    dtype=palm_pos_w.dtype,
  ).expand_as(palm_pos_w)
  tag_in_palm_quat = torch.tensor(
    TAG_IN_PALM_QUAT_WXYZ,
    device=palm_quat_w.device,
    dtype=palm_quat_w.dtype,
  ).expand_as(palm_quat_w)
  tag_pos_w = palm_pos_w + quat_apply(palm_quat_w, tag_in_palm_pos)
  tag_quat_w = quat_mul(palm_quat_w, tag_in_palm_quat)
  return tag_pos_w, tag_quat_w


def draw_pose_reach_frame_triads(
  *,
  visualizer: "DebugVisualizer",
  num_envs: int,
  palm_pose_w: "torch.Tensor",
) -> None:
  """Draw palm-frame (RGB) and tag-frame (CMY) triads per env."""
  palm_pos_t = palm_pose_w[:, 0:3]
  palm_quat_t = palm_pose_w[:, 3:7]
  palm_R = matrix_from_quat(palm_quat_t).detach().cpu().numpy()
  palm_pos = palm_pos_t.detach().cpu().numpy()

  tag_pos_t, tag_quat_t = _tag_pose_from_palm_pose(palm_pos_t, palm_quat_t)
  tag_R = matrix_from_quat(tag_quat_t).detach().cpu().numpy()
  tag_pos = tag_pos_t.detach().cpu().numpy()

  for env_idx in goal_vis_env_indices(num_envs):
    visualizer.add_frame(
      position=palm_pos[env_idx].astype(np.float32),
      rotation_matrix=palm_R[env_idx].astype(np.float32),
      scale=_FRAME_TRIAD_LEN,
      axis_radius=_FRAME_TRIAD_RADIUS,
      alpha=1.0,
      label=f"palm_frame_env{env_idx}",
    )
    visualizer.add_frame(
      position=tag_pos[env_idx].astype(np.float32),
      rotation_matrix=tag_R[env_idx].astype(np.float32),
      scale=_FRAME_TRIAD_LEN,
      axis_radius=_FRAME_TRIAD_RADIUS,
      alpha=1.0,
      axis_colors=_TAG_TRIAD_COLORS,
      label=f"tag_frame_env{env_idx}",
    )


@dataclass
class PoseReachCommandVisualization:
  mesh_name: str
  """``"<entity>/<mesh>"`` of the ghost's mesh in the compiled model.

  Render-time only: the goal ghost borrows the object's own mesh entry and draws
  it at a scaled size. It is a full path rather than an entity name because the
  mesh is what gets looked up, and because the nine-family scene has nine
  candidate objects to draw a ghost of."""
  ghost_mesh_id: int | None = None
  ghost_mat_id: int = -1
  ghost_mesh_size: np.ndarray = field(default_factory=lambda: _GHOST_MESH_SIZE.copy())
  ghost_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
  """``geom_pos`` of the model geom that draws ``mesh_name``.

  Read off the compiled model rather than assumed zero. MuJoCo re-poses mesh
  assets at compile time -- it rewrites ``mesh_vert`` into the mesh's own frame
  and hands the inverse back to every geom that references it -- so a geom's
  local pose is the only thing that puts the mesh back in the body frame."""
  ghost_quat: np.ndarray = field(default_factory=lambda: _IDENTITY_QUAT.copy())
  """``geom_quat`` of the model geom that draws ``mesh_name``.

  **Not the identity, and this is the whole bug it exists to fix.** On the
  shipped hammer the compensation is a **90 deg rotation about the object's z
  axis plus a 52.45 mm shift** (the cube's is the identity, which is why this
  was invisible for the entire cube era). A ghost that draws the raw mesh asset
  while the live object is drawn *through its geom* therefore lands 90 deg
  rotated and 52 mm displaced from the object it claims to be a goal for --
  which reads exactly like a policy that has learned the wrong orientation."""
  status_markdown: object | None = None
  get_env_idx: Callable[[], int] | None = None

  def create_gui(
    self,
    *,
    name: str,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
  ) -> None:
    with server.gui.add_folder(name.capitalize()):
      self.status_markdown = server.gui.add_markdown("")
    self.get_env_idx = get_env_idx

  def attach_status_targets(
    self,
    *,
    status_markdown,
    get_env_idx: Callable[[], int],
  ) -> None:
    """Test seam for injecting GUI targets without constructing a real Viser UI."""
    self.status_markdown = status_markdown
    self.get_env_idx = get_env_idx

  def update_status_gui(
    self,
    *,
    num_envs: int,
    policy_status_for_env: Callable[[int], tuple[float, float, bool]],
  ) -> None:
    if self.status_markdown is None or self.get_env_idx is None:
      return
    update_pose_reach_status_markdown(
      status_markdown=self.status_markdown,
      get_env_idx=self.get_env_idx,
      num_envs=num_envs,
      policy_status_for_env=policy_status_for_env,
    )

  def _ensure_ghost_mesh(self, mj_model) -> bool:
    """Populate ghost mesh/material/local pose once; cache misses to avoid repeats."""
    if self.ghost_mesh_id == _GHOST_MESH_LOOKUP_MISS:
      return False
    if self.ghost_mesh_id is not None:
      return True

    import mujoco

    mesh_id = mujoco.mj_name2id(
      mj_model, mujoco.mjtObj.mjOBJ_MESH, self.mesh_name
    )
    if mesh_id < 0:
      self.ghost_mesh_id = _GHOST_MESH_LOOKUP_MISS
      return False

    self.ghost_mesh_id = mesh_id
    for geom_idx in range(mj_model.ngeom):
      if (
        mj_model.geom_type[geom_idx] == mujoco.mjtGeom.mjGEOM_MESH
        and mj_model.geom_dataid[geom_idx] == self.ghost_mesh_id
      ):
        self.ghost_mat_id = mj_model.geom_matid[geom_idx]
        # Borrow the geom's local pose along with its material: the live object
        # is rendered through this geom, so the ghost has to carry the same one.
        # See ``ghost_quat`` for what goes wrong without it.
        self.ghost_pos = np.array(mj_model.geom_pos[geom_idx], dtype=np.float64)
        self.ghost_quat = np.array(mj_model.geom_quat[geom_idx], dtype=np.float64)
        break
    return True

  def draw_debug_visuals(
    self,
    *,
    visualizer: "DebugVisualizer",
    num_envs: int,
    palm_pose_w: "torch.Tensor",
    goal_pos_w: "torch.Tensor",
    goal_quat_w: "torch.Tensor",
    policy_status_for_env: Callable[[int], tuple[float, float, bool]],
  ) -> None:
    """Draw frame triads, ghost goal mesh, and status spheres for all envs.

    The ghost is the goal *itself* -- drawn at ``(goal_pos_w, goal_quat_w)`` -- not
    a marker floating near the object: the whole point of a 6D goal is that its
    position is as much of a target as its orientation, and a ghost pinned above
    the object would show only the orientation half.

    "At the goal" means the **body** frame, which is the frame the criterion
    measures in -- so the ghost composes the target body pose with the geoms'
    own local pose before drawing, exactly as the renderer does for the live
    object. Skipping that composition draws the mesh asset in the mesh's frame
    instead; see ``ghost_quat``.
    """
    draw_pose_reach_frame_triads(
      visualizer=visualizer,
      num_envs=num_envs,
      palm_pose_w=palm_pose_w,
    )

    if not hasattr(visualizer, "mj_model") or not hasattr(visualizer, "scn"):
      return

    if not self._ensure_ghost_mesh(visualizer.mj_model):
      return
    assert self.ghost_mesh_id is not None

    import mujoco

    mj_scene = visualizer.scn
    goal_rot = matrix_from_quat(goal_quat_w)
    # The target body pose composed with the geom's own local pose -- the same two
    # steps ``mjv_updateScene`` takes for the live object, and the reason the
    # ghost lands on it rather than a quarter turn off it.
    local_rot = matrix_from_quat(
      torch.as_tensor(
        self.ghost_quat, dtype=goal_quat_w.dtype, device=goal_quat_w.device
      ).unsqueeze(0)
    )[0]
    local_pos = torch.as_tensor(
      self.ghost_pos, dtype=goal_pos_w.dtype, device=goal_pos_w.device
    )

    for env_idx in goal_vis_env_indices(num_envs):
      if mj_scene.ngeom >= mj_scene.maxgeom:
        break

      ori_error_rad, pos_error_m, is_success = policy_status_for_env(env_idx)
      env_goal_rot = goal_rot[env_idx]
      vis_pos = (
        (goal_pos_w[env_idx] + env_goal_rot @ local_pos)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
      )
      geom = mj_scene.geoms[mj_scene.ngeom]
      mj_scene.ngeom += 1
      geom.category = mujoco.mjtCatBit.mjCAT_DECOR
      mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_MESH.value,
        self.ghost_mesh_size,
        vis_pos.astype(np.float64),
        (env_goal_rot @ local_rot)
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
        .astype(np.float64),
        _GOAL_RGBA,
      )
      # MuJoCo stores the renderable mesh geom data slot as 2 * mesh_id for meshes.
      geom.dataid = 2 * self.ghost_mesh_id
      geom.matid = self.ghost_mat_id
      geom.texcoord = 1

      status_pos = vis_pos.copy()
      status_pos[0] += _STATUS_VIS_X_OFFSET
      visualizer.add_sphere(
        center=status_pos,
        radius=_STATUS_VIS_RADIUS,
        color=pose_reach_status_color_rgba(is_success),
        label=(
          f"pose_reach_status_env{env_idx}"
          f"_err_{np.degrees(ori_error_rad):.1f}deg"
          f"_pos_{pos_error_m * 1e3:.1f}mm"
          f"_success_{is_success}"
        ),
      )
