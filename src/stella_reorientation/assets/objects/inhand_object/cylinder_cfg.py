# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Cylinder in-hand object config (d=60mm, h=60mm).

Parallel to ``agility_ball_cfg.py`` for the 敏捷球. The watertight
trimesh-generated STL (512 faces, mm authorship) serves as the VISUAL mesh only;
the COLLISION is a native ``mjGEOM_CYLINDER`` primitive (radius 30 mm, half-length
30 mm) — analytic, so it avoids the GJK/EPA degeneracies the flat end-caps produce
against the palm (MJWarp's fixed 24-edge "EPA horizon" overflows on flat-on-flat
mesh contacts), and it makes ``dr.geom_size`` applicable for the multi-scale
grasp-cache plan (primitives only, mesh raises).

Authored geometry (reminder for the grasp-calibration tools):
  * axis along local Z, base at z=0, top at z=0.06
  * x/y extents +/- 30 mm  -> bbox 60 x 60 x 60 mm
"""

from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from mjlab.entity import EntityCfg

_ASSETS_DIR = Path(__file__).resolve().parents[2]
_SELF_OBJECTS_DIR = _ASSETS_DIR / "self_objects"

CYLINDER_STL: Path = _SELF_OBJECTS_DIR / "cylinder.stl"
assert CYLINDER_STL.exists(), f"Missing cylinder STL: {CYLINDER_STL}"

# Watertight mesh volume (measured, m^3): pi*0.03^2*0.06 = 1.696e-4.
CYLINDER_VOLUME_M3 = 1.696e-4
# Phase-1 default mass: 60 g per the part spec. Density works out to
# 0.060 / 1.696e-4 = 354 kg/m^3 = 0.354 g/cm^3, so this is a hollow / printed
# shell, NOT solid PLA (solid PLA ~210 g at this volume) -- retune in
# check_grasp once the real part's mass is measured.
CYLINDER_DEFAULT_MASS_KG = 0.060

# Native collision primitive (mjGEOM_CYLINDER) dimensions, meters: radius 30 mm,
# half-length 30 mm (axis along the body's +Z = the cylinder's symmetry axis).
# MuJoCo's cylinder primitive takes ``size=[radius, half_length]``.
_CYLINDER_RADIUS_M = 0.03
_CYLINDER_HALF_LENGTH_M = 0.03

# Contact params = nailong 校准的高摩擦 (1.6, 0.10, 0.0001)。圆柱是零曲率 LINE contact
# + 锐端面棱（球是点接触有曲率），滑动物理上需要高摩擦咬合：硬 PLA 0.36 在快转下打滑 →
# 端面棱退化刮擦 → 求解器发散 NaN（根因见 spin_hora_config §8）。所以这里不抄球的硬 PLA，
# 跟 nailong 对齐，让物体侧出来主导接触 μ（> 手橡胶 0.7）。condim=3 下 torsional (0.10) /
# rolling (0.0001) 是死参数，只有 sliding 1.6 有意义——但三值与 nailong 保持一致，材质语义清晰。
#
# 训练时滑动被 recipe_overrides 的 object_friction abs [0.3, 3.0] 每集覆盖，不依赖这里；
# 这里的 1.6 只在「DR 剥掉」的场合起效，正是要它们咬合包胶真机（μ≈1.28~1.6）：
#   * play 模式：对象滑动回落 baked×friction_scale 0.8 ≈ 1.28 > 手 0.7，物体主导，不撮；
#   * 非-HORA `_tip_z` 基线：默认 scale (0.6, 1.4) → 0.96~2.24，同样物体主导。
# 真机对应：圆柱缠防滑胶/胶带把真实 μ 抬到 ~1.6，复刻 nailong 材料的抓握。
_CYLINDER_FRICTION = (1.6, 0.10, 0.0001)
_CYLINDER_SOLREF = (0.008, 1.0)
_CYLINDER_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
_CYLINDER_CONDIM = 3
_CYLINDER_PRIORITY = 1

# Placeholder init state; the grasp-calibration tool searches the real values.
CYLINDER_OBJECT_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.55),
  rot=(1.0, 0.0, 0.0, 0.0),
  lin_vel=(0.0, 0.0, 0.0),
  ang_vel=(0.0, 0.0, 0.0),
)


def _bbox_center_offset_mm() -> list[float]:
  """Authored bbox-centre offset (mm) used as ``mesh.refpos`` (pre-scale).

  The cylinder is generated symmetric about its centroid, so the offset is
  (0, 0, 30); computing it from the mesh keeps (mesh, refpos) internally
  consistent if the STL is ever re-authored.
  """
  mesh = trimesh.load(CYLINDER_STL, force="mesh")
  lo, hi = mesh.bounds
  return [float((lo[i] + hi[i]) * 0.5) for i in range(3)]


def _get_spec(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Build the cylinder object spec (freejoint body, visual + collision)."""
  mass = CYLINDER_DEFAULT_MASS_KG if mass_kg is None else mass_kg
  scale = float(size_scale)
  if scale <= 0.0:
    raise ValueError(f"size_scale must be > 0, got {scale}")
  if float(friction_scale) <= 0.0:
    raise ValueError(f"friction_scale must be > 0, got {friction_scale}")
  offset = _bbox_center_offset_mm()
  stl = CYLINDER_STL

  spec = mujoco.MjSpec()

  visual = spec.add_mesh()
  visual.name = "cylinder_visual"
  visual.file = str(stl)
  visual.scale = [1e-3 * scale] * 3
  visual.refpos = offset

  # Embed the mesh bytes so per-world duplication is self-contained (used by the
  # visual mesh above; collision is the native primitive further down).
  spec.assets = {stl.name: stl.read_bytes()}

  body = spec.worldbody.add_body()
  body.name = "object"
  body.add_freejoint()
  body.first_joint().name = "object_freejoint"

  gv = body.add_geom()
  gv.name = "cylinder_visual"
  gv.type = mujoco.mjtGeom.mjGEOM_MESH
  gv.meshname = "cylinder_visual"
  gv.contype = 0
  gv.conaffinity = 0
  gv.density = 0.0
  gv.group = 2
  gv.rgba = [0.65, 0.65, 0.72, 1.0]

  gc = body.add_geom()
  gc.name = "cylinder"
  gc.type = mujoco.mjtGeom.mjGEOM_CYLINDER
  # MuJoCo's binding wants the fixed 3-slot size array (box uses all three);
  # a cylinder only reads [radius, half_length], the third slot is unused.
  gc.size = [_CYLINDER_RADIUS_M * scale, _CYLINDER_HALF_LENGTH_M * scale, 0.0]
  gc.contype = 1
  gc.conaffinity = 1
  gc.condim = _CYLINDER_CONDIM
  gc.priority = _CYLINDER_PRIORITY
  friction = [c * float(friction_scale) for c in _CYLINDER_FRICTION]
  if sliding_friction is not None:
    friction[0] = float(sliding_friction)
  gc.friction = friction
  gc.solref = list(_CYLINDER_SOLREF)
  gc.solimp = list(_CYLINDER_SOLIMP)
  gc.group = 3
  gc.mass = mass

  site = body.add_site()
  site.name = "cylinder_center"
  site.group = 4

  return spec


def get_cylinder_cfg(
  mass_kg: float | None = None,
  size_scale: float = 1.0,
  sliding_friction: float | None = None,
  friction_scale: float = 1.0,
) -> EntityCfg:
  """In-hand cylinder EntityCfg (mirrors ``get_agility_ball_cfg``)."""
  return EntityCfg(
    init_state=CYLINDER_OBJECT_INIT_STATE,
    spec_fn=partial(
      _get_spec, mass_kg, size_scale, sliding_friction, friction_scale
    ),
  )
