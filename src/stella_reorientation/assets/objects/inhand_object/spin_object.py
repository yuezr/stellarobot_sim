# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""In-hand object registry — the single place to register a tip-spin object.

「传一个物体进来，训练它」的标准化流程 = 在这里加一条 :class:`SpinObjectSpec`，
其余全部自动派生：

  1. **注册物体** —— 加一条 spec（资产工厂 / 质量）。
  2. **调整抓取** —— ``pose_editor --object <name>`` 的 ``--object`` 列表从这里
     派生（经 ``calibrate_grasp`），C 键保存到 ``cache/<name>_initial_state.npy``，
     正是训练时读的那份 npy，没有代码改动。
  3. **训练** —— ``scripts/train/train_hora_two_stage.sh --object <name>`` 从
     spec 派生 task id / run 名（训练轮次走共享 ``spin_hora_config``），注册新物体
     后脚本不用改；自转轴系在任务层 ``spin_hora_config.HORA_AXIS_BY_OBJECT``。

一个物体在这里**不可推导**的两样东西：

  * 资产工厂 ``factory`` —— 几何（box / sphere / STL 凸包）+ 碰撞 + 质量，见
    ``cube_cfg`` / ``agility_ball_cfg`` / ``nailong_cfg`` 等，各有各的几何代码；
  * 机器人根位姿 ``robot_root_pos`` —— 影响 npy 解析出的 robot_init_state。

自转轴系（``axis_frame`` / ``spin_axis``）不是 spec 字段 —— 它是可改的调参项，权威
在任务层 ``spin_hora_config.HORA_AXIS_BY_OBJECT``（球 palm +X，方块/十二面体/草莓
object +Z），改那里直接生效。

其余（奖励 / 域随机化 / 时间延迟 / 自转目标那一整套配方）是**共享**的，在任务层
``spin_hora_config.spin_hora_extra_kwargs()``，不属于任何单个物体。个别球上量出来、
新物体最好重测的几何阈值，可通过 ``recipe_overrides`` 在共享配方之上按物体覆盖。

本模块只依赖资产层（import 这些工厂模块与 ``calibrate_grasp.py`` 同一层级），不反向
依赖任务层——所以 ``calibrate_grasp`` / ``pose_editor`` 和任务注册层都能无环引用它。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .agility_ball_cfg import get_agility_ball_cfg
from .ball_4cm_cfg import get_ball_4cm_cfg
from .cube_cfg import get_cube_cfg
from .cylinder_cfg import get_cylinder_cfg
from .dodecahedron_cfg import get_dodecahedron_cfg
from .nailong_cfg import get_nailong_object_cfg
from .strawberry_cfg import get_strawberry_cfg

# Repo root, for deriving ``cache/<name>_initial_state.npy`` (pose_editor's C key).
# spin_object.py 在 src/stella_reorientation/assets/objects/inhand_object/，故
# parents[5] = 仓库根。
_CACHE_DIR = Path(__file__).resolve().parents[5] / "cache"

# ``get_<name>_cfg`` 的统一调用形状（所有工厂共享，见各 *_cfg.py）。
#   factory(mass_kg, size_scale, sliding_friction, friction_scale) -> EntityCfg
_ObjectFactory = Callable[..., object]


@dataclass(frozen=True)
class SpinObjectSpec:
  """One tip-spin object's identity + the training-chain values derived from it.

  ``name`` 同时充当 task stem（``gaia20_<name>_tip_z[_slow_hora{,_s2}]``）、碰撞
  geom 名（``object/<name>``）、抓取 npy 文件名（``cache/<name>_initial_state.npy``）
  —— tip-spin 约定「物体的 geom 按物体命名」，当前所有物体三者一致；真需要分叉时
  再加显式字段（YAGNI，暂不分）。
  """

  name: str
  factory: _ObjectFactory
  default_mass_kg: float
  default_size_scale: float = 1.0

  # --- npy 驱动的自转训练链（只对走标准化流程的物体填） ---
  robot_root_pos: tuple[float, float, float] = (0.0, 0.0, 0.5)
  hand_coupling: str = "tendon"  # 非-HORA 命名 task 的默认耦合（HORA 统一 tendon）
  # 非空 = 注册 gaia20_<name>_tip_z + HORA 两阶段链（工具层用不到的物体留空）。
  tip_z_run_name: str = ""
  hora_run_name: str = ""
  # 在共享球配方之上、按物体覆盖的键值（最后 merge）。用于球上量出来、新物体应重测的
  # 几何阈值（palm_clear_z / fingertip_floor_z / object_tilt_range / object_z_palm_x_*）
  # 等。当前球/方块都先用共享值，故留空。
  recipe_overrides: dict = field(default_factory=dict)
  # 采集器是否用 uniform SO(3) 随机化物体姿态（gen_grasp 的 randomize_object_orientation）。
  # 所有自转物体都用 True（全姿态多样性，靠 settle+hold 窗口筛出真正抓得住的姿态）。曾为
  # 圆柱置 False：锐端面棱 + 零曲率线接触在低摩擦下接不了 full SO(3)（乱摆刮棱 → NaN）；
  # 圆柱已改高摩擦（nailong 1.6，见下），此顾虑消失，故回到 True。
  uniform_orientation: bool = True


# 顺序即 ``calibrate_grasp --object`` 的注册表迭代顺序（展示时仍 sorted，见该脚本）。
SPIN_OBJECTS: dict[str, SpinObjectSpec] = {
  "agility_ball": SpinObjectSpec(
    name="agility_ball",
    factory=get_agility_ball_cfg,
    default_mass_kg=0.050,
    # 球自转轴系（palm +X）见 spin_hora_config.HORA_AXIS_BY_OBJECT。
    hand_coupling="tendon",
    tip_z_run_name="TipSpinZ_Ball",
    hora_run_name="BallTipZSlowHora",
  ),
  "cube": SpinObjectSpec(
    name="cube",
    factory=get_cube_cfg,
    default_mass_kg=0.120,
    hand_coupling="equality",
    tip_z_run_name="TipSpinZ_Cube",
    hora_run_name="CubeTipZSlowHora",
  ),
  "dodecahedron": SpinObjectSpec(
    name="dodecahedron",
    factory=get_dodecahedron_cfg,
    default_mass_kg=0.060,
    # 面/棱接触（非球点接触），轴系同 cube。
    hand_coupling="equality",
    tip_z_run_name="TipSpinZ_Dodecahedron",
    hora_run_name="DodecahedronTipZSlowHora",
  ),
  "strawberry": SpinObjectSpec(
    name="strawberry",
    factory=get_strawberry_cfg,
    default_mass_kg=0.060,
    # 草莓：真实基-尖形状（48.2×46.3×58.1 mm，高度轴 +Z），60 mm 直径（scale ≈1.213）。
    hand_coupling="equality",
    tip_z_run_name="TipSpinZ_Strawberry",
    hora_run_name="StrawberryTipZSlowHora",
  ),
  "nailong": SpinObjectSpec(
    name="nailong",
    factory=get_nailong_object_cfg,
    default_mass_kg=0.030,
  ),
  "cylinder": SpinObjectSpec(
    name="cylinder",
    factory=get_cylinder_cfg,
    default_mass_kg=0.060,
    # 非-HORA 基线用 equality 耦合（与 cube/dodecahedron/strawberry 一致；
    # calibrate_grasp 也按 equality 填 non-thumb j4）。HORA 链照旧统一 tendon。
    hand_coupling="equality",
    tip_z_run_name="TipSpinZ_Cylinder",
    hora_run_name="CylinderTipZSlowHora",
    # 覆盖共享球配方的摩擦 DR，把圆柱训练摩擦顶到 nailong 高摩擦级（sim-to-real 修复）。
    #
    # 两次方向决策的因果链，别改回低摩擦：
    #
    #   ① «忠实 μ=0.7» 路线（已弃）：让训练接触 μ 恒 ≈ 真机 0.7（手橡胶主导）。球走这条
    #      「安全方向」（训练 μ∈[0.14,0.42] < 真机 0.7）没问题——球是点接触有曲率。圆柱是
    #      零曲率 line contact + 锐端面棱，μ=0.7 下自转一快过 ~0.43 rad/s 就端面棱刮手 mesh
    #      → 求解器发散 NaN。target 压 0.3 + overspeed 惩罚只软性限速，挡不住早期随机策略
    #      甩到 0.75 rad/s 越线，训练 iter~9 直接 Na 死——忠实路线贴着 NaN 门槛，弃。
    #
    #   ② «高摩擦 + 真机包胶» 路线（现版）：回 nailong 1.6 级高摩擦让物体侧主导接触 μ
    #      （∈[0.7,3.0]，均值 ~1.65），线接触不打滑 → 不刮棱 → 不 NaN，圆柱能像 nailongpush
    #      一样训高速自转。代价是训练 μ 高于裸 PLA 圆柱的真机值，所以**真机圆柱要缠防滑胶/**
    #      胶带**把真实 μ 抬到 ~1.6 对齐训练分布（物体主导 = 更抓 + 摩擦黏住不滑，西瓜籽效应
    #      也被压住）。
    #
    #   * object_friction abs [0.3, 3.0] —— 每集物体滑动 μ∈[0.3,3.0]，覆盖球配方 scale[0.2,0.4]；
    #   * robot_friction (1.0, 1.0) —— 关掉手橡胶 DR（球配方 scale[0.2,0.6] 把 0.7 拉到
    #     [0.14,0.42]，正是圆柱线接触 NaN 的低 μ 区），手固定 0.7 = 真机（手没改，不包胶）。
    #   condim=3 下 torsional/rolling 是死参数；基础摩擦用 nailong 的 1.6（见 cylinder_cfg），
    #   play（剥 DR）时滑动回落到 1.6×friction_scale 0.8 ≈ 1.28，仍物体主导 ≈ 包胶真机。
    recipe_overrides={
      "object_friction_op": "abs",
      "object_friction_range": (0.3, 3.0),
      "robot_friction_range": (1.0, 1.0),
    },
  ),
  "ball_4cm": SpinObjectSpec(
    name="ball_4cm",
    factory=get_ball_4cm_cfg,
    default_mass_kg=0.050,
  ),
}


def get_spin_object(name: str) -> SpinObjectSpec:
  """Look up one object spec by registry key."""
  try:
    return SPIN_OBJECTS[name]
  except KeyError:
    raise KeyError(
      f"Unknown spin object {name!r}; known: {sorted(SPIN_OBJECTS)}"
    ) from None


def default_grasp_npy(name: str) -> Path:
  """The ``cache/<name>_initial_state.npy`` pose_editor's C key saves / training reads."""
  return _CACHE_DIR / f"{name}_initial_state.npy"


def grasp_cache_npy(name: str) -> Path | None:
  """The ``gen_grasp`` distribution ``cache/<name>_grasps_n<N>.npy``, if collected.

  ``None`` when the object has no collected grasp cache (training falls back to the
  single ``default_grasp_npy`` center grasp). With several ``_grasps_n<N>`` files,
  the largest ``N`` parsed from the filename wins — deterministic, and no numpy
  import (this module stays asset-layer-only, no numpy dependency).
  """
  candidates = tuple(_CACHE_DIR.glob(f"{name}_grasps_n*.npy"))
  if not candidates:
    return None

  def _target_count(p: Path) -> int:
    suffix = p.stem[len(name) + len("_grasps_n"):]
    try:
      return int(suffix)
    except ValueError:
      return -1

  return max(candidates, key=_target_count)


# 走标准化自转训练链的物体名（注册 gaia20_<name>_tip_z + HORA 两阶段）。
SPIN_CHAIN_OBJECTS: tuple[str, ...] = tuple(
  name for name, spec in SPIN_OBJECTS.items() if spec.hora_run_name
)