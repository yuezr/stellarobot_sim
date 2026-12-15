# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""GaiaPro right-hand robot configuration.

GaiaPro 是 Gaia20 之外的第二只灵巧手资产（``assets/robots/Gaiapro_Right/``）。与
Gaia20 **同构**的部分：掌心 body ``right_palm_link`` + 5 指、指尖 site 命名
``right_<finger>_tip``、碰撞 geom 命名 ``right_<body>_col``、全部位置伺服
（``<position>`` actuator，kp/kv）——所以 :func:`_get_assets` / :func:`_get_spec`
与 Gaia20 逐行同构。唯一的路径差别：本资产的 MJCF 直接放在资产目录根
（``Gaiapro_Right/gaiapro_right.xml``，``meshdir="meshes"``），不像 Gaia20 有
``mjcf/`` 子目录与 equality/tendon 两套耦合 XML（GaiaPro 只有一套，故
:func:`get_gaiapro_hand_cfg` 没有 ``coupling`` 参数）。

与 Gaia20 的**结构差异**——绑定层必须知道的两条：

  1. **拇指 5 节**：``right_thumb_joint_1..5``，指尖 site ``right_thumb_tip`` 挂在
     ``right_thumb_link_5`` 上；其余四指仍是 ``link_1..4``，指尖在 ``link_4``。
     Gaia20 拇指只有 4 节——照抄 Gaia20 的 ``.*_link_4`` 指尖正则会漏掉拇指指尖。
  2. **无 equality/mimic**：21 个关节**全部独立驱动**（Gaia20 是 16 驱动 + 4 个
     mimic，joint_4 从动于 joint_3）。GaiaPro 不存在"从动关节"这回事，所以
     ``reset_joint_position_range`` 之类的关节级 DR 必须覆盖全部 21 个关节。

关节 range 也与 Gaia20 不同，尤其**非拇指 joint_3/joint_4 的符号**：GaiaPro 用
``axis="0 -1 0"`` + ``range="[-1.5708, 0]"`` 表达与 Gaia20 ``axis="0 1 0"`` +
``[0, 1.5708]`` 完全相同的屈曲方向（``middle_joint_4`` 是例外，仍是 ``axis="0 1 0"``
+ 正 range，但物理方向一致）。因此 :data:`GAIAPRO_HAND_HOME_KEYFRAME` 不能从 Gaia20
照抄数值，见该常量的注释。

资产本身的已知坑（不是本模块引入的，是 MJCF 里就有的，绑定时要绕开）：

  * ``right_thumb_link_2_col`` 在 XML 里被注释掉了（拇指第 2 节没有碰撞体）；
  * 非拇指 ``*_link_1_col`` 是 ``contype=0 conaffinity=0``（不参与碰撞），
    ``*_link_2_col`` 是 ``contype=2 conaffinity=2``（只与同为 2 的 geom 碰，
    与 ``contype=1`` 的物体**不产生接触**）——所以与物体的有效接触面是
    ``link_3``/``link_4``（拇指 ``link_3``/``link_4``/``link_5``）;
  * ``kp/kv`` 是从 gaiahand20_right 继承的**占位值**（XML 注释自己声明的：
    "Verify against real motor specs"），不是实测电机参数；
  * ``<option noslip_iterations="10"/>``。
"""

from functools import partial
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

_ASSET_DIR = Path(__file__).resolve().parent

# 本资产的 MJCF 就放在资产目录根（不是 gaia20 的 mjcf/ 子目录）。单文件、无耦合变体。
_GAIAPRO_XML = "gaiapro_right.xml"


def _resolve_gaiapro_hand_xml(hand_side: str) -> Path:
  """Path to the GaiaPro MJCF.

  与 Gaia20 的 ``_resolve_gaia20_hand_xml`` 同形：``hand_side`` 是第一个位置参数，
  但目前只有右手资产，其它取值直接报错而不是静默回退到右手——静默回退会把"资产
  拿错了"测量成"策略有差异"。
  """
  if hand_side != "right":
    raise ValueError(
      f"Unsupported hand_side '{hand_side}'. Only 'right' is available for GaiaPro."
    )
  xml_path = _ASSET_DIR / _GAIAPRO_XML
  if not xml_path.exists():
    raise FileNotFoundError(f"GaiaPro right-hand MJCF not found: {xml_path}")
  return xml_path


def _add_assets(
  assets: dict[str, bytes], mesh_root: Path, meshdir: str, pattern: str
) -> None:
  for path in mesh_root.glob(pattern):
    if path.is_file():
      assets[f"{meshdir}/{path.name}"] = path.read_bytes()


def _get_assets(xml_path: Path, meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  mesh_root = (xml_path.parent / meshdir).resolve()
  _add_assets(assets, mesh_root, meshdir, "*.STL")
  _add_assets(assets, mesh_root, meshdir, "*.stl")
  _add_assets(assets, mesh_root, meshdir, "*.OBJ")
  _add_assets(assets, mesh_root, meshdir, "*.obj")
  return assets


def _get_spec(
  xml_path: Path,
  stiffness_scale: float = 1.0,
  force_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Load the GaiaPro MJCF and optionally rescale the hand actuators.

  ``stiffness_scale`` multiplies the position-actuator stiffness (``kp``), and
  ``force_scale`` the actuator force limit (``forcerange``) -- same two knobs and
  same semantics as Gaia20's ``_get_spec`` (see there for the gainprm/biasprm
  rationale: scaling kp scales ``gainprm[0]`` and ``biasprm[1]`` together, and
  ``biasprm[2]`` = -kv is deliberately left untouched). Both default to 1.0, so
  the authored XML is reproduced unchanged.
  """
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.assets = _get_assets(xml_path, spec.meshdir)
  if stiffness_scale != 1.0 or force_scale != 1.0:
    for actuator in spec.actuators:
      if stiffness_scale != 1.0:
        gain = actuator.gainprm
        gain[0] *= stiffness_scale
        actuator.gainprm = gain
        bias = actuator.biasprm
        bias[1] *= stiffness_scale
        actuator.biasprm = bias
      if force_scale != 1.0:
        actuator.forcerange = actuator.forcerange * force_scale
  return spec


# 21 个独立关节（拇指 5 + 四指各 4），全部由一个 <position> actuator 驱动。
GAIAPRO_HAND_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    XmlActuatorCfg(
      target_names_expr=(".*_(thumb|index|middle|ring|little)_joint_.*",),
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)


# 关节名 -> home 值。数值意图与 Gaia20 的 home 一致（半屈曲的"虚握"），但**不能照抄
# Gaia20 的数**：GaiaPro 的非拇指 joint_3/joint_4 用负 range 表达屈曲（见模块 docstring），
# 所以相同物理屈曲在 GaiaPro 上写负值。对照表（物理方向 → 本资产的符号）：
#
#   Gaia20 (axis +y, range [0, 1.5708])   ->   GaiaPro (axis -y, range [-1.5708, 0])
#       joint_3 = +0.8                        ->   joint_3 = -0.8
#       joint_4 = +0.5                        ->   joint_4 = -0.5
#
# middle_joint_4 是唯一例外（仍是 axis +y / 正 range），故取 +0.5。
#
# 拇指是**占位值**：GaiaPro 拇指 5 节与 Gaia20 的 4 节不同构，没法映射。取
# (0.0, 0.35, 0.6, 0.6, -0.6)——前四节沿用 Gaia20 的量级、第 5 节按 XML 注释
# "thumb_joint_5 mirrors thumb_joint_4"（同轴反向）取 -0.6。真正的初始抓取由
# ``pose_editor`` 手调后存 npy、训练链从 npy 读（见 pose_reach 的任务层常量），
# 本 keyframe 只在单独 ``view`` 这个资产时起作用。
GAIAPRO_HAND_HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.5),
  rot=(1.0, 0.0, 0.0, 0.0),
  joint_pos={
    # Thumb — 5 independent joints (GaiaPro only)
    ".*_thumb_joint_1": 0.0,
    ".*_thumb_joint_2": 0.35,
    ".*_thumb_joint_3": 0.6,
    ".*_thumb_joint_4": 0.6,
    ".*_thumb_joint_5": -0.6,
    # Index
    ".*_index_joint_1": 0.0,
    ".*_index_joint_2": 0.8,
    ".*_index_joint_3": -0.8,
    ".*_index_joint_4": -0.5,
    # Middle
    ".*_middle_joint_1": 0.0,
    ".*_middle_joint_2": 0.8,
    ".*_middle_joint_3": -0.8,
    ".*_middle_joint_4": 0.5,
    # Ring
    ".*_ring_joint_1": 0.0,
    ".*_ring_joint_2": 0.8,
    ".*_ring_joint_3": -0.8,
    ".*_ring_joint_4": -0.5,
    # Little — joint_1 外展，同 Gaia20 的 0.3
    ".*_little_joint_1": 0.3,
    ".*_little_joint_2": 0.8,
    ".*_little_joint_3": -0.8,
    ".*_little_joint_4": -0.5,
  },
  joint_vel={".*": 0.0},
)


def get_gaiapro_hand_cfg(
  hand_side: str = "right",
  stiffness_scale: float = 1.0,
  force_scale: float = 1.0,
) -> EntityCfg:
  """Build the GaiaPro Hand EntityCfg.

  与 :func:`get_gaia20_hand_cfg` 同形，只少了 ``coupling``——本资产只有一套 MJCF，
  没有 joint_3 -> joint_4 的 equality/tendon 变体。

  ``stiffness_scale`` / ``force_scale`` 在加载 MJCF 时统一缩放手的位置伺服
  （stiffness = ``kp``，force = ``forcerange``），默认 1.0 = 原样。语义与 Gaia20 一致：
  这是烘进基础模型的确定性标称改动，与每集的 ``pd_gains`` / 接触 DR 事件叠加。
  """
  xml_path = _resolve_gaiapro_hand_xml(hand_side)
  return EntityCfg(
    init_state=GAIAPRO_HAND_HOME_KEYFRAME,
    spec_fn=partial(_get_spec, xml_path, stiffness_scale, force_scale),
    articulation=GAIAPRO_HAND_ARTICULATION,
  )
