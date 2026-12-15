# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""GaiaPro Hand pose_reach task-specific initial pose.

**初始抓取的真源是每个物体各自的 ``cache/<object>_initial_state_gaiapro.npy``**
—— 由 ``scripts/tools/pose_editor.py --hand gaiapro --object <object>`` 手调、
按 ``C`` 存下来的那一版。本模块在 import 时读它，把关节角 / 机器人根位姿 /
物体初始位姿 / 尺寸 / 质量一并取出来。

**按族（family）解析**，因为抓取是物体的属性、不是任务的属性：手型相同的
43 mm 方块与塑料锤，指关节角、掌心贴面深度、物体位姿全都不同。所以
``TRAINED_FAMILY`` 决定读哪一个 npy，两族各持一份，互不覆盖。

导出分两组，读的时候要看清楚是问谁：

  * ``GAIAPRO_POSE_REACH_OBJECT_*`` / ``ROBOT_*`` —— **训练族**（今天=锤子）。
    场景怎么摆、``force_ref_n`` 用多少牛顿，都看这一组。
  * ``GAIAPRO_POSE_REACH_CUBE_*`` —— **方块族自己的**尺寸/质量锚点。方块阶梯
    （``shape_families._CUBE_EDGES_M``）的质量全部由它派生，所以它不许跟着
    训练族走：把训练物体换成锤子时若顺手改了它，方块三档会静默改成锤子的密度。

.. warning::

   ``cache/*.npy`` 是 **gitignore 的**（见 .gitignore），CI 与别人的 checkout 上
   不存在。所以本文件保留了一套**几何推导的占位值**作为 fallback：
   npy 不在 → 用占位值 + 打一行日志。这样测试/无 npy 环境仍能建场景。

   但占位值**不是抓取**（下面各常量的注释记录了它为什么不是）；真机上训练前
   必须确认日志里打的是 ``[gaiapro] loaded tuned grasp from <当前族的 npy>``，
   而不是 ``fallback`` —— 尤其**换物体之后**：日志里出现的是 cube 那个 npy 的
   名字，就说明训练族没换成功。

掌心帧约定（与 gaia20 一致，本资产实测核对过）：
  * **+X = 掌心法线**（掌面朝 +X；拇指在 +X 侧，与 tip_spin 的掌帧约定同）；
  * **+Y = 手指展开方向**；
  * **+Z = 沿手指伸出方向**。
"""

from __future__ import annotations

from pathlib import Path

from mjlab.entity import EntityCfg

from stella_reorientation.assets.objects.inhand_object.npy_grasp_io import (
  load_npy_grasp_file,
)
from stella_reorientation.assets.robots.Gaiapro_Right.gaiapro_right_cfg import (
  GAIAPRO_HAND_HOME_KEYFRAME,
)
from stella_reorientation.assets.robots.Gaiapro_Right.joint_names import (
  GAIA_PRO_SIM_JOINT_NAMES_21,
)

# Repo root -> cache/, the same idiom as assets/objects/inhand_object/spin_object.py
# (this file sits two directories deeper, hence parents[6] not parents[5]).
_CACHE_DIR = Path(__file__).resolve().parents[6] / "cache"

#: Which family's grasp this module resolves. Must name a family registered in
#: ``shape_families.SHAPE_FAMILIES`` -- importing it from there would be circular
#: (``shape_families`` imports this module), so the literal lives here and
#: ``shape_families`` re-exports it as its own ``TRAINED_FAMILY``. The two are
#: cross-checked by ``test_gaiapro_grasp_source``.
TRAINED_FAMILY: str = "hammer"

#: Per-family tuned grasps. Each was dialled at its own size/mass/mesh, so they
#: are NOT interchangeable: reading the cube's npy while the scene builds a hammer
#: silently yields a cube-sized, cube-weighted grip around the plastic hammer -- the
#: hand closes on nothing and training starts from a dropped object.
#:
#: **A tuned grasp does not survive a mesh swap, even under the same family name.**
#: This npy stores the OBJECT's pose, so the plastic hammer that replaced the
#: 140 mm claw hammer on 2026-10-08 reads the old file and is placed at the old
#: object's grip until someone re-tunes it -- silently, because the file is present
#: and parses. Re-tune with ``scripts/tools/pose_editor.py --hand gaiapro --object
#: hammer --mass-kg 0.1``; see also ``_GRASP_CACHE_BASE_STEM`` for the other half.
TUNED_GRASP_NPY_BY_FAMILY: dict[str, Path] = {
  "cube_43": _CACHE_DIR / "cube_initial_state_gaiapro.npy",
  "hammer": _CACHE_DIR / "hammer_initial_state_gaiapro.npy",
}

# pose_editor's C key output for the trained family. The "_gaiapro" suffix is what
# keeps it from colliding with the gaia20 cube grasp in
# cache/cube_initial_state.npy, which belongs to a different hand and a different
# 54 mm cube and must not be read here.
TUNED_GRASP_NPY = TUNED_GRASP_NPY_BY_FAMILY[TRAINED_FAMILY]

#: The diverse stable-grasp distribution G collected by
# ``scripts/gen_grasp_pose_reach.py``. Rows share the tuned npy's layout, so one
# row is one (q, object pose) pair that survived a 3 s hold -- see
# ``resolve_grasp_cache``. Not required to exist.
#:
#: **The stem names the family.** A cache carries the *object pose* of the family
#: it was collected on, and ``reset_grasp_from_cache`` writes that pose onto
#: whatever the scene built -- so one cache file is only ever valid for one family.
#: A shared stem means the cube's 20 000 rows are replayed onto the plastic hammer:
#: every reset puts the object at a cube grasp (~5 cm out along the palm normal),
#: the hand closes on air, and the run trains from a dropped object with nothing
#: reporting why. Hence one stem per family, matching the ``cache_glob``
#: ``shape_families`` gives each registry entry.
#:
#: The family name is necessary but not sufficient: a cache is also pinned to the
#: *mesh*, so replacing a family's object under the same name -- as the plastic
#: hammer did here -- leaves a same-named file holding the previous
#: object's poses, which ``resolve_grasp_cache`` (largest ``_n<N>`` wins) will
#: happily replay. Deleting or renaming the stale file is part of the swap, and it
#: is silent if skipped: there is no error, only a hand closing on air.
_GRASP_CACHE_BASE_STEM = "cube_grasps_gaiapro"

#: Families whose cache predates per-family naming and therefore carries no family
#: suffix. Only the cube's is historical (``cube_grasps_gaiapro_n20000.npy``, the
#: cache the task was developed on). Every family added since -- the hammer
#: included -- gets the suffixed stem by the rule below, which is exactly what
#: ``shape_families``' globs already spell out: ``cube_grasps_gaiapro_<name>``.
_LEGACY_GRASP_CACHE_STEM: dict[str, str] = {"cube_43": _GRASP_CACHE_BASE_STEM}


def grasp_cache_stem(family: str) -> str:
  """The cache stem for ``family`` -- ``cube_grasps_gaiapro_<family>``.

  The collector and the resolver both go through this, so a collected file is
  found by the next training run without either side naming a filename.
  """
  return _LEGACY_GRASP_CACHE_STEM.get(family, f"{_GRASP_CACHE_BASE_STEM}_{family}")


def grasp_cache_glob(family: str) -> str:
  """What ``resolve_grasp_cache`` searches for -- one pattern per family."""
  return f"{grasp_cache_stem(family)}_n*.npy"


def grasp_cache_filename(family: str, target_count: int) -> str:
  """What the collector writes for ``family``.

  One function for both ends of the cache on purpose: the collector never reads
  back the file it wrote, so a drift between the name it produces and the pattern
  the resolver globs is invisible until a fresh run silently trains on the single
  tuned grasp instead of the distribution someone collected.
  """
  return f"{grasp_cache_stem(family)}_n{target_count}.npy"


GRASP_CACHE_STEM = grasp_cache_stem(TRAINED_FAMILY)
GRASP_CACHE_GLOB = grasp_cache_glob(TRAINED_FAMILY)


def resolve_grasp_cache(
  cache_dir: Path | str = _CACHE_DIR, family: str = TRAINED_FAMILY
) -> Path | None:
  """The collected grasp cache ``cache/<stem>_n<N>.npy`` for ``family``, if any.

  ``None`` when nothing has been collected -- training then resets from the single
  ``TUNED_GRASP_NPY`` grip exactly as it did before the cache existed. With
  several ``_n<N>`` files the largest ``N`` parsed from the filename wins, the same
  rule ``spin_object.grasp_cache_npy`` uses (deterministic, and no numpy import).

  Another family's cache is never a candidate -- see ``GRASP_CACHE_STEM``. The
  family is a parameter rather than a module read so a caller can ask about a
  family that is not the trained one, which is how the contract test pins the
  isolation without depending on which family is trained today.

  Deliberately *not* raising on a malformed candidate: an extra ``_n``-suffixed
  file someone dropped in cache/ must not take training down. A parse failure
  scores -1 and therefore loses to any real count.
  """
  stem = grasp_cache_stem(family)
  candidates = tuple(Path(cache_dir).glob(grasp_cache_glob(family)))
  if not candidates:
    return None

  def _target_count(path: Path) -> int:
    suffix = path.stem[len(stem) + len("_n"):]
    try:
      return int(suffix)
    except ValueError:
      return -1

  return max(candidates, key=_target_count)

# ---------------------------------------------------------------------------
# Fallback: robot root pose —— 掌心朝上
# ---------------------------------------------------------------------------
# R_y(-90°) = (cos(-45°), 0, sin(-45°), 0)。把掌帧 +X（掌心法线）转到世界 +Z ⇒ 掌心朝上，
# 手指指向世界 -X（水平）。这是 ``pose_reach_constants.py`` 记录的基准约定。
#
# gaia20 用的是 R_y(-110°)（多 tilt 20°，其注释写"palm faces up and slightly back"）——
# 那 20° 是配 gaia20 的笼子调出来的，对 GaiaPro 没有依据，故这里回到基准 -90°。
# 实测：tuned npy 的 hand_y_deg 也正是 -90°，两者一致。
_FALLBACK_ROBOT_ROOT_POS = (0.0, 0.0, 0.5)
_FALLBACK_ROBOT_ROOT_ROT = (0.70710678, 0.0, -0.70710678, 0.0)
# 上面那个 R_y 的偏航角（度），即抓取行布局里的 ``hand_y_deg`` 列。与 tuned npy 同量纲。
_FALLBACK_HAND_Y_DEG = -90.0

# ---------------------------------------------------------------------------
# Fallback: cube initial pose —— 掌心局部 (0.0484, 0.010, 0.075) 过 R_y(-90°) 到世界
# ---------------------------------------------------------------------------
# 掌心局部的取法（实测 GaiaPro 在 home 位姿下的碰撞几何）：
#   * 掌心碰撞 mesh 的掌面在 x = 0.0269（包围盒 x ∈ [-0.0240, 0.0269]）；
#   * 方块半棱 0.0215 ⇒ 贴掌面放置时中心 x = 0.0269 + 0.0215 = 0.0484；
#   * y = 0.010 ≈ 四指指腹的 y 中心（index 0.032 / middle 0.010 / ring -0.012 /
#     little -0.045 的中位数），让方块落在手指的展开中线上；
#   * z = 0.075 取掌面在 z 方向的覆盖上界（掌 mesh z ≤ 0.062）与四指远端指腹
#     （z ≈ 0.12~0.15）之间 —— 即"掌托得住、指尖够得着"的区间。与方块大小无关。
# 世界坐标 = root_pos + R_y(-90°) @ (0.0484, 0.010, 0.075) = (-0.075, 0.010, 0.5484)。
_FALLBACK_CUBE_INIT_POS = (-0.075, 0.010, 0.5484)
_FALLBACK_CUBE_INIT_ROT = (1.0, 0.0, 0.0, 0.0)  # identity；训练会随机化

# cube_reorient 的 fallback 目标尺寸/质量。
#
# **``_FALLBACK_OBJECT_EDGE_M`` 是方块阶梯的尺寸真源**：``shape_families._CUBE_EDGES_M[1]``
# 必须与它相等，``test_shape_families_contract::test_trained_family_reproduces_the_tuned_object``
# 拿**编译后的** geom 半棱与 body 质量去比 ``GAIAPRO_POSE_REACH_CUBE_*``。
# 所以「把方块改成别的尺寸」= 改这里 + 改 ``_CUBE_EDGES_M`` + 重调 npy，三者同时。
#
# ``size_scale`` 是相对 **这里** 的倍率（``object_edge_m = _FALLBACK_OBJECT_EDGE_M
# * size_scale``），不是相对 ``object_cfg.BASELINE_EDGE_M``（cube.xml 的 54 mm）——
# 后者是 ``ShapeFamily.size_scale`` 那套给观察用的口径，两回事。
_FALLBACK_OBJECT_EDGE_M = 0.043
_FALLBACK_OBJECT_MASS_KG = 0.050

# ---------------------------------------------------------------------------
# Fallback: hammer initial pose —— 掌心局部 (0.100, 0.010, 0.137) 过 R_y(-90°) 到世界
# ---------------------------------------------------------------------------
# 掌心局部的取法与方块那组同源（掌心面 x = 0.0269、指腹 y 中线 0.010）。
#
# 朝向沿用旧那把的惯例：**长轴顺着手指，不是顺着掌心法线**。体帧长轴是 z（两版 STL
# 都沿 z 建模），合成掌→世界那个 R_y(-90°) 之后，体帧轴到掌帧的对应是
# **体 x → 掌 +y、体 y → 掌 +x、体 z → 掌 −z**（实测，不是按惯例推的）。所以物体在
# 掌帧的包围盒 = 172 mm 的长轴落在掌 z 上、两侧是头的 31.18 (掌 x) / 50.0 (掌 y) mm。
# 2026-10-14 换 172 mm 新网格时复核过这张对应表：**没动**，因为新网格的 PCA 长轴
# 还是体帧 z（(0.0062, 0, −1.0)，离 −z 0.35°），所以四元数不变。
# 把原点（= 包围盒中心）放在掌心局部 (100, 10, 137) mm 时，对 172 mm 这把实测：
#   * 物体所占的掌帧 x 区间是 **[84.4, 115.6] mm**（31.1 mm 宽，由头宽顶着），而掌面在
#     x = 26.9 mm —— 离掌面最近 **57.5 mm**；
#   * 掌帧 z 区间 [51.1, 222.9] mm（整条 171.8 mm 沿手指）、y 区间 [−15.0, 35.0] mm；
#   * 三个碰撞几何到 base 汤（掌心 + 五个近节的三角形汤）的最小**真实**间隙（这次用
#     ``mj_geomDistance`` 量的，不是当年那个 AABB 代理量）= **57.60 mm**（``hammer_head``
#     对 ``right_base_link_col``）。所以**没有穿掌**。
#     （别拿 ``mj_geomDistance`` 对 ``hammer_visual`` 量 —— 它 contype=0/conaffinity=0，
#     会**假报 0.00 mm**。只信三个碰撞几何。）
# 旧那把 140 mm 的四元数 (0.5, −0.5, −0.5, −0.5) 是同一件事：旧长轴在**体帧 y**，
# 映射到掌帧 ∓Z。所以对应取法就是把长轴从体帧 y 换到体帧 z 之后的那一个。
# （教训：这条"贴着掌面外侧、与手指平行地浮在指上方"的形状**不是**从
# ``geom_rbound`` 或工作空间规则推得出来的 —— 那两条都只约束**位置**，对朝向一无所知。
# 只有把顶点变换到掌帧去量才知道。所以这里记的是实测值，不是推导值。）
#
# **位置**由工作空间规则定，实测（``ManagerBasedRlEnv`` + 采集器的 ``workspace_params``，
# 1 env，CPU；下表是 2026-10-14 换 172 mm 新网格后重测的）：
#   * 碰撞几何 ``hammer``（柄的**上半段**，见下）的 ``geom_rbound`` = **38.11 mm**
#     （另两壳：``hammer_butt`` 38.11、``hammer_head`` 32.37；判据只读主几何）；
#   * ``positions_are_admissible`` 要求 ``base_clearance(原点) >= rbound``（绝对判据，
#     见 ``mdp/goal_sampling.positions_are_admissible``；base 是掌心+拇指近节的三角形汤）；
#   * 目标盒能提供的 ``base_clearance`` 天花板是 **89.09 mm**（在 (100, −23, 145) mm 处），
#     所以余量 **+50.98 mm**（旧那把 52.95 时只有 +36.14）；
#   * 在 y = 10 mm、z = 137 mm 这条线上实测可行 x 区间 **x ∈ [48.44, 100] mm**，51.56 mm 宽
#     （旧那把只剩 34.25 mm 宽 —— rbound 掉下来，同一把尺子上能放的区间就宽了）；
#   * 在 x = 100 mm、y = 10 mm 这条线上实测可行 z 区间是**整条 [100, 145] mm**。
# 上面那条位置实测 ``base_clearance`` = **85.05 mm ≥ 38.11 mm ✓**、原点在目标盒内 ✓、
# 余量 **+46.94 mm**。（这个位姿的掌心帧原点恰好是 (100.00, 10.00, 137.00) mm，
# 也就是上面那条"y = 10 / z = 137"的线在 x = 100 —— 线的右端点上。）
# 整个目标盒里可行的体积占比实测 **47.12 %**（41 × 11 × 41 网格，8714/18491）。
# （同一把尺子下的对比：旧那把 239.6 mm 的锤子 rbound 53.21 mm 时是 30.98 %；215 mm 那把
# 52.95 mm 时是 31.24 %。所以拆壳把目标采样的预算从"旧物体本体就 1.2 %"抬到了 30 %，
# 2026-10-14 换成**本来就不用削柄**的 172 mm 之后又抬到 47.12 %。）
# （base 汤只由手决定，与物体无关，所以 85.05 / 89.09 / 两条线的可行区间端点换物体也不动
# —— 变的只有 rbound，以及由它派生的可行体积和区间宽度。）
#
# **柄的落地方式是拆凸壳，不是扩目标盒。** 新网格整条柄（体帧 z 0→145）是一个 145 mm 长的
# 正六棱柱凸壳，``geom_rbound`` = **73.38 mm**。它**能**过 89.09 mm 的天花板 —— 但吃掉
# **82.4 %** 的预算，整盒只剩 15.7 mm 给目标采样用；不拆的话可行体积会掉回去。整体凸壳
# 则是 145.86 mm 的柄加头，``geom_rbound`` = **112.12 mm**，**直接越顶**（89.09 的 125.9 %），
# 盒内可行体积**恰好是 0**，不是"少"而是"没有"。而且它和"抓得住"是互斥的：物体被攥住时
# 中心在 x ≈ 74–88 mm，那里的间隙只有 60–74 mm，要清出 112.12 得把中心浮到 x ≈ 150 mm
# （早在手指之外），``project_into_workspace`` 还会每步把锚点再往外推 ~40 mm，目标直接从
# 手里被拽出去。**扩盒子解决不了**，因为卡住的是物体自己的抓取位姿。
# 真正的杠杆是半径本身：柄是**直棱柱**，从中间切成两段凸壳后覆盖是**精确**的
# （见 ``hammer_cfg``：两段都是把同一圈顶点平移到两个切面造出来的凸壳，幻影体积 0 ——
# 新网格上三段凸壳体积之和 = 网格体积，逐位吻合），而主几何 rbound 从 73.38 掉到 38.11。
# 切点在柄的中站位（z = 72.5 mm）—— 取中点是为了让**较大的那一段尽量小**。
# 注意新网格上 ``HAMMER_HEAD_UNDERSIDE_MM`` 与 ``HAMMER_HANDLE_TOP_MM`` 相等（都是 145）：
# 柄真的在头的下底面结束，不再往头里插一段，所以"柄单壳"的上界就是头的下底面。
#
# **这个四元数不能和旧那把互换** —— 除非两把的长轴都在体帧 z（这一对恰好都是）。网格整个
# 换了（柄截面、总长、头形、质量都变了），所以位姿**按上面重新验过**；哪天真换一把长轴
# 不在体帧 z 的（就像 140 mm 那把在体帧 y），四元数必须重取。
#
# **这不是抓取。** 手只是"把这根棒子架在指上方"的合法起点 —— 真抓取用
# ``scripts/tools/pose_editor.py --hand gaiapro --object hammer --mass-kg 0.066`` 调。
# 世界坐标 = root_pos + R_y(-90°) @ (0.100, 0.010, 0.137) = (-0.137, 0.010, 0.600).
# 这个位置**没有随换网格改动**：它是"重心放在盒里、长轴顺手指"的合法起点，新网格在上面
# 逐条判据都过（余量从 +32.10 涨到 +46.94），而且它只在没有调好的 npy / 缓存时才会被用到。
_FALLBACK_HAMMER_INIT_POS = (-0.137, 0.010, 0.600)
_FALLBACK_HAMMER_INIT_ROT = (0.5, 0.5, 0.5, 0.5)

#: 各族 fallback 物体位姿 + 尺寸口径（``edge_m=None`` = 该族没有"棱长"这个量，
#: 尺寸由网格自己定，``size_scale`` 只当倍率）。键必须覆盖 ``TRAINED_FAMILY``。
_FALLBACK_BY_FAMILY: dict[str, dict] = {
  "cube_43": {
    "init_pos": _FALLBACK_CUBE_INIT_POS,
    "init_rot": _FALLBACK_CUBE_INIT_ROT,
    "edge_m": _FALLBACK_OBJECT_EDGE_M,
    "mass_kg": _FALLBACK_OBJECT_MASS_KG,
  },
  "hammer": {
    "init_pos": _FALLBACK_HAMMER_INIT_POS,
    "init_rot": _FALLBACK_HAMMER_INIT_ROT,
    # 锤子没有"棱长"：它的尺寸已经烘进 ``hammer_cfg.HAMMER_SIZE_SCALE``，
    # ``size_scale`` 只是相对那个尺寸的倍率。留 None 而不是填一个数，是为了让
    # ``object_edge_m`` 在被误用时炸出来，而不是给出一个看着合理的假数。
    # （总长 0.172 不是可替换项：它已经烘进网格，不是从 npy 的 size_scale 推出来的
    #   —— 这条族里的 size_scale 是相对烘焙尺寸的倍率，不是绝对长度。）
    "edge_m": None,
    "mass_kg": 0.066,
  },
}

# ---------------------------------------------------------------------------
# Hand joint angles (active keyframe)
# ---------------------------------------------------------------------------
# fallback 用资产层的 home keyframe（``gaiapro_right_cfg.GAIAPRO_HAND_HOME_KEYFRAME``），
# 单一真源、不复制 21 个数值。
#
# **这个位姿不是抓取**：实测该 home 位姿下四指远端指腹在 (x≈0.05~0.08, y≈-0.045~0.032,
# z≈0.12~0.15)，而拇指远节在 (x≈0.02~0.07, y≈0.065~0.094, z≈0.036~0.056) —— 拇指与
# 四指在 y/z 上都相差 6~10 cm，**构不成对指笼**；实测 5 个指尖对物体 0 接触、方块
# 静置 5 s 下沉 11 mm 后压在掌心上。所以它只是"手大致屈着"的合法初始位姿。
_FALLBACK_JOINT_POS: dict[str, float] = dict(GAIAPRO_HAND_HOME_KEYFRAME.joint_pos)


def load_tuned_grasp(npy_path: Path | str) -> dict | None:
  """Read a tuned-grasp ``.npy``, or ``None`` when the file is not there.

  Missing file -> ``None`` (the caller falls back). A file that IS there but does
  not parse raises: it means someone saved a grasp for a different hand, or the
  layout changed, and quietly training the geometric placeholder instead is the
  silent failure this whole path exists to remove.
  """
  path = Path(npy_path)
  if not path.exists():
    return None
  return load_npy_grasp_file(
    path,
    robot_root_pos=_FALLBACK_ROBOT_ROOT_POS,
    sim_joint_names=GAIA_PRO_SIM_JOINT_NAMES_21,
  )


def resolve_grasp(
  npy_path: Path | str, family: str = TRAINED_FAMILY, verbose: bool = True
) -> dict:
  """Every constant this module exports, resolved from ``npy_path``.

  Split out of the module body so the fallback branch is reachable from a test
  without reloading the module (``cache/*.npy`` is gitignored, so CI only ever
  takes the fallback -- it must not be the untested half).

  ``family`` selects whose fallback pose / size the result carries when the npy is
  missing; with an npy present it only decides ``object_edge_m``'s scale reference
  (see ``_FALLBACK_BY_FAMILY``). Pass it explicitly to resolve a family other than
  the trained one -- ``_CUBE_RESOLVED`` below does exactly that, with
  ``verbose=False`` so the one log line that matters (the trained family's) is not
  buried under the cube's.

  Returns a dict with the ``GAIAPRO_POSE_REACH_*`` values plus ``source``, which
  is the npy filename when a tuned grasp was read and ``"fallback"`` otherwise.
  ``object_edge_m`` is ``None`` for a family with no edge length (a mesh).
  """
  try:
    fallback = _FALLBACK_BY_FAMILY[family]
  except KeyError:
    raise KeyError(
      f"no fallback registered for family {family!r}; "
      f"known: {sorted(_FALLBACK_BY_FAMILY)}"
    ) from None

  def _edge(size_scale: float) -> float | None:
    """Edge length, or None when the family has no such quantity (a mesh)."""
    base = fallback["edge_m"]
    return None if base is None else base * size_scale

  grasp = load_tuned_grasp(npy_path)

  if grasp is None:
    if verbose:
      print(
        f"[gaiapro] {Path(npy_path).name} not found -> FALLBACK geometric placeholder "
        f"grasp for {family} (the hand does NOT grip the object; this is for "
        f"wiring/CI only). Tune one with scripts/tools/pose_editor.py --hand "
        f"gaiapro --object {family} --save-to cache/{Path(npy_path).name} "
        f"--mass-kg {fallback['mass_kg']}."
      )
    return {
      "source": "fallback",
      "robot_root_pos": _FALLBACK_ROBOT_ROOT_POS,
      "robot_root_rot": _FALLBACK_ROBOT_ROOT_ROT,
      "cube_init_pos": fallback["init_pos"],
      "cube_init_rot": fallback["init_rot"],
      "object_edge_m": fallback["edge_m"],
      "object_mass_kg": fallback["mass_kg"],
      "hand_y_deg": _FALLBACK_HAND_Y_DEG,
      "size_scale": 1.0,
      "joint_pos": _FALLBACK_JOINT_POS,
      "robot_init_state": EntityCfg.InitialStateCfg(
        pos=_FALLBACK_ROBOT_ROOT_POS,
        rot=_FALLBACK_ROBOT_ROOT_ROT,
        joint_pos=_FALLBACK_JOINT_POS,
        joint_vel={".*": 0.0},
      ),
      "cube_init_state": EntityCfg.InitialStateCfg(
        pos=fallback["init_pos"],
        rot=fallback["init_rot"],
      ),
    }

  if verbose:
    print(
      f"[gaiapro] loaded tuned grasp for {family} from {Path(npy_path).name}: "
      f"hand_y={grasp['hand_y_deg']:.1f} deg, size={grasp['size_scale']:.3f}, "
      f"mass={grasp['mass_kg']:.3f} kg"
    )
  return {
    "source": Path(npy_path).name,
    "robot_root_pos": grasp["robot_init_state"].pos,
    "robot_root_rot": grasp["robot_init_state"].rot,
    # The object pose in the npy is world coordinates in the tuning scene, which
    # puts the hand root at ROBOT_ROOT_POS -- the same origin the task uses, so it
    # drops in unchanged (both entity init states are offset by the env origin
    # together).
    "cube_init_pos": grasp["object_init_state"].pos,
    "cube_init_rot": grasp["object_init_state"].rot,
    "object_edge_m": _edge(grasp["size_scale"]),
    "object_mass_kg": grasp["mass_kg"],
    "hand_y_deg": grasp["hand_y_deg"],
    "size_scale": grasp["size_scale"],
    "joint_pos": dict(grasp["robot_init_state"].joint_pos),
    "robot_init_state": grasp["robot_init_state"],
    "cube_init_state": grasp["object_init_state"],
  }


_TRAINED_RESOLVED = resolve_grasp(TUNED_GRASP_NPY, TRAINED_FAMILY)
# The cube ladder's own anchor, resolved whether or not the cube is the trained
# family -- ``shape_families._cube_family`` derives every rung's mass from it, so
# it must not follow the trained object.
_CUBE_RESOLVED = resolve_grasp(
  TUNED_GRASP_NPY_BY_FAMILY["cube_43"], "cube_43", verbose=False
)

# --- trained family (what the scene, the rewards and the collector read) -------
GAIAPRO_POSE_REACH_GRASP_SOURCE = _TRAINED_RESOLVED["source"]
GAIAPRO_POSE_REACH_ROBOT_ROOT_POS = _TRAINED_RESOLVED["robot_root_pos"]
GAIAPRO_POSE_REACH_ROBOT_ROOT_ROT = _TRAINED_RESOLVED["robot_root_rot"]
GAIAPRO_POSE_REACH_OBJECT_INIT_POS = _TRAINED_RESOLVED["cube_init_pos"]
GAIAPRO_POSE_REACH_OBJECT_INIT_ROT = _TRAINED_RESOLVED["cube_init_rot"]
GAIAPRO_POSE_REACH_OBJECT_MASS_KG = _TRAINED_RESOLVED["object_mass_kg"]
# The two grasp-row scalars a collector must echo back into every row it writes,
# so a re-tune at a different wrist angle / object size carries into the cache
# instead of being flattened to whatever the collector defaults to.
GAIAPRO_POSE_REACH_HAND_Y_DEG = _TRAINED_RESOLVED["hand_y_deg"]
GAIAPRO_POSE_REACH_SIZE_SCALE = _TRAINED_RESOLVED["size_scale"]
GAIAPRO_POSE_REACH_JOINT_POS = _TRAINED_RESOLVED["joint_pos"]
GAIAPRO_POSE_REACH_ROBOT_INIT_STATE = _TRAINED_RESOLVED["robot_init_state"]
GAIAPRO_POSE_REACH_OBJECT_INIT_STATE = _TRAINED_RESOLVED["cube_init_state"]

# --- cube ladder anchor (only ``shape_families``, the probe, and their tests) ---
GAIAPRO_POSE_REACH_CUBE_EDGE_M = _CUBE_RESOLVED["object_edge_m"]
GAIAPRO_POSE_REACH_CUBE_MASS_KG = _CUBE_RESOLVED["object_mass_kg"]
GAIAPRO_POSE_REACH_CUBE_INIT_POS = _CUBE_RESOLVED["cube_init_pos"]
GAIAPRO_POSE_REACH_CUBE_INIT_ROT = _CUBE_RESOLVED["cube_init_rot"]
GAIAPRO_POSE_REACH_CUBE_INIT_STATE = _CUBE_RESOLVED["cube_init_state"]
# The cube's own hand pose, for a scene that builds a cube. A caller pairing this
# object with ``GAIAPRO_POSE_REACH_ROBOT_INIT_STATE`` gets the *trained* family's
# hand -- correct only while the trained family is the cube, and a hand that grips
# nothing once it is not. ``test_shape_probe_gpu`` builds its control scene out of
# the cube ladder for exactly this reason, and its grip has to be a real one.
GAIAPRO_POSE_REACH_CUBE_ROBOT_INIT_STATE = _CUBE_RESOLVED["robot_init_state"]
