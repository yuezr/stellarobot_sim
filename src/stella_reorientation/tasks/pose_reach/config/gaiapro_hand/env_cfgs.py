# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""GaiaPro Hand pose reaching environment configuration.

绑定层要做的唯一一件事：把 :func:`make_pose_reach_env_cfg` 的每个 pattern 参数
填成 **GaiaPro 的命名与几何**。与 gaia20 binding 的三处实质差异（都源自
``gaiapro_right.xml`` 的结构，见 ``Gaiapro_Right/gaiapro_right_cfg.py`` 的模块
docstring）：

  1. **拇指 5 节**：GaiaPro 的拇指指尖在 ``right_thumb_link_5``（其余四指仍在
     ``link_4``）。凡是原来用一条 ``.*_<fingers>_link_4`` 覆盖全部五指的 pattern，
     都要拆成"拇指 link_5 + 四指 link_4"两条。
  2. **拇指没有 link_2 碰撞体**：``right_thumb_link_2_col`` 在 XML 里被注释掉了。
     拇指段的 geom pattern 一律写成 ``[1-5]`` 区间（link_2 不匹配任何东西，无害），
     这样既不漏掉 link_5，也不用为缺失的 link_2 写特例。
  3. **非拇指 link_1/link_2 不参与物体接触**：``*_link_1_col`` 是
     ``contype=0 conaffinity=0``（与任何东西都不碰），``*_link_2_col`` 是
     ``contype=2``（与 ``contype=1`` 的物体不碰）。所以"手指与物体的有效接触面"
     实际是 ``link_3``/``link_4``。近端/远端接触列表按此取，见下。
"""

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from stella_reorientation.assets.robots import get_gaiapro_hand_cfg
from stella_reorientation.tasks.pose_reach import mdp
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (
  GAIAPRO_POSE_REACH_OBJECT_INIT_STATE,
  GAIAPRO_POSE_REACH_ROBOT_INIT_STATE,
  resolve_grasp_cache,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  TRAINED_FAMILY,
  family_of,
)
from stella_reorientation.tasks.pose_reach.pose_reach_env_cfg import (
  make_pose_reach_env_cfg,
)

_FINGERS = r"(thumb|index|middle|ring|little)"
_NON_THUMB_FINGERS = r"(index|middle|ring|little)"
# middle_joint_4 是唯一正屈曲的非拇指 j4，故 j4 要按 "middle / 其余三指" 分开写。
_THREE_FINGERS = r"(index|ring|little)"
# 拇指段：用区间 [1-5] 覆盖 "1/3/4/5" 四个真实存在的节（link_2 无碰撞体，不匹配即无害）。
_THUMB_SEGMENT = r".*_thumb_link_[1-5]"
_THUMB_SEGMENT_COL = rf"{_THUMB_SEGMENT}_col"
_NON_THUMB_SEGMENT = rf".*_{_NON_THUMB_FINGERS}_link_[1-4]"
_NON_THUMB_SEGMENT_COL = rf"{_NON_THUMB_SEGMENT}_col"

# 指尖 site：命名与 gaia20 同构（``right_<finger>_tip``），可原样复用。
_GAIAPRO_TIP_SITE_NAMES = (rf".*_{_FINGERS}_tip",)

# 指尖 body / 碰撞 geom：拇指在 link_5，四指在 link_4。
_GAIAPRO_TIP_BODY_NAMES = (r".*_thumb_link_5", rf".*_{_NON_THUMB_FINGERS}_link_4")
_GAIAPRO_TIP_COLLISION_GEOMS = (
  r".*_thumb_link_5_col",
  rf".*_{_NON_THUMB_FINGERS}_link_4_col",
)

# 近端接触（不该碰物体的部位）。语义同 gaia20（掌 + 拇指第 1 节 + 非拇指 link_1..3），
# 列出那些 body 名在 GaiaPro 上全部存在。注意其中只有掌和拇指第 1 节能真正触到物体
# （非拇指 link_1 是 contype=0、link_2 是 contype=2），多列无害。
_GAIAPRO_PROXIMAL_OBJECT_CONTACT_BODIES = (
  ".*_palm_link",
  rf".*_{_FINGERS}_link_[12]",
)

# 远端接触（奖励用）：GaiaPro 拇指的远端是 link_3/4/5（link_2 无碰撞体）。
_GAIAPRO_DISTAL_OBJECT_CONTACT_BODIES = (
  r".*_thumb_link_[345]",
  rf".*_{_NON_THUMB_FINGERS}_link_[34]",
)

# 手指自碰撞 / 手指接触传感器的作用 geom。
_GAIAPRO_FINGER_COLLISION_GEOMS = (_THUMB_SEGMENT_COL, _NON_THUMB_SEGMENT_COL)

# 摩擦 DR 与接触参数 DR 的作用面：掌 + 全部指节碰撞体。
_GAIAPRO_ROBOT_CONTACT_GEOMS = (
  "right_base_link_col",
  _THUMB_SEGMENT_COL,
  _NON_THUMB_SEGMENT_COL,
)

# **写死的 geom 名**（不是正则）—— 换手时最容易静默漏掉一块的地方。
# GaiaPro 必须比 gaia20 多一个 ``right_thumb_link_5_col``：那是拇指**远端指腹**，
# 正是指尖捏合的主力接触面。漏掉它不会报错，只会让这一块保持默认 solref/solimp
# 而其余接触面被随机化 —— 表现为"拇指侧偶尔莫名打滑"，极难归因。
_GAIAPRO_CONTACT_PARAMS_PALM_THUMB_GEOMS = (
  "right_base_link_col",
  "right_thumb_link_1_col",
  "right_thumb_link_3_col",
  "right_thumb_link_4_col",
  "right_thumb_link_5_col",
)
_GAIAPRO_CONTACT_PARAMS_FINGER_GEOMS = (
  rf".*_{_NON_THUMB_FINGERS}_link_[2-4]_col",
)

# 不该碰物体的 body（惩罚项）。gaia20 那份列出的 body 在 GaiaPro 上全部存在，且拇指远端
# （link_5）与非拇指远端（link_4）都不在列 —— 它们是"该"碰的部位，故原样沿用。
_GAIAPRO_UNDESIRED_OBJECT_CONTACT_BODIES = (
  ".*_palm_link",
  ".*_thumb_link_1",
  ".*_index_link_1",
  ".*_index_link_2",
  ".*_index_link_3",
  ".*_middle_link_1",
  ".*_middle_link_2",
  ".*_middle_link_3",
  ".*_ring_link_1",
  ".*_ring_link_2",
  ".*_ring_link_3",
  ".*_little_link_1",
  ".*_little_link_2",
)

# "逃出笼子"判定用的 body：全部指节 + 掌。
_GAIAPRO_CAGE_ESCAPE_BODIES = (
  ".*_palm_link",
  r".*_thumb_link_[1-5]",
  rf".*_{_NON_THUMB_FINGERS}_link_[1-4]",
)

# 目标位姿下物体要避开的"基座"：掌心 + 各指近节。近节在本 XML 里的碰撞属性分两种——
# 拇指 ``right_thumb_link_1_col`` 是 contype=1（真参与碰撞），非拇指 ``*_link_1_col``
# 是 contype=0/conaffinity=0（与任何东西都不碰，会被 workspace 构建跳过）——所以这个
# 元组今天实际由"掌 + 拇指近节"决定。写成"掌 + 全部近节"是为了让意图留在纸面上：
# 一旦资产换掉、近节变成可碰撞，判定自动跟着变，不需要回来改这里。
_GAIAPRO_BASE_OBJECT_CLEARANCE_BODIES = (
  ".*_palm_link",
  rf".*_{_FINGERS}_link_1",
)

# Reset 时的关节偏移。**这是相对抓取默认位姿的偏移**（事件用
# ``use_default_offset=True``：采样值 = default_joint_pos + U(low, high)，再夹到软限位），
# 不是绝对角度 —— 所以决定符号的是"往哪个方向算放松抓取"。gaia20 那份
# （j1/j3/j4 全 -0.3~-0.1）在 GaiaPro 上会**反向**：GaiaPro 用负值表达屈曲
# （``axis="0 -1 0"`` + range ``[-1.5708, 0]``），负偏移 = 抓得更紧，与"略松"的意图相反。
# 逐关节按 GaiaPro 的屈曲方向重排如下；middle_joint_4 与拇指 j1/j3/j4 是正屈曲，故保持负偏移。
_GAIAPRO_RESET_JOINT_POSITION_RANGE: dict[str, tuple[float, float]] = {
  # 拇指 —— 5 节独立。j5 与 j4 同轴反向（XML 注释：thumb_joint_5 mirrors thumb_joint_4），
  # 故屈曲方向相反 ⇒ 放松方向也相反。
  # j1 的 range 是 [0, 1.5708]（gaia20 是 [-0.5236, 0.5236]）：负偏移在 GaiaPro 上会被
  # 夹到软下限（≈0.0785，即"掌骨尽可能外展"），保留 -0.3~-0.1 以见其意图。
  r".*_thumb_joint_1": (-0.3, -0.1),
  r".*_thumb_joint_2": (0.0, 0.0),
  r".*_thumb_joint_3": (-0.3, -0.1),
  r".*_thumb_joint_4": (-0.3, -0.1),
  r".*_thumb_joint_5": (0.1, 0.3),
  # 四指 —— j2 屈曲为正、j3 屈曲为负；j4 只有 middle 是正的（资产建模不一致，见
  # gaiapro_right_cfg 的 docstring），故 middle 单独一条。
  rf".*_{_NON_THUMB_FINGERS}_joint_1": (-0.3, -0.1),
  rf".*_{_NON_THUMB_FINGERS}_joint_2": (0.0, 0.0),
  rf".*_{_NON_THUMB_FINGERS}_joint_3": (0.1, 0.3),
  r".*_middle_joint_4": (-0.3, -0.1),
  rf".*_{_THREE_FINGERS}_joint_4": (0.1, 0.3),
}


def cache_provenance_settings(
  cache_file: str | Path | None,
) -> tuple[str | None, bool]:
  """``(cache_validation, action_reset_reference)`` implied by ``cache_file``.

  A cache the lightning route produced is written as a **pair** -- the ``.npy``
  and a manifest beside it -- by one script in one run
  (``scripts/validate_lightning_paper_gate.py``). The collector in this repo
  (``scripts/gen_grasp_pose_reach.py``) writes the ``.npy`` alone. So the
  manifest's presence is what says which of the two produced a given file, and
  that is why both settings are derived from it instead of being two flags:

  * Nothing has to *remember* to turn validation on, and a manifest that exists is
    never skipped. A hardcoded ``"qualified"`` could not express this: the hammer
    has a collector cache in use today and a lightning cache tomorrow under the
    **same filename**, so a constant would either reject the file that is training
    right now or trust the one that has not been gated.
  * The two settings flip together, and they have to: a row further from
    ``default_joint_pos`` than one ``action_scale`` is uncommandable, so a cache
    that needed the reset reference would be silently unusable without it. The
    task registration in ``__init__.py`` builds both env cfgs at **import** time,
    which is also why this cannot be a constant there -- the package would be
    unimportable until a manifest existed, including for the gate script, the one
    script that can produce one.

  The honest limit of classifying by artifact rather than by flag: a manifest
  removed by hand (or a lightning ``.npy`` dropped in without one) reads as a
  collector cache and is trusted. That is tampering with the provenance record;
  the other direction -- bytes edited under a manifest -- is what
  ``payload_sha256`` catches.

  Returns ``(None, False)`` for no cache or a collector cache, and
  ``("qualified", True)`` for a manifest-bearing one.
  """
  if cache_file is None:
    return None, False
  path = Path(cache_file)
  if not path.with_suffix(path.suffix + ".json").is_file():
    return None, False
  return "qualified", True


def gaiapro_hand_pose_reach_env_cfg(
  play: bool = False,
  num_envs: int = 8192,
  use_grasp_cache: bool = True,
  grasp_cache_file: str | None = None,
  cache_validation: str | None = "auto",
  defer_cache_validation: bool = False,
  action_reset_reference: bool | None = None,
) -> ManagerBasedRlEnvCfg:
  """Create the GaiaPro Hand pose reaching task configuration.

  Args:
    use_grasp_cache: sample every reset from the diverse stable-grasp cache
      ``cache/<trained family's stem>_n<N>.npy`` when one has been collected
      (``scripts/gen_grasp_pose_reach.py``). **Play included.** Play used to skip
      the search, on the theory that it "stays on the single tuned grasp so an
      evaluation starts from a fixed state" -- but the no-cache reset is
      ``reset_object_pose``, which overwrites the object's orientation with
      ``random_quat_uniform()``, so a play episode opened on a hammer that was
      never grasped: measured on the shipped play cfg over 256 resets, the
      object's attitude in the palm frame was uniform SO(3) (median pairwise
      angle 132.5 deg, 82 % of pairs past 90 deg) and it left the hand by 56 mm
      in five zero-action steps (training, cache active: 16.9 deg and 3.6 mm).
      Every goal is anchored to that attitude, so play was showing goals the task
      cannot generate. Pass ``use_grasp_cache=False`` for the old behaviour.
      Missing cache -> no effect: resets fall back to the three pose/joint
      resets, whose object term is that same uniform draw rather than the tuned
      grasp. The search is per family (``resolve_grasp_cache``), so another
      family's collected cache is never replayed onto this one's object.
    grasp_cache_file: explicit cache path, bypassing the search. Wins over
      ``use_grasp_cache``.
    cache_validation: ``"auto"`` (the default) derives it from ``grasp_cache_file``
      through :func:`cache_provenance_settings`; name ``"qualified"`` /
      ``"paper_screened"`` / ``None`` to override. Overriding to ``None`` on a
      manifest-bearing cache is how the gate drives its own throwaway payloads.
    defer_cache_validation: hold the manifest check back until the first reset.
      Set by the task registration in ``__init__.py`` and nowhere else: that
      registration builds cfgs at **import** time, so a cache that fails the check
      would otherwise make the package unimportable -- including for
      ``scripts/validate_lightning_paper_gate.py``, the one script that can write
      the manifest being demanded. The provenance *classification* is unaffected
      (it reads only whether a manifest exists, which is knowable without checking
      it), so a deferred cache still builds in the qualified regime with
      ``reset_reference`` on; only the field/threshold verification moves.
    action_reset_reference: ``None`` (the default) derives it from the same call,
      so it always matches the cache's provenance; pass a bool only to override.
  """
  if grasp_cache_file is None and use_grasp_cache:
    resolved = resolve_grasp_cache()
    if resolved is not None:
      grasp_cache_file = str(resolved)
      print(f"[gaiapro] grasp cache G: {resolved.name} -> resets sample from it")

  derived_validation, derived_reset_reference = cache_provenance_settings(
    grasp_cache_file
  )
  if cache_validation == "auto":
    cache_validation = derived_validation
  if action_reset_reference is None:
    action_reset_reference = derived_reset_reference
  if derived_validation is not None and cache_validation is None:
    print(
      f"[gaiapro] WARNING: {Path(str(grasp_cache_file)).name} has a manifest but "
      "cache_validation was overridden to None; it will be loaded unverified."
    )

  cfg = make_pose_reach_env_cfg(
    play=play,
    num_envs=num_envs,
    defer_cache_validation=defer_cache_validation,
    tip_body_names=_GAIAPRO_TIP_BODY_NAMES,
    tip_collision_geoms=_GAIAPRO_TIP_COLLISION_GEOMS,
    undesired_object_contact_bodies=_GAIAPRO_UNDESIRED_OBJECT_CONTACT_BODIES,
    proximal_object_contact_bodies=_GAIAPRO_PROXIMAL_OBJECT_CONTACT_BODIES,
    distal_object_contact_bodies=_GAIAPRO_DISTAL_OBJECT_CONTACT_BODIES,
    finger_collision_geoms=_GAIAPRO_FINGER_COLLISION_GEOMS,
    hand_contact_geoms=_GAIAPRO_ROBOT_CONTACT_GEOMS,
    robot_friction_geoms=_GAIAPRO_ROBOT_CONTACT_GEOMS,
    contact_params_palm_thumb_geoms=_GAIAPRO_CONTACT_PARAMS_PALM_THUMB_GEOMS,
    contact_params_finger_geoms=_GAIAPRO_CONTACT_PARAMS_FINGER_GEOMS,
    dr_param_geoms=_GAIAPRO_ROBOT_CONTACT_GEOMS,
    cage_escape_bodies=_GAIAPRO_CAGE_ESCAPE_BODIES,
    base_object_clearance_bodies=_GAIAPRO_BASE_OBJECT_CLEARANCE_BODIES,
    reset_joint_position_range=_GAIAPRO_RESET_JOINT_POSITION_RANGE,
    grasp_cache_file=grasp_cache_file,
    cache_validation=cache_validation,
    action_reset_reference=action_reset_reference,
  )
  # The object entity comes from the shape registry, not from a literal: the name
  # is ``object_<family>`` and the geometry is that family's. Only the trained
  # family is built today; the ten-family scene adds the other nine (Stage 3).
  #
  # There is deliberately no ``"object"`` alias. A consumer that still names the
  # old key fails loudly with a ``KeyError`` rather than silently reading family
  # 0's state, which is the failure this refactor exists to prevent.
  trained = family_of(TRAINED_FAMILY)
  cfg.scene.entities = {
    "robot": get_gaiapro_hand_cfg(),
    trained.entity_name: trained.build(),
  }
  cfg.scene.entities["robot"].init_state = GAIAPRO_POSE_REACH_ROBOT_INIT_STATE
  # Pose/size/mass come from the trained family's tuned grasp when one is present,
  # so a re-tune at a different --size-scale / --mass-kg carries through instead of
  # silently training a differently-sized object than the one that was gripped.
  cfg.scene.entities[trained.entity_name].init_state = (
    GAIAPRO_POSE_REACH_OBJECT_INIT_STATE
  )
  cfg.viewer.body_name = "right_palm_link"

  # Startup: publish ``env.active_shape_ids``. The accessor resolves every object
  # read and write through it, so a scene missing this event fails at the first
  # observation rather than at build time.
  cfg.events["shape_sampler"] = EventTermCfg(
    mode="startup",
    func=mdp.shape_sampler,
    params={"families": (TRAINED_FAMILY,)},
  )

  cfg.events["contact_params_palm_thumb"] = EventTermCfg(
    mode="startup",
    func=mdp.randomize_contact_params,
    params={
      "robot_cfg": SceneEntityCfg(
        "robot",
        geom_names=_GAIAPRO_CONTACT_PARAMS_PALM_THUMB_GEOMS,
      ),
      "solref_timeconst_range": (1.0, 2.0),
      "solref_dampratio_range": (0.8, 1.2),
      "solimp_width_range": (2.0, 5.0),
      "solimp_dmin_range": (0.5, 1.0),
    },
  )

  cfg.events.pop("robot_geom_size", None)
  if not play:
    cfg.events.pop("geom_size_curriculum_event", None)

  return cfg
