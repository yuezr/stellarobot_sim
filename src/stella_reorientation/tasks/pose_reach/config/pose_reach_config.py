# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""pose_reach 的全部可调旋钮，一处一个名字。

这个文件回答「我想改 X，该动哪儿」。在此之前每个值都写在调用点里：
成功判据在 ``pose_reach_terms.build_pose_reach_commands``，13 个域随机化区间在
``build_pose_reach_events`` 的 ``params=`` 字典里，仿真步长在
``pose_reach_env_cfg``，PPO 超参在 ``config/gaiapro_hand/rsl_rl/ppo.py`` ——
要改一个得先在 4000 行的文件里搜到它，而且改完不知道还有没有第二处。

**这个模块被真正读取**，不是文档：上面那几个 builder 改成 import 这里的常量。
（tip_spin 那条链路是同一套路，见 ``tasks/tip_spin/config/gaia20_hand/spin_hora_config.py``。）

有两处与那个模板**有意不同**：

1. **没有 ``pose_reach_extra_kwargs()``。** 模板返回一个 kwargs dict 是因为 tip_spin
   有 5 个物体变体共享同一份 kwargs；pose_reach 只注册 GaiaPro 一个变体，``**`` 展开
   只是多一层间接，直接 import 命名常量读起来更直、报错也更准。
2. **本模块只 import ``math``。** 见下面的「循环 import」一节 —— 这不是风格洁癖，
   是硬约束。

==================  ==========================================================
改这里            会改什么
==================  ==========================================================
§1                  什么样算「到达目标」—— 直接决定训练目标和评测口径
§2                  六项奖励各值多少分 —— 想调奖励就改这里
§3                  课程什么时候升一档
§4                  训练时物理参数抖多大 —— 影响 sim-to-real，不影响任务定义
§5                  观测噪声 —— 影响策略能依赖什么
§6                  复位分布与外力扰动
§7                  动作平滑与 warmup
§8                  物理精度与回合长度 —— **改 episode_length_s 会让前后两次
                     run 的 ``Episode_Reward/*`` 不可比**（它按标称时长归一化）
§9                  网络宽度、优化器、跑多少轮、开几个 env
§10                 采集器（gen_grasp）接受一个抓取的标准 —— 决定缓存 G 的分布
==================  ==========================================================

§0 —— **不在此文件的东西，以及为什么**
---------------------------------------

有些常量看着该收进来，但它们的家在别处，搬过来会出事：

* **论文的数学常量** —— ``_ORI_TAU_DEG`` / ``_POSE_LADDER`` / ``_POSE_COEF_R`` /
  ``_POSE_COEF_P`` / ``_GOAL_HOLD_BONUS`` / ``_GOAL_SUCCESS_BONUS`` —— 在
  :mod:`...mdp.rewards`。它们是 POISE Eq. (3)-(7) 的逐字复刻，每个旁边都挂着
  provenance 注释说明出自哪一版；那份注释和常量是一体的，搬家会把出处和值拆散。
* **目标盒与 ROT/TRANS 阶梯** —— ``GOAL_BOX_MIN_M`` / ``GOAL_BOX_MAX_M`` /
  ``ROT_LIMIT_*`` / ``TRANS_LIMIT_*`` / ``AMPLITUDE_PROBS`` —— 在
  :mod:`...mdp.goal_sampling`。它们的取值与投影几何、admissibility 判据耦合，
  而且被 ``tests/test_goal_sampling_contract.py`` 逐个钉住（含 4 个私有 helper）。
* **掉落判定阈值** ``CAGE_DROP_MAX_OUTSIDE_STEPS`` —— 在 :mod:`...mdp.cage`。
  那个模块与 pantheon15q 的重定向任务共享，**不许动**。
* **成功判据在评测侧的 3 份拷贝** —— ``tooling/eval_core.py`` 的 ``EvalConfig``、
  ``tooling/scene_builder.py`` 的 ``check_hold`` 签名、评测 CLI 的默认值。
  它们与本文件 §1 是**故意重复**的：评测工具从一个 ONNX 导出加一个 JSON sidecar
  建场景，刻意不 import 训练配置。``tests/test_pose_reach_criterion.py`` 就是
  看着这四份别漂的看守 —— 改 §1 而不改那三份，那个测试会红。

**循环 import（为什么本模块只 import math）**
---------------------------------------------

实测确认过：单独一句 ``import ...pose_reach.mdp.rewards`` 就会连带拉起
``config.gaiapro_hand.env_cfgs``、``shape_families``、``rsl_rl.ppo`` 和
``pose_reach_terms``，并且真的把任务注册掉。链路是
``mdp/__init__.py`` → ``.active_object`` → ``config.gaiapro_hand.shape_families``
（import 子模块必然先跑父包的 ``__init__``）→ ``config/gaiapro_hand/__init__.py``
→ ``.env_cfgs`` → ``pose_reach_terms`` → 本模块。

所以如果这里写一句 ``from ...mdp.rewards import X``，而 ``config/gaiapro_hand/__init__.py``
又 ``from ..pose_reach_config import ...``，执行顺序就是：本模块跑到第 2 行 →
触发上面整条链 → ``pose_reach_terms`` 回头 import 本模块 → 本模块在 ``sys.modules``
里但停在第 2 行 → ``ImportError: cannot import name``。

``mdp → config`` 这个方向已经存在且安全（``mdp/active_object.py``、
``mdp/curriculums.py`` 都从 ``config.gaiapro_hand.shape_families`` 取东西）；
反方向不行。**不要为了少抄一个数去 import ``mdp``。**

怎么用
------

改一个值 = 改一个常量，然后跑一遍 pose_reach 的测试。下面三个是典型场景：

* **「目标太难，课程卡在第一档」** → §1 的 ``SUCCESS_THRESHOLD_RAD`` /
  ``POS_SUCCESS_THRESHOLD_M`` 是判据，不是难度；难度在 ``mdp.goal_sampling`` 的
  ROT/TRANS 阶梯（见 §0）。改 §1 会**同时**改掉训练目标和评测口径，所以必须连带
  改评测侧那 3 份拷贝，否则 ``test_pose_reach_criterion.py`` 会红。
* **「策略学得太慢 / 不探索」** → §9 的 ``MIN_STD``。它是个**渐近下限**，短 run 里
  看不到它起作用；改它之前先看 ``rsl_rl/ppo.py`` 里那段 20 行说明。
* **「sim-to-real 掉了」** → §4/§5/§6，只影响训练时的随机化，不动任务定义。想关掉
  随机化看裸策略，用 play 模式（``_PLAY_DISABLED_EVENTS``），不要改这里的值。

在 shell 里读一个值（跑训练脚本时常用）::

    PY=./.pixi/envs/deploy/bin/python
    $PY -c "from stella_reorientation.tasks.pose_reach.config import pose_reach_config as c; \
            print(c.MAX_ITERATIONS)" | tail -1

``| tail -1`` 不是装饰：import 这个包会触发 ``tasks`` 的 ``import_packages`` 走一遍，
把任务注册掉，中途往 stdout 打 ``[gaiapro] ...`` 那几行。直接取值会连日志一起拿到。

**验证改对了没有** —— 值确实流进了注册结果（不只是源码里换了个名字）::

    $PY -c "
    import mjlab, stella_reorientation.tasks.pose_reach.config.gaiapro_hand
    from mjlab.tasks.registry import load_env_cfg
    c = load_env_cfg('GaiaproHand_PoseReach')
    print(c.commands['pose_reach_command'].success_hold_steps,
          c.rewards['cage_escape'].weight, c.sim.mujoco.timestep, c.decimation,
          c.scene.num_envs, c.episode_length_s)" | tail -1

**建立这个模块的那次重构**不改变任何训练行为：所有常量求值后与改动前逐位相同。
但自那以后这里改过值了 —— 现在唯一被动过的是 §1 的 ``GOAL_SWITCH_TIMEOUT_S``
（5.0 → 0.0，2026-09-24，见那一条的注释）。**动过值就意味着：这个 run 之前训出来的
checkpoint 和之后的不可直接比较。**
"""

from __future__ import annotations

import math

# =============================================================================
# §1 成功判据 —— POISE Sec. V-A
# =============================================================================
# ``train.`` 前缀的四个值同时决定「训练目标」和「什么算一次成功」。它们在整个
# 课程里**固定不变**，不随阶段放宽 —— 阶梯调的是目标有多远（见 §0 指的
# ``mdp.goal_sampling``），不是判据有多松。
#
# 改这里的后果：训练侧立刻生效，评测侧不会跟着动。改完必须同步
# ``tooling/eval_core.py::EvalConfig``、``tooling/scene_builder.py::check_hold``
# 的签名默认、以及评测 CLI 的默认值，否则 ``test_pose_reach_criterion.py`` 会红
# —— 那个测试存在的唯一理由就是拦住「训练换了档、评测还按老档打分」。

#: 姿态容差，10 度。存成弧度是因为下游全用弧度比较。
SUCCESS_THRESHOLD_RAD = math.radians(10.0)

#: 位置容差，10 mm。与上一条必须同时满足才算到达。
POS_SUCCESS_THRESHOLD_M = 0.010

#: 连续多少步同时满足上两条才算一次到达（POISE 的 N = 20）。
#: 20 步 = 1.0 s = ``decimation`` 20 × ``timestep`` 0.0025 的 20 倍。
SUCCESS_HOLD_STEPS = 20

#: 到达之后把目标再留几步。POISE Sec. III 说到达后立刻换目标、不重置手物状态，
#: 所以理想的 0 步 —— 但 Eq. (7) 的 45 分是奖励在 ``success_achieved`` 之后一步
#: 才读到的，而成功那一步 ``window_timer`` 已经是 1。2 是让那 45 分读得到的最小值；
#: 旧的 20 会对一个已经不动了的目标再付一整个 ``0.5 * s_t`` 阶段。
GOAL_SWITCH_DELAY = 2

#: 一个目标活多久（秒）。**0 = 永不过期**，2026-09-24 起是发货值。
#: POISE Sec. III 只给了一条转移：目标被**达成**后换下一个，论文没有任何地方把
#: 「没达成的目标」退役掉，Eq. (10) 也没有对应项。超时是加到任务上的一条，不是
#: 从论文里读出来的一条。它同时让训练和评测/部署重新对齐 ——
#: ``tooling/scene_builder.py`` 从来就没镜像这个超时，因为那边一次 trial 就是一个
#: 目标。
#:
#: 2026-09-22 到 2026-09-24 之间它是 5.0 s（100 步），理由是「够不到的目标会吃掉
#: 整个回合，``goal_reach_count`` 就只统计够得到的目标」。那个理由没被推翻，它是
#: 账单：`2026-09-22_12-25-26_PoseReach_Long` 那 195 次迭代里 ``goal_timer`` 走到
#: 400 步中的 301、``ori_error`` 12-22° 对 15° 档位上限、``hold_counter`` 0.3-0.8
#: 对需要的 20、reward 从第 20 次迭代起平在 ~11.3、课程没越过 15°。要盯的两个诊断
#: 就是 ``ori_error`` 和 ``hold_counter``：它们停住而 ``goal_timer`` 还在涨，就把
#: 这个值调回去。完整账目在 ``InHandPoseReachCommandCfg.goal_switch_timeout``。
#:
#: 非 0 时必须严格大于 ``success_hold_steps + goal_switch_delay`` 那个循环，
#: 否则 command term 构造时就抛错。
GOAL_SWITCH_TIMEOUT_S = 0.0

#: 两次换目标之间的最小间隔（秒）。0 = 关。
MIN_GOAL_INTERVAL_S = 0.0

#: 命令项自己的重采样周期。设成 1e6 秒 = 实际上关掉：目标只由「到达」触发重画
#: （``GOAL_SWITCH_TIMEOUT_S`` 为 0 时「过期」这条路也不存在），不由计时器触发。
GOAL_RESAMPLING_TIME_RANGE = (1.0e6, 1.0e6)

#: 目标姿态里，物体手柄方向与掌帧 z（沿手指）的最小夹角，**度**。
#:
#: 掌帧约定见 ``mdp/goal_sampling.py`` 的 ``GOAL_BOX_MIN_M``：x = 掌法线、y = 侧向、
#: z = 沿手指。锤子在抓取时手柄几乎垂直于手指（缓存 51166 行实测 74.7-90°、中位
#: 88°），而目标旋转的固定轴是掌帧 x（竖直偏航），所以幅度转到 ~88° 时手柄正好压在
#: 掌帧 z 上。
#:
#: **30° 是约束，不是标定。** 实测的代价（同一条命令，按旋转上限 L 分档）：
#:
#:   L = 45°   整个 [0,L] 100 %   边界带 [35,45] 100 %
#:   L = 65°   92.2 %             51.6 %
#:   L = 75°（当前档）80.0 %      **0.8 %**
#:   L = 80°（阶梯顶）75.0 %      **0 %**
#:   L = 180°（play，课程清空）67.2 %
#:
#: 也就是说高档位的**边界带**目标基本全被重抽成更小幅度，而 ``rot_limit`` 照旧往上
#: 爬 —— 课程读数的含义因此变了。2026-10-23 由用户拍板：**课程不动，照此实现**，
#: 代价由 ``Metrics/pose_reach_command/goal_handle_redraws`` 暴露。
#:
#: 只对有手柄的族生效（``ShapeFamily.handle_axis_local`` 非 None，目前只有 hammer）。
GOAL_MIN_HANDLE_OFF_WRIST_Z_DEG = 30.0


# =============================================================================
# §2 奖励注册权重
# =============================================================================
# 想调奖励就改这里。每个常量 = 训练日志里的一列 ``Episode_Reward/<注册名>``，值就是
# 注册权重本身（罚项是负的）。真正把它们塞进注册表的是
# ``pose_reach_terms.build_pose_reach_rewards``；每一项的公式和出处（POISE Eq. 3-10）
# 在 ``mdp/rewards.py`` 的对应函数里。**值只能是字面量**：本模块不能 import ``mdp``，
# 理由见 §0 的「循环 import」一节。
#
#   常量                      注册名            现值     原始值域      是什么
#   -----------------------   ---------------   ------   -----------   -----------------
#   POSE_REACH_WEIGHT         pose_reach        10.0     [0, 0.4167]   6D 位姿稠密奖励
#   GOAL_COMPLETION_WEIGHT    goal_completion   10.0     0.5 / 45      保持 + 达成目标
#   TORQUE_WEIGHT             torque            -0.10    (N m)^2       ||tau||^2
#   POWER_WEIGHT              power             -0.15    W^2           (tau . qdot)^2
#   PALM_CONTACT_WEIGHT       palm_contact      -0.5     [0, 1]        掌托税（非论文）
#   CAGE_ESCAPE_WEIGHT        cage_escape       -80.0    {0, 1}        -80 d_t（一次掉落）
#
# 改之前先看这三条（前两条有测试/机制钉着，第三条有测试钉着比值）：
#
# 1. ``POSE_REACH_WEIGHT`` 与 ``GOAL_COMPLETION_WEIGHT`` **必须相等**。10.0 是
#    把 Eq. (5) 和 Eq. (7) 这一对整体放大，用来压过论文那组保持字面量的罚项
#    （所以 dense 与罚项之间的**所有**比值都是论文的 10 倍）。两个权重拆开就是把
#    Eq. (5) 对 Eq. (7) 重新归一化，而 1/6 : 1/4 和 0.5 : 45 是论文定的比值。
#    实测表在 ``mdp/rewards.py`` 的 ``DENSE_REWARD_SCALE``。
# 2. ``CAGE_ESCAPE_WEIGHT`` **不能设成 0**：它的计数器是共享状态（``cage_drop``
#    终止和 ``goal_completion`` 的 ``s_t`` 都读它），注册函数会直接抛错。
# 3. ``PALM_CONTACT_WEIGHT`` 和 ``POSE_REACH_WEIGHT`` 是一对：掌托税占 ``r^pose``
#    上限的比例 = ``|PALM_CONTACT_WEIGHT| / (0.4167 * POSE_REACH_WEIGHT)``，现在
#    0.5 / 4.1667 = **12%**。想恢复「掌托比任何位姿都亏」得把 ``|PALM|`` 抬到
#    4.1667 以上。这个比值被 ``tests/test_palm_contact_contract.py`` 钉住（±0.005）。
#
# 读日志：``Episode_Reward/<名字>`` **不是每步值**，mjlab 记的是
# ``mean(回合内 Σ raw*weight*dt) / max_episode_length_s``（§8，标称 20 s）。换算回
# 每步要乘 ``max_episode_length_s / 本回合实际秒数``（实测约 1.1）。
#
# 改完确认它真的流进了注册结果，而不只是源码里换了个名字：
#   $PY -c "import mjlab, stella_reorientation.tasks.pose_reach.config.gaiapro_hand; \
#           from mjlab.tasks.registry import load_env_cfg; \
#           c = load_env_cfg('GaiaproHand_PoseReach'); \
#           print({k: v.weight for k, v in c.rewards.items()})" | tail -1
#
# （数值现在与 ``mdp/rewards.py`` 的同名常量一致，那四个常量是论文侧的字面量和
# provenance，改它们**不会**影响注册；有测试盯着两边别漂。）

#: 稠密 6D 位姿奖励的权重，POISE Eq. (3)-(5)，原始值域 [0, 0.4167]。
#: **必须与 ``GOAL_COMPLETION_WEIGHT`` 相等**，理由见上面第 1 条。
POSE_REACH_WEIGHT = 40.0

#: Eq. (7) ``r^goal = 0.5 * s_t + 45 * c_t`` 的权重。**必须与 ``POSE_REACH_WEIGHT`` 相等**。
GOAL_COMPLETION_WEIGHT = 40.0

#: Eq. (10) 的 ``-0.10 * ||tau||^2``。读的是**原始**关节力矩，没按每根手指的力气
#: 归一化，单位 (N m)^2 —— 换成 ``sum((tau/tau_max)^2)`` 改的是「努力在手上怎么分摊」，
#: 不只是收多少税，所以两者的权重不能互相换算。
TORQUE_WEIGHT = -0.10

#: Eq. (10) 的 ``-0.15 * (tau . qdot)^2``。内积**带符号**，所以手保持姿势时它接近 0
#: （包括一个正在使劲保持的姿势，那正是 ``torque`` 收费的地方），真的在搬东西时才涨。
POWER_WEIGHT = -0.15

#: 掌**面**接触力 ``min(||F_palm|| / F_ref, 1)`` 的权重。**不是 Eq. (10)**，是本任务
#: 自己加的。``F_ref`` = 当前训练物体自己的重量（hammer 66 g -> 0.64746 N），在
#: ``pose_reach_terms`` 里从抓取常量算出来，所以 ``pose_editor`` 改质量会连带改它的尺度。
#: 读的是 ``palm_object_contact`` 传感器（只匹配掌面），不是把每根手指近节也算进去的
#: ``palm_object_found``。见上面第 3 条。
PALM_CONTACT_WEIGHT = -0.5

#: **原始**动作一阶+二阶差分的权重。**不是 Eq. (10)**，是从 ``tasks/reorient`` 继承来、
#: 2026-09-21 被「删掉一切非论文惩罚」撤掉、2026-10-15 又装回来的一项。
#: 当年的撤除理由里明写了「删它会*释放* sigma，不只是少收一笔税」，而它是**那时唯一
#: 被点名要盯的**。事后看这条预言完全兑现：撤掉之后的每一次长跑 sigma 都只涨不落
#: （09-22 0.39 → 09-24 0.57 → 10-04 1.17 → 10-09 4.23 → 10-10 7.54 → 10-13 14.29 →
#: 10-14 **103.9**），一次都没回头。短跑看着正常只是因为提前被杀。
#:
#: **为什么是奖励项而不是给 ``log_std`` 加个上限**：``rsl_rl`` 只有 ``min_std``，
#: 补一个 ``max_std`` 是三行的事，但那是错的修法——硬上限不给回复力，sigma 会顶在
#: 天花板上不下来，等于永久 ±0.5 rad 的全关节噪声。缺的是**力**，而这项提供的是
#: 一个**不封顶**的力：它读的是未被 clamp 的原始采样输出
#: （``ActionManager.process_action`` 在 per-term scale 之前存盘），所以税 ∝ ``sigma^2``，
#: sigma 跑到 103 时它还在往下拉；换成 clamp 过的动作就会在 ``|a|=1`` 处饱和、失效。
#:
#: **-0.2 是算出来的，不是抄的。** 21 个关节下期望税 = ``21 * (2 + 6) * sigma^2``
#: （一阶 ``2 sigma^2``、二阶 ``6 sigma^2``），``init_std=0.5`` 时原始值 **42**；
#: 同一次 run 的逐步值读数是 ``goal_completion`` 11.7、``pose_reach`` 8.7
#: （读法：``Episode_Reward`` × 1000 / ``Mean episode length``），
#: ``-0.2`` 下就是 **8.4/步**——和最大的一项同量级，但不压倒它。
#: 历史那个 ``-1.0`` 在 21 关节下是 42/步，比其余全部之和（约 19.6）还大一倍，
#: 09-21 把 sigma 压到 0.065 贴地板就是这么来的。
#:
#: **怎么调**：平衡点 ``sigma_eq ∝ 1/sqrt(w)``，所以 w 翻倍只让 sigma 降 1.4 倍，
#: 不用微调。sigma 还涨就翻倍，贴到 0.05 就减半。
ACTION_RATE_WEIGHT = -0.2

#: Eq. (10) 的 ``-80 * d_t``：逃出笼子（= 掉落）的价格。**不能为 0**，见上面第 2 条。
#: 一次掉落 80 对一次到达 ``45 * GOAL_COMPLETION_WEIGHT`` = 450，即一个目标 ≈ 5.6 次掉落；
#: 想动任一端的相对轻重，两边一起想。
CAGE_ESCAPE_WEIGHT = -120.0

#: 笼子判定的外扩余量（米）。笼子本身由手自身的 body 位置算出来（见 ``mdp/cage.py``），
#: 这个值只决定「擦边」算不算出去。注意 ``mdp/cage.py`` 对 +z 方向另有一个
#: 0.03 的上盖余量，那个是共享常量、不在这里。
CAGE_ESCAPE_MARGIN_M = 0.01


# =============================================================================
# §3 课程推进 —— 什么时候把 ROT/TRANS 阶梯升一档
# =============================================================================
# 课程按「处于当前上限的目标里成功了多大比例」决定要不要升档。三个值分别管
# 门槛、统计窗口、最少样本数。

#: 处于上限的目标中，成功比例达到这个值才升档。
#: 这是**零余量**的：2026-09-23 那次 run 的四次升档里三次只赢了 0.4% 以内
#: （0.4031 / 0.4038 / 0.4141 对 0.40），随后在 0.36 附近卡住爬不上去。
#: 想让它更保守就调高，但注意配合 §9 的 ``MAX_ITERATIONS`` —— 门太紧会永远
#: 升不上去，那不是「更稳」，是任务卡死在第一档。
CURRICULUM_SUCCESS_RATE = 0.4

#: 一个决策窗口有多少控制步。2000 步 = 50 次迭代（``NUM_STEPS_PER_ENV`` 40）
#: ≈ 5000 轮 run 里的 3 分钟；整条 18 档阶梯约需 900 次迭代，不是瓶颈。
#: 同时也是 ``PoseReach_GoalExpiry2`` 那次「20 次迭代冲满全程并钉在 180 度」的
#: 每档约 44 步的 45 倍 —— 那个值就是用来防这种事的。
CURRICULUM_WINDOW_STEPS = 2000

#: 窗口里至少要有多少个「处于上限」的样本才肯判定。不够就这一窗作废、不开新档。
CURRICULUM_MIN_SAMPLES = 10

#: 进程启动后**头几个窗口作废**（测了但不判）。1 = 丢掉第一个窗口。
#: 2026-10-07 定：把两次续跑的日志按窗口切开，每个 segment 里**唯一**越过 0.40 门限的
#: 就是进程刚起来的那一个 —— 13950→15311 那段的第一个窗口 0.4835（10554 个上限样本）
#: 买走 85→95 度，其余 26 个窗口最高只有 0.2085；15300→19078 那段第一个窗口 0.4164
#: 买走 95→105 度，其余 74 个最高 0.1679。一窗约 1e4 个样本，速率的标准误 ≈0.004，
#: 0.17 对 0.42 不是噪声 —— 也就是说**阶梯只在进程重启时动**，每次重启白送一档，
#: 而策略在 105 度上的稳态边界成功率只有 0.15。
#: 机理没查清（最可能是刚启动时全体 env 同步复位、每个目标都从刚摆好的手里起手，
#: 而稳态窗口里各 env 处在回合的各个阶段）。但第二个窗口起就恢复正常，所以 1 够用。
#: 代价：每次启动多花 1 个窗口（50 次迭代）。
#: 被丢掉的窗口的速率**照常打进日志**（`{rot,trans}_rate_mean`，另有 `_warmup` 标 1），
#: 这样这个异常仍然看得见 —— 将来若稳态也变成 0.45，就是这一行先报。
#: CLI 口子：env.curriculum.goal_curriculum.params.warmup_windows=0（关掉，即旧行为）。
CURRICULUM_WARMUP_WINDOWS = 1

# 阶梯的**起点**也是可调的，但值不在这里 —— 它是 ``mdp/goal_sampling.py`` 的
# ``ROT_LIMIT_START_RAD`` / ``TRANS_LIMIT_START_M``（见本文件 §0），
# ``mdp.DEFAULT_ROT_LIMIT_START_DEG`` / ``DEFAULT_TRANS_LIMIT_START_MM`` 只是把它们
# 换算成日志单位。CLI 口子：
#   env.curriculum.goal_curriculum.params.rot_limit_start_deg=65
#   env.curriculum.goal_curriculum.params.trans_limit_start_mm=30
# 用途只有一个：**续跑**。checkpoint 不带课程状态，不顶这个值的话梯子会从 5 度重来
# （2026-10-02 实测重爬一次要 2850 次迭代 / 约 18 小时）。正常跑不要动它 ——
# 从高档起步等于白送难度。真正的解法见 ``rl/curriculum_state.py``（侧车文件）。


# =============================================================================
# §4 域随机化（startup 事件）
# =============================================================================
# 全部是 startup 模式：每个 env 初始化时抽一次、整个 episode 保持。play 模式下
# 这些事件会被 ``pose_reach_env_cfg._PLAY_DISABLED_EVENTS`` 整个摘掉。

# --- 物体 ---
#: 物体质心偏移（米），加法操作。
OBJECT_COM_RANGE = (-0.003, 0.003)
#: 物体碰撞几何尺寸缩放。
OBJECT_SIZE_RANGE = (0.85, 1.15)
#: 物体质量与惯量缩放。
OBJECT_MASS_RANGE = (0.4, 1.6)

# --- 手：摩擦与几何 ---
#: 手部几何摩擦系数缩放（乘法）。
ROBOT_FRICTION_RANGE = (0.7, 1.3)
#: 手部**胶囊**几何的尺寸缩放。``randomize_geom_size_uniform`` 拒绝 mesh 几何，
#: 所以这个事件只作用于 10 个 primitive capsule；mesh 手指不在内。
ROBOT_GEOM_SIZE_RANGE = (0.97, 1.03)

# --- 手：接触参数，按解剖结构分两组 ---
# 掌 + 整个拇指（连续硅胶软垫区，5 个几何）用软的一档；食指到小指（刚性抓握手指，
# 12 个几何）用硬的一档。两组共用 solref 与 dmin，只差 solimp width。
#: 软垫区接触宽度 2-5 mm。下端与手指组的 max 重叠，所以「磨薄了的软垫」会表现得
#: 像一根硬手指，而不是一个不连续的第二模态。
PAD_SOLIMP_WIDTH_RANGE = (2.0, 5.0)
#: 刚性手指区的接触宽度 1-2 mm。
FINGER_SOLIMP_WIDTH_RANGE = (1.0, 2.0)
#: 两组的公共 solref / dmin。
SOLREF_TIMECONST_RANGE = (1.0, 2.0)
SOLREF_DAMPRATIO_RANGE = (0.8, 1.2)
SOLIMP_DMIN_RANGE = (0.5, 1.0)

# --- 手：执行器与关节 ---
#: PD 增益缩放，log-uniform。
PD_KP_RANGE = (0.75, 1.5)
PD_KD_RANGE = (0.5, 2.0)
#: 关节阻尼缩放，log-uniform。
DOF_DAMPING_RANGE = (0.3, 3.0)
#: 关节 armature 缩放。
DOF_ARMATURE_RANGE = (0.75, 1.3)
#: 关节摩擦损耗缩放。
DOF_FRICTIONLOSS_RANGE = (0.5, 2.0)
#: 编码器零位偏置（弧度），加法操作。
ENCODER_BIAS_RANGE = (-0.01, 0.01)
#: 连杆惯量与质量缩放。
LINK_INERTIA_RANGE = (0.4, 1.5)
LINK_MASS_RANGE = (0.4, 1.5)


# =============================================================================
# §5 观测噪声
# =============================================================================
# 只加在 policy 组（``enable_corruption=True``）；critic 组读干净值。

#: 关节角的逐环境均匀噪声（折算到限位归一化之后）。
JOINT_ANGLE_NOISE_HALFWIDTH = 0.06
#: 物体位置观测的均匀噪声半宽（米）。
CUBE_POS_NOISE_HALFWIDTH = 0.008
#: 每个策略步有多大概率拿到一份刚注入的干净观测（对抗观测历史全脏）。
OBS_INJECTION_PROB = 0.02

#: 姿态误差观测的噪声 std。这两个数写在 term 的 ``params`` 里而不是走 ``noise=``
#: 模型，因为噪声要跟着课程档位走，而 ``NoiseModel.__call__(data)`` 看不到 env。
#: 满量程时的值就是这里这两个（与当初用 ``noise=`` 模型时相同）；早期档位按比例
#: 变小，这样「这一档要解决的那个误差」始终高于噪声底。见
#: ``mdp.observations.goal_rot_err_6d``。
ORI_ERROR_NOISE_STD = 0.05
#: 位置误差观测的均匀噪声半宽（米）。
GOAL_POS_NOISE_HALFWIDTH = 0.008


# =============================================================================
# §6 复位分布与外力扰动
# =============================================================================

#: 复位时手根节点的俯仰角范围（弧度）：-20° 到 +10°。
RESET_PITCH_RANGE = (-0.3491, 0.1745)
#: 复位时物体位置噪声（米）。
RESET_OBJECT_POS_NOISE = 0.01

#: 两次外力踢之间的间隔（秒）—— 下限。**这个下限必须大于一次完整的保持窗口**
#: （``SUCCESS_HOLD_STEPS`` 20 步 = 1.0 s），否则两次踢之间放不下一次保持，
#: 按保持判定的成功就永远拿不到。旧的 (0.6, 1.8) 下限 0.6 s 对 1.0 s 窗口，
#: 正是保持型判据活不下来的那一种安排。
#:
#: 这个事件是我们自己的、不是论文的，所以取值是设计选择而非复现；但它改变每一档
#: 的可达性，因此改前改后的 run **不可比**。
DISTURBANCE_INTERVAL_S = (2.5, 4.0)
#: 踢的初速度范围（米/秒）。0.05 的下限本身每步就位移 2.5 mm，而且速度会一直持续
#: 到摩擦把它耗掉。
DISTURBANCE_MIN_SPEED = 0.05
DISTURBANCE_MAX_SPEED = 0.15
#: 开始踢之前先静默多久（秒），以及强度爬坡的两个比例。
DISTURBANCE_WARMUP_S = 3.0
DISTURBANCE_WARMUP_FRAC = 0.05
DISTURBANCE_RAMPUP_FRAC = 0.80


# =============================================================================
# §7 动作项
# =============================================================================

#: 动作到关节目标偏移的缩放。``JointPositionOffsetEMAAction`` 里
#: ``target = default_joint_pos + clamp(a) * action_scale`` —— 也就是说
#: **零动作就是校准好的那个抓取姿态**，这正是「不动的手」这个基线的含义。
ACTION_SCALE = 0.5
#: EMA 平滑系数，抵消 §1 那 16 个关节的真机时延（各关节 tau 不同，见 HORA 那张表）。
ACTION_EMA_ALPHA = 0.5
#: warmup 时长（秒）。这段时间内动作被忽略、保持复位写下的姿态 —— 复位刚把
#: 手指摆到抓取位，立刻跟动作会让它一上来就甩开。
ACTION_WARMUP_S = 0.4


# =============================================================================
# §8 物理精度与回合长度
# =============================================================================
# 控制频率 = 1 / (``PHYSICS_TIMESTEP`` * ``DECIMATION``) = 1 / 0.05 = 20 Hz。

#: 物理步长（秒）= 400 Hz 物理。
#:
#: **不是自由参数**：2.5 ms 是实测的稳定性下限，10 ms（改前的值）会让锤子在几十个
#: 控制步内发散成 NaN。2026-09-30 实测（256 env × 400 步 × 3 seed）：10 ms 三个
#: seed 分别在 step 5/12/10 崩，零动作也崩（step 12）；把 ``reset_object_pose`` 与
#: ``reset_robot_joints`` 两项随机化都关掉、从「零穿透」的调好的抓取出发，仍然
#: step 7 崩 —— 与复位状态、与动作都无关，是步长本身。
#:
#: 失效的是接触对：锤子是**网格**碰撞（两片凸包 hull），GaiaPro 的手也是网格，
#: 而物体只有 24 g，粗步长下接触冲量过冲。``tip_spin_constants.PHYSICS_TIMESTEP``
#: 记录过同一个坑（nailong 30 g 网格，10 ms 必崩 → 2.5 ms），这里与它对齐。
#: 调 ``nconmax``/``njmax``/迭代次数只能推迟发散，真正解决的是减小步长。
PHYSICS_TIMESTEP = 0.0025
#: 每个策略步走几个物理步。20 × 0.0025 = 0.05 s = 20 Hz 控制。
#:
#: 与 ``PHYSICS_TIMESTEP`` 必须成反比（控制率恒为 20 Hz），所以
#: ``success_hold_steps``、``ACTION_EMA_ALPHA``、观测 history、``episode_length_s``
#: 全都不受影响。代价：每个策略步的物理步数 ×4。
DECIMATION = 20
#: MuJoCo 求解器迭代次数。
SOLVER_ITERATIONS = 10
#: 线搜索迭代次数。
SOLVER_LS_ITERATIONS = 20
#: 每环境最大接触数 / 最大约束行数。``nconmax`` 与形状族的数量耦合 ——
#: ``test_shape_probe_gpu.py`` 会按它算 9 个形状族的配对预算。
NCONMAX = 180
NJMAX = 1500

#: 训练场景的 env 间距与地面范围（米）。
TRAIN_ENV_SPACING = 0.75
SCENE_EXTENT = 0.8

#: 训练回合长度（秒）。**这不是一个自由参数**：``Episode_Reward/*`` 按标称
#: ``max_episode_length_s`` 归一化，所以在 50 s 或别的值上跑的 run，每个
#: per-episode 奖励都换算在一个不同的基准上，与改后的 run **不可比**。
#: POISE Sec. V-A 是 400 个控制步 = 20 s @ 20 Hz（改前是 50 s）。
TRAIN_EPISODE_LENGTH_S = 20.0

# --- play 模式 ---
#: play 只开 4 个 env，间距收窄，回合放长。
PLAY_NUM_ENVS = 4
PLAY_ENV_SPACING = 0.5
#: 比训练长得多是有意的：play 是用来看「这个目标到底够不够得着」，而 20 s 的
#: 训练视野会在追到一半时把试验切断。60 s = 3× 是**观看体验**的选择，不是约束：
#: ``GOAL_SWITCH_TIMEOUT_S`` 为 0，一回合就是一个目标，拉更长只会给同一个目标
#: 更多时间，不会在一回合里塞进更多目标。
PLAY_EPISODE_LENGTH_S = 60.0

#: 查看器相机的距离/仰角/方位角，聚焦在手掌 body 上。
VIEWER_DISTANCE = 0.5
VIEWER_ELEVATION = -18.0
VIEWER_AZIMUTH = 90.0


# =============================================================================
# §9 训练规模与优化器
# =============================================================================

#: 两个注册任务各自的 env 数与总迭代数。``_Light`` 是 CPU / 小卡上的那档：
#: env 减半、轮次多一半。
NUM_ENVS = 8192
NUM_ENVS_LIGHT = 4096
MAX_ITERATIONS = 5000
MAX_ITERATIONS_LIGHT = 7500

#: actor / critic 的 MLP 宽度。
ACTOR_HIDDEN_DIMS = (512, 256, 128)
CRITIC_HIDDEN_DIMS = (512, 512, 256, 128)

#: 初始探索噪声。
INIT_STD = 0.5

#: 探索噪声的**渐近下界**，不是当前值 —— 别指望它在短 run 里显形。
#: ``SoftplusGaussianDistribution`` 算的是 ``std = softplus(scale_raw) + min_std``，
#: 所以 ``min_std`` 是硬下界；``err / sigma`` 稳定在约 47 度每单位，所以 2.5 度的
#: 第一档目标需要 ``sigma <= 0.053``。
#:
#: 为什么是 0.05 而不是旧的 0.2：0.2 会把平均误差压在 9 度附近，第一档无论策略
#: 多好都够不着。0.05 让目标**勉强**在射程内，所以这是一个贴着阈值的取舍 ——
#: 悄悄调回去会重新锁死第一档，而症状（课程永不升档）出现在离这个文件很远的
#: 地方。``init_std`` 保持 0.5，早期探索不变。
MIN_STD = 0.05

#: PPO 超参。与 Gaia20 那套逐项相同 —— 换手只换资产与绑定，不动优化器。
VALUE_LOSS_COEF = 0.5
CLIP_PARAM = 0.2
ENTROPY_COEF = 0.001
NUM_LEARNING_EPOCHS = 4
NUM_MINI_BATCHES = 32
LEARNING_RATE = 5.0e-5
GAMMA = 0.99
LAM = 0.95
MAX_GRAD_NORM = 1.0

#: 每多少次迭代存一个 checkpoint。阶段间的 teacher 抓取依赖这个约定
#: （最后一次迭代落盘的文件名是 ``model_{N-1}.pt``）。
SAVE_INTERVAL = 50
#: 每次迭代每个 env 采多少步。40 步 @ 20 Hz = 2 秒。
NUM_STEPS_PER_ENV = 40


# =============================================================================
# §10 采集器验收（gen_grasp -> 缓存 G）
# =============================================================================
# 采集器从扰动后的标定抓取里采样候选，跑一小段，只有通过验收的才写进缓存
# ``cache/<family>_grasps_gaiapro_n<N>.npy``（文件名带族名，见
# ``gaiapro_constants.grasp_cache_stem``：缓存里的物体位姿只对采集它的那个族有效）。
# 缓存里的每一行都是训练回合的**起点**，所以这里的阈值实际决定了训练看到的初始分布。

#: 复位后先让物理稳定多少步再开始判定。这期间「离掌」和接触条件都不检查 ——
#: 刚写下去的那一帧还没稳定，按它判定会把每个候选都杀掉。
COLLECTOR_SETTLE_STEPS = 5
#: 稳定之后要连续保持多少步才算「稳定抓取」。100 步 @ ``step_dt`` 0.05 s = **5 秒**
#: （2026-10-12 用户要求「保持 5 秒不掉」，原为 60 步 = 3 秒）。这个窗口同时决定
#: ``episode_length_s = (5 + 100) × 0.05 = 5.25 s`` 和指尖比例条件需要的命中数
#: （``ceil(0.5 × hold_steps)`` = 50 步），改这里这两处一起走。
COLLECTOR_HOLD_STEPS = 100

#: 候选采样的三个扰动幅度：关节角、姿态（度）、位置（米）。
COLLECTOR_JOINT_PERTURB = 0.15
COLLECTOR_ROT_PERTURB_DEG = 10.0
COLLECTOR_POS_PERTURB = 0.005

#: 至少要有几个指尖同时接触物体。
COLLECTOR_MIN_TIP_CONTACTS = 2
#: 每个指尖在保持窗口里至少有多少比例的步数处于接触。
COLLECTOR_TIP_CONTACT_FRAC = 0.5

#: 物体中心在**掌帧 x**（掌面法线，从掌面往外为正）上必须达到的最小值，单位米。
#:
#: 这是「抓着」而不是「用手掌托着」的判据。掌托的物体贴在掌面上，x 大约是物体
#: 在法线方向上的半个厚度 —— 掌面在 0.0269 m，锤平躺上去时：
#: 柄对边 12.31 / 对角 14.21、头 19.63（半宽），也就是中心最浅 39.2 mm、最深 46.6 mm；
#: 被指尖捏住的物体在指尖那一侧，x 是几厘米。0.04 m 切在这两者之间。
#:
#: **2026-10-12 用户拍板 0.06 → 0.04**（「物体中心掌帧 x ≥ 40 mm」）。两边的实测：
#: 标定抓取掌帧 x 均值 0.071、最小 0.060（64 env，CPU，扰动后的候选），而掌托最深处
#: 0.0392 —— 旧的 0.06 正好卡在候选的最小值上，任何让物体往掌心回落几个毫米的抓取
#: 都被判死，而这类抓取本身是好的；新的 0.04 对候选留出约 30 mm，但对掌托只剩
#: **0.8 mm** 余量。掌托依然被判死，只是这条判据的裕度已经很窄
#: （``test_palm_contact_contract.py`` 钉住这条关系，柄再缩细它是第一个变红的）。
#: 下面那条「比承重松」的权衡也因此更松了一档。
#:
#: 2026-09-24 之前这里是手掌承重上限（``COLLECTOR_PALM_FORCE_MAX = 0.05`` N）。
#: 换成几何量是因为承重是个**动力学读数**：同一个掌托姿态，手稍微抖一下力就
#: 在阈值上下跳，而且力的大小还随物重走 —— 阈值实际编码的是「50 g 的方块」，
#: 换物体就得重调。x 是**运动学量**，与物重、与手的刚度/PD 增益都无关，只问
#: 「物体到底在掌面上还是被架出来了」。代价是它比承重更松：掌托着但被指尖
#: 顶出去的物体能过，所以它和上面两条指尖条件是一起用的，不是替代关系。
COLLECTOR_MIN_PALM_FRAME_X_M = 0.04

#: 掌帧取自哪根 body。与 ``InHandPoseReachCommandCfg.palm_body_pattern`` 必须一致
#: —— 这个 x 和 §1 工作空间盒用的是同一个掌帧，两处取不同的 body 会让判据错位。
#: ``test_grasp_cache_contract.py`` 钉住了这个一致性。
COLLECTOR_PALM_BODY_PATTERN = ".*_palm_link"
