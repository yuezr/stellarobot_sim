# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""HORA tip-spin 任务的全部可调参数，收在一个文件里（球上调试，敏捷球/方块/十二面体/草莓/圆柱共用）。

改这里 = 直接调训练，不用再翻三处：

* ``__init__.py`` 的 ``_HORA_EXTRA_KWARGS`` 以前是一堆 inline 数字，现在改成
  ``spin_hora_extra_kwargs()`` 从本文件取值；
* ``tip_spin_hora_constants.py`` 的 per-joint 时延表 ``GAIA20_EMA_TAU_PER_JOINT``
  搬到了这里（叫 ``SPIN_EMA_TAU_PER_JOINT``），换算函数 ``ema_alpha_from_tau`` 仍
  从那边 import；
* ``tip_spin_terms.py`` 里原本**硬编码**的两个权重（``object_linvel -3.0`` /
  ``tip_slide -0.15``）和一批只用默认值的 reward 权重，现在都穿透到了本文件，可
  以直接改。

不在这里管的东西（因为它们跟着 ``_HORA_KWARGS`` 与 nailong HORA 共享，改一个动
两个任务，故意留在一起）：``friction_scale``、``with_priv_info``、
``overspeed_slope``、``history_length``。启动 DR 事件
（friction/com/mass/PD/contact/encoder_bias/惯性/阻尼/armature/frictionloss）是
开关，由 ``tip_spin_env_cfg._PLAY_DISABLED_EVENTS`` 决定（训练全开、play 全剥），
也不在这里。

分八段：域随机化 / 时间延迟 / 奖励函数 / 自转目标 / 手执行器 / 训练轮次 / 物体选择 / 物理精度。
"""

from __future__ import annotations

import math

from stella_reorientation.tasks.tip_spin.tip_spin_hora_constants import (
  ema_alpha_from_tau,
)


# ============================================================================
# 1. 域随机化 (Domain Randomization)
# ============================================================================
# 每集 reset 的扰动。注意「启动 DR 事件」是另一回事（见模块头注释），不由这里管。

# 手腕俯仰随机化，弧度。球 HORA 设为 (0, 0) = 关，保持 npy 初始位姿的
# hand_Y_deg=-75 不变（用户拍板：球自转策略依赖那个固定手腕角）。
SPIN_WRIST_PITCH_RANGE: tuple[float, float] = (0.0, 0.0)

# 球姿态随机倾斜，弧度。0~0.5236 = 0~30°。比默认(0~10°)大，让每个 reset 从一个
# 不同倾角的抓取起步，而不是 npy 里烧死的那一个倾角（用户拍板 0~30°）。
SPIN_OBJECT_TILT_RANGE: tuple[float, float] = (0.0, 0.5236)

# 绕物体轴的随机自转角，弧度，±π 全范围（make_tip_spin_env_cfg 的默认值）。
SPIN_OBJECT_SPIN_RANGE: tuple[float, float] = (-math.pi, math.pi)

# 球位置噪声，米（make_tip_spin_env_cfg 的默认是 0.002，这里已加到大）。
SPIN_OBJECT_POS_NOISE: float = 0.006

# 每步观测噪声：叠加在 policy 读到的关节角观测（noisy_joint_angles）上的均匀噪声
# 幅度，Unoise(±这个值)，归一化关节角单位。默认 ±0.06。这是「每步随机」的传感噪
# 声，只作用于 policy 组（critic 组是干净镜像）。跟下面的 encoder_bias（持久偏置）
# 是两种不同故障：U noise 训不了对持久偏置的容错。
SPIN_JOINT_POS_NOISE: float = 0.06

# 持久编码器标定偏置幅度，弧度。每集 startup 由 randomize_encoder_bias 随机一次
# ±这个值（默认 ±0.03 = 1.7°），并保持整集不变——模拟真机编码器「策略永远看不到的
# 固定标定偏移」。它跟 SPIN_JOINT_POS_NOISE 互补：一个训持久偏置容错，一个训逐步噪
# 声容错。仍在 startup DR 事件里（训练全开、play 全剥，见 _PLAY_DISABLED_EVENTS），
# 只是把幅度拉出来可调。
SPIN_ENCODER_BIAS_RANGE: float = 0.03

# 物体大小缩放范围（缩放倍数，0.8 = 80% 大小、1.0 = 100% 原大小）。用户 2026-08-25
# 要求加「物体大小 [0.8,1] 的 reset 随机」。**当前未接线**，只把意图和约束记在这里：
#
#   球的碰撞是 mesh（凸包），MuJoCo 把 size 在编译期 baked 进 mesh 顶点（全局共享，
#   per-world 改不了）；mjlab 的 dr.geom_size 只支持 primitive（sphere/capsule/
#   ellipsoid/cylinder/box），对 mesh 会 raise。也见 build_tip_spin_events 里
#   「No object_size」那段注释。所以没法像 object_mass 那样每集连续随机缩放。
#
# 两条可行的绕道，等用户拍板后再接线（都别擅自改碰撞几何）：
#   1) 碰撞换 ellipsoid primitive（保留 mesh 视觉）→ 复用 dr.geom_size，真·每集 uniform 随机；
#   2) VariantEntityCfg 分桶（保留 mesh 碰撞）→ N 档 size，per-world 训练期锁档，非每集随机。
SPIN_OBJECT_SIZE_RANGE: tuple[float, float] = (0.8, 1.0)

# 物体摩擦随机缩放范围（object_friction DR 事件，operation=scale）。每集 startup
# 把球的三个摩擦分量统一乘 uniform[这个区间]。球摩擦基准 = (0.36, 0.06, 0.0001) ×
# friction_scale 0.8 = (0.288, 0.048, 0.00008)。
#
# ⚠️ 球是硬 PLA、手是橡胶（手 geom friction=0.7 priority=1，torsional 用默认 5e-3）：
# 相等 priority → MuJoCo 取逐分量 max。所以球↔手接触里：
#   · sliding 由手主导（0.7 > 0.288）→ 这个 object_friction 事件**不影响**球↔手滑动；
#   · torsional 由球主导（0.048 > 手 5e-3）→ 这个事件**才是**球↔手「拧着传转」的随机源；
#   · 球自己的 0.288 滑动只在「球↔地板/桌面」接触里生效。
# 这条目从「实际生效的滑动摩擦随机」变成了「扭转摩擦 + 球↔地板」随机。
SPIN_OBJECT_FRICTION_RANGE: tuple[float, float] = (0.2, 0.4)

# 手摩擦随机缩放范围（robot_friction DR 事件，operation=scale）。跟上面相反，现在它
# **才是**球↔手滑动摩擦的主导随机项：橡胶手 sliding 0.7 是 max 的赢家，乘 uniform[这个区间]
# → 每集球↔手滑动随机。旧注释「对球↔手基本无效」的前提（球 1.28 > 手 0.7）在球改成
# 硬 PLA 0.36 之后已不成立。这个事件同时对「手↔手」接触（指腹互碰/掌心擦掌）生效。
SPIN_ROBOT_FRICTION_RANGE: tuple[float, float] = (0.2, 0.6)


# ============================================================================
# 2. 时间延迟 (per-joint EMA)
# ============================================================================
# 真机手的阶跃响应不匀速：拇指和近端 j2 快（~0.08 s 一阶滞后），j3/远端慢
# （~0.20 s），指根 j1 居中（~0.12 s）。这张表按关节给出一阶时间常数 τ，让仿真的
# ema_alpha 复现这个散布，而不是一个全局速率。
#
# 顺序 = 执行器顺序：拇指 j1..j4，然后食指/中指/无名指/小指 j1..j3，匹配
# ``_JOINT_LABELS`` / 16 个位置执行器。
#
# 2026-08-25 在 smooth_level=3（部署默认）重标定，来自
# dump_hand_tracking_20260825_153121.txt + _154838.txt：0.3 rad 阶跃的 per-joint
# tau63。四条用代表性屈曲值 0.16 s 代入而非实测（index_j1 / ring_j1 在伸展测试位
# 粘滞、middle_j1 部分粘滞、little_j1 干净但噪声大）：j1 粘滞是测量姿态假象，不是
# 真实平滑滞后。真实传输死时间（~15-25 ms）低于一个 50 ms 控制步，此处不建模。
SPIN_EMA_TAU_PER_JOINT: tuple[float, ...] = (
#   # thumb（四条都 ~0.14，两轮都干净）
   0.14, 0.16, 0.14, 0.14,
#   # index：j1 代入（粘滞），j2/j3 实测
   0.16, 0.16, 0.15,
#   # middle：j1 代入（部分粘滞），j2/j3 实测
   0.16, 0.13, 0.14,
#   # ring：j1 代入（粘滞），j2/j3 实测
   0.16, 0.13, 0.13,
#   # little：j1 代入（噪声），j2/j3 实测
   0.16, 0.18, 0.16,
)
# SPIN_EMA_TAU_PER_JOINT: tuple[float, ...] = (
#    # thumb（四条都 ~0.14，两轮都干净）
#   0.39, 0.39, 0.39, 0.39,
#    # index：j1 代入（粘滞），j2/j3 实测
#   0.38, 0.38, 0.35,
#    # middle：j1 代入（部分粘滞），j2/j3 实测
#   0.38, 0.36, 0.38,
#    # ring：j1 代入（粘滞），j2/j3 实测
#   0.39, 0.36, 0.36,
#    # little：j1 代入（噪声），j2/j3 实测
#   0.34, 0.35, 0.36,
# )
# 换成每个关节的 EMA 因子 α = 1 - exp(-dt/τ)，dt=50 ms（PHYSICS_TIMESTEP 0.0025
# × DECIMATION 20）。16 个 α，喂给 JointPositionOffsetEMAActionCfg(ema_alpha=...)。
SPIN_EMA_ALPHA = ema_alpha_from_tau(SPIN_EMA_TAU_PER_JOINT)

# 每步目标位移硬上限，弧度。继承 HORA 的 0.34 → 球 0.22（硬件限速，数值更保守）。
# 下面 SPIN_MAX_TARGET_DELTA_PER_JOINT 给三个关节单独限得比这个默认值更紧。
SPIN_MAX_TARGET_DELTA: float = 0.16

# 三个关节的单独限速（度/步）。用户 2026-08-26 拍板：拇指 j1/j2、中指 j1 限速 10°。
# 10° = 0.1745 rad/步，比其余关节的 0.22 rad（12.6°/步）更紧，让这三根主力屈曲/抓握
# 关节更慢更稳。
SPIN_SLOW_JOINT_DELTA_DEG: float = 5.0
_SPIN_SLOW_DELTA_RAD: float = math.radians(SPIN_SLOW_JOINT_DELTA_DEG)

# 逐关节每步位移上限（16 元素，执行器顺序 = 同 SPIN_EMA_TAU_PER_JOINT：
# thumb j1..j4，然后 index/middle/ring/little j1..j3）。thumb_j1/j2、middle_j1
# 限 10°（SPIN_SLOW_JOINT_DELTA_DEG），其余 13 关节保持 SPIN_MAX_TARGET_DELTA。
SPIN_MAX_TARGET_DELTA_PER_JOINT: tuple[float, ...] = (
  _SPIN_SLOW_DELTA_RAD, _SPIN_SLOW_DELTA_RAD,                  # thumb j1, j2 ← 限 10°
  SPIN_MAX_TARGET_DELTA, SPIN_MAX_TARGET_DELTA,                # thumb j3, j4
  SPIN_MAX_TARGET_DELTA, SPIN_MAX_TARGET_DELTA, SPIN_MAX_TARGET_DELTA,  # index j1-j3
  _SPIN_SLOW_DELTA_RAD, SPIN_MAX_TARGET_DELTA, SPIN_MAX_TARGET_DELTA,   # middle j1←10°, j2, j3
  SPIN_MAX_TARGET_DELTA, SPIN_MAX_TARGET_DELTA, SPIN_MAX_TARGET_DELTA,  # ring j1-j3
  SPIN_MAX_TARGET_DELTA, SPIN_MAX_TARGET_DELTA, SPIN_MAX_TARGET_DELTA,  # little j1-j3
)


# ============================================================================
# 3. 奖励函数 (Reward function)
# ============================================================================
# 每个 term 一行。标注「球 HORA 调的」= 这是本任务区别于默认值的地方；「默认」=
# 保持 build_tip_spin_rewards / 球 builder 的现值，只是拉出来方便一起调。
#
# 权重单位：每步 (weight × value × dt)。稳态 target 速度下自转主导，约 +0.7/步。

# --- 自转 / 对齐（球 HORA 的核心，权重重）---
SPIN_SPIN_RATE_WEIGHT: float = 60.0          # X7S2 原始值：30（window 模式）
SPIN_TORQUE_WEIGHT: float = 0             # X7S2 原始值：-12（torque 保持 -12）
SPIN_OBJECT_Z_PALM_X_WEIGHT: float = 25.0    # X7S2 原始值：对齐 +25；35° 内全分，过 35° 按 tolerance 软降
SPIN_OBJECT_Z_PALM_X_MARGIN: float = 0.35    # X7S2 原始值：tolerance 软过渡带宽(rad)，核已恢复 tolerance（非二值）
SPIN_OBJECT_Z_PALM_X_UPRIGHT_BOUND: float = 0.61  # ≈35°（0.61 rad）：物体 +Z 与掌 +X 夹角的「全分」上限，≤此值给 1、超过按 margin 软降
# 乘性对齐门（本质修，X10/X11 的实验项）：X7S2 无此门。回 X7S2 → 置 0 关闭（bit-identical）。
# 保留说明：把 spin_rate 奖励乘对齐门(object +Z vs palm +X)，核 = 死区 cos²，35° 内全额，
# 过 35° 陡降。想再启用就设回 1.0。
SPIN_SPIN_ALIGN_GATE_WEIGHT: float = 0.0
# 离掌门控：spin_rate 只有在物体离掌（≥ clear_z）时才拿满，杯子里搓 = 0 分。
# 与 palm_distance_penalty 互补（它罚 (1-lift)，这门乘 lift）。1.0 = 纯门。
SPIN_SPIN_RATE_LIFT_GATE_WEIGHT: float = 0.0
SPIN_SPIN_RATE_LIFT_GATE_CLEAR_Z: float = 0.07  # 满分离掌基准线，同 SPIN_PALM_CLEAR_Z
SPIN_AXIS_ALIGN_WEIGHT: float = 0.0          # 球 HORA 调的：关掉旧 anti-tumble（跟掌+X打架）

# --- 防跌落 / 离掌 ---
SPIN_FINGERTIP_DROP_WEIGHT: float = 0.0 #-40.0     # 指尖跌落悬崖（球 builder 默认）
SPIN_FINGERTIP_FLOOR_Z: float = 0.07       # 跌到指尖支撑线以下才扣 0.08
SPIN_PALM_DISTANCE_WEIGHT: float = 0.0 #-10.0      # 离掌软抬升（球 builder 默认，nailong=0）
SPIN_PALM_CLEAR_Z: float = 0.075              # 抬升基准线（球 resting orbit 中位 0.0987 下方） 0.085

# --- 握持 / 接触连续性 ---
SPIN_OBJECT_HELD_WEIGHT: float = 0.0 #3.0         # 默认：指尖持球奖励（≥2 指尖+离掌）
SPIN_PAD_CONTACT_WEIGHT: float = 0.0 #2.0         # 默认：≥2 指腹持续接触
SPIN_AIRBORNE_WEIGHT: float = -10.0          # 默认：离地惩罚（防抛接步态）

# --- 稳定 / 正则 ---
SPIN_HAND_POSE_WEIGHT: float = 0.0 #-0.5          # 默认：手型保持
SPIN_SPIN_WOBBLE_WEIGHT: float = -5.0        # X7S2 原始值：-5.0。spin_axis_wobble_penalty 防翻滚
  # （perp = omega_fd - spin_rate·axis，纯绕 +X 转 perp≈0 不扣，绕横轴翻跟头才扣）。

SPIN_CAGE_ESCAPE_WEIGHT: float = -4.0        # 默认：逃出笼（非零：cage_drop 终止读它）
SPIN_CAGE_MARGIN: float = 0.03               # 默认：笼边距
SPIN_ACTION_RATE_WEIGHT: float = -0.05       # 默认：动作变化率（非 reorient 的 -0.5）
SPIN_ACTION_JERK_SCALE: float = 3.0          # 动作二阶(jerk):一阶(velocity)罚重比；>1 灭高频抖、放过大幅度平滑移动（1.0=历史 1:1）
SPIN_FINGER_COLLISION_WEIGHT: float = -0.5   # 自碰撞罚（默认 -0.25 → 提到 -0.5 压手指互擦；reorient 用 -1.0）
SPIN_OBJECT_LINVEL_WEIGHT: float = -3.0      # 默认（原硬编码）：球线速度
SPIN_TIP_SLIDE_WEIGHT: float = -0.15         # 默认（原硬编码）：指尖滑动
SPIN_WORK_WEIGHT: float = 0.0                # 默认：关节功（0 = 关）

#spin_rate_rad_s（带符号）＝ 每步沿命令轴的角速度 spin 的有号平均。往前转是正、往后转是负，一正一负就互相抵消。
#spin_rate_abs（无符号）＝ 每步 |spin| 的绝对平均。只看「转没转、转了多大」，不看方向，所以永不抵消。
# ============================================================================
# 4. 自转目标
# ============================================================================

# 转速课程上限，rad/s。HORA 默认 1.0 → 球 0.8（球更小更轻，慢一点稳）。
SPIN_SPIN_SPEED_END: float = 0.5

# 速率测量模式："window" = 0.5s 窗口净位移（X7S2 用的）。"cumulative" = 整集累计净转
# （后方实验杀 ratchet 的改法）。回 X7S2 → 用 "window"。
SPIN_RATE_MODE: str = "window"

# 命令轴系 + 轴方向：权威在下面 §7 的 HORA_AXIS_BY_OBJECT（球 palm +X，
# 方块/十二面体/草莓 object +Z），__init__.py 注册循环读它。


# ============================================================================
# 5. 手执行器 (hand actuator 刚度/力度)
# ============================================================================
# 把这只手的「刚度」和「力度」整体放大 n 倍。刚度 = 位置执行器的 kp（关节位置伺服
# 刚度），力度 = 执行器发力上限 forcerange（手指能顶出的最大力矩）。两者都定 5.0 是
# 2026-08-25 拍板：让手指更硬、夹球更有劲。
#
# 这是「确定性名义缩放」，在加载 MJCF 时烧进基础模型（gaiahand20_right_cfg 的
# _get_spec 直接乘上去），不是 DR —— pd_gains / 接触参数那些 startup 事件仍会在这
# 个新名义值上继续 ± 随机。kv（阻尼，biasprm[2]）故意不动：放大它改的是阻尼比而不是
# 刚度。这两个键 >1 才会真的动（当成「放大 n 倍」的接口，想还原就把 5.0 改回 1.0）。
SPIN_HAND_STIFFNESS_SCALE: float = 1   #刚度 scale  调到 sim 手的跟踪滞后 ≈ 真手实测 τ  调过头 = 训出一个以为手比真机硬得多的策略，部署时真手跟不上 → sim-real 反而开了个反方向的缝。
SPIN_HAND_FORCE_SCALE: float = 1      #力度 scale  调到 sim 手指能稳稳夹住球、又不至于没饱和就够。太低 = 夹不住/掉球；太高 = 不真实的狠握。

# 扭矩（力度上限 forcerange）每集 DR 随机范围，log_uniform 乘子。1.0 = 名义不变、
# 3.0 = 手指能顶出 3 倍力矩。以 gaiahand20_right_tendon.xml 的 forcerange 为中心，
# 每集乘 uniform-log 一个落在 [1,3] 的系数 —— 训一个对手指「时弱时强」鲁棒的策略，
# 而不是像上面两个 scale 那样烧死一个固定值。注意这是**改 saturation 上限**，跟
# pd_gains（改 kp/kv 刚度）正交，二者一起开 = 同时覆盖「软硬」和「强弱」两个维度。
# 只接在自转物体 HORA 链（__init__ 的 _SPIN_BUILDERS 循环走 spin_hora_extra_kwargs），
# nailong 已发布链与各物体非-HORA +Z 基线保持 byte-identical 不开。
SPIN_HAND_TORQUE_RANGE: tuple[float, float] = (1.0, 1.5)

# 刚度（kp，位置伺服刚度）每集 DR 随机范围，log_uniform 乘子，[1,3]。以 tendon XML
# 的名义 kp 为中心，每集乘一个系数。跟扭矩 DR 正交：一个改「软硬」、一个改「强弱」。
# 走 pd_gains 事件（已有、原硬编码 kp [0.75,1.5]），这里把自转物体 HORA 链的 kp 范围
# 拉宽到 [1,3]；nailong 与各物体非-HORA +Z 基线仍用老 [0.75,1.5] 不变。kd（阻尼）
# 保持既有 [0.5,2.0] 不动 —— STIFFNESS_SCALE 注释里说过 kv「故意不动」，这里同样只动 kp。
SPIN_HAND_STIFFNESS_RANGE: tuple[float, float] = (1.0, 1.5)

#kp/force 放大 → 手追 setpoint 更猛（「快」的错觉），不影响 setpoint 限速。
# max_target_delta=0.22 照旧有约束力，手越硬它越重要。
# 调 kp/force 要奔着「匹配真机固件」去，别奔着「手感」。

# joint_3 -> joint_4 欠驱动联动模型（tendon / equality）。这是「手结构」开关、不是
# 刚度开关：换它 = 换整个手模型，checkpoint 不通用（j3=1.51 时两模型 j4 差 ~14°），
# 切换后必须重训。只作用于本文件驱动的自转物体 HORA 链（此处覆盖 _HORA_KWARGS 的
# tendon）；nailong HORA 链与各物体非-HORA +Z 基线不经过这里、照旧各自固定。
#
#   "tendon"    —— j4 是接触驱动的自由 DOF，挂软弹簧（gaiahand20_right_tendon.xml，
#                  coef 0.46 / stiffness 0.1 / damping 0.005），物理欠驱动、接触时
#                  可被推开。自转链历史默认。
#   "equality"  —— j4 = 4 次多项式(j3) 刚性联动（gaiahand20_right.xml 的 <equality>，
#                  零柔顺）；已发布 baseline checkpoint 的默认，高屈曲区 j4 卷得比
#                  tendon 更凶（-14°）。
SPIN_HAND_COUPLING: str = "equality"

# ============================================================================
# 6. 训练轮次
# ============================================================================
# 注意：这两个是 RL 配置（runner 的 max_iterations），不走 spin_hora_extra_kwargs()，
# 而是由 __init__.py 注册任务时、train_hora_two_stage.sh / train_ball_hora_two_stage.sh
# / train_cube_hora_two_stage.sh 直接读 —— **一份共享值，所有自转物体统一**（从前每
# 物体在 spin_object 各存一份 stage1_iters/stage2_iters，现已删除）。改这里 → 重跑
# 脚本即生效（脚本据此算 FINAL_ITER 和 passed-in 的 agent.max_iterations）。

# 阶段1（teacher，读 priv_info 学 extrinics 潜变量）的 PPO max_iterations。最后落盘
# checkpoint = model_<N-1>.pt（runner.py 的 terminal 约定），脚本据此抓 teacher。
# 共享轮次 1500，来自球 HORA 从 nailong HORA 的 4000 砍到 1500（用户拍板）。
SPIN_STAGE1_MAX_ITERATIONS: int = 1200

# 阶段2（冻结 teacher，HoraStage2 蒸馏 adapt_tconv）的 max_iterations。
SPIN_STAGE2_MAX_ITERATIONS: int = 1200

# ============================================================================
# 7. 训练哪个物体 (object selection)
# ============================================================================
# 走 HORA 两阶段链的物体全部由 spin_object 注册表驱动，训练脚本
#   bash scripts/train/train_hora_two_stage.sh --object <name>
# 的 <name> 可取（= spin_object.SPIN_CHAIN_OBJECTS，按注册顺序）：
#
#   agility_ball   palm 帧 +X   （球无稳定体轴，body 轴翻滚无意义）
#   cube           object 帧 +Z （54 mm 方块，体轴明确）
#   dodecahedron   object 帧 +Z （十二面体，体轴明确）
#   strawberry     object 帧 +Z （近球形，但 mesh 有固定朝向，起步同方块）
#   cylinder       object 帧 +Z （60 mm 圆柱，体轴明确；碰撞是原生 mjGEOM_CYLINDER）
#
# 各物体自转轴系的**权威来源就是下面这张 HORA_AXIS_BY_OBJECT**（__init__.py 的注册
# 循环读它）—— 改这里 = 改该物体「绕什么轴转」，训练脚本不用动。上面的轴系列表只是
# 人读镜像。各自的 builder（env_cfgs）内部已按物体绑定 grasp npy + 碰撞几何名。
#
# pose_editor / calibrate_grasp 的 `--object` 除了上面 5 个，还多注册了
# nailong / ball_4cm（有抓取采集器，但没接 HORA 两阶段链）。
#
# 注意：nailong 的 HORA 链在 __init__.py 里另有独立注册（gaia20_nailong_tip_z_slow_hora，
# 守着已发布的 checkpoint），不并入本分派，以免双注册 / 覆盖其 run 目录。
HORA_AXIS_BY_OBJECT: dict[str, dict[str, str]] = {
  # 球：palm 帧 +X —— 球体 body 轴在滚动下翻滚无意义，命令掌面法线方向自转。
  "agility_ball": {"axis_frame": "palm", "spin_axis": "+X"},
  # 方块：object 帧 +Z —— 体轴明确（identity 朝向时 +Z == 世界 +Z），与 nailong 同义。
  "cube": {"axis_frame": "object", "spin_axis": "+Z"},
  # 十二面体：object 帧 +Z —— 体轴明确，与方块/nailong 同义。
  "dodecahedron": {"axis_frame": "object", "spin_axis": "+Z"},
  # 草莓：object 帧 +Z —— mesh 有固定朝向，起步同方块。
  "strawberry": {"axis_frame": "object", "spin_axis": "-Z"},
  "cylinder": {"axis_frame": "object", "spin_axis": "+Z"}
}

# gen_grasp 采集的抓取分布缓存是否接入训练。True = 每个 episode reset 从
# ``cache/<name>_grasps_n<N>.npy``（scripts/gen_grasp.py 采的 5 条件验收通过抓取，
# 宽关节扰动 + 物体姿态多样性，每行都过了 3 s hold 窗口）随机抽一行作初始抓取；
# False = 回退到单条中心抓取 ``cache/<name>_initial_state.npy`` + 默认 ±0.02 rad
# 关节抖动（reset_robot_joints，即接入缓存之前的行为）。
#
# 只接在自转物体 HORA 链（__init__ 的 _SPIN_BUILDERS 循环读 spin_hora_extra_kwargs）——
# 各物体非-HORA +Z 基线（gaia20_<name>_tip_z）不走这里，它们 builder 的
# use_grasp_cache 参数默认 True，与此开关解耦。play 模式无论此处为何值都不读缓存
# （保持确定性，仍用中心抓取评估）。
SPIN_USE_GRASP_CACHE: bool = True


# ============================================================================
# 8. 物理精度 (physics step / solver)
# ============================================================================
# 保持 nailongpush 成功训圆柱的默认精度：newton + iterations 10 + 0.0025/20。
#
# 一度把「圆柱高速自转 NaN」误判为 solver/timestep 问题，来回折腾：先 halve 一步
# （0.00125/40），发现 iter 59 仍崩（转速更低 0.43），又换 cg（mjwarp GPU 后端只
# 实现 NEWTON/CG，pgs 直接 NotImplementedError），仍然崩/卡。真正根因是**摩擦**，
# 不是 solver 或精度——当前仓库把球的硬 PLA 0.36 套到圆柱，line-contact 圆柱在低
# 滑动摩擦（0.058~0.115，永远低于手橡胶 0.7，手主导滑动）下高速自转打滑 → 端面棱
# 退化刮擦 → 求解器发散 NaN（随机命中、断点飘忽）。修法：cylinder_cfg 基础摩擦回
# nailong 校准集 (1.6, 0.10, 0.0001) + spin_object 的 recipe_overrides 把
# object_friction 改成 abs [0.3, 3.0]（覆盖滑动，让物体侧出来主导）。nailongpush 的
# 4000-iter 成功 run 就是这套默认精度 + 高摩擦，故这里回 default。
#
# 这四个键仍在 spin_hora_extra_kwargs() 里透传（想单独调自转物体精度时用），但默认
# 值已等同 nailong / 非-HORA 基线的默认，改动它们不再改变任何 run。
SPIN_PHYSICS_TIMESTEP: float = 0.0025
SPIN_DECIMATION: int = 20
SPIN_SOLVER: str = "newton"
SPIN_SOLVER_ITERATIONS: int = 10


def spin_hora_extra_kwargs() -> dict:
  """产出共享 HORA 配方的全部键值，供 ``__init__.py`` 解包后按物体分发。

  这是球上调出来的一套配方，但除了自转轴系之外全是「手 + 轨道」的通用项，所有自转
  物体（敏捷球/方块/十二面体/草莓/圆柱）照旧继承，是同一条训练链路。自转轴系不走
  这里——它因物体而异，由 §7 的 ``HORA_AXIS_BY_OBJECT`` 给出。
  摩擦 / with_priv_info / overspeed_slope / history_length 仍走共享 ``_HORA_KWARGS``，
  不在这里重复；hand_coupling 已由 §5 的 ``SPIN_HAND_COUPLING`` 在这里覆盖
  ``_HORA_KWARGS``（tendon/equality 二选一，默认 tendon）。
  """
  return dict(
    rate_mode=SPIN_RATE_MODE,
    spin_speed_end=SPIN_SPIN_SPEED_END,
    # 域随机化
    wrist_pitch_range=SPIN_WRIST_PITCH_RANGE,
    object_tilt_range=SPIN_OBJECT_TILT_RANGE,
    object_spin_range=SPIN_OBJECT_SPIN_RANGE,
    object_pos_noise=SPIN_OBJECT_POS_NOISE,
    joint_pos_noise=SPIN_JOINT_POS_NOISE,
    encoder_bias_range=SPIN_ENCODER_BIAS_RANGE,
    object_friction_range=SPIN_OBJECT_FRICTION_RANGE,
    robot_friction_range=SPIN_ROBOT_FRICTION_RANGE,
    # 时间延迟
    ema_alpha=SPIN_EMA_ALPHA,
    max_target_delta=SPIN_MAX_TARGET_DELTA_PER_JOINT,
    # 手执行器（联动模型 + 刚度/力度放大 + 扭矩/刚度 DR 随机）
    hand_coupling=SPIN_HAND_COUPLING,
    hand_stiffness_scale=SPIN_HAND_STIFFNESS_SCALE,
    hand_force_scale=SPIN_HAND_FORCE_SCALE,
    effort_limit_range=SPIN_HAND_TORQUE_RANGE,
    kp_range=SPIN_HAND_STIFFNESS_RANGE,
    # 自转 / 对齐
    spin_rate_weight=SPIN_SPIN_RATE_WEIGHT,
    torque_weight=SPIN_TORQUE_WEIGHT,
    object_z_palm_x_weight=SPIN_OBJECT_Z_PALM_X_WEIGHT,
    object_z_palm_x_margin=SPIN_OBJECT_Z_PALM_X_MARGIN,
    object_z_palm_x_upright_bound=SPIN_OBJECT_Z_PALM_X_UPRIGHT_BOUND,
    align_gate_weight=SPIN_SPIN_ALIGN_GATE_WEIGHT,
    lift_gate_weight=SPIN_SPIN_RATE_LIFT_GATE_WEIGHT,
    lift_gate_clear_z=SPIN_SPIN_RATE_LIFT_GATE_CLEAR_Z,
    axis_align_weight=SPIN_AXIS_ALIGN_WEIGHT,
    # 防跌落 / 离掌
    fingertip_drop_weight=SPIN_FINGERTIP_DROP_WEIGHT,
    fingertip_floor_z=SPIN_FINGERTIP_FLOOR_Z,
    palm_distance_weight=SPIN_PALM_DISTANCE_WEIGHT,
    palm_clear_z=SPIN_PALM_CLEAR_Z,
    # 握持 / 接触
    object_held_weight=SPIN_OBJECT_HELD_WEIGHT,
    pad_contact_weight=SPIN_PAD_CONTACT_WEIGHT,
    airborne_weight=SPIN_AIRBORNE_WEIGHT,
    # 稳定 / 正则
    hand_pose_weight=SPIN_HAND_POSE_WEIGHT,
    spin_wobble_weight=SPIN_SPIN_WOBBLE_WEIGHT,
    cage_escape_weight=SPIN_CAGE_ESCAPE_WEIGHT,
    cage_margin=SPIN_CAGE_MARGIN,
    action_rate_weight=SPIN_ACTION_RATE_WEIGHT,
    action_jerk_scale=SPIN_ACTION_JERK_SCALE,
    finger_collision_weight=SPIN_FINGER_COLLISION_WEIGHT,
    object_linvel_weight=SPIN_OBJECT_LINVEL_WEIGHT,
    tip_slide_weight=SPIN_TIP_SLIDE_WEIGHT,
    work_weight=SPIN_WORK_WEIGHT,
    # 抓取分布（gen_grasp 缓存）是否接入训练，见 §7 SPIN_USE_GRASP_CACHE
    use_grasp_cache=SPIN_USE_GRASP_CACHE,
    # 物理精度（仿真步长 / 求解器，见 §8）
    physics_timestep=SPIN_PHYSICS_TIMESTEP,
    decimation=SPIN_DECIMATION,
    solver=SPIN_SOLVER,
    solver_iterations=SPIN_SOLVER_ITERATIONS,
  )