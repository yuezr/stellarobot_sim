# 敏捷球 HORA 两阶段转球 — 会话交接笔记（handoff）

状态日期：2026-08-20。这篇是给下一个对话快速接上的操作手册，不是技术深挖文档（深挖见「参考文档」一节）。

> **要跑训练链路（任意物体）直接跳 §八「通用训练链路」** —— 那里是从看网格到实机的 8 步通用命令 + 参数注释，
> 前面几节是球这次任务的历史记录。§一～§七 里凡涉及常量现值的地方，以 §八 的表格为准。

任务 id：

- `gaia20_agility_ball_tip_z_slow_hora` —— 阶段 1
- `gaia20_agility_ball_tip_z_slow_hora_s2` —— 阶段 2

---

## 一、一句话主线

参考已训练并发布的 nailong HORA 两阶段任务（`gaia20_nailong_tip_z_slow_hora` / `_s2`），给**敏捷球（agility_ball / 番茄球）**平行注册同一条技能链。与 nailong 的差别只有三处：

1. **物体** = 敏捷球，`AGILITY_BALL_SIZE_SCALE 1.0`（真实尺寸）、50 g（`AGILITY_BALL_DEFAULT_MASS_KG`），而非 2.15× nailong。球是在「真实尺寸」下通过握姿验收门槛的物体（10 s 被动 hold 全过）；球体给手指一个可以推的支点。
2. **握手模型** = 当时是 **tendon** 耦合（`get_gaia20_hand_cfg(coupling="tendon")`，见 commit `2178d4d`）。nailong 主线的 equality 耦合保持不动。
3. **初始握姿** = 球专用 grasp（手 R_y(−40°)，16 个驱动关节抱住球），常量在 `agility_ball_grasp_constants.py`。

> ⚠️ **本段有两处已被后续改动推翻，勿照抄**（核实于 2026-09-23）：
>
> - 耦合：`spin_hora_config.SPIN_HAND_COUPLING` 现在 = **`"equality"`**，经 `_HORA_EXTRA_KWARGS`
>   覆盖掉 `_HORA_KWARGS` 的 tendon。nailong 链仍走 tendon（两处常量，见 §8.4）。
> - `ema_alpha 0.32`：已被 **per-joint 滞后表**取代（`SPIN_EMA_ALPHA` 由
>   `SPIN_EMA_TAU_PER_JOINT` 的 16 关节 τ 按 `α = 1-exp(-dt/τ)` 导出，标定自真机时延）。
>   所以"共用 `_HORA_KWARGS` 的 ema_alpha"只对 nailong 成立。

**与 nailong 共用**的 `_HORA_KWARGS`（见 `config/gaia20_hand/__init__.py` 的阶段循环）：spin_speed_end 1.0 rad/s、history_length 30、actor_frames 5、critic 5、priv_mlp 256/128/8、friction_scale 0.8（从 `_slow` 继承）、ema_alpha 0.32。

⚠️ **checkpoint 在 nailong 与 ball 之间不通用**（物体不同 + tendon 耦合差异），两边各自 `experiment_name` 独立落盘，不要混用。

## 二、代码都在哪

| 文件 | 作用 |
|---|---|
| `src/stella_reorientation/tasks/tip_spin/config/gaia20_hand/__init__.py` | **注册**：球 HORA stage1 + `_s2` 的阶段循环（沿用 `_HORA_KWARGS`） |
| `src/stella_reorientation/tasks/tip_spin/config/gaia20_hand/env_cfgs.py` | `gaia20_agility_ball_tip_spin_env_cfg`（**默认 tendon**）+ `_tip_z_env_cfg` |
| `src/stella_reorientation/tasks/tip_spin/tip_spin_hora_constants.py` | HORA 全部常量与设计说明（30 帧 = 1.5 s；priv 瓶颈宽度 8；tendon 与 equality 的 14° 差） |
| `src/stella_reorientation/assets/objects/inhand_object/` | `agility_ball_cfg.py`（物体）、`agility_ball_grasp_constants.py`（球专用握姿） |
| `scripts/tools/pose_editor.py` | 交互捏握姿；**已支持把初始位姿存成/载入 `.npy`**（按 `c` 保存；`--from-npy` 载入） |
| `scripts/test/render_init.py` | 渲染训练初始帧（多 seed、side+top、samples.html） |
| `docs/tasks/gaia20-nailong-tip-hora.md` | nailong HORA 深挖文档，球侧的语义基本都在这 |

### 完成情况（git 脉络）

```
2178d4d feat(agility_ball): default hand to tendon coupling   <- latest
5d6b39f feat: register agility-ball HORA two-stage (+Z, tendon hand)
4f5dda4 fix: track agility ball asset files ...
176b829 feat: add gaia20_agility_ball_tip_z (HORA) task parallel to nailong
```

**当前未提交**：`scripts/tools/pose_editor.py`（npy 保存能力）、`scripts/test/render_init.py`（新文件）、`cache/agility_ball_initial_state.npy`（手调新抓取）。`cache/` 是渲染产物目录，不入库。

### 新抓取 npy 热加载（新能力）

`pose_editor` 的 `c` 键把当前握姿存成单个 `.npy`（布局见 pose_editor docstring；20 关节角 + obj pos/quat + hand_y/size/mass/axis）。现在**球 env cfg 直接读它**：

- `src/stella_reorientation/assets/objects/inhand_object/agility_ball_grasp_io.py` —— 新模块，把 `.npy` 解析成 `robot_init_state` / `object_init_state`（镜像 nailong 的 `nailong_io`，但吃 npy 不吃文本 block）。
- `env_cfgs.ga20_agility_ball_tip_spin_env_cfg(grasp_file=...)` —— 有则覆盖手/物体 init state，并把 npy 的 size/mass 接进物体 cfg。注意它是 **builder 参数不是 CLI override**，脚本要直接调 builder。
- `scripts/test/render_init.py --grasp-file <npy>` —— 渲染该抓取的训练初始帧。

**新版与新常量差异**（2026-08-20）：关节最大差 ~±19°（拇指 j1/j4 各 `−19.3°`/`−19.2°`，主要让球更扣掌心）；物体位置前移 6mm、上抬 9mm；物体从直立在 `−40°` 手握里变成**相对刚体倾斜 17.8°**（转轴 (−0.47,−0.32,0.82)）。⚠️ 这意味着局部 `+Z` 轴初始不再对齐世界 +Z，绕轴旋转口径要重新确认。已验证 npy 经 env 复位后零随机时物体姿态与文件逐位一致（关节在配置噪声带内）。

## 三、命令速查（统一用 deploy 解释器，不要 `pixi run`）

> ⚠️ `pixi run` 会先触发一次 `updating pypi packages`（慢、有网络依赖且没必要）。
> 一律用：
>
> ```bash
> env -u PYTHONPATH ./.pixi/envs/deploy/bin/python <脚本> <参数>
> ```
>
> 原因：`PYTHONPATH` 里带 ROS 路径会污染 import；deploy 环境的 editable `.pth` 已指到本仓库；若某天 import 跑飞，先检查 `.pixi/envs/<env>/lib/python3.11/site-packages/*.pth`。

**训练阶段 1**（已完成 run = `2026-08-21_10-21-09_BallTipZSlowHora1`，`rate_mode="window"`；它前面那个 `10-16-00_BallTipZSlantWindow` 只跑了几分钟被停、不算数）：

```bash
WANDB_MODE=offline env -u PYTHONPATH ./.pixi/envs/deploy/bin/python \
  scripts/train/train_rsl_rl.py \
  --task gaia20_agility_ball_tip_z_slow_hora \
  agent.run_name=BallTipZSlantWindow   # （首次重跑要起新 run 时改名，避免覆盖）
```

> `WANDB_MODE=offline` 必须带：本机无 wandb key，不带会卡在登录报错终止。

**看进度**：

```bash
ps aux | grep train_rsl_rl          # 训练进程还活着吗
ls -lt logs/rsl_rl/gaia20_agility_ball_tip_z_slow_hora/*/model_*.pt | head
```

**实时查看一个 checkpoint**（有 DISPLAY=:1，MuJoCo viewer，关窗口退出）：

```bash
env -u PYTHONPATH ./.pixi/envs/deploy/bin/python scripts/play/play_rsl_rl.py \
  --task gaia20_agility_ball_tip_z_slow_hora \
  --checkpoint-file logs/rsl_rl/gaia20_agility_ball_tip_z_slow_hora/<run>/model_250.pt
```

**无头渲染 mp4**（可留存/对比）：

```bash
env -u PYTHONPATH ./.pixi/envs/deploy/bin/python scripts/record_video.py \
  --task gaia20_agility_ball_tip_z_slow_hora \
  --checkpoint-file logs/rsl_rl/gaia20_agility_ball_tip_z_slow_hora/<run>/model_250.pt \
  --video-length 5000
```

**渲染训练初始帧**（确认 reset 姿态 / 随机化过对）：

```bash
env -u PYTHONPATH ./.pixi/envs/deploy/bin/python scripts/test/render_init.py \
  --task gaia20_agility_ball_tip_z_slow_hora --num-samples 8
# 输出 cache/<task>_render_init/samples.html
```

**渲染一档新抓取 npy 的初始帧**（同 + `--grasp-file`）：

```bash
env -u PYTHONPATH ./.pixi/envs/deploy/bin/python scripts/test/render_init.py \
  --task gaia20_agility_ball_tip_z_slow_hora \
  --grasp-file cache/agility_ball_initial_state.npy --num-samples 4
```

**量化评估**（判断「旋转是否为真」的第一关，阶段 1 收敛后必跑）：

```bash
TS=src/stella_reorientation/tasks/tip_spin/scripts
env -u PYTHONPATH ./.pixi/envs/deploy/bin/python $TS/measure_spin_axis.py \
  logs/rsl_rl/.../<run>/model_3999.pt --task gaia20_agility_ball_tip_z_slow_hora
env -u PYTHONPATH ./.pixi/envs/deploy/bin/python $TS/evaluate_checkpoint.py \
  logs/rsl_rl/.../<run>/model_3999.pt
```

**真机部署**（2026-08-21 发布后验证过；镜像 nailong HORA 的两步法）：

> ⚠️ **先 home，再真机**。`play` 的 `--no-grasp-home` **必带**：不带的话 env reset 会
> 重新 home 到位姿、把已在手里的球推飞。home 结束**不是张开待球**——`--object ball`
> 的 home 目标就是 `cache/agility_ball_initial_state.npy` 的**抓球位姿**（20 关节包球），
> 所以要么「先放球再 home 合拢」（推荐），要么 home 完毕后把球对准 palm pos ≈
> (−0.037, 0.017, 0.65) 塞入。手里已握球可直接跳过 home。

```bash
PY=.pixi/envs/deploy/bin/python
PORT=/dev/ttyACM0

# 1) home 到球的握姿（--object ball 是新增参数；nailong 默认不变）
$PY deploy/tip_spin/scripts/home_tip_spin.py --port $PORT --object ball

# 2) 真机盲转（20 Hz，0.05 s/步；--duration 600 = 10 min，Ctrl+C 停止并归位松弛）
$PY deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt releases/gaia20_agility_ball_tip_z_slow_hora/policy_seed1.onnx \
  --port $PORT --no-grasp-home --duration 600
```

> 两张卡的差异（写给后来人）：`play_real_tip_spin.py` 已参数化 `--object`
> （默认 auto，从 `--opt` 的 task 前缀自动选球/钉），grasp 构建读
> `cache/agility_ball_initial_state.npy`（与训练同一文件）。`deploy_env_cfg.py`
> 新加了球 HORA 分支，球 release 的 ONNX 能直接构建 deploy cfg。

### 真机手指轨迹记录 + 仿真回放观看（real2sim 回看）

把 `play_real_tip_spin.py` 跑的时候**真手实际动到哪**逐帧录成 npz，再在 MuJoCo
里原样播一遍，回看手指轨迹（不是建模、不是追轨迹，纯可视化）。

```bash
# 1) 真机跑 + 同时录音（默认 --encoder-mode background = 电机实测；别改 command 只录到命令回声）
$PY deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt releases/gaia20_agility_ball_tip_z_slow_hora/policy_seed1.onnx \
  --port $PORT --no-grasp-home --duration 600 \
  --record-traj /tmp/real_traj.npz

# 2) 任意机器回看（--loop 循环播、--speed 倍速；窗口关掉即退）
$PY scripts/tools/replay_real_traj_sim.py --traj /tmp/real_traj.npz --loop
```

> 落盘 npz 的字段：`t`（相对 loop 起点的秒）、`qpos`（`(n,20)`，
> `GAIA20_SIM_JOINT_NAMES_20` 顺序，被动 j4 已填好，回放时只写 16 主动关节、
> `mj_forward` 解被动）、`ctrl_dt`、`encoder_mode`、`joint_names`。

> 两个边界：① 录的是「真」还是「命令」取决于 `--encoder-mode`——默认
> `background` 就是实测真轨迹，改 `command` 只拿到 EMA 平滑后的期望姿态；
> ② 回放**只有手没有球**——tip_spin 真机是 blind spin、无物体跟踪，球无法
> 「原样」复现，脚本只回看手指（要看手+球得另加球模型做背景，属后续增强）。

## 四、阶段 2 接棒（阶段 1 跑完后）

照 nailong HORA 文档的 [Reproduce] 节，只把 task id 换成球的。

1. 阶段 1 收尾确认：`evaluate_checkpoint.py` + `measure_spin_axis.py`，确认「绕轴旋转」而非乱甩（axis coherence / 30 deg 内比例达标才算数）。
2. 阶段 2（HoraStage2Runner 冻结 teacher 蒸馏）:

   ```bash
   CK1=logs/rsl_rl/gaia20_agility_ball_tip_z_slow_hora/2026-08-21_10-21-09_BallTipZSlowHora1/model_1500.pt
   WANDB_MODE=offline env -u PYTHONPATH ./.pixi/envs/deploy/bin/python scripts/train/train_rsl_rl.py \
     --task gaia20_agility_ball_tip_z_slow_hora_s2 \
     agent.algorithm.teacher_checkpoint=$CK1
   ```

   （注册时 `_s2` 的 `teacher_checkpoint` 留空；不填 runner 会拒绝启动。`WANDB_MODE=offline` 别省，本机无 wandb key。）

   > **2026-08-21 已完成**：阶段 2 已用上述 `model_1500.pt` 启动，跑起来了
   > （Run name `BallTipZSlowHora2`，iter 0/1500，ETA ~4h15m）。启动即健康：
   > `latent_mse` 0.34→0.11(3 iter)、EMA 0.24→0.81（越过 0.72 晋升线）、
   > reward 52→245、episode length 39→99。无需 step 段爬档，teacher 接手即转。
3. `check_stage2_freeze.py` 确认阶段 1 权重确实冻结，再对比 `_s2` 是否追平阶段 1。

   ```bash
   env -u PYTHONPATH ./.pixi/envs/deploy/bin/python \
     src/stella_reorientation/tasks/tip_spin/scripts/check_stage2_freeze.py \
     <TEACHER.pt> <STUDENT.pt>
   ```
   > 位置参数（TEACHER 在前、STUDENT 在后），**不是** `--checkpoint/--task`（那套参数会直接 `unrecognized arguments` 崩）。task 从 checkpoint 内部解析。挑 model_100 落盘后再跑，避免抓到半截 checkpoint。

### 阶段 2 收官归档（2026-08-21 晚上，run `2026-08-21_14-17-14_BallTipZSlowHora2`）

**交付档 = `model_650.pt`**（自然停，没跑满 1500——latent_mse 在 ~600 iter 已平在 0.033 平台、所有稳态指标零漂移，后面是纯烧电）。发布在 `releases/gaia20_agility_ball_tip_z_slow_hora/`（seed1 = model_650）。

| 指标 | stage1 teacher (model_1500) | **stage2 交付档 (model_650)** | retention |
|---|---|---|---|
| canonical objective | 0.3473 | **0.3446** | **99.2%** |
| spin rate (rad/s) | 0.933 | **0.927** | 99.4% |
| timeout (hold) | 100.0% | **99.9%** | — |
| ep_len / tilt / tips | 100.0 / 46.1° / 2.44 | **100.0 / 46.1° / 2.44** | 相同 |
| 30° 内 env 比例 | 64% | **61%** | — |
| 轴偏差 vs +Z | 1.5° | **3.0°** | — |
| coherence | 0.404 | **0.397** | — |

`check_stage2_freeze TEACHER=model_1500 STUDENT=model_650` → **PASS（22 frozen / 16 learned）**。
measure 的三组数（63/64%、68/61%、coherence .39-.40）趟间波动 ~±4%（CV 5.6%）：
**结论是「s2 与 teacher 同档」，不能吹「s2 超过 teacher」，也没退化。** 交付口径写这版。

### 顺手修的 bug：`task_resolution.py` 球任务过滤漏掉 HORA 变体

`known_tasks()` 扫球的过滤器原是 `re.compile(r"gaia20_agility_ball_tip_([xyz])$")` —— `$` 锚在轴字母上，`_slow_hora` / `_s2` 变体**根本进不了列表**，
`infer_task` 于是把 s2 checkpoint 解析成基线 `gaia20_agility_ball_tip_z`（240 维 MLP），
`evaluate_checkpoint` / `verify_onnx_parity` 的 strict load 直接 RuntimeError。
已改为与 nailong 对称的 `t.startswith("gaia20_agility_ball_tip_")`。nailong 侧无此洞（它本来就是 startswith）。

## 五、日志怎么读（快速版）

- 迭代块分三层：`Episode_Reward/*`（每个奖励项「每秒平均加权贡献」，谁在赚钱一目了然）、`Episode_Metrics/*`（物理量，`spin_rate_rad_s` 最重要）、`Curriculum/*`（自动调难度）。
- **控制 20 Hz / 模拟 400 Hz**：`PHYSICS_TIMESTEP=0.0025`、`DECIMATION=20`、一集 100 控制步 = 5 s。
- 一个容易看错的口径：`Episode_Metrics/total_revolutions` 是**锯齿平均值**（≈终点值的一半）；`Curriculum/spin_stats/mean_revolutions` 才是「每集实际转了几圈」（≈ 前者 ×2）。
- 晋升判定看 `Curriculum/spin_speed/`：run 的 env.yaml 里 `promote_ratio=0.72`，每升一档 +0.1，cooldown 2000 calls ≈ 50 迭代，最终目标 1.0。
- 好信号：`cage_drop` 趋近 0、`survival` 打满、`fingertip_contact_count ≥ 2`。
- **最大的问题通常是倾斜**：`spin_rate_rad_s / spin_rate_abs` 的比值 = cos(tilt)，直接看 `object_tilt_deg`。

## 六、新对话开始，按这个顺序回忆

1. 读本文件 + `git log --oneline -8`;
2. `git status` 看未提交（pose_editor.py / render_init.py / **task_resolution.py 的 bug fix** / **releases/ 新目录**）;
3. `ps aux | grep train_rsl_rl` —— 训练进程全停了（阶段 1 + 2 都收官，无活跃训练）;
4. **球 HORA 已完成**：阶段2 `_s2` 交付档 = `2026-08-21_14-17-14_BallTipZSlowHora2/model_650.pt`（自然停 650/1500），freeze PASS，canonical objective retention 99.2%、30°内 61%、coherence 0.397;
5. **已发布**：`releases/gaia20_agility_ball_tip_z_slow_hora/`（policy_seed1.pt/.onnx + config.json + stage1_teacher_seed1.pt，并跑过 verify_onnx_parity）;
6. 若还要补 seed2/3：镜像 nailong `_HORA_KWARGS` 重训两阶段，新 checkpoint 直接并进同一 release 目录（seed 后缀区分）;
7. 未提交的 bug fix：`task_resolution.py` 球过滤从轴锚定 regex 改 `startswith`（否则 s2 被 parse 成基线）——**下次 commit 时务必带上**。

## 七、已知事实备忘（防止重复劳动）

- 腕角：current randomized span ±10°（nominal −40°），还没有像 nailong 那样扫过球专属安全腕角 span —— 留给以后的测量。
- 球握姿经 `pose_editor --object agility_ball --mass-kg 0.05 --size-scale 1.0` 调出，验收两次全过（`validate_tip_spin_grasp.py` / `check_grasp.py`）。
- **阶段 1 切 `rate_mode="window"`（2026-08-21）**：旧 `20-46-01_BallTipZSlant`（step 模式）跑满 4000 iter 课程卡 0.3 档未升满、绕轴旋转弱（30° 内 ~10%）→ 判定摇晃钻进逐帧奖励。window 只改 `_BALL_HORA_EXTRA_KWARGS`，nailong 保持 step。
- **阶段 1 收官数据（2026-08-21，run `2026-08-21_10-21-09_BallTipZSlowHora1`）**：课程满档 1.0，期末 EMA 0.93，`measure_spin_axis model_1450`：30° 内 **63%**（400→650→1100→1450：43→47→59→63%）、平均轴偏差 **1.1°**、coherence 0.39。用户目视：**球有少量掌窝参与，可接受，不加硬禁**（`object_held ~0.4/2.0`、`pad_contact ~1.0/3.0` 为常驻读数）。阶段 2 已在用其 `model_1500.pt` 蒸馏。
- **阶段 2 收官数据（2026-08-21 晚上，run `2026-08-21_14-17-14_BallTipZSlowHora2`）**：交付档 model_650（650/1500 自然停）。蒸馏收敛轨迹：latent_mse 0.34→0.11→0.042(iter~400)→**0.033 平台(iter~600 平)**、EMA 满档 0.92-0.93、reward ~249。freeze PASS（22/16）。canonical objective 0.3446（teacher 0.3473 → **99.2% retention**）、30°内 61%（同 seed 趟间 teacher 64%/s2 61%，±4% 波动）、轴偏差 3.0°、coherence 0.397。**发布在 `releases/gaia20_agility_ball_tip_z_slow_hora/`（seed1）**。
- 阶段 1 早期观察（step 时代）：约 iter 194 时 spin 0.503 rad/s @ 目标 0.6、EMA 0.83（已过 0.72 门槛但处于 cooldown 暂未升档）、tilt ≈ 40°、cage_drop 0.3%。约 8 分钟 / 50 迭代（4096 / 单 4090）。

## 八、通用训练链路（任意自转物体，8 步）+ nailong 参考链

> **本节是主线，前面几节是球的历史记录。** 8.0–8.9 是注册表派生的通用链路（任意
> 自转物体），**8.10 是 nailong** —— 它独立注册、不走派生，但实机和训练命令都在那；
> 8.11 是坑清单。球只是注册表里的一个物体：在
> `src/stella_reorientation/assets/objects/inhand_object/spin_object.py` 的
> `SPIN_OBJECTS` 里加一条 `SpinObjectSpec`，下面 8 步**全部自动派生** —— task id、
> run 名、`cache/<name>_initial_state.npy`、碰撞 geom 名、cap 采集器的 `--object`
> 候选，训练脚本一行都不用改。`--object` 的合法取值就是 `SPIN_OBJECTS` 的键。
>
> 全篇统一（原因见 §三 开头，`pixi run` 会先触发一次 `updating pypi packages`）：
>
> ```bash
> PY="env -u PYTHONPATH ./.pixi/envs/deploy/bin/python"
> PORT=/dev/ttyACM0
> ```

### 8.0 在册物体（`--object` 取值 → 自动派生的一切）

| `--object` | 阶段 1 / 阶段 2 task id | 自转轴（帧 + 方向） | 中心抓取 npy | 抓取池 |
|---|---|---|---|---|
| `agility_ball` | `gaia20_agility_ball_tip_z_slow_hora` / `_s2` | **palm +X** | `cache/agility_ball_initial_state.npy` ✅ | ❌ 没有 |
| `cube` | `gaia20_cube_tip_z_slow_hora` / `_s2` | object +Z | `cache/cube_initial_state.npy` ✅ | ❌ 没有 |
| `cylinder` | `gaia20_cylinder_tip_z_slow_hora` / `_s2` | object +Z | `cache/cylinder_initial_state.npy` ✅ | ✅ `cylinder_grasps_n50000.npy` |
| `dodecahedron` | `gaia20_dodecahedron_tip_z_slow_hora` / `_s2` | object +Z | `cache/dodecahedron_initial_state.npy` ✅ | ❌ 没有 |
| `strawberry` | `gaia20_strawberry_tip_z_slow_hora` / `_s2` | object **−Z** | `cache/strawberry_initial_state.npy` ✅ | ✅ `strawberry_grasps_n50000.npy` |
| `nailong` | `gaia20_nailong_tip_z_slow_hora` / `_s2` ⚠️ 见下 | object +Z | — 走 v4 常量 | ❌ |
| `ball_4cm` | —（**不在**两阶段链） | — | ❌ 不存在 | ❌ |

三个要点：

1. **轴系权威在 `spin_hora_config.HORA_AXIS_BY_OBJECT`**（`{axis_frame, spin_axis}`），
   `__init__.py` 的注册循环读它。改那里 = 改该物体"绕什么轴转"，训练脚本不用动。
   球是 `palm +X`（球体 body 轴在滚动下无意义），其余物体是 `object ±Z`（体轴明确）。
2. **nailong 不在上表的派生机制里**：它没有 `hora_run_name`（`SPIN_OBJECTS` 里留空），
   HORA 链是在 `__init__.py` 里**另外手写注册**的（守着已发布契约）。所以
   `train_hora_two_stage.sh --object nailong` 会报未知物体 —— 它的训练是手动两次
   `train_rsl_rl.py`，实机命令也不带 `--object`。全在 **§8.10**。
   `ball_4cm` 则是真的没有链，只有抓取采集器。
3. 抓取池那列「有」= `cache/<name>_grasps_n<N>.npy` 存在**且文件名能被认出来**，
   见 §8.4 的命名坑。

### 8.1 看物体网格（调新物体时先看）

手 + 物体放在一起，MuJoCo viewer 里转着看，确认尺寸/朝向/贴手位置对不对。

```bash
$PY scripts/tools/view_hand_object.py /tmp/agility_ball_ver3.stl \
  --target-size 0.05      # 期望的**最长边**尺寸（米），工具自己算 scale
```

| 参数 | 说明 |
|---|---|
| `<stl>`（位置参数） | 要看的 STL 路径 |
| `--target-size M` | 把最长边缩放到 M 米（与 `--scale` 互斥） |
| `--scale F` | 直接给缩放系数（mm→m 是 0.001；与 `--target-size` 互斥） |
| `--place beside\|above` | 物体放手边还是手上方（默认 beside） |
| `--pos X Y Z` | 显式指定物体位置（米），覆盖 `--place` |
| `--no-recenter` | 保留 STL 原始原点，不按 bbox 居中 |
| `--no-axes` | 不画物体的 RGB=XYZ 坐标轴 |
| `--gravity` | 开重力（**没有地板**，开了会掉出视野） |
| `--info` | 只打印网格报告（面数/extents/最长轴）和缩放表，不开窗口 |

> ⚠️ **本机跑不起来，缺依赖**：`view_hand_object.py` 顶层就 `import fast_simplification`
> （第 36 行），而 deploy 环境**没装**这个包 → 直接 `ModuleNotFoundError`。它只在面数
> 超过 `_VIEW_FACE_CAP = 60_000` 时用来抽稀给 viewer 看（**不碰你磁盘上的资产**）。
> 两条路：
>
> ```bash
> # 路 A：塞一个最小 stub（面数 <6 万时根本不会被调用；≥6 万时是"假抽稀"——
> #       直接截断三角形列表，只能看个大概形状，不能当几何结论）
> mkdir -p /tmp/fs_stub && cat > /tmp/fs_stub/fast_simplification.py <<'EOF'
> def simplify(verts, faces, reduction):
>     keep = max(1, int(len(faces) * (1.0 - reduction)))
>     return verts, faces[:keep]
> EOF
> PYTHONPATH=/tmp/fs_stub $PY scripts/tools/view_hand_object.py <stl> --info
> ```
>
> ```bash
> # 路 B：正经装上（pixi 环境里没有 pip，要走 pixi 加依赖，不是 pip install）
> ```

### 8.2 标定抓取位姿 `pose_editor.py`

交互捏握姿，按 **`C`** 把当前初始状态存成 `cache/<object>_initial_state.npy` ——
**训练读的就是这一份 npy**，没有代码改动。

```bash
$PY scripts/tools/pose_editor.py --object cube \
  --from-npy cache/cube_initial_state.npy \
  --y-angle-deg -40            # 手腕俯仰（绕世界 Y，度），绝对值覆盖、物体刚性跟随
```
### 采集
 env -u PYTHONPATH ./.pixi/envs/deploy/bin/python scripts/gen_grasp_pose_reach.py   --num-envs 8192 --target-count 20000

### 调试抓取
./.pixi/envs/deploy/bin/python scripts/tools/pose_editor.py   --hand gaiapro --object hammer --mass-kg 0.1   --from-npy cache/hammer_initial_state_gaiapro.npy --y-angle-deg -90
| 参数 | 说明 |
|---|---|
| `--object NAME` | 物体名（`calibrate_grasp._OBJECT_FACTORIES`：`agility_ball` `ball_4cm` `cube` `cube_reorient` `cylinder` `dodecahedron` `nailong` `strawberry`） |
| `--hand gaia20\|gaiapro` | 哪只手（gaia20 = 20 关节，gaiapro = 21 关节）。**必须与存 npy 时一致** —— 关节数写在文件布局里，配错会静默错位切分而不报错 |
| `--from-npy PATH` | 从已存的 npy 起手（恢复关节角 + 物体位姿 + 手腕角 + size + mass）。优先级高于 `--from-v3/--from-v4/--from-seed` |
| `--y-angle-deg D` | 手腕俯仰（度），**绝对**覆盖 + 物体刚性跟随。默认取载入位姿自己的值 |
| `--mass-kg M` | 物体质量。默认取注册表里该物体的训练目标值（nailong 30 g / cube 120 g / 十二面体·圆柱·草莓 60 g / 球 50 g） |
| `--size-scale S` | 均匀缩放（1.0 = 授权尺寸）。默认取注册表值（只有草莓是 ~1.213，为了凑 60 mm 肚径）。**质量不跟着变**，要单独给 `--mass-kg` |
| `--yaw-deg` / `--pitch-deg` / `--roll-deg` | 物体自身帧的偏航/俯仰/翻滚覆盖，ZYX 顺序叠加在载入位姿之上 |
| `--spin-axis +Z/-Z/+X/...` | **物体自身帧**里的自转轴（工具里按 `X` 可实时切）；红箭头指的就是它 |
| `--save-to PATH` | `C` 键写到哪，默认 `<repo>/cache/<object>_initial_state.npy` |
| `--from-v4` / `--from-v3` / `--from-seed` | 从 nailong 的种子抓持起手（**gaiapro 手不支持**，会 `NotImplementedError`） |

键位：`空格` 切 EDIT/SIM（EDIT 时物体无碰撞、位置钉住，只捏手；SIM 放开碰撞+重力，看
是否真握得住）、`R` 复位回冻结态、`I/K/J/L/U/O` 只挪物体位置、`P` 打印全部关节角 +
物体位姿 + 每指腹/指背接触摘要、`C` 存 npy。

> `P` 打印的 **TASK SETUP 块**是原样可贴的（`OBJECT_SIZE_SCALE` / `GRASP_JOINT_POS` /
> `OBJECT_INIT_POS` / `OBJECT_INIT_ROT` / `SPIN_AXIS_LOCAL` / `HAND_Y_DEG`）——
> §8.3 的 `check_grasp --pose-file` 吃的就是它。

### 8.3 抓取验收 `check_grasp.py`（推荐，但可选）

被动 hold：不动手指，看物体能不能在手里待住 10 s；再逐个松开一根手指，看其余手指
能否独立兜住（这是"5 指都真参与"的证据）。

```bash
$PY src/stella_reorientation/tasks/tip_spin/scripts/check_grasp.py \
  --object cube \
  --pose-file /tmp/cube_pose.py \
  --mass-kg 0.120 \
  --friction-scale 1.0 \
  --hold-seconds 10
```


| 参数 | 说明 |
|---|---|
| `--object NAME` | **只选物体几何**，不选种子（与 pose_editor 的 `--object` 不是一回事） |
| `--pose-file PATH` | pose_editor 按 `P` 打印的 TASK SETUP 块，原样存成文件即可（解析器接受打印出的赋值语句原文） |
| `--grasp v2\|v3\|v4` | 用 nailong 的三个种子抓持（`v3`/`v4` 是 2.15× 龙的五指控，**别用在其它物体上**） |
| `--mass-kg M` | ⚠️ **默认 0.030，会无条件覆盖物体 cfg 自己的默认值** —— 不传就是在标 30 g 的假物体 |
| `--friction-scale F` | 三个摩擦分量（滑动/扭转/滚动）**一起**乘，找临界点用这个 |
| `--friction F` | 只动滑动项，扭转仍留 0.10 → 自相矛盾的接触模型（脚本 `--help` 原文就警告了） |
| `--y-angle-deg D` | 把抓持扛到另一个腕角（物体相对手的位姿不变，但掌系里重力方向变了） |
| `--size-scale S` / `--coupling equality\|tendon` | 同训练侧口径 |
| `--hold-seconds S` | 每根手指的 hold 时长判据（默认 10 s） |
| `--retract M` | 抬升/回撤量（默认 0.25） |

> ⚠️ `--grasp` 和 `--pose-file` **必须给一个**：两个都不给会走到
> `_seed_from_file(None)` 然后 `AttributeError` 崩掉。

### 8.4 采集抓取池 `gen_grasp.py`（可选，给了更稳）

每个 env 采样一个候选抓持（关节抖动 + 物体姿态/位置扰动），settle 后必须扛住 3 s
hold 才被收进池子。训练侧 `SPIN_USE_GRASP_CACHE = True` 时，每集 reset 从池里随机抽
一行 —— 比单条中心抓取 + 默认 ±0.02 rad 抖动多样性高得多。

```bash
$PY scripts/gen_grasp.py --object cube \
  --num-envs 8192 --target-count 20000 --device cuda:0 --output-dir cache \
  --settle-steps 5 --hold-steps 60 --joint-perturb 0.15 \
  --proximity-threshold 0.13 --min-contact-fingers 2 \
  --fall-height 0.10 --palm-clear-z 0.075 \
  --hand-coupling equality
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--object NAME` | 必填 | `SPIN_OBJECTS` 的键 |
| `--num-envs` | 8192 | 并行 env 数（显存/速度权衡） |
| `--target-count` | 20000 | 收满多少条就停；**同时决定输出文件名里的 N** |
| `--device` / `--output-dir` | `cuda:0` / `cache` | |
| `--settle-steps` | 5 | 给候选"坐实"的控制步数（**别调大**：把 settle 拉长会把 hold 窗口吞掉） |
| `--hold-steps` | 60 | 之后必须扛住的步数（3 s @ 0.05 s/步） |
| `--joint-perturb` | 0.15 | 关节抖动 = 各关节软行程的 15% |
| `--proximity-threshold` | 0.13 | 条件①：**5 个指尖到物体中心**的最大距离（米） |
| `--min-contact-fingers` | 2 | 条件②：至少几个指尖有接触（复用 `tip_object_contact` 接线） |
| `--fall-height` | 0.10 | 条件③：物体中心世界 z 必须高于此值（掉地上就废） |
| `--palm-clear-z` | 0.075 | 条件④：物体中心在**掌系 x**（掌法线）上必须高于此值，同 `SPIN_PALM_CLEAR_Z` |
| `--hand-coupling equality\|tendon` | `equality` | 必须与训练的手模型一致（见下面的坑） |

输出 `cache/<object>_grasps_n<target-count>.npy`，行布局 `16 驱动关节 | quat wxyz | xyz`。

> ⚠️ **命名坑（现在正踩着）**：训练侧的发现逻辑是 glob
> `cache/<name>_grasps_n*.npy`，取文件名里 N 最大的那个
> （`spin_object.grasp_cache_npy`）。所以名字里**不能有夹在中间的东西**：
> `cylinder_grasps_n50000.npy` ✅、`strawberry_grasps_n50000.npy` ✅，而
> `agility_ball_grasps_r0.15_n1000.npy` ❌（多了 `r0.15_`）、
> `cube_grasps_gaiapro_n20000.npy` ❌（且那是 pose_reach 的池，不是 tip_spin 的）。
> 后果是**球和方块现在其实没吃到抓取池**，仍在用单条中心抓取。
>
> ⚠️ **`--hand-coupling` 要对齐训练**：手模型是 `joint_3 → joint_4` 的欠驱动联动
> 开关，换它 = 换整个手模型，checkpoint 不通用。当前 **`SPIN_HAND_COUPLING = "equality"`
> （`spin_hora_config.py`）** —— 自转物体 HORA 链覆盖掉了 `_HORA_KWARGS` 的 `tendon`；
> nailong HORA 链与非-HORA 基线不走这个覆盖，仍是各自的固定值。

### 8.5 训练（一条龙：阶段 1 跑满自动接阶段 2）

```bash
bash scripts/train/train_hora_two_stage.sh --object cube --run CubeTipSlowHora2
```

| 参数 | 说明 |
|---|---|
| `--object NAME` | 必填，`SPIN_CHAIN_OBJECTS` 之一（= 有 `hora_run_name` 的物体）。不给会打印可选列表 |
| `--run NAME` | 可选，本次**阶段 1** 的 run 名（决定落盘目录名）。阶段 2 = 它 + `S2`。缺省 = `spec.hora_run_name + "1"`（如 `CubeTipZSlowHora1`） |

脚本自动做的事（都不用手填）：

- task id 从注册表派生：`gaia20_<object>_tip_z_slow_hora` / `..._s2`；
- **teacher checkpoint 不是手填的** —— 从阶段 1 训练输出里抓 `train_rsl_rl.py` 打印的
  `Logging experiment in directory: <dir>`，取该目录的 `model_<FINAL_ITER>.pt`，
  所以不会误配到旧 run（grep 失败时 fallback 到该 run 目录里 iter 最大的 checkpoint）；
- 轮次读共享常量 `spin_hora_config.SPIN_STAGE1_MAX_ITERATIONS` /
  `SPIN_STAGE2_MAX_ITERATIONS`（**当前都是 1200**，所有自转物体统一），
  且 `FINAL_ITER = STAGE1_ITERS - 1`（runner 的 terminal `model_<N-1>.pt` 约定）；
- `export WANDB_MODE=offline`（本机无 wandb key，不带会卡在登录报错）；
- 阶段 1 退出码非 0 → **不接阶段 2**，直接带码退出。

> 想中途改参数、分两次手动跑（不推荐，容易配错 teacher）：
>
> ```bash
> WANDB_MODE=offline $PY scripts/train/train_rsl_rl.py \
>   --task gaia20_cube_tip_z_slow_hora agent.run_name=CubeTipSlowHora2 \
>   agent.max_iterations=1200
> # 阶段 2 必须显式给 teacher（注册时留空，不给 runner 拒绝启动）
> WANDB_MODE=offline $PY scripts/train/train_rsl_rl.py \
>   --task gaia20_cube_tip_z_slow_hora_s2 agent.run_name=CubeTipSlowHora2S2 \
>   agent.algorithm.teacher_checkpoint=<阶段1目录>/model_1199.pt
> ```
>
> ⚠️ `agent.run_name` **必须起新名**：不写会 materialize 进旧 run 目录（旧档不覆盖，
> 但对照就糊了）。
>
> `scripts/train/train_ball_hora_two_stage.sh` 和 `train_cube_hora_two_stage.sh` 是把
> 物体写死的早期版本，逻辑与通用脚本相同 —— **新物体一律用 `train_hora_two_stage.sh`**。

看进度：

```bash
ps aux | grep train_rsl_rl                                       # 还活着吗
ls -lt logs/rsl_rl/gaia20_cube_tip_z_slow_hora/*/model_*.pt | head
```

### 8.6 看某个 checkpoint（MuJoCo viewer，关窗口退出）

阶段 1：

```bash
$PY scripts/play/play_rsl_rl.py \
  --task gaia20_agility_ball_tip_z_slow_hora \
  --checkpoint-file logs/rsl_rl/gaia20_agility_ball_tip_z_slow_hora/<run>/model_250.pt \
  --num-envs 8
```

阶段 2（**task 必须带 `_s2`**）：

```bash
$PY scripts/play/play_rsl_rl.py \
  --task gaia20_agility_ball_tip_z_slow_hora_s2 \
  --checkpoint-file logs/rsl_rl/gaia20_agility_ball_tip_z_slow_hora_s2/<run>/model_200.pt \
  --num-envs 8
```

| 参数 | 说明 |
|---|---|
| `--task TASK_ID` | 用哪个任务的 env 构建（阶段 2 不给 `_s2` 会按阶段 1 建 actor，strict load 崩） |
| `--checkpoint-file PATH` | `model_*.pt` |
| `--num-envs N` | 并行 env 数（看的时候 8 就够） |

### 8.7 转 ONNX

```bash
$PY src/stella_reorientation/tasks/tip_spin/tooling/hora_onnx_export.py \
  logs/rsl_rl/gaia20_cube_tip_z_slow_hora_s2/<run>/model_1199.pt \
  --filename policy.onnx
```

| 参数 | 说明 |
|---|---|
| `<checkpoint>`（位置参数） | **必须是阶段 2** 的 `model_*.pt`。阶段 1 读 `priv_info`（真值物体位姿 + DR 参数），真机上不存在 —— 正是阶段 2 存在的理由，所以导出器**直接拒绝**阶段 1 |
| `--filename` | 默认 `policy.onnx`，落在 checkpoint 同目录 |

产出两个文件，都在 checkpoint 同目录：

- `policy.onnx`：单输入单输出（`obs (1, T*terms*joints)` → `actions (1, 16)`），
  extrinics 估计器在内部（`obs_normalizer → adapt_tconv → tanh → mlp`），所以部署侧
  与普通 tip-spin 导出**只差一个 `history_len`**；
- `config.json`：**sidecar**，部署侧靠它把真机 env 建成和 checkpoint 一致
  （`ctrl_dt`、`history_len`、`action_scale`、`ema_alpha`、`warmup_time_s`、
  `max_target_delta` + 派生出的 `max_joint_speed_rad_s`、`hand_coupling`、`hora_stage`）。

### 8.8 实机（**先 home，再跑**）

**nailong（最常跑的一组）** —— `--object` 的默认值就是 `nailong`，所以 home 那条
**不用带任何物体参数**；它读的是 **v4 常量抓持**，不是 npy：

```bash
# 1) home 到 nailong 抓取位姿
$PY deploy/tip_spin/scripts/home_tip_spin.py --port /dev/ttyACM0

# 2) 放手、跑自转（已发布的 stage-2 ONNX）
$PY deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt releases/gaia20_nailong_tip_z_slow_hora/policy_seed1.onnx \
  --port /dev/ttyACM0 \
  --no-grasp-home \
  --duration 600
```

**其它在册物体（球 / 方块 / 圆柱 / …）** —— home 改读 `cache/<object>_initial_state.npy`
（与训练同一份），所以必须显式给 `--object`：

```bash
$PY deploy/tip_spin/scripts/home_tip_spin.py --port $PORT --object cube

$PY deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt logs/rsl_rl/gaia20_cube_tip_z_slow_hora_s2/<run>/policy.onnx \
  --port $PORT --no-grasp-home --duration 600 --smooth-level 3
```

已发布、拿来就能跑的 ONNX（不用自己训）：

| 物体 | ONNX | 备注 |
|---|---|---|
| nailong | `releases/gaia20_nailong_tip_z_slow_hora/policy_seed1.onnx` | stage-2 `model_950`/1500 |
| agility_ball | `releases/gaia20_agility_ball_tip_z_slow_hora/policy_seed1.onnx` | ⚠️ 见下 |

> ⚠️ 球那份 release 是 2026-08 导出的**旧配置**（sidecar 里 `tendon` / `0.34` / `0.32`），
> 与当前自转链代码（`equality` / 逐关节限速 / `SPIN_EMA_TAU_PER_JOINT`）不一致。跑是能跑
> （deploy 只吃 sidecar），但它代表的是旧手模型下训出来的策略 —— 要新配置得自己重训重导。

`home_tip_spin.py`：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--object NAME` | **`nailong`** | 哪个物体的抓取位姿（候选 = `SPIN_OBJECTS`）。`nailong` 走 v4 常量，其余走 `cache/<name>_initial_state.npy` |
| `--port` | `/dev/ttyACM0` | Gaia20 串口 |
| `--duration` | 3.0 | 平滑到抓取位姿用几秒 |
| `--use-slcan` / `--no-use-slcan` | 开 | 走 slcan CAN 接口 |

`play_real_tip_spin.py`：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | nailong HORA release | ONNX 路径 |
| `--port` | `/dev/ttyACM0` | |
| `--no-grasp-home` | — | **必带**。不带的话 env reset 会重新 home 到位姿，把已在手里的物体推飞 |
| `--duration` | 无限 | 跑多少秒（600 = 10 min），Ctrl+C 停止并归位松弛 |
| `--smooth-level N` | `-1` | **Gaia20 SDK 固件的位置 LPF 档位**：`-1` 关、`0` 最激进、`3` 是固件默认 |
| `--command-speed F` | 1.0 | SDK 命令速度因子 |
| `--disable-action-ema` / `--no-disable-action-ema` | **开**（= 客户端 EMA 关） | 默认关掉客户端 EMA：真手自己就有滞后，再叠一层是重复计数。想让真机**重新吃训练时那套 per-joint 滞后表**，传 `--no-disable-action-ema` |
| `--encoder-mode` | `background` | `background` = 后台线程缓存的**实测**编码器值（唯一不阻塞 50 ms 控制步的真观测模式）；`command` = 返回上一条命令而非真手状态 |
| `--home-duration` | 3.0 | home 动作时长 |
| `--object` | `auto` | 哪个物体（决定 home 抓取位姿）；`auto` 从 `--ckpt` 路径反查 task id |
| `--show-sim` | — | 开 MuJoCo 被动 viewer 看真手镜像 |
| `--record-traj PATH` | — | 逐帧录真手轨迹到 `.npz`（配合 `scripts/tools/replay_real_traj_sim.py --traj ... --loop` 回看，详见 §三末尾） |

内置安全网：策略吐出 NaN/Inf 动作会**拒绝执行**并安全停机；连续 IO 失败到阈值同样安全
停机（归位到松弛的 cube reorient 位姿，而不是攥着可能已经掉了的物体）。

### 8.9 旋钮表：哪个是 CLI、哪个在配置里

实机调平滑/限速最容易找错地方。**先分清说的是哪条链** —— nailong 与自转物体的 HORA
常量是**两套独立的值**，同一个名字在两边的数字不一样：

| 旋钮 | **nailong 参考链** | **自转物体链**（球/方块/圆柱/十二面体/草莓） |
|---|---|---|
| `max_target_delta` | `0.34`（`HORA_MAX_TARGET_DELTA` ← `SLOW_PROFILES["+Z"]`，标量） | `0.16`（`SPIN_MAX_TARGET_DELTA`）+ **逐关节覆盖**：thumb j1/j2、middle j1 各 5°/步，其余 13 关节 `0.16` rad（≈9.2°）/步 |
| `ema_alpha` | `0.32`（`HORA_EMA_ALPHA` ← `SLOW_EMA_ALPHA`，标量） | `SPIN_EMA_ALPHA`，由 `SPIN_EMA_TAU_PER_JOINT` 的 16 关节 τ 表导出（`α = 1-exp(-dt/τ)`，dt = 50 ms） |
| `hand_coupling` | `tendon`（`HORA_HAND_COUPLING`） | `equality`（`SPIN_HAND_COUPLING` 覆盖） |
| 自转目标速度 | `1.0` rad/s（`HORA_SPIN_SPEED_END`） | `0.5` rad/s（`SPIN_SPIN_SPEED_END`） |
| rate 模式 | `step`（默认，未覆盖） | `window`（`SPIN_RATE_MODE`） |
| 训练轮次 | stage1 `4000` / stage2 `1500`（注册处写死） | `1200` / `1200`（`spin_hora_config` 共享常量） |
| 训练入口 | 手动两次 `train_rsl_rl.py`（见 §8.10，**没有**通用脚本） | `train_hora_two_stage.sh --object <name>` |
| 常量文件 | `tasks/tip_spin/tip_spin_hora_constants.py` | `tasks/tip_spin/config/gaia20_hand/spin_hora_config.py` |

**改哪一类**：

| 旋钮 | 改哪 | 生效方式 |
|---|---|---|
| `--smooth-level` / `--command-speed` | **CLI** | 立刻，改的是真手固件行为 |
| `--disable-action-ema` | **CLI** | 立刻，改的是客户端是否重放训练滞后 |
| `ema_alpha` / `max_target_delta` / `action_scale` / `warmup_time_s` | **checkpoint sidecar**（`config.json`） | 部署时从 ONNX 旁读入，**不是命令行参数** |
| 上表 sim 侧那些常量 | 各自链的常量文件 | 改了要**重训 + 重导**（值烘进 sidecar） |
| `SPIN_HAND_STIFFNESS_SCALE` / `SPIN_HAND_FORCE_SCALE` | `spin_hora_config.py`（当前都是 1.0） | 加载 MJCF 时的**确定性名义缩放**，不是 DR；改了要重训 |

> ⚠️ **`--pos-kp` / `--pos-kd` / `--max-cur-ma` / `--ema-alpha` / `--max-target-delta`
> 不是 `play_real_tip_spin.py` 的参数** —— 仓库里（含兄弟 checkout）根本没有这几个
> flag，`argparse` 会 `unrecognized arguments` 直接退出。`max_target_delta` / `ema_alpha`
> 只能改常量 → 重训 → 重导 ONNX。
>
> **但数值 `0.34` / `0.32` 本身是对的** —— 那是 **nailong** 的实际取值，也正是
> `releases/gaia20_nailong_tip_z_slow_hora/config.json` 里烘着的数。别把它当成自转链的
> 值：自转链现在是 `0.16` + 逐关节表。数值对、位置（CLI vs 配置）错，是最容易混的一种。

### 8.10 nailong 参考链（独立注册，不走注册表派生）

nailong 是最早的 HORA 两阶段链，也是 §8.0 里所有物体照抄的对象。但它**不在**
`SPIN_OBJECTS` 派生循环里 —— 在 `config/gaia20_hand/__init__.py` 里单独手写注册，
`_HORA_KWARGS` 直接内联（`tendon` 耦合、`+Z`、history 30、spin target 1.0 rad/s），
守着已发布的契约不动。

| 项 | 值 |
|---|---|
| task id | `gaia20_nailong_tip_z_slow_hora` / `gaia20_nailong_tip_z_slow_hora_s2` |
| 默认 run 名 | `TipSpinZSlowHora1` / `TipSpinZSlowHora2` ⚠️ stage2 是 `...2`，**不是** `X1S2` 后缀（自转物体的命名规则不同） |
| 注册轮次上限 | stage1 `4000` / stage2 `1500`（这次实际都在**收敛处**停：1250 / 950） |
| 耦合 / 轴 / 目标速度 | `tendon` / `+Z` / 1.0 rad/s |

**训练：手动跑两次**（nailong 没有一龙脚本，`train_hora_two_stage.sh` 也不认它）：

```bash
# 阶段 1（~8.6 h @ 4096 envs、单 4090、7.8 s/迭代）
WANDB_MODE=offline $PY scripts/train/train_rsl_rl.py \
  --task gaia20_nailong_tip_z_slow_hora \
  env.scene.num_envs=4096 agent.max_iterations=4000 \
  agent.logger=tensorboard agent.seed=1

# 阶段 2 蒸馏该 teacher（~3 h）；teacher_checkpoint 必给 —— 注册时留空，不给 runner 拒绝启动
WANDB_MODE=offline $PY scripts/train/train_rsl_rl.py \
  --task gaia20_nailong_tip_z_slow_hora_s2 \
  env.scene.num_envs=4096 agent.max_iterations=1500 \
  agent.logger=tensorboard agent.seed=1 \
  agent.algorithm.teacher_checkpoint=logs/rsl_rl/gaia20_nailong_tip_z_slow_hora/<run>/model_1249.pt
```

**验收 → 导出 → 实机**（顺序别换，freeze 没过就别往下走）：

```bash
CK1=logs/rsl_rl/gaia20_nailong_tip_z_slow_hora/<run>/model_1249.pt
CK2=logs/rsl_rl/gaia20_nailong_tip_z_slow_hora_s2/<run>/model_949.pt

$PY src/stella_reorientation/tasks/tip_spin/scripts/check_stage2_freeze.py $CK1 $CK2   # 蒸馏没跑偏？
$PY src/stella_reorientation/tasks/tip_spin/scripts/measure_spin_axis.py $CK1 --task gaia20_nailong_tip_z_slow_hora
$PY src/stella_reorientation/tasks/tip_spin/scripts/verify_onnx_parity.py $CK2        # ONNX vs torch
$PY src/stella_reorientation/tasks/tip_spin/tooling/hora_onnx_export.py $CK2          # 只导阶段 2

# 实机（见 §8.8）：home 不带 --object，play 用 release
$PY deploy/tip_spin/scripts/home_tip_spin.py --port /dev/ttyACM0
$PY deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt releases/gaia20_nailong_tip_z_slow_hora/policy_seed1.onnx \
  --port /dev/ttyACM0 --no-grasp-home --duration 600
```

发布包 `releases/gaia20_nailong_tip_z_slow_hora/`：`policy_seed1.pt`（stage-2
`model_950`）、`policy_seed1.onnx`、`config.json`、**`stage1_teacher_seed1.pt`**
（一起发是因为阶段 2 只有相对 teacher 才可解读，`check_stage2_freeze.py` 要用）、
`wrist_angle_grid.mp4`。

> 完整设计史、测量协议、以及 nailong 专属的抓取门槛（`check_grasp.py --grasp v4
> --friction-scale 0.8 --coupling tendon`）看 `docs/tasks/gaia20-nailong-tip-hora.md`
> —— 那边「Reproduce」一节与本处等价，只是用 `pixi run python` 写法。

### 8.11 坑清单

1. **`agent.run_name` 不写会 materialize 进旧 run 目录** —— 对照实验就糊了。每次新跑都起新名。
2. **teacher 必须取自本次阶段 1 的 checkpoint** —— 用旧 run 的权重会把旧轴偏置重新引入。
3. **阶段 2 的 `--task` / `--checkpoint` 必须成对** —— 用阶段 1 的 task id 加载 `_s2` 的
   checkpoint，`strict=True` 直接崩（actor 结构不同）。
4. **`check_grasp` 的 `--mass-kg` 默认 30 g** 会覆盖物体自身默认值；**`--friction` 会留
   一个自相矛盾的扭转项**，找临界点一律用 `--friction-scale`。
5. **抓取池文件名必须匹配 `cache/<name>_grasps_n*.npy`**，否则训练侧静默回退到单条中心
   抓取（球和方块现在就是这个状态）。
6. **改了奖励/DR/轴/耦合/手模型 → 必须重训**：训练是 config snapshot，跑着的 run 不会变；
   已导出的 ONNX 更不会变（sidecar 烘死了当时的参数）。
7. **短 run 的对比结论是噪声** —— 先算清假设要多少次迭代才显形，再下结论。
8. **两条链的 run 命名规则不一样**：nailong 是 `TipSpinZSlowHora1` / `TipSpinZSlowHora2`，
   自转物体是 `<HoraRunName>1` / `<HoraRunName>1S2`。抄路径时别串。
9. **发布的 release ≠ 当前代码**。`releases/gaia20_agility_ball_tip_z_slow_hora/` 是
   2026-08 导出的，sidecar 里烘的是**当时**的 `tendon` / `0.34` / `0.32`；自转链代码
   后来换成了 `equality` / `0.16` / per-joint。要拿新配置的 ONNX 必须重训重导，**改不了
   现成的 release**（sidecar 是导出时写死的）。
10. **`home_tip_spin.py` 对 nailong 读的是 v4 常量、对其余物体读 npy** —— 所以换物体时
   忘了带 `--object` 会静默 home 到 nailong 抓持（默认值就是 nailong），不会报错。

## 参考文档

- `docs/tasks/gaia20-nailong-tip-hora.md` —— nailong HORA 设计、测量与发布全史
- `docs/tasks/gaia20-nailong-tip-slow.md` —— `_slow` 变体（球 HORA 继承它的速度/摩擦）
- `docs/tasks/gaia20-nailong-tip-z.md` —— 基线 +Z 任务
- `docs/tasks/gaia20-nailong-tip-z-findings.md` —— 测量协议、CV 5.6% 噪声底