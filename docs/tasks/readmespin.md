# readmespin — 命令速查（tip_spin 自转 + pose_reach）


## 0. 统一约定

```bash
# 全篇统一：仓库根目录下执行
PY="env -u PYTHONPATH ./.pixi/envs/deploy/bin/python"
PORT=/dev/ttyACM0
export WANDB_MODE=offline        # 本机无 wandb key，不带会卡在登录报错终止
```

> ⚠️ **不要用 `pixi run`** —— 它会先触发一次 `updating pypi packages`（慢、依赖网络、
> 没必要）。一律 `env -u PYTHONPATH ./.pixi/envs/deploy/bin/python`。
>
> `env -u PYTHONPATH` 的原因：环境里的 `PYTHONPATH` 带 ROS 路径会污染 import；deploy 环境的
> editable `.pth` 已指向本仓库。若某天 import 跑飞，先查
> `.pixi/envs/<env>/lib/python3.11/site-packages/*.pth`。

### task id 一览

| 链路 | 阶段 1 | 阶段 2 |
|---|---|---|
| 自转·球 | `gaia20_agility_ball_tip_z_slow_hora` | `…_s2` |
| 自转·方块 | `gaia20_cube_tip_z_slow_hora` | `…_s2` |
| 自转·圆柱 | `gaia20_cylinder_tip_z_slow_hora` | `…_s2` |
| 自转·十二面体 | `gaia20_dodecahedron_tip_z_slow_hora` | `…_s2` |
| 自转·草莓 | `gaia20_strawberry_tip_z_slow_hora` | `…_s2` |
| **nailong**（独立注册） | `gaia20_nailong_tip_z_slow_hora` | `…_s2` |
| pose_reach | `GaiaproHand_PoseReach` | —（单阶段） |

其它已注册基线（非 HORA）：`gaia20_nailong_tip_z` / `_tip_y` / `_tip_y_slow` /
`_tip_z_slow` / `_tip_y_hora` 等。列全部：`$PY scripts/list_envs.py`。

日志落盘：`logs/rsl_rl/<task_id>/<时间戳>_<run_name>/model_<iter>.pt`。

---

## A. 自转链路（tip_spin，任意自转物体）

> 在 `assets/objects/inhand_object/spin_object.py` 的 `SPIN_OBJECTS` 加一条
> `SpinObjectSpec`，A.1–A.9 全部自动派生（task id、run 名、`cache/<name>_initial_state.npy`、
> 碰撞 geom 名）。`--object` 的合法取值 = `SPIN_OBJECTS` 的键。

### 其他物体：交叉体、灯泡、苹果、鸭子
### A.0 在册物体

| `--object` | 自转轴（帧 + 方向） | 中心抓取 npy | 抓取池 |
|---|---|---|---|
| `agility_ball` | **palm +X** | `cache/agility_ball_initial_state.npy` ✅ | ❌（文件名不匹配，见 §D-5） |
| `cube` | object +Z | `cache/cube_initial_state.npy` ✅ | ❌（同上） |
| `cylinder` | object +Z | `cache/cylinder_initial_state.npy` ✅ | ✅ `cylinder_grasps_n50000.npy` |
| `dodecahedron` | object +Z | `cache/dodecahedron_initial_state.npy` ✅ | ❌ |
| `strawberry` | object **−Z** | `cache/strawberry_initial_state.npy` ✅ | ✅ `strawberry_grasps_n50000.npy` |
| `nailong` | object +Z | — 走 v4 常量 | ❌ |
| `ball_4cm` | —（无 HORA 链） | ❌ 不存在 | ❌ |

轴系权威：`spin_hora_config.HORA_AXIS_BY_OBJECT`。球是 `palm +X`（球体 body 轴在滚动下
无意义），其余 `object ±Z`。

### A.1 看物体网格（调新物体先看）

```bash
$PY scripts/tools/view_hand_object.py xxx.stl 
```

| 参数 | 说明 |
|---|---|
| `<stl>`（位置参数） | 要看的 STL 路径 |
| `--target-size M` | 把最长边缩放到 M 米（与 `--scale` 互斥） |
| `--scale F` | 直接给缩放系数（mm→m 是 0.001） |
| `--place beside\|above` | 物体放手边还是手上方（默认 beside） |
| `--pos X Y Z` | 显式物体位置（米），覆盖 `--place` |
| `--no-recenter` | 保留 STL 原始原点，不按 bbox 居中 |
| `--no-axes` | 不画物体的 RGB=XYZ 坐标轴 |
| `--gravity` | 开重力（**没有地板**，开了会掉出视野） |
| `--info` | 只打印网格报告（面数/extents/最长轴）+ 缩放表，不开窗口 |

> ⚠️ **本机跑不起来**：脚本顶层 `import fast_simplification`（第 36 行），deploy 环境**没装**。
> 它只在面数 > `_VIEW_FACE_CAP = 60_000` 时用于抽稀给 viewer 看（**不碰磁盘资产**）。
> 面数小于 6 万时塞个 stub 即可：
>
> ```bash
> mkdir -p /tmp/fs_stub && cat > /tmp/fs_stub/fast_simplification.py <<'EOF'
> def simplify(verts, faces, reduction):
>     keep = max(1, int(len(faces) * (1.0 - reduction)))
>     return verts, faces[:keep]
> EOF
> PYTHONPATH=/tmp/fs_stub $PY scripts/tools/view_hand_object.py <stl> --info
> ```
>
> 面数 ≥ 6 万时这是**假抽稀**（直接截断三角形列表），只能看大致形状，不能当几何结论。

### A.2 标定抓取位姿 `pose_editor.py`

交互捏握姿，按 **`C`** 存成 `cache/<object>_initial_state.npy` —— **训练读的就是这一份**。

```bash
$PY scripts/tools/pose_editor.py --object cube \
  --from-npy cache/cube_initial_state.npy \
  --y-angle-deg -75
```

| 参数 | 说明 |
|---|---|
| `--object NAME` | `agility_ball` `ball_4cm` `cube` `cube_reorient` `cylinder` `dodecahedron` `nailong` `strawberry` |
| `--hand gaia20\|gaiapro` | 哪只手（20 / 21 关节）。**必须与存 npy 时一致** —— 关节数写在文件布局里，配错静默错位切分、不报错 |
| `--from-npy PATH` | 从已存 npy 起手（关节角 + 物体位姿 + 腕角 + size + mass）。优先级高于 `--from-v3/--from-v4/--from-seed` |
| `--y-angle-deg D` | 手腕俯仰（度），**绝对**覆盖 + 物体刚性跟随。默认取载入位姿自己的值 |
| `--mass-kg M` | 物体质量。默认取注册表值（nailong 30 g / cube 120 g / 十二面体·圆柱·草莓 60 g / 球 50 g） |
| `--size-scale S` | 均匀缩放（1.0 = 授权尺寸）。默认取注册表值（只有草莓是 ~1.213）。**质量不跟着变**，要单独给 `--mass-kg` |
| `--yaw-deg` / `--pitch-deg` / `--roll-deg` | 物体自身帧的偏航/俯仰/翻滚覆盖，ZYX 叠加在载入位姿之上 |
| `--spin-axis +Z/-Z/+X/…` | **物体自身帧**里的自转轴（工具里按 `X` 实时切）；红箭头指的就是它 |
| `--save-to PATH` | `C` 键写到哪，默认 `<repo>/cache/<object>_initial_state.npy` |
| `--from-v4` / `--from-v3` / `--from-seed` | 从 nailong 种子抓持起手（**gaiapro 手不支持**，`NotImplementedError`） |

键位：`空格` 切 EDIT/SIM（EDIT 物体无碰撞、位置钉住，只捏手；SIM 放开碰撞+重力）、
`R` 复位回冻结态、`I/K/J/L/U/O` 只挪物体位置、`P` 打印全部关节角 + 物体位姿 + 每指腹/指背接触摘要、
`C` 存 npy、`X` 切自转轴。

`P` 打印的 **TASK SETUP 块**原样可贴 —— A.3 的 `--pose-file` 吃的就是它。


### A.4 采集抓取池 `gen_grasp.py`

每 env 采样一个候选抓持（关节抖动 + 物体姿态/位置扰动），settle 后扛住 3 s hold 才入池。
`SPIN_USE_GRASP_CACHE = True` 时每集 reset 从池里随机抽一行。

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
| `--num-envs` | 8192 | 并行 env 数 |
| `--target-count` | 20000 | 收满多少条就停；**同时决定输出文件名里的 N** |
| `--device` / `--output-dir` | `cuda:0` / `cache` | |
| `--settle-steps` | 5 | 候选"坐实"的控制步数（**别调大**：会把 hold 窗口吞掉） |
| `--hold-steps` | 60 | 之后必须扛住的步数（3 s @ 0.05 s/步） |
| `--joint-perturb` | 0.15 | 关节抖动 = 各关节软行程的 15% |
| `--proximity-threshold` | 0.13 | 条件①：5 个指尖到物体中心的最大距离（米） |
| `--min-contact-fingers` | 2 | 条件②：至少几个指尖有接触 |
| `--fall-height` | 0.10 | 条件③：物体中心世界 z 必须高于此值 |
| `--palm-clear-z` | 0.075 | 条件④：物体中心在**掌系 x**（掌法线）上必须高于此值 |
| `--hand-coupling equality\|tendon` | `equality` | 必须与训练的手模型一致 |

输出 `cache/<object>_grasps_n<target-count>.npy`，行布局 `16 驱动关节 | quat wxyz | xyz`。

> ⚠️ **命名坑**：训练侧 glob `cache/<name>_grasps_n*.npy` 取 N 最大者
> （`spin_object.grasp_cache_npy`），名字里**不能有夹在中间的东西**。见 §D-5。

### A.5 训练（一条龙：阶段 1 跑满自动接阶段 2）

```bash
bash scripts/train/train_hora_two_stage.sh --object cube --run CubeTipSlowHora2
```

| 参数 | 说明 |
|---|---|
| `--object NAME` | 必填，`SPIN_CHAIN_OBJECTS` 之一（= 有 `hora_run_name` 的物体）。不给会打印可选列表 |
| `--run NAME` | 可选，**本次阶段 1** 的 run 名（决定落盘目录名）。阶段 2 = 它 + `S2`。缺省 = `spec.hora_run_name + "1"` |

脚本自动做：task id 从注册表派生；**teacher checkpoint 不手填** —— 从阶段 1 输出 grep
`Logging experiment in directory: <dir>` 取 `model_<FINAL_ITER>.pt`（grep 失败 fallback 到
该 run 目录 iter 最大的）；轮次读 `spin_hora_config.SPIN_STAGE{1,2}_MAX_ITERATIONS`（当前都是 1200），
`FINAL_ITER = STAGE1_ITERS - 1`；`WANDB_MODE=offline`；阶段 1 非 0 退出则不接阶段 2。

手动分两次跑（不推荐，容易配错 teacher）：

```bash
WANDB_MODE=offline $PY scripts/train/train_rsl_rl.py \
  --task gaia20_cube_tip_z_slow_hora agent.run_name=CubeTipSlowHora2 \
  agent.max_iterations=1200

WANDB_MODE=offline $PY scripts/train/train_rsl_rl.py \
  --task gaia20_cube_tip_z_slow_hora_s2 agent.run_name=CubeTipSlowHora2S2 \
  agent.algorithm.teacher_checkpoint=<阶段1目录>/model_1199.pt
```

> ⚠️ `agent.run_name` **必须起新名**：不写会 materialize 进旧 run 目录（旧档不覆盖，
> 但对照就糊了）。
>
> `train_ball_hora_two_stage.sh` / `train_cube_hora_two_stage.sh` 是把物体写死的早期版本，
> 逻辑相同 —— **新物体一律用 `train_hora_two_stage.sh`**。

看进度：

```bash
ps aux | grep train_rsl_rl
ls -lt logs/rsl_rl/gaia20_cube_tip_z_slow_hora/*/model_*.pt | head
```

### A.6 看 checkpoint / 录视频 / 渲染 reset 帧

**交互 viewer**（有 `DISPLAY=:1`，关窗口退出）：

```bash
$PY scripts/play/play_rsl_rl.py \
  --task gaia20_agility_ball_tip_z_slow_hora \
  --checkpoint-file logs/rsl_rl/gaia20_agility_ball_tip_z_slow_hora/<run>/model_250.pt \
  --num-envs 8
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--task TASK_ID` | `reorient` | 阶段 2 **必须带 `_s2`**，否则按阶段 1 建 actor，strict load 崩 |
| `--checkpoint-file PATH` | 无 | `model_*.pt` |
| `--num-envs` | 取 cfg | 并行 env 数 |
| `--viewer auto\|native\|viser` | `auto` | |
| `--no-terminations` | 关 | 关掉终止条件，方便一直看 |
| `--video` / `--video-length` / `--video-width/height` | 关 / 200 | ⚠️ 这个入口的视频只有 320×240，**要录像用下面的 `record_video.py`** |

**无头录 mp4**（640×480，固定步数，干净退出）：

```bash
$PY scripts/record_video.py \
  --task gaia20_agility_ball_tip_z_slow_hora \
  --checkpoint-file logs/rsl_rl/gaia20_agility_ball_tip_z_slow_hora/<run>/model_250.pt \
  --video-length 5000
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--task` | `reorient` | |
| `--checkpoint-file` | **必填** | |
| `--num-envs` | 取 cfg | |
| `--video-length` | 1000 | 步数 |
| `--video-dir` | 默认 | 输出目录 |

**渲染训练初始帧**（确认 reset 姿态 / 随机化过对）：

```bash
$PY scripts/test/render_init.py \
  --task gaia20_agility_ball_tip_z_slow_hora --num-samples 8
# 输出 cache/<task>_render_init/samples.html

# 指定一档抓取 npy：
$PY scripts/test/render_init.py \
  --task gaia20_agility_ball_tip_z_slow_hora \
  --grasp-file cache/agility_ball_initial_state.npy --num-samples 4
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--task` | 球的 HORA 任务 | |
| `--num-samples` | 3 | 采几个样本 |
| `--grasp-file PATH` | 无 | 用这份 npy 覆盖任务自带起始抓取（关节角 + 物体位姿；size/mass 只在 task cfg 支持时生效） |
| `--seed` | 42 | 基础 RNG 种子 |
| `--output-dir` | 默认 | 输出目录 |
| `--width` / `--height` | 640 / 480 | |
| `--no-html` | 关 | 不生成 samples.html |
| `--device` | 自动 | |

### A.7 量化评估（判"旋转是否为真"的第一关）

```bash
TS=src/stella_reorientation/tasks/tip_spin/scripts

$PY $TS/measure_spin_axis.py <model_*.pt> --task gaia20_agility_ball_tip_z_slow_hora
$PY $TS/evaluate_checkpoint.py <model_*.pt>
```

阶段 1 收敛后**必跑** `measure_spin_axis`。阶段 2 跑完必须再跑：
`check_stage2_freeze.py <stage1.pt> <stage2.pt>`（蒸馏没跑偏？）。

### A.8 转 ONNX

```bash
$PY src/stella_reorientation/tasks/tip_spin/tooling/hora_onnx_export.py \
  logs/rsl_rl/gaia20_cube_tip_z_slow_hora_s2/<run>/model_1199.pt \
  --filename policy.onnx

$PY src/stella_reorientation/tasks/tip_spin/scripts/verify_onnx_parity.py <model_*.pt>
```

| 参数 | 说明 |
|---|---|
| `<checkpoint>`（位置参数） | **必须是阶段 2** 的 `model_*.pt`。阶段 1 读 `priv_info`（真值物体位姿 + DR 参数），真机上不存在 —— 导出器直接拒绝 |
| `--filename` | 默认 `policy.onnx`，落在 checkpoint 同目录 |

产出两个文件：

- `policy.onnx`：单输入单输出（`obs (1, T*terms*joints)` → `actions (1, 16)`），
  extrinsics 估计器在内部，部署侧与普通 tip-spin 导出**只差一个 `history_len`**；
- `config.json`：**sidecar**，部署侧靠它把真机 env 建成与 checkpoint 一致
  （`ctrl_dt`、`history_len`、`action_scale`、`ema_alpha`、`warmup_time_s`、
  `max_target_delta` + 派生出的 `max_joint_speed_rad_s`、`hand_coupling`、`hora_stage`）。

非 HORA 的 tip_spin 导出：`$PY src/stella_reorientation/tasks/tip_spin/scripts/export_onnx.py <ckpt>`。

### A.9 实机（**先 home，再跑**）

**nailong（`--object` 默认值就是它，home 那条不带任何物体参数；读 v4 常量不是 npy）**：

```bash
$PY deploy/tip_spin/scripts/home_tip_spin.py --port /dev/ttyACM0

$PY deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt releases/gaia20_nailong_tip_z_slow_hora/policy_seed1.onnx \
  --port /dev/ttyACM0 \
  --no-grasp-home \
  --duration 600
```

**其它在册物体（home 读 `cache/<object>_initial_state.npy`，必须显式 `--object`）**：



```bash
$PY deploy/tip_spin/scripts/home_tip_spin.py --port $PORT --object cube

$PY deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt logs/rsl_rl/gaia20_cube_tip_z_slow_hora_s2/<run>/policy.onnx \
  --port $PORT --no-grasp-home --duration 600 --smooth-level 3
```

已发布、拿来就能跑的 ONNX：

| 物体 | ONNX | 备注 |
|---|---|---|
| nailong | `releases/gaia20_nailong_tip_z_slow_hora/policy_seed1.onnx` | stage-2 `model_950`/1500 |
| agility_ball | `releases/gaia20_agility_ball_tip_z_slow_hora/policy_seed1.onnx` | ⚠️ 旧配置，见 §D-9 |

**`home_tip_spin.py`**：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--object NAME` | **`nailong`** | `nailong` 走 v4 常量，其余走 `cache/<name>_initial_state.npy` |
| `--port` | `/dev/ttyACM0` | Gaia20 串口 |
| `--duration` | 3.0 | 平滑到抓取位姿用几秒 |
| `--use-slcan` / `--no-use-slcan` | 开 | 走 slcan CAN 接口 |

**`play_real_tip_spin.py`**：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ckpt` | nailong HORA release | ONNX 路径 |
| `--port` | `/dev/ttyACM0` | |
| `--no-grasp-home` | — | **必带**。不带的话 env reset 会重新 home 到位姿，把已在手里的物体推飞 |
| `--duration` | 无限 | 跑多少秒（600 = 10 min），Ctrl+C 停止并归位松弛 |
| `--smooth-level N` | `-1` | **Gaia20 SDK 固件的位置 LPF 档位**：`-1` 关、`0` 最激进、`3` 是固件默认 |
| `--command-speed F` | 1.0 | SDK 命令速度因子 |
| `--disable-action-ema` / `--no-disable-action-ema` | **开**（= 客户端 EMA 关） | 默认关客户端 EMA：真手自己有滞后，再叠一层是重复计数。想让真机**重新吃训练那套 per-joint 滞后表**，传 `--no-disable-action-ema` |
| `--encoder-mode` | `background` | `background` = 后台线程缓存的**实测**编码器值（唯一不阻塞 50 ms 控制步的真观测模式）；`command` = 返回上一条命令而非真手状态 |
| `--home-duration` | 3.0 | home 动作时长 |
| `--object` | `auto` | 哪个物体（决定 home 抓取位姿）；`auto` 从 `--ckpt` 路径反查 task id |
| `--show-sim` | — | 开 MuJoCo 被动 viewer 看真手镜像 |
| `--record-traj PATH` | — | 逐帧录真手轨迹到 `.npz`（见 A.10） |

内置安全网：策略吐出 NaN/Inf 动作会**拒绝执行**并安全停机；连续 IO 失败到阈值同样安全停机。

### A.10 真机轨迹录制 + 仿真回放（real2sim 回看）

```bash
# 1) 真机跑 + 同时录（默认 --encoder-mode background = 电机实测；别改 command，那只录到命令回声）
$PY deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt releases/gaia20_agility_ball_tip_z_slow_hora/policy_seed1.onnx \
  --port $PORT --no-grasp-home --duration 600 \
  --record-traj /tmp/real_traj.npz

# 2) 任意机器回看（--loop 循环播、--speed 倍速；窗口关掉即退）
$PY scripts/tools/replay_real_traj_sim.py --traj /tmp/real_traj.npz --loop
```

| `replay_real_traj_sim.py` 参数 | 默认 | 说明 |
|---|---|---|
| `--traj PATH` | **必填** | A.10 第 1 步落的 npz |
| `--loop` | 关 | 循环播放 |
| `--speed F` | 1.0 | 倍速 |
| `--coupling equality\|tendon` | 同训练 | 手模型 |
| `--physics-dt` | 0.0025 | 物理步长 |

落盘 npz 字段：`t`（相对 loop 起点的秒）、`qpos`（`(n,20)`，`GAIA20_SIM_JOINT_NAMES_20` 顺序，
被动 j4 已填好；回放时只写 16 主动关节、`mj_forward` 解被动）、`ctrl_dt`、`encoder_mode`、
`joint_names`。

> 回放**只有手没有球** —— tip_spin 真机是 blind spin、无物体跟踪。

### A.11 旋钮表：哪个是 CLI、哪个在配置里

**先分清说的是哪条链** —— nailong 与自转物体的 HORA 常量是**两套独立的值**：

| 旋钮 | **nailong 参考链** | **自转物体链**（球/方块/圆柱/十二面体/草莓） |
|---|---|---|
| `max_target_delta` | `0.34`（`HORA_MAX_TARGET_DELTA` ← `SLOW_PROFILES["+Z"]`，标量） | `0.16`（`SPIN_MAX_TARGET_DELTA`）+ **逐关节覆盖**：thumb j1/j2、middle j1 各 5°/步，其余 13 关节 `0.16` rad（≈9.2°）/步 |
| `ema_alpha` | `0.32`（`HORA_EMA_ALPHA` ← `SLOW_EMA_ALPHA`，标量） | `SPIN_EMA_ALPHA`，由 `SPIN_EMA_TAU_PER_JOINT` 的 16 关节 τ 表导出（`α = 1-exp(-dt/τ)`，dt = 50 ms） |
| `hand_coupling` | `tendon`（`HORA_HAND_COUPLING`） | `equality`（`SPIN_HAND_COUPLING` 覆盖） |
| 自转目标速度 | `1.0` rad/s（`HORA_SPIN_SPEED_END`） | `0.5` rad/s（`SPIN_SPIN_SPEED_END`） |
| rate 模式 | `step`（默认，未覆盖） | `window`（`SPIN_RATE_MODE`） |
| 训练轮次 | stage1 `4000` / stage2 `1500` | `1200` / `1200` |
| 训练入口 | 手动两次 `train_rsl_rl.py`（§B） | `train_hora_two_stage.sh --object <name>` |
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
> 不是 `play_real_tip_spin.py` 的参数** —— 仓库里（含兄弟 checkout）没有这几个 flag，
> `argparse` 会 `unrecognized arguments` 直接退出。`max_target_delta`/`ema_alpha` 只能改
> 常量 → 重训 → 重导 ONNX。
>
> **但数值 `0.34` / `0.32` 本身是对的** —— 那是 **nailong** 的实际取值，也正是
> `releases/gaia20_nailong_tip_z_slow_hora/config.json` 里烘着的数。别把它当自转链的值。
> （`--ema-alpha` / `--action-scale` 确实存在，但只在 **pose_reach 的 eval 脚本**里，见 C.3。）

---

## B. nailong 参考链（独立注册，不走注册表派生）

nailong 是最早的 HORA 两阶段链，也是 §A 所有物体照抄的对象。但它**不在** `SPIN_OBJECTS`
派生循环里 —— 在 `config/gaia20_hand/__init__.py` 里单独手写注册，`_HORA_KWARGS` 直接内联
（`tendon` 耦合、`+Z`、history 30、spin target 1.0 rad/s），守着已发布契约不动。

| 项 | 值 |
|---|---|
| task id | `gaia20_nailong_tip_z_slow_hora` / `…_s2` |
| 默认 run 名 | `TipSpinZSlowHora1` / `TipSpinZSlowHora2` ⚠️ stage2 是 `...2`，**不是** `X1S2` 后缀 |
| 注册轮次上限 | stage1 `4000` / stage2 `1500`（本次实际都在**收敛处**停：1250 / 950） |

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

**抓取门槛 → 验收 → 导出 → 实机**：

```bash
# 花 GPU 时间之前先过抓取门（free fingers ≥ 2 是底线）
$PY src/stella_reorientation/tasks/tip_spin/scripts/check_grasp.py \
  --grasp v4 --friction-scale 0.8 --coupling tendon

CK1=logs/rsl_rl/gaia20_nailong_tip_z_slow_hora/<run>/model_1249.pt
CK2=logs/rsl_rl/gaia20_nailong_tip_z_slow_hora_s2/<run>/model_949.pt

$PY src/stella_reorientation/tasks/tip_spin/scripts/check_stage2_freeze.py $CK1 $CK2  # 蒸馏没跑偏？
$PY src/stella_reorientation/tasks/tip_spin/scripts/measure_spin_axis.py $CK1 \
  --task gaia20_nailong_tip_z_slow_hora
$PY src/stella_reorientation/tasks/tip_spin/scripts/verify_onnx_parity.py $CK2        # ONNX vs torch
$PY src/stella_reorientation/tasks/tip_spin/tooling/hora_onnx_export.py $CK2          # 只导阶段 2

# 实机（同 A.9）
$PY deploy/tip_spin/scripts/home_tip_spin.py --port /dev/ttyACM0
$PY deploy/tip_spin/scripts/play_real_tip_spin.py \
  --ckpt releases/gaia20_nailong_tip_z_slow_hora/policy_seed1.onnx \
  --port /dev/ttyACM0 --no-grasp-home --duration 600
```

发布包 `releases/gaia20_nailong_tip_z_slow_hora/`：`policy_seed1.pt`（stage-2 `model_950`）、
`policy_seed1.onnx`、`config.json`、**`stage1_teacher_seed1.pt`**（一起发是因为阶段 2 只有
相对 teacher 才可解读，`check_stage2_freeze.py` 要用）、`wrist_angle_grid.mp4`。

> 完整设计史与测量协议看 `docs/tasks/gaia20-nailong-tip-hora.md`。

---

## C. pose_reach（`GaiaproHand_PoseReach`）

GaiaPro 手 + 方块（`cube_reorient`）的 in-hand 6D 位姿到达。**单阶段**，无 HORA 蒸馏。

### C.1 采集抓取池

```bash
# 8192 envs / 20000 grasps 在单张 RTX 4090 上约 39 s
$PY scripts/gen_grasp_pose_reach.py --num-envs 8192 --target-count 20000
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--num-envs` | 4096 | |
| `--device` | `cuda:0` | |
| `--target-count` | 20000 | 收满就停；**同时是输出文件名里的 N** |
| `--output-dir` | `cache` | |
| `--settle-steps` | 5 | 候选在其命令下坐实的控制步数 |
| `--hold-steps` | 60 | 之后必须扛住的步数（3 s @ 0.05 s/步） |
| `--joint-perturb` | 0.15 | 关节抖动 = 各关节软半程的比例 |
| `--rot-perturb-deg` | 10.0 | 方块姿态扰动，绕随机轴 ± 度 |
| `--pos-perturb` | 0.005 | 方块位置扰动，每轴 ± 米 |
| `--min-tip-contacts` | 2 | 必须搭在方块上的指尖数 |
| `--tip-contact-frac` | 0.5 | 这些指尖必须在场的时间占比 |
| `--min-palm-frame-x` | 0.06 | 物体中心在掌帧 x（掌面法线，从掌面往外为正）上每步必须达到的最小值，米。2026-09-24 之前这里是手掌承重上限 `--palm-force-max = 0.05 N` |

输出 `cache/cube_grasps_gaiapro_n<target-count>.npy`，行布局 `n + 11`（`n` = 21 关节）。
**`n` 是隐式的** —— 文件里没记是哪只手写的；加载器按 `sim_joint_names` 长度拒绝不匹配的文件。

### C.2 训练

```bash
$PY scripts/train/train_rsl_rl.py \
  --task GaiaproHand_PoseReach \
  agent.logger=wandb        # 或 tensorboard；离线的话 export WANDB_MODE=offline
```

训练自动认 `cache/cube_grasps_gaiapro_n<N>.npy`（取 N 最大者），认到时会打印
`[gaiapro] grasp cache G: <name>`。

> ⚠️ **看第一行日志**。如果打的是 `fallback` 而不是 `[gaiapro] loaded tuned grasp...`，
> 说明手还在 home 位姿上、**根本没有抓取** —— 实测 0 指尖接触、方块 5 s 内沉进掌心 11 mm。
> fallback 是给 CI（`cache/*.npy` 被 gitignore）建任务用的，**不是**让训练从它开始。
> 重新标定用：
>
> ```bash
> $PY scripts/tools/pose_editor.py --hand gaiapro --object cube_reorient
> ```

### C.3 评估成功率

```bash
$PY -m stella_reorientation.tasks.pose_reach.scripts.eval_success_rate \
  <policy.onnx> --num-trials 100
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `<onnx_path>`（位置参数） | — | ONNX 路径（或实验名） |
| `--num-trials` | 100 | 试验次数 |
| `--trial-timeout` | 14.0 | 单次超时（秒） |
| `--success-threshold` | `radians(10)` | 成功角度阈值（rad），POISE Sec. V-A 的 10°，固定 |
| `--pos-success-threshold` | 0.010 | 成功位置阈值（米），POISE 的 10 mm；成功需两半都满足，**必须与训练侧 `InHandPoseReachCommandCfg.pos_success_threshold` 一致** |
| `--success-hold-steps` | 20 | 连续多少步在目标才确认成功（POISE 的 N=20，**必须与训练一致**） |
| `--goal-switch-delay` | 2 | `SUCCESS_WINDOW` 里多少步后换目标（**必须与训练一致**） |
| `--drop-height` | −0.15 | 掉落判定高度（米） |
| `--no-viewer` | 关 | 无头 |
| `--action-scale` | 无 | 覆盖 action scale |
| `--ema-alpha` | 无 | 覆盖 EMA alpha |
| `--cube-edge-m` | 无 | 覆盖方块边长（米，如 0.0405）；不传则回落 `train_config['cube_edge_m']`，再回落场景默认（54 mm） |
| `--json-output PATH` | 无 | 把结构化 `EvalResult` 写成 JSON |

### C.4 导出 ONNX

```bash
$PY -m stella_reorientation.tasks.pose_reach.scripts.export_onnx \
  path/to/model_10000.pt --filename policy.onnx
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `<checkpoint>`（位置参数） | — | `model_*.pt` |
| `--filename` | `policy.onnx` | 输出文件名 |

### C.5 可视化

**dummy-policy viewer**（看模型/碰撞）：

```bash
cd /home/cjc/stella-reorientation

env -u PYTHONPATH ./.pixi/envs/deploy/bin/python scripts/play/play_rsl_rl.py \
  --task GaiaproHand_PoseReach \
  --checkpoint_file logs/rsl_rl/gaiapro_pose_reach/2026-09-24_10-14-05_PoseReach/model_100.pt \
  --num-envs 1 \
  --viewer native
## 查看缓存
./.pixi/envs/deploy/bin/python scripts/tools/view_lightning_pool.py


./.pixi/envs/deploy/bin/python scripts/tools/view_grasp_cache.py


$PY src/stella_reorientation/tasks/pose_reach/scripts/view_task.py GaiaproHand_PoseReach \
  --num-envs 1 --viewer viser
$PY src/stella_reorientation/tasks/pose_reach/scripts/view_task.py GaiaproHand_PoseReach \
  --num-envs 1 --viewer native --play
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `<task_id>`（位置参数） | — | `GaiaproHand_PoseReach` |
| `--agent zero\|random` | `zero` | 用哪种 dummy 策略 |
| `--play` | 关 | 用 play cfg 建 env |
| `--num-envs` | 1 | |
| `--viewer auto\|native\|viser` | `auto` | |
| `--device` | 自动 | |

**四个腕朝向下的掌系坐标轴**：

```bash
$PY src/stella_reorientation/tasks/pose_reach/scripts/visualize_frames_viewer.py \
  --num-envs 4 --viewer auto
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--num-envs` | 4 | env 数 / 腕朝向数（限 1–8） |
| `--viewer auto\|native\|viser` | `auto` | |
| `--device` | 自动 | |

### C.6 BPS 描述子表

```bash
$PY scripts/gen_bps_table.py --check     # 重算并与已提交的表比对（不写盘）
$PY scripts/gen_bps_table.py             # 重新生成
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--check` | 关 | 重算并比对已提交的表，而不是写盘 |
| `--out` | `assets/objects/inhand_object/bps_table_gaiapro_n9.npy` | 输出路径 |

> BPS 目前**没有接进任何运行时观测**。表和测试都在，观测组还没消费 —— Stage-3 的机器。

### C.7 物理常量标定探针

```bash
$PY scripts/probe_grasp_quality.py --settle-s 0.0 --steps <N> --reduce per_geom
$PY scripts/probe_effort_budget.py --steps 60 --settle-s 0.4 --actions 0.0 0.1 0.3 0.6
```

| `probe_grasp_quality.py` | 默认 | 说明 |
|---|---|---|
| `--settle-s` | 0.0 | 采样前先保持默认关节位姿这么久（env 的 `warmup_time_s` 是 0.4；0.0 = 采 reset 瞬间本身） |
| `--steps` | `REFERENCE_STEPS` | 报告多少控制步的 `Q_t`（`Q*` 取前 4 步平均） |
| `--reduce` | `per_geom` | 传感器如何归并接触：`per_geom` / `all` / `top_k:1..6`（`per_geom` 对齐训练传感器的 20-geom primary + `num_slots=1`） |
| `--f-sat` | 几何网格 | 扫哪些 `f_sat` |
| `--json-out` | 无 | 结果写 JSON |

| `probe_effort_budget.py`（POISE Eq. 10 的两个 effort 惩罚权重） | 默认 | 说明 |
|---|---|---|
| `--steps` | 60 | 每种 regime 的控制步数 |
| `--settle-s` | 0.4 | 采样前 warmup（与 env 一致） |
| `--actions` | `0.0 0.1 0.3 0.6` | 要阶跃的恒定 \|action\| 幅值 |
| `--json-out` | 无 | 结果写 JSON |

### C.8 测试

```bash
env -u PYTHONPATH ./.pixi/envs/deploy/bin/python -m pytest \
  src/stella_reorientation/tasks/pose_reach/tests -m "not slow" -q
```

---
