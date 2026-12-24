# Gaia Hand 20 转方块接手指南

核对范围为服务器 `/home/cjc/stella-reorientation`，分支 `nailong-hora-new-branch`，HEAD 为 `46a7e57`，包含本地未提交改动。项目从 wuji-mjlab 演进而来，训练使用 mjlab、MuJoCo 和 RSL-RL。本文记录当前工作区及已有模型，现场实际使用的版本需要对照启动命令或模型文件。

## 快速启动 Gaia20 视觉重定向

[查看 12 秒仿真回放](../logs/gaia20_reorient_preview_4999/gaia20_reorient_4999.mp4) · [原始调试画面](../logs/gaia20_reorient_preview_4999/rl-video-step-0.mp4)。前一段调整了相机并隐藏了手部包围盒，两段都来自同一策略的独立仿真。上方悬浮的是目标朝向，手里的是受物理作用的方块。

这些命令沿用本机已安装的 Pixi `deploy` 环境。`--as-is` 避免更新依赖。每开一个新终端，先执行以下三行。

```bash
cd /home/cjc/stella-reorientation
unset PYTHONPATH
RUN=logs/rsl_rl/gaia20_reorient/2026-07-25_21-25-07_Reorient
```

### A. 仿真，不连接硬件

在有图形桌面的终端运行以下命令。用 `Ctrl+C` 结束。

```bash
pixi run --as-is -e deploy play --task Gaia20Hand_Reorient \
  --checkpoint-file "$RUN/model_4999.pt" --num-envs 1 --device cpu --viewer native
```

通过 SSH 登录时，把 `native` 换成 `viser`。在自己电脑上用 SSH 转发终端里打印的端口，例如 `ssh -L 8080:127.0.0.1:8080 cjc@服务器地址`，再打开 `http://127.0.0.1:8080`。本机 Viser 默认监听所有网卡，注意限制访问。看不到桌面、也无法使用网络端口时，可用下面的命令离线录制 240 帧。

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 \
  .pixi/envs/deploy/bin/python scripts/record_video.py \
  --task Gaia20Hand_Reorient --checkpoint-file "$RUN/model_4999.pt" \
  --num-envs 1 --video-length 240 --video-dir "logs/gaia20_preview_$(date +%Y%m%d_%H%M%S)"
```

### B. 验证 ONNX，不连接硬件

```bash
pixi run --as-is -e deploy play-real --ckpt "$RUN/policy.onnx" \
  --driver mock --no-cube-zmq --no-show-sim \
  --goal-mode auto --no-benchmark --duration 5 --no-stuck-recovery
```

应看到 `driver: mock`、`[1, 183]` 和约 20 Hz 的汇总。这里使用固定的方块位姿，成功次数为零也可能正常。不要把 `--no-cube-zmq` 带入实机命令。

### C. 先验证相机和模拟驱动

在接有相机与手的电脑上运行。两进程默认通过本机 ZMQ 5555 端口通信。如果换电脑，需要准备相同的代码、deploy 环境、模型及配套 JSON，并修改上面的项目路径。以下假定 RealSense D435、50 mm 的 24 个唯一标签方块和 96 mm 的 `tag16h5` 基准标签 ID 1，与 [标定文件](../deploy/cube_detect/apriltag_cube_24.yaml) 和 [视觉任务](../pixi.toml) 一致。标签布局不同需要重新核对标定。

终端 A 运行以下命令，保持开启。

```bash
pixi run --as-is -e deploy vision
```

等预览显示 `WORLD FIXED`，并确认终端持续输出 `Tags`、`Pos`、`Quat`。转动方块时，姿态应跟随变化。只有 `WORLD FIXED` 不能证明方块已识别。

终端 B 先执行上面的三行准备命令，再启动带相机的模拟驱动。此时不控制电机。

```bash
pixi run --as-is -e deploy play-real --ckpt "$RUN/policy.onnx" \
  --driver mock --show-sim --goal-mode auto --auto-goal-sampler face-aligned \
  --cube-position-calibration start --cube-position-mode calibrated \
  --no-benchmark --duration 15 --no-stuck-recovery
```

确认虚拟方块和实物朝向同步。若出现 `calibration skipped`、`Cube: NOT DETECTED`、姿态跳变或画面冻结，先排查相机和标签。脚本可能继续使用初始值或最后一次有效位姿。

### D. 真手短测，会使能电机并自动回位

仅在现场有人监护、已确认停机方式并做好防夹和防飞出隔离时执行。先确认手与串口对应关系，例如查看 `ls -l /dev/serial/by-id/`。保持终端 A 运行，等上一步模拟进程结束。按现场流程把手和方块准备到起始抓姿，手指运动区域内无人。启动后将自动回位、标定并执行策略，中间没有等待放置方块的交互提示。

以下示例假设已确认是 `/dev/ttyACM0`，使用仓库默认 SLCAN、默认关节反馈模式和模型配套控制参数，策略循环限时 5 秒。示例未在这台磨损的手上验证。

```bash
pixi run --as-is -e deploy play-real --ckpt "$RUN/policy.onnx" \
  --driver gaia20 --gaia-port /dev/ttyACM0 --gaia-use-slcan \
  --goal-mode auto --auto-goal-sampler face-aligned \
  --cube-position-calibration start --cube-position-mode calibrated \
  --no-benchmark --duration 5 --no-stuck-recovery --show-sim
```

- 保留 `--no-benchmark`，否则默认跑 20 次基准测试。5 秒仅指策略循环，不含启动和退出回位。
- 正常结束或在策略循环按 `Ctrl+C` 时，程序会尝试回位，再关闭电机。关掉显示窗口不能代替停机。方块飞出、视觉失效或动作异常时使用现场急停。
- 默认 `command` 模式回读的是指令值，镜像不能验证背隙。请勿仅凭镜像判断手指已实际到位。`hand_utils.py check` 也会使能电机。

## 1. 先按演示方式选任务

| 怎么辨认 | 视觉重定向 `reorient` | 指尖连续自转 `tip_spin` |
|---|---|---|
| 现场动作 | 相机识别 AprilTag 方块，转到指定朝向，达标后再换目标 | 不需要相机，依靠手指反馈让方块绕自身 +Z 轴持续转 |
| 训练任务 | `Gaia20Hand_Reorient`，低显存版加 `_Light` | `gaia20_cube_tip_z_slow_hora`，第二阶段加 `_s2` |
| 实机入口 | [play_real.py](../deploy/reorient/scripts/play_real.py) 和 [cube_world_observer.py](../deploy/reorient/scripts/cube_world_observer.py) | [play_real_tip_spin.py](../deploy/tip_spin/scripts/play_real_tip_spin.py)，留意它默认选奶龙，需要核对 `--ckpt` |
| 本机 ONNX | 3 帧 × 61 维 → 16 个动作 | 30 帧 × 48 维 → 16 个动作 |
| 当前仿真名义值 | 50 mm，100 g，20 Hz | 54 mm，120 g，20 Hz |
| 要同时看 | 达标率、达标用时、掉块率 | 有方向的转速、掉块前持续时间、掉块率 |

还有单阶段自转基线 `gaia20_cube_tip_z`。下面自转部分针对服务器上找到的 HORA 两阶段模型。手模型有 20 个关节，拇指 4 个主动关节，其余四指各 3 个主动关节。四根非拇指的第 4 关节随第 3 关节联动，所以策略只输出 16 路。

## 2. 找到前任的模型

下面是相对仓库根目录的路径。每个目录先读 `params/env.yaml` 和 `params/agent.yaml`，再看同目录的 `config.json` 和启动参数。前两份是训练时的配置快照，JSON 记录导出时的控制和观测设置。训练或回放用 `.pt`，实机推理用 `.onnx`。保留完整目录，特别是自转脚本会从路径推断任务名。

| 用途 | 运行目录 | 检查点 |
|---|---|---|
| 视觉重定向 | [gaia20_reorient/2026-07-25_21-25-07_Reorient](../logs/rsl_rl/gaia20_reorient/2026-07-25_21-25-07_Reorient/) | `model_4999.pt` 对应 `policy.onnx` |
| 自转第一阶段 | [2026-09-08_17-04-01_CubeTipSlowHora1](../logs/rsl_rl/gaia20_cube_tip_z_slow_hora/2026-09-08_17-04-01_CubeTipSlowHora1/) | `model_1499.pt` 是第二阶段配置指定的教师 |
| 自转第二阶段 | [2026-09-08_20-08-07_CubeTipSlowHora1S2](../logs/rsl_rl/gaia20_cube_tip_z_slow_hora_s2/2026-09-08_20-08-07_CubeTipSlowHora1S2/) | `model_1499.pt` 对应 `policy.onnx` |

在 CPU 上用 16 组固定随机输入比对了两份 ONNX 与各自目录内的 PyTorch 检查点。上表两组对应关系的最大动作绝对误差分别为 `7.2e-7` 和 `1.2e-6`。这能核对权重，无法说明实机成功率。核对现场文件可用 `sha256sum`，本机两份 ONNX 的 SHA-256 前 16 位分别是 `a6b85b64ef8ca237` 和 `fe277712e91965d9`。

## 3. 从入口读到手指

从 [训练入口](../scripts/train/train_rsl_rl.py) 的 `main()` 开始。它用 `--task` 找注册项，由 [task_cfg_utils.py](../src/stella_reorientation/utils/task_cfg_utils.py) 加载环境和算法配置并应用命令行覆盖值，最后交给 runner 训练。省略任务时默认选视觉重定向。[仿真回放](../scripts/play/play_rsl_rl.py) 使用 `play=True`，会关闭多项随机扰动，回放成功不能代替磨损条件下的评测。

### 视觉重定向

1. [任务注册](../src/stella_reorientation/tasks/reorient/config/gaia20_hand/__init__.py) 把任务名、环境和 [PPO 配置](../src/stella_reorientation/tasks/reorient/config/gaia20_hand/rsl_rl/ppo.py) 连起来。标准版默认 8192 个并行环境、5000 次迭代。
2. [env_cfgs.py](../src/stella_reorientation/tasks/reorient/config/gaia20_hand/env_cfgs.py) 选择手、方块尺寸和质量。[gaia20_constants.py](../src/stella_reorientation/tasks/reorient/config/gaia20_hand/gaia20_constants.py) 给出初始手型和方块位姿。[reorient_env_cfg.py](../src/stella_reorientation/tasks/reorient/reorient_env_cfg.py) 组装仿真环境。
3. **优先读 [reorient_terms.py](../src/stella_reorientation/tasks/reorient/reorient_terms.py)**。第 53 行是观测，第 294 行是动作，第 320 行附近开始配置随机化，第 537 行是奖励，第 614 行附近是终止条件。具体计算在 [mdp](../src/stella_reorientation/tasks/reorient/mdp/) 内。看转向目标读 `commands.py`，看抓持和滑动读 `rewards.py`。
4. [实机环境](../deploy/reorient/lib/real_hand_env.py) 把相机与关节数据送进策略。[play_real.py](../deploy/reorient/scripts/play_real.py) 可覆盖动作增益、EMA 平滑系数和预热时间。中英文 README 的示例值不同，要以现场启动参数为准。[control.yaml](../deploy/reorient/config/control.yaml) 主要设置通信端口。

### 指尖连续自转

1. [注册文件](../src/stella_reorientation/tasks/tip_spin/config/gaia20_hand/__init__.py) 第 299 行附近合并公共参数、旋转轴和物体专用参数。[spin_object.py](../src/stella_reorientation/assets/objects/inhand_object/spin_object.py) 注册物体。若只改方块，可优先用方块的 `recipe_overrides` 隔离已有参数。
2. **优先读 [spin_hora_config.py](../src/stella_reorientation/tasks/tip_spin/config/gaia20_hand/spin_hora_config.py)**。这里的逐关节响应时间、单步限幅、奖励、联动方式和训练轮次由多种自转物体共享。[方块环境](../src/stella_reorientation/tasks/tip_spin/config/gaia20_hand/env_cfgs.py) 的 `gaia20_cube_tip_spin_env_cfg()` 读取 [初始抓姿](../cache/cube_initial_state.npy)，其中还保存尺寸倍率和质量。
3. [tip_spin_terms.py](../src/stella_reorientation/tasks/tip_spin/tip_spin_terms.py) 设置观测、动作、扰动、奖励和终止条件。[自转奖励实现](../src/stella_reorientation/tasks/tip_spin/mdp/rewards.py) 里可查转速、晃动、腾空和指腹接触。
4. 第一阶段用 PPO 学习利用仿真真值的策略。第二阶段 [冻结教师](../src/stella_reorientation/rl/hora/runner.py)，[用关节历史估计环境信息](../src/stella_reorientation/rl/hora/algorithm.py)。要改变奖励驱动的抓持行为，需从第一阶段验证，再训练第二阶段。只重跑第二阶段无法让冻结的策略重新学习奖励。
5. [自转实机配置](../deploy/tip_spin/lib/deploy_env_cfg.py) 默认关闭客户端 EMA，保留 `max_target_delta`。实机脚本默认后台读编码器。仿真中的 EMA 用于近似手本身的响应滞后。

### 两套任务共用

| 问题 | 去哪里读 |
|---|---|
| 策略输出怎么变成目标角 | [mdp/actions.py](../src/stella_reorientation/tasks/reorient/mdp/actions.py) 的 `process_actions()`。原始动作限幅，按 `action_scale` 换算为相对初始姿态的偏移，经过关节限制、EMA、可选单步限幅和预热保持 |
| 手指怎么联动、仿真力矩上限在哪 | [gaiahand20_right_cfg.py](../src/stella_reorientation/assets/robots/gaiahand20_right/gaiahand20_right_cfg.py) 选择 [MJCF](../src/stella_reorientation/assets/robots/gaiahand20_right/mjcf/) 的 XML。看 `kp`、`kv`、`forcerange` 以及 `equality` 或 `tendon` |
| 怎么判掉块 | [mdp/cage.py](../src/stella_reorientation/tasks/reorient/mdp/cage.py) 在掌坐标系检查方块是否越出手部包围盒。越界计数增加，回来后逐步衰减，达到 10 触发 `cage_drop`。`cage_escape` 奖励项维护这个计数，直接把权重设为零会影响掉块判定 |
| 策略实际收到了什么关节角 | [hand_driver.py](../deploy/reorient/lib/hand_driver.py) 的 `read_encoders()`。视觉脚本默认 `command` 返回上次下发的目标。`background` 优先返回后台遥测，数据缺失时有回退。非拇指末关节由多项式补全 |

## 4. 背隙变大后，先排查什么

1. **先固定基线。** 记录现场 ONNX、同目录配置、启动命令、手的编号、方块尺寸质量、表面材质和起手姿势。视觉任务另查方块跟踪丢帧与延迟。按相同条件统计掉块率和任务表现，避免把手不动、块不掉算成改进。
2. **找出换向空程。** 对照同一关节正反方向接近同一目标时的指端位置，配合命令、带时间戳的遥测和视频。若编码器在传动间隙上游，电机到位时指端仍可能有偏差。[历史数据](../cache/dump_hand_tracking/) 和 [仿真阶跃工具](../scripts/tools/dump_hand_tracking_sim.py) 可参考响应时间。[实机阶跃工具](../deploy/reorient/tools/dump_hand_tracking.py) 会驱动手，主要测阶跃响应。9 月 4 日那份记录的 16 路均无有效样本。
3. **再做单变量对照。** 先核对实机增益与平滑是否覆盖训练值。在仿真中比较原设置、减小单步目标变化、加强平滑三组，记录指尖接触数、越界频率和动作突变。调小 `action_scale` 会缩小可达范围，也可能妨碍松指换抓。
4. **区分受力晃动和换向空程。** 原版重定向任务含刚度、阻尼、摩擦和编码器偏置等随机化。第 9 节的独立训练任务用同一套机械间隙模拟两种现象。若问题在被动末节，需另外核对联动模型。

## 5. 已核对的复现问题

- **视觉评测入口会报错。** 用旧 ONNX 副本运行 `eval_success_rate.py --no-viewer`，在 [scene_builder.py](../src/stella_reorientation/tasks/reorient/tooling/scene_builder.py) 第 326 行找不到 `robot/right_finger1_joint1`。[eval_core.py](../src/stella_reorientation/tasks/reorient/tooling/eval_core.py) 还按 20 维目标误差和 20 维动作历史拼观测。修复时需一起对齐 20 个关节、16 个动作、183 维输入和方块规格。该故障发生在独立评测工具中。
- **自转历史配置和当前默认值有差异。** 9 月 8 日那次训练两阶段各 1500 轮，当前各 1200 轮。历史第一阶段的 `fingertip_drop / object_held / pad_contact` 权重为 `-30 / 2 / 3`，当前均为 0。旧 JSON 写着 `tendon`，当前环境实际加载 `equality`。但 [HORA 导出器](../src/stella_reorientation/tasks/tip_spin/tooling/hora_onnx_export.py) 第 204 行把 `tendon` 写死，无法仅据 JSON 判定旧训练实际用的 XML。
- **自转一键训练脚本读参有风险。** 单独复现了 [通用脚本](../scripts/train/train_hora_two_stage.sh) 的配置读取步骤，首行是 `[gaiapro]` 日志，末行才是 `1200 1200 CubeTipZSlowHora`。脚本取首行。[方块专用脚本](../scripts/train/train_cube_hora_two_stage.sh) 也直接捕获导入时的标准输出。正式训练前需分离日志和数值，或经 [train_rsl_rl.py](../scripts/train/train_rsl_rl.py) 分阶段指定任务和教师。

## 6. 哪些目录可以先跳过

| 类别 | 目录与用途 |
|---|---|
| 本次保留并优先看 | `src/stella_reorientation/`、`scripts/train/`、`scripts/play/`、对应的 `deploy/`、`logs/rsl_rl/`、`cache/`。自转模型和抓姿文件被 Git 忽略，重新克隆未必有 |
| 暂时不必改 | `src/rl_libs/rsl_rl/` 是算法后端，`.pixi/` 是本机环境。`pixi.toml`、`pixi.lock`、`pyproject.toml` 负责依赖和命令 |
| 其他手型、任务和实验 | `tasks/pose_reach/`、`rl/world_model/`、`gaia16_v2/`、Pantheon15Q、`Dex-Supermimic-main/`、`grasp_synthesis/`、`releases/` 下的奶龙和球模型。注册任务时仍可能导入其他包，先跳过阅读即可 |
| 容易看错的副本与产物 | `data/` 有另一套相似目录，本机 deploy 环境实际导入根目录下的 `src/`。`wandb/`、`.tmp/`、`MUJOCO_LOG.TXT`、`*.bundle` 主要供追溯或排错。以上分类仅用于阅读导航 |

只想查看本机任务名，可以在仓库根目录执行以下只读命令。它不启动训练或连接实机。

```bash
env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" .pixi/envs/deploy/bin/python -B scripts/list_envs.py \
  | grep -E 'Gaia20Hand_Reorient|gaia20_cube_tip_z'
```

## 7. 装上 12.14 视觉标签底座，单独评估掌根晃动

[查看装配预览](images/gaia20_tag_mount.png)。原手的 `right_base_link.STL` 是手腕外壳，外接底座使用独立的 [STL 副本](../src/stella_reorientation/assets/robots/gaiahand20_right/mount/visual_tag_base_1214.stl)。源 STEP 保留在下载目录供机械设计核对。运行仿真无需访问下载目录。

在服务器桌面打开一个环境，加载 7 月 25 日的 `model_4999.pt`。

```bash
cd /home/cjc/stella-reorientation
env -u PYTHONPATH .pixi/envs/deploy/bin/python scripts/play/eval_gaia20_reorient.py \
  --device cuda:0 --viewer native --num-envs 1 --mount-gap-deg 2
```

需要浏览器显示时改为 `--viewer viser`。去掉 `--viewer native` 后改用批量评测。下面的命令让三组都保持相同的安装位姿、物理步长和手指状态。

```bash
cd /home/cjc/stella-reorientation
env -u PYTHONPATH .pixi/envs/deploy/bin/python scripts/play/eval_gaia20_reorient.py \
  --device cuda:0 --num-envs 2048 --seed 41 --mount-gap-deg off 0 2
```

| 参数 | 含义 |
|---|---|
| `--mount-gap-deg off` | 无底座的对照。与同批其他组使用相同的手掌初始角度和 1 ms 物理步长 |
| `--mount-gap-deg 0` | 安装刚性底座，无新增关节 |
| `--mount-gap-deg 2` | 安装底座，掌根绕局部 X、Y 两轴各有 ±1° 的软限位。轴心在 20 × 60 mm 螺孔矩形中心 |
| `--mount-stiffness 90 --mount-damping 0.25` | 默认试验值，单位分别为 N·m/rad 和 N·m·s/rad。可把刚度设为 0，观察重力使连接靠向一侧限位的情况 |
| `--mount-pose level` | 默认底座平放，手掌绕 Y 轴 −105°，保持方块相对手掌的初始中心位置。所有组关闭整体随机俯仰 |
| `--mount-pose play` | 所有组恢复原 play 的手掌高度、俯仰随机化和方块位置。此模式下底座随整手悬空倾斜，可用于与先前 1 ms 对照复核 |
| `--backlash-deg 4` | 在上述命令末尾追加，可同时开启五指前两轴的被动间隙，拇指到小指的全宽依次为 4°、4°、3°、2°、1°。底座组默认手指间隙为 0 |

[底座装配代码](../src/stella_reorientation/assets/robots/gaiahand20_right/tag_mount.py) 让底座固定，连接处受手指动作、重力和方块接触力影响，带回正刚度和阻尼。该模型只近似两轴转动，未包含轴向松动、滑移、扭转和底座与方块的碰撞。底座的 STL 只参与显示，避免整体凸包挤占手掌空间。参数尚未实测。视觉标签参考系固定在底座上，沿用原模型零偏转的标定。真实标签贴装位置、朝向和视觉延迟仍需在部署电脑核对。

[评测配置](../src/stella_reorientation/tasks/reorient/tooling/gaia20_backlash.py) 保留旧模型的 20 个关节观测、16 路动作和 20 Hz 策略频率。原训练和常规 play 入口保持不变。[评测脚本](../scripts/play/eval_gaia20_reorient.py) 将结果写到 `logs/gaia20_mount/时间戳/`，其中 `summary.csv` 对每组给出 60 秒统计，JSON 保留 12、14、30、50、60 秒的累计结果与每个环境的记录。

- 成功率统计首回合至少达到一次目标的环境比例，掉块率包含达到目标后又掉块的环境。查看 `success_without_drop_pct` 可同时要求至少一次成功和全程未掉块。
- `control_tick_mount` 每 50 ms 采样一次。峰值包含开局，均值、角速度均方根和贴近限位比例从第 1 秒后统计，只计首回合存活样本。接近限位指绝对偏角达到单边上限的 95%。这些采样无法捕获控制帧间的所有尖峰。

## 8. 单独评估拇指与食指之间的飞出风险

`Gaia20Hand_Reorient_ThumbIndex` 在原版 Gaia20 方块重定向任务上增加两项奖励。原任务 `Gaia20Hand_Reorient` 和轻量版保持原有奖励。新任务单独设置训练记录名 `Reorient_ThumbIndex`，不改变策略输入、动作、目标采样或掉块判定。机械背隙和底座仍由评测脚本的参数控制。此任务本身没有开启训练时的背隙随机化。

| 奖励项 | 试验权重 | 触发条件 |
|---|---:|---|
| `thumb_index_outward_speed` | −3 | 方块位于虎口对应范围且向外速度超过 0.10 m/s。在出口内侧 60 mm 内逐渐增强，速度项在 0.40 m/s 饱和 |
| `thumb_index_support_loss` | −6 | 方块中心距出口小于 30 mm 且仍向外运动。无支撑时最大，只有一处支撑时减半，两处及以上为零 |

[计算代码](../src/stella_reorientation/tasks/reorient/mdp/rewards.py) 用右手拇指和食指各自的第二关节到指尖的线段近似虎口边界，以手掌局部 +Y 为向外方向。先扣除手掌平移及角速度在方块中心引起的速度。方块随整手运动、相对静止或向内回收时，两项惩罚都为零。横向范围使用 50 mm 方块的半边长做过渡。两个原始惩罚都在 0 到 1 之间，再由奖励管理器应用权重和时间步长。

支撑估计复用手掌、近端指节、远端指节与方块的接触信号。手掌算一处，每根手指最多算一处。接触数量只近似支撑情况，尚未考虑力的方向、接触强度或方块棱角朝向。[配置文件](../src/stella_reorientation/tasks/reorient/config/gaia20_hand/env_cfgs.py) 中的权重及上述阈值均为初值，需通过多种子对照验证。

在已安装环境、保留原检查点的服务器工作目录运行以下命令。新克隆的源码快照不含训练权重，使用其他位置的模型时请传入 `--checkpoint-file`。

```bash
cd /home/cjc/stella-reorientation
env -u PYTHONPATH .pixi/envs/deploy/bin/python scripts/play/eval_gaia20_reorient.py \
  --task Gaia20Hand_Reorient_ThumbIndex --viewer native --device cuda:0 \
  --num-envs 1 --mount-gap-deg 2 --backlash-deg 4
```

该命令只回放旧策略，可从启动时的奖励列表确认两项已注册。旧策略的权重固定，回放中新计算的惩罚不会改变其动作。需要使用新奖励训练或微调后，再对比掉块率、虎口飞出比例及每回合达标次数。

## 9. 带机械背隙的 GPU 微调

### 第一轮改进 · 4999 到 5580

针对方块从拇指与食指之间飞出的现象，第一轮沿用第 8 节的两项负奖励。速度项（−3）让策略在接近虎口时减少快速外推，支撑项（−6）让策略在方块向外移动时尽量保持两处独立支撑。训练任务为 `Gaia20Hand_Reorient_Backlash`。`Gaia20Hand_Reorient_ThumbIndex` 可用于单独检查两项奖励。

12 月 16 日的水平底座磨损仿真中，每个模型运行 2,048 个首回合，种子 41，时长 60 秒。手指根部总间隙从拇指到小指依次为 4°、4°、3°、2°、1°，底座两轴均为 2°。

| 检查点 | 至少达标一次 | 达标且未掉 | 掉块 | 达标总次数 |
|---|---:|---:|---:|---:|
| 4999 | 83.69% | 82.47% | 100（4.88%） | 8,185 |
| 5580 | 91.16% | 89.94% | 93（4.54%） | 14,638 |

这轮同时引入虎口奖励和背隙训练，无法单独估计每种改动的贡献。达标后再掉块的回合同时计入达标和掉块。掉块率差的近似 95% 区间为 −1.08 至 +0.39 个百分点，尚不能判定掉块率降低。总掉块数也无法区分飞出方向。

### 背隙建模与训练设置

`Gaia20Hand_Reorient_Backlash` 在第 8 节基础上给五指各自的根部两轴加同轴被动关节。指节角度由电机轴角度和被动角度相加得到。方块可以在间隙内推动指节，电机反向时也可以先走过间隙，再带动指节。没有额外叠加 `target` 指令空程。手掌可相对底座绕两轴偏转，标签参考系固定在底座。保留原训练姿态随机化、183 维策略输入、389 维价值网络输入、16 维动作和 20 Hz 控制频率。物理步长为 1 ms。

每次重置独立抽取该环境的磨损程度，约 15% 的回合将被动关节上下限都设为零。求解器允许小幅限位误差，严格的原版对照请用原任务。其余回合用同一随机比例缩放五指总间隙上限，依次为 6°、6°、4.5°、3° 和 1.5°。底座总间隙独立抽取 0～2°。这些都是试验范围，单侧限位为总间隙的一半。原生回放固定使用手指最大 4°、底座 2°。

旧模型的 TensorBoard 记录显示，8,192 个环境训练 5,000 轮约需 5 小时 20 分。带背隙任务在这台机器用 8,192 个环境试跑时每轮约 32 秒。以下示例从原模型开始第一阶段微调。完整的 5580 实验也包含从 5000 检查点恢复的阶段，见下文。使用新优化器加载旧策略和价值网络，避免覆盖微调学习率。已有任务运行时请勿重复执行。

```bash
cd /home/cjc/stella-reorientation
unset PYTHONPATH
.pixi/envs/default/bin/python scripts/train/train_rsl_rl.py \
  --task Gaia20Hand_Reorient_Backlash --gpu-ids '[0]' --require-gpu \
  --fresh-optimizer --background env.scene.num_envs=8192 \
  agent.max_iterations=580 agent.save_interval=500 agent.run_name=Gaia20_Backlash_8k \
  agent.logger=tensorboard agent.upload_model=false agent.resume=true \
  agent.load_run=2026-07-25_21-25-07_Reorient agent.load_checkpoint=model_4999.pt \
  agent.algorithm.learning_rate=0.00001 agent.seed=42
```

ONNX 导出时从 `sim.mujoco.timestep` 读取物理步长，并兼容旧版 `sim.timestep`。背隙任务每 50 个 1 ms 物理步执行一次策略，导出的 `ctrl_dt` 应为 0.05 秒。

背隙训练每到 500 的整数倍保存一次，最后一轮另外保存。恢复同一训练时用 `--resume-next` 替换 `--fresh-optimizer`，指定已保存的训练目录和检查点，并按剩余轮数设置 `agent.max_iterations`。例如从 `model_5000.pt` 接着训练 580 轮，包含第 5,001 至 5,580 轮，保存 `model_5500.pt` 和 `model_5580.pt`。如需重启仍在运行的同一后台任务，可配合 `--restart-log` 指定它的日志文件。该操作会中断对应的旧进程，尚未保存的进度会丢失。

终端打印后台 PID 和日志路径。通过 `tail -f` 查看该日志。`[backlash]` 行给出首次重置后的零间隙数量和各部位的总间隙最大值。`Episode_Metrics/thumb_index_play_deg` 和 `Episode_Metrics/mount_tilt_deg` 是平均绝对偏角，单位为度。训练回合包含探索噪声与扰动，评测请按第 8 节指定同一套物理参数、相同种子和不同的 `--checkpoint-file`，去掉 `--viewer native` 后运行批量对照。
