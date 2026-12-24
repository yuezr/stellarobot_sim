# stella-reorientation

[English](README.md)

Stellarobot 灵巧手重定向任务的强化学习训练、测评、机器人模型与 sim-to-real 真机部署仓库。当前支持 Gaia20 和 Pantheon15Q，训练框架基于 [mjlab](https://github.com/mujocolab/mjlab)、MuJoCo 与 RSL-RL。

[Gaia20 方块重定向 · 两轮虎口奖励改进、背隙训练和 4999 / 5580 / 6080 仿真对照](docs/gaia20_wear_v2_zh.md)

## 支持的模型

| 灵巧手 | 任务 ID | URDF | MJCF |
|---|---|---|---|
| Gaia20 | `Gaia20Hand_Reorient` | `src/stella_reorientation/assets/robots/gaiahand20_right/urdf/gaiahand20_right.urdf` | `src/stella_reorientation/assets/robots/gaiahand20_right/mjcf/gaiahand20_right.xml` |
| Pantheon15Q | `Pantheon15QHand_Reorient` | `src/stella_reorientation/assets/robots/pantheon15q_hand/urdf/right_pantheon15q.urdf` | `src/stella_reorientation/assets/robots/pantheon15q_hand/mjcf/right_pantheon15q.xml` |

每个模型目录均包含模型引用的 mesh。Gaia20 使用当前质量/惯性参数和新版 CAD 导出的碰撞模型。

## 安装

运行环境要求：glibc 2.35 或更新版本的 Linux x86_64、Python 3.11、训练所需的 NVIDIA GPU，以及 0.66 或更新版本的 [pixi](https://pixi.sh)。

```bash
git clone https://github.com/stellarobot/stella-reorientation
cd stella-reorientation
pixi install
```

真机部署环境会从 PyPI 安装 `handsdk`：

```bash
pixi install -e deploy
```

已有的非 pixi 真机环境也可以直接安装：

```bash
pip install handsdk
```

PyPI 包名为 `handsdk`，Python 导入模块名为 `hand`，不再需要仓库内的 SDK 副本。

## 训练与测评

```bash
# Gaia20
pixi run train --task Gaia20Hand_Reorient --agent.upload-model False

# Pantheon15Q
pixi run train --task Pantheon15QHand_Reorient --agent.upload-model False

# 回放 Gaia20 checkpoint
pixi run play --task Gaia20Hand_Reorient \
  --checkpoint-file logs/rsl_rl/gaia20_reorient/<run>/model_<iteration>.pt \
  --num-envs 8 --viewer native

pixi run list-envs
```

测评和 ONNX 导出工具位于 `src/stella_reorientation/tasks/reorient/scripts/`。

## 真机部署

真机链路使用 RealSense 或 Hikvision 相机追踪方块，以腕部 AprilTag 建立坐标系，通过 ONNX 策略和 `handsdk` 提供的 Gaia20 driver 控制灵巧手。

```bash
pixi run -e deploy home
pixi run -e deploy vision
pixi run -e deploy play-real --ckpt <policy.onnx>
```
### 快速部署gaia20
```bash
pixi run -e deploy vision

pixi run -e deploy play-real   --ckpt logs/rsl_rl/gaia20_reorient/2026-07-25_21-25-07_Reorient/policy.onnx   --driver gaia20   --gaia-port /dev/ttyACM0   --gaia-use-slcan   --gaia-smooth-level -1   --gaia-command-speed 1.0   --gaia-encoder-mode command   --cube-position-calibration start   --cube-position-mode calibrated   --goal-mode auto   --auto-goal-sampler face-aligned   --deploy-action-gain 1.0   --deploy-ema-alpha 0.75   --deploy-warmup-time 0.3   --no-benchmark   --duration 600   --show-sim   --viz-cube-position-mode policy   --viz-goal-offset 0,-0.16,0.04   --no-stuck-recovery
```

`vision` 是使用原生 AprilTag3 和 24 个唯一标签标定数据的 RealSense 链路。
原先使用四个同 ID 标签和 board-PnP 的链路保留为 `vision-4-same-id`。
`play-real --show-sim` 在每次自动目标完成后，会在 MuJoCo viewer 顶部显示
绿色、约 15 px 字高的 `Success`，保持当前目标 3 秒后再切换；时长由
`--success-pause-sec` 控制。

详细说明见 [deploy/reorient/README_zh.md](deploy/reorient/README_zh.md) 和 [docs/sim2real/gaia20_setup_zh.md](docs/sim2real/gaia20_setup_zh.md)。

## 仓库结构

```text
stella-reorientation/
├── src/stella_reorientation/   # 模型、任务配置、MDP 与测评工具
├── src/rl_libs/rsl_rl/         # 内嵌 RSL-RL 后端
├── deploy/reorient/            # Gaia20 sim-to-real 链路
├── scripts/                    # 训练、回放及工具入口
└── docs/                       # 配置与工作流文档
```

## 致谢

Thanks to [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab)，本仓库的重定向训练框架基于该项目演进而来。

同时感谢 mjlab、MuJoCo、mujoco-warp 和 RSL-RL。

## 许可证

Apache 2.0。来源归属见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
