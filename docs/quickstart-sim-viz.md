# Gaia20 V3 Reorient 仿真可视化 — 快速部署指南

在一台新 Linux 机器上从零跑起 Gaia20 V3 转方块的 MuJoCo 可视化。

## 前提条件

| 项目 | 要求 |
|------|------|
| OS | Linux x86_64 (Ubuntu 22.04+ 推荐) |
| GPU | NVIDIA GPU + 驱动 (CUDA 12.x) |
| 显示 | 需要桌面环境或 X11 转发 (native viewer); 无显示器可用 viser (浏览器) |
| 磁盘 | ~15 GB (pixi 环境 ~8 GB + 项目源码 + 权重) |

## 1. 安装 Pixi

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

安装完成后重新加载 shell:

```bash
source ~/.bashrc   # 或 source ~/.zshrc
pixi --version     # 应显示 0.70.x 或更高
```

## 2. 复制项目文件

将整个 `stella-reorientation/` 文件夹复制到目标机器, 确保包含以下关键内容:

```
stella-reorientation/
├── pixi.toml                  # 依赖声明
├── pixi.lock                  # 锁定版本 (保证可复现)
├── pyproject.toml
├── src/                       # 项目源码
│   ├── stella_reorientation/
│   └── rl_libs/rsl_rl/  # RL 库 (本地依赖)
├── scripts/play/              # play 入口
└── logs/rsl_rl/gaia20v3_reorient/
    └── 2026-06-14_00-05-21_AR_R6_10k/
        └── model_9999.pt      # 权重文件 (~11 MB)
```

> **最小拷贝**: 如果只想跑可视化, 不需要拷贝 `.pixi/` 目录 (会自动重建)、
> 其他 `logs/` 下的训练 run、以及 `.git/` 历史。

## 3. 安装依赖

```bash
cd stella-reorientation
pixi install
```

首次安装需要下载 PyTorch + CUDA wheels, 视网速约 5-15 分钟。
`pixi.lock` 确保安装和源机器完全一致的版本。

## 4. 运行可视化

### 方式 A: 原生 MuJoCo 窗口 (需要显示器)

```bash
pixi run play \
  --task Gaia20Hand_Reorient \
  --checkpoint-file logs/rsl_rl/gaia20v3_reorient/2026-06-14_00-05-21_AR_R6_10k/model_9999.pt \
  --num-envs 8 \
  --viewer native
```

### 方式 B: Viser 浏览器查看 (无显示器 / 远程机器)

```bash
pixi run play \
  --task Gaia20Hand_Reorient \
  --checkpoint-file logs/rsl_rl/gaia20v3_reorient/2026-06-14_00-05-21_AR_R6_10k/model_9999.pt \
  --num-envs 8 \
  --viewer viser
```

启动后在浏览器打开终端输出的 URL (默认 `http://localhost:8012`)。

### 常用参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--num-envs N` | 并行环境数量 | play 模式默认 4 |
| `--viewer native/viser` | 查看器类型 | auto |
| `--agent zero` | 零动作 (看初始姿态) | trained |
| `--agent random` | 随机动作 | trained |

### 运行参数说明

- 仿真物理 timestep: 0.01s, decimation: 5 → 策略频率 20 Hz
- Play 模式 episode 超时: 60 秒 (1200 步后自动 reset)
- 按 `Ctrl+C` 手动停止

## 5. 一键脚本

将以下内容保存为 `run_viz.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

TASK="Gaia20Hand_Reorient"
CKPT="logs/rsl_rl/gaia20v3_reorient/2026-06-14_00-05-21_AR_R6_10k/model_9999.pt"
NUM_ENVS="${1:-8}"
VIEWER="${2:-native}"

if [ ! -f "$CKPT" ]; then
  echo "ERROR: checkpoint not found: $CKPT"
  exit 1
fi

exec pixi run play \
  --task "$TASK" \
  --checkpoint-file "$CKPT" \
  --num-envs "$NUM_ENVS" \
  --viewer "$VIEWER"
```

```bash
chmod +x run_viz.sh

# 默认: 8 环境, native 窗口
./run_viz.sh

# 自定义: 4 环境, viser 浏览器
./run_viz.sh 4 viser
```

## 故障排查

| 问题 | 解决 |
|------|------|
| `pixi: command not found` | 重新 `source ~/.bashrc` 或检查 `~/.pixi/bin` 是否在 PATH |
| `GLFW error` / 无法创建窗口 | 没有显示器, 改用 `--viewer viser` |
| `CUDA not available` | 检查 `nvidia-smi`, 确认 CUDA 驱动已安装 |
| `pixi install` 报网络错误 | 检查代理设置; PyTorch wheels 从 `download.pytorch.org` 下载 |
| 画面卡顿 | 减少 `--num-envs` 或检查 GPU 占用 |


  pixi run play \
    --task Pantheon15QHand_Reorient \
    --checkpoint-file logs/rsl_rl/pantheon15q_reorient/2026-06-20_10-55-44_AR_R7_35mm_10k/model_49995.pt \
    --num-envs 8 \
    --viewer native



        "ENABLE_TOOL_SEARCH": "false"