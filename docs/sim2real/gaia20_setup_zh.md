# Gaia20 真机部署准备

## 软件

推荐使用仓库的 deploy 环境：

```bash
pixi install -e deploy
pixi run -e deploy python -c "from hand import create_hand; print('handsdk ready')"
```

已有 Python 环境可直接执行 `pip install handsdk`。仓库不包含 SDK 副本，也不会修改 `sys.path` 搜索本地 SDK。

## 硬件

- Gaia20 右手及其 CAN/SLCAN 连接
- RealSense D435，或配置完成的 Hikvision 相机
- 腕部 AprilTag 世界坐标标记
- 带标签的标定方块

连接设备后先执行：

```bash
pixi run -e deploy python deploy/reorient/scripts/hand_utils.py check
pixi run -e deploy home
```

如 SDK 未自动找到串口，可向 `hand_utils.py` 传入 `--port /dev/ttyACM0`；策略控制入口使用 `play_real.py` 的 `--gaia-port` 参数。

## 视觉与标定

启动 RealSense 观测器：

```bash
pixi run -e deploy vision
```

该任务默认使用 24 个唯一 AprilTag 的标定链路。旧四个同 ID 标签的 board-PnP
链路需要显式运行 `pixi run -e deploy vision-4-same-id`。

确认方块位姿稳定后运行数字孪生对齐检查：

```bash
pixi run -e deploy python deploy/reorient/tools/calib_check.py
```

## 策略部署

```bash
pixi run -e deploy play-real --ckpt <policy.onnx>
```

ONNX 策略必须由 `Gaia20Hand_Reorient` 导出，并与同目录的策略 JSON sidecar 配套使用。首次联调建议增加 `--driver mock`，确认相机、ZMQ、策略维度和 viewer 均正常后再连接真机。
