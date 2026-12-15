# Gaia20 Sim-to-real 真机部署

该模块在 Gaia20 真机上运行重定向 ONNX 策略。相机观测通过 ZMQ 提供方块位姿，关节指令通过 pip 安装的 `handsdk` 下发，MuJoCo 镜像场景复用训练时的观测与动作流水线。

## 安装

```bash
pixi install -e deploy
```

deploy 环境会从 PyPI 安装 `handsdk>=1.0`。包的导入名为 `hand`，不使用仓库内的 `third_party` SDK。

## 运行

分别在三个终端执行：

```bash
pixi run -e deploy home
pixi run -e deploy vision
pixi run -e deploy play-real --ckpt <policy.onnx>
```

旧 Hikvision 相机使用 `vision-mvs`；原 RealSense 四个同 ID 标签的 board-PnP
链路使用 `vision-4-same-id`。只验证软件链路时，可给 `play-real` 增加
`--driver mock`。

### 标定式 AprilTag 方块检测

正常运行命令和可选的 pose 镜像工具为：

```bash
pixi run -e deploy vision
pixi run -e deploy python \
  deploy/reorient/tools/pose_mirror_viewer.py
```

`vision` 使用 `deploy/cube_detect/apriltag_cube_24.yaml` 中 24 个唯一
AprilTag 的标定位置和旋转。任意一个已标定标签都可以给出完整方块位姿；多个
标签同时可见时，会按检测质量加权融合并剔除平移或旋转离群值。YAML 中的
六个面法向量必须与当前项目 `config/cube_tags_face_ids.json` 的
TOP/BOTTOM/FRONT/BACK/LEFT/RIGHT 坐标轴一一对应，否则启动时直接报错。
标定仍由 `deploy/cube_detect/detect_apriltag_cube_24.py` 单独完成。
observer 使用 `detect_apriltag_cube_24_apriltag3.py` 中的原生 AprilTag3
Gray/HSV-V 双通道检测和 quiet-zone 颜色评分，并与独立脚本共享历史朝向 PnP
refinement、颜色加权候选融合和位置/朝向 EMA。`vision` 默认最小标签边长为
10 px、decision margin 为 20、颜色分数为 0.05、颜色权重下限为 0.2、
`filter-alpha=0.25`，最大重投影误差为 2 px。单帧或短时丢失只停止发布，
不会清空 pose 历史。
腕部标签采样、训练对齐坐标变换和 ZMQ 数据格式均保持不变。只有兼容旧四个
同 ID 标签布局时才使用 `vision-4-same-id`。

`play-real` 和 `pose_mirror_viewer.py` 会直接渲染 `CubeReceiver` 已稳定的 pose，
不再叠加第二层 viewer 专用滤波；使用等价位置模式时，两者显示的是同一时刻的
位置和朝向。
使用 `play-real --show-sim` 时，每次自动目标完成持续 hold 后，MuJoCo viewer
顶部中央会显示 `Success`，并保持已完成的旧目标 3 秒；该时长可通过
`--success-pause-sec` 修改。暂停不会阻塞控制循环，结束后才采样并切换下一个
目标。提示使用 MuJoCo 原生文字 HUD，在顶部中央以最大 300% 字号显示
`SUCCESS`。异步 viewer 线程会先同步 scene，再在提示可见期间逐帧提交文字，
提示结束时清除 HUD。仅瞬时进入角度阈值、目标超时或卡住重置均不会触发该提示。

标定方法、文件职责、坐标约定、运行参数和故障排查详见
[`deploy/cube_detect/README_zh.md`](../cube_detect/README_zh.md)。其中
`apriltag_cube_24.yaml` 是当前硬件的实测标定，不是通用理论布局；新生成的文件
应先单独验证，再替换仓库版本。

observer 预览按键为：`q`/Esc 退出，`r` 清空方块位姿历史，`w` 重新采样世界系
并重算自动 ROI，`s` 手动选择并持久化 ROI。位姿流仍发布到 5555 端口；
`vision` 还会在 5557 端口发布调试图像。
终端周期状态会同时显示实测吞吐与相机配置目标，例如
`FPS: 32.6 | Expected FPS: 60`。期望值是请求的相机帧率，不代表检测链路一定能
达到该吞吐。
RealSense RGB 流启动后，后端会在设备支持时设置并校验
`auto_exposure_priority=0`。自动曝光仍保持开启，但不能再通过延长曝光把帧率
降到约 30 FPS；若 60 FPS 下画面偏暗，应增加照明，而不是重新开启曝光优先。

## 仿真—真机关节镜像

先执行不连接硬件的 dry-run，确认 checkpoint、单环境和目标轨迹正常：

```bash
pixi run -e deploy play-hil \
  --task Gaia20Hand_Reorient \
  --checkpoint-file <model.pt> \
  --num-envs 1 \
  --viewer native
```

移除方块并确认真手运动空间无障碍后，显式增加 `--arm`：

```bash
pixi run -e deploy play-hil \
  --task Gaia20Hand_Reorient \
  --checkpoint-file <model.pt> \
  --num-envs 1 \
  --viewer native \
  --arm \
  --gaia-port /dev/ttyACM0 \
  --gaia-use-slcan
```

`play-hil` 始终将硬件源固定为 env 0，并把 viewer 锁定在 1x。所有有限的
处理后目标都会直接镜像，不再检查单步跳变阈值。关闭 viewer 或按 Ctrl-C
后，日志保存到 `logs/hil/gaia20_hil_*.npz`，其中 `target`、`sim_qpos`、
`real_qpos` 均为相同顺序、弧度制的 16 个主动关节。

## 主要模块

| 路径 | 作用 |
|---|---|
| `scripts/cube_world_observer.py` | 相机检测和 ZMQ 方块位姿发布 |
| `../cube_detect/` | 独立方块标定工具、运行时适配层和标定几何 |
| `scripts/play_real.py` | ONNX 控制循环、目标管理与镜像 viewer |
| `scripts/play_hil.py` | 将单个训练仿真环境的关节目标实时镜像到 Gaia20 真手 |
| `lib/hand_driver.py` | Gaia20 `handsdk` driver 与 mock driver |
| `lib/real_hand_env.py` | 与训练流水线一致的真机环境 |
| `tools/calib_check.py` | 相机与数字孪生对齐检查 |
| `config/` | 相机、观测器和控制配置 |

策略应由 `Gaia20Hand_Reorient` 导出，预期观测维度为 183、动作维度为 16。
