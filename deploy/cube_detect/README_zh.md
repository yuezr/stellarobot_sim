# AprilTag 方块标定与位姿估计

本目录负责 Gaia20 部署链路中的 AprilTag 方块相机系位姿估计。腕部/世界标签
坐标变换和 ZMQ 消息不属于本目录，仍由
`deploy/reorient/scripts/cube_world_observer.py` 统一处理。

## 当前 24 标签链路

当前调试链路使用边长 50 mm、每面 4 个唯一 `tag16h5` 标签的方块，共 24 个
标签。仓库中的标定文件与当前实体硬件对应，其中保存的是每个标签实测的位置和
旋转，而不只是贴纸的理论布局。

| 文件 | 作用 |
|---|---|
| `apriltag_cube_24.yaml` | ID 0 到 23 的权威标定几何 |
| `detect_apriltag_cube_24.py` | 独立 RealSense 标定与相机系位姿查看器 |
| `detect_apriltag_cube_24_apriltag3.py` | 生产用原生 AprilTag3 双通道/颜色评分查看器与运行时辅助函数 |
| `apriltag_cube_24_pose.py` | observer 导入的项目适配和完整性校验接口 |
| `apriltag_cube.yaml` | 为 `calibrated-offsets` 保留的旧六面标定 |
| `detect_apriltag_cube.py` | 旧六面标定/查看工具 |
| `apriltag_cube_pose.py` | 旧六面运行时辅助函数 |

原生 AprilTag3 独立脚本和 observer 共用检测筛选、历史朝向引导的 PnP
refinement、颜色加权候选融合、离群值剔除和位姿 EMA。不要在 observer 中复制
这些实现。

## 安装

在仓库根目录执行：

```bash
pixi install -e deploy
```

下述命令都应使用 deploy 环境，其中包含 RealSense、OpenCV AprilTag、YAML 和
ZMQ 依赖。

## 验证现有标定

连接 RealSense 相机后执行：

```bash
pixi run -e deploy python \
  deploy/cube_detect/detect_apriltag_cube_24_apriltag3.py \
  --calibration-file deploy/cube_detect/apriltag_cube_24.yaml
```

生产用原生 AprilTag3 脚本会显示相机画面和 3D 方块视图，按 `q` 或 Esc 退出。
需要确认：

- 输出的标签族、标签尺寸、方块尺寸和标定路径正确；
- 六个面都处于已标定状态；
- 可见面切换时，渲染位姿连续；
- 接收的标签 ID 与实际可见面一致。

## 新建或替换标定

先使用新路径生成标定；硬件尺寸不同时应填写实测值，单位为米：

```bash
pixi run -e deploy python deploy/cube_detect/detect_apriltag_cube_24.py \
  --calibration-file /tmp/apriltag_cube_24.yaml \
  --family tag16h5 \
  --tag-size 0.020 \
  --cube-size 0.050
```

先让三个互相垂直的面保持可见，等待采样完成，再展示相对角的另外三个面。脚本
会把完成的面测量写入所选 YAML。每个采样窗口内应保持方块静止，并保持文件中
定义的物理 ID 布局。

如果确实要丢弃并重建已有文件中的几何，需要同时传入 `--recalibrate`、
`--tag-size` 和 `--cube-size`。该操作会覆盖已标定的面数据，因此应先验证单独的
新文件，再替换仓库中的标定文件。

## 运行集成 observer

```bash
pixi run -e deploy vision
```

`vision` 选择 `calibrated-24`，当前默认参数如下：

| 参数 | 数值 |
|---|---:|
| 检测器/通道 | 原生 AprilTag3，Gray + HSV-V |
| 最小标签边长 | 10 px |
| 最小 decision margin | 20 |
| 最小 quiet-zone 颜色分数 | 0.05 |
| 颜色权重下限 | 0.2 |
| 位置/朝向 EMA alpha | 0.25 |
| 最大重投影 RMS | 2 px |
| 平移离群阈值 | `0.35 * cube_size_m` |
| 旋转离群阈值 | 25 度 |
| 位姿 ZMQ 端口 | 5555 |
| 调试图像端口 | 5557 |

任意一个已标定标签都能初始化完整位姿，多个一致标签会参与融合。检测丢失或样本
被拒绝时暂停发布，但保留位姿历史供下一帧 PnP refinement 使用。按 `r` 清空方块
位姿历史；按 `w` 还会重采样世界坐标系并重新计算自动 ROI；按 `s` 手动选择并把
`fast_roi` 持久化到 `camera.yaml`。

原四个同 ID 标签的 board-PnP 链路保留为
`pixi run -e deploy vision-4-same-id`，仅用于兼容旧实体标签布局。

## 坐标系与四元数约定

独立求解器把原生 AprilTag3 corners 重排到标定所用的 OpenCV 约定，再用经过检查
的 OpenCV SQPnP 输出 `T_camera_cube`。只有 observer 可以把
它转换到固定腕部标签/训练坐标系并发布。ZMQ 中的朝向字段使用 SciPy 顺序
`x, y, z, w`；`CubeReceiver` 再转换为 MuJoCo/策略使用的 `w, x, y, z`。

不要直接把 `pupil_apriltags.pose_R` 与标定矩阵混用，也不要把
独立工具输出的相机系位姿直接发布给策略。

腕部/世界标签为 `tag16h5-1`，与方块标签 ID 1 重号。observer 会先删除图像中与
世界标签空间重叠的检测，再使用面积比例作为兜底。修改任一实体标签后，需要同步
修改 observer 命令并重新验证排除逻辑。

## 验证

无需相机的回归测试：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pixi run -e deploy python -m pytest \
  deploy/reorient/tests/test_calibrated_apriltag_cube_24_pose.py \
  deploy/reorient/tests/test_calibrated_apriltag_cube_pose.py
```

第一个测试文件覆盖当前 24 标签实现；第二个保护仍保留兼容性的
`calibrated-offsets` 旧链路。关闭插件自动加载可以避免系统 ROS pytest 插件污染
Pixi 环境。

## 常见问题

- `YAML model must be fixed_24_tag_cube`：选择的是旧格式或不完整的标定文件。
- 启动时提示缺少 ID 或面：集成 observer 要求 ID 0 到 23 和六个已标定面完整。
- 独立查看器稳定但 MuJoCo 镜像错误：应检查腕部标签/世界坐标标定，而不是修改
  `T_camera_cube`。
- 标签 1 出现时位姿跳变：检查 96 mm 世界标签是否被误认为较小的方块标签，并
  确认其标签族和 ID 配置。
- ROI 导致标签丢失：按 `w` 重新计算启动 ROI，或按 `s` 手动选择新的持久 ROI。
