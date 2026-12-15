# 姿态抵达任务

该任务实现完整 SO(3) 方块手内重定向。机器人无关的观测、动作、奖励、事件、终止条件和测评工具位于本包内；机器人 binding 只负责挂载模型、初始状态和接触参数。

## Binding

| Binding | 环境工厂 | PPO 工厂 | Task ID |
|---|---|---|---|
| GaiaPro（右手） | `gaiapro_hand_pose_reach_env_cfg()` | `gaiapro_hand_pose_reach_ppo_runner_cfg()` | `GaiaproHand_PoseReach` |

GaiaPro 的低显存注册项为 `GaiaproHand_PoseReach_Light`。

pose_reach 链路只注册 GaiaPro。Gaia20 / Pantheon15Q 的资产仍在，但它们的
pose_reach binding 已移除；对应任务仍在 `tasks/reorient` 里。

## 目录

- `pose_reach_env_cfg.py`：共享环境组装。
- `pose_reach_terms.py`：共享 manager term。
- `config/<robot>/`：机器人 binding、初始常量和 PPO 配置。
- `mdp/`：动作、观测、命令、奖励、事件、指标和终止条件。
- `tooling/`：测评场景和 ONNX 导出内部实现。
- `scripts/`：测评、导出和可视化入口。
- `tests/`：快速契约与流水线测试。

```bash
pytest src/stella_reorientation/tasks/pose_reach/tests -m "not slow"
```
