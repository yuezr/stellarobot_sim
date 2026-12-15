# 重定向任务

该任务实现完整 SO(3) 方块手内重定向。机器人无关的观测、动作、奖励、事件、终止条件和测评工具位于本包内；机器人 binding 只负责挂载模型、初始状态和接触参数。

## Binding

| Binding | 环境工厂 | PPO 工厂 | Task ID |
|---|---|---|---|
| Gaia20 | `gaia20_hand_reorient_env_cfg()` | `gaia20_hand_reorient_ppo_runner_cfg()` | `Gaia20Hand_Reorient` |
| Pantheon15Q | `pantheon15q_hand_reorient_env_cfg()` | `pantheon15q_hand_reorient_ppo_runner_cfg()` | `Pantheon15QHand_Reorient` |

Gaia20 的低显存注册项为 `Gaia20Hand_Reorient_Light`。

## 目录

- `reorient_env_cfg.py`：共享环境组装。
- `reorient_terms.py`：共享 manager term。
- `config/<robot>/`：机器人 binding、初始常量和 PPO 配置。
- `mdp/`：动作、观测、命令、奖励、事件、指标和终止条件。
- `tooling/`：测评场景和 ONNX 导出内部实现。
- `scripts/`：测评、导出和可视化入口。
- `tests/`：快速契约与流水线测试。

```bash
pytest src/stella_reorientation/tasks/reorient/tests -m "not slow"
```
