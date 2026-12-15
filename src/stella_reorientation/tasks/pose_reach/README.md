# Pose Reaching Task

The shared task implements full SO(3) in-hand cube pose reaching. Robot-independent observations, actions, rewards, events, terminations, and evaluation tools live in this package; robot bindings only attach assets and robot-specific initial/contact settings.

## Bindings

| Binding | Environment factory | PPO factory | Task ID |
|---|---|---|---|
| GaiaPro (right) | `gaiapro_hand_pose_reach_env_cfg()` | `gaiapro_hand_pose_reach_ppo_runner_cfg()` | `GaiaproHand_PoseReach` |

The low-memory GaiaPro registration is `GaiaproHand_PoseReach_Light`.

The pose_reach chain registers GaiaPro only. Gaia20 / Pantheon15Q assets remain, but
their pose_reach bindings were removed; their tasks still live in `tasks/reorient`.

## Layout

- `pose_reach_env_cfg.py`: shared environment assembly.
- `pose_reach_terms.py`: shared manager term groups.
- `config/<robot>/`: robot binding, initial constants, and PPO configuration.
- `mdp/`: actions, observations, commands, rewards, events, metrics, and terminations.
- `tooling/`: evaluation scene construction and ONNX export internals.
- `scripts/`: user-facing evaluation/export/visualization entry points.
- `tests/`: fast contract and pipeline tests.

Run the fast suite with:

```bash
pytest src/stella_reorientation/tasks/pose_reach/tests -m "not slow"
```
