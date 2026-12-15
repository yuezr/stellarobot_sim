# Reorientation Task

The shared task implements full SO(3) in-hand cube reorientation. Robot-independent observations, actions, rewards, events, terminations, and evaluation tools live in this package; robot bindings only attach assets and robot-specific initial/contact settings.

## Bindings

| Binding | Environment factory | PPO factory | Task ID |
|---|---|---|---|
| Gaia20 | `gaia20_hand_reorient_env_cfg()` | `gaia20_hand_reorient_ppo_runner_cfg()` | `Gaia20Hand_Reorient` |
| Pantheon15Q | `pantheon15q_hand_reorient_env_cfg()` | `pantheon15q_hand_reorient_ppo_runner_cfg()` | `Pantheon15QHand_Reorient` |

The low-memory Gaia20 registration is `Gaia20Hand_Reorient_Light`.

## Layout

- `reorient_env_cfg.py`: shared environment assembly.
- `reorient_terms.py`: shared manager term groups.
- `config/<robot>/`: robot binding, initial constants, and PPO configuration.
- `mdp/`: actions, observations, commands, rewards, events, metrics, and terminations.
- `tooling/`: evaluation scene construction and ONNX export internals.
- `scripts/`: user-facing evaluation/export/visualization entry points.
- `tests/`: fast contract and pipeline tests.

Run the fast suite with:

```bash
pytest src/stella_reorientation/tasks/reorient/tests -m "not slow"
```
