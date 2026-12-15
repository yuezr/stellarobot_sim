"""Open-close cycle test with the full reorient task (hand + cube).

The hand alternates between fully open and fully closed every 0.5 s.
When the cube drops (cage_drop termination), the environment auto-resets
and the cycle continues. Watch whether the hand motion pushes the cube.

Usage:
    pixi run python scripts/test/test_hand_open_close_with_cube.py
    pixi run python scripts/test/test_hand_open_close_with_cube.py --viewer viser
    pixi run python scripts/test/test_hand_open_close_with_cube.py --num-envs 4
"""

from __future__ import annotations

import argparse
import os

import stella_reorientation.tasks  # noqa: F401 — trigger task registration
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

TASK_ID = "Gaia20Hand_Reorient"
HALF_CYCLE_STEPS = 10  # env steps per half-cycle (decimation=5, dt=0.01 → step_dt=0.05 → 10 steps = 0.5s)


class OpenClosePolicy:
    """Alternates between max-open and max-close actions."""

    def __init__(self, action_shape: tuple[int, ...], device: str, half_cycle: int = HALF_CYCLE_STEPS):
        self.action_shape = action_shape
        self.device = device
        self.half_cycle = half_cycle
        self._step = 0
        self._closing = True

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        phase = self._step // self.half_cycle
        self._closing = (phase % 2) == 0

        if self._closing:
            action = torch.ones(self.action_shape, device=self.device)
        else:
            action = -torch.ones(self.action_shape, device=self.device)

        self._step += 1
        return action

    def reset(self) -> None:
        self._step = 0
        self._closing = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Hand open-close with cube")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--viewer", choices=["native", "viser", "auto"], default="auto")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.scene.num_envs = args.num_envs

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=None)

    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape  # type: ignore
    policy = OpenClosePolicy(action_shape, device=env.unwrapped.device)

    viewer_choice = args.viewer
    if viewer_choice == "auto":
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        viewer_choice = "native" if has_display else "viser"

    print(f"Task: {TASK_ID}")
    print(f"Envs: {args.num_envs}, Viewer: {viewer_choice}")
    print(f"Action shape: {action_shape}")
    print(f"Half-cycle: {HALF_CYCLE_STEPS} steps = {HALF_CYCLE_STEPS * env.unwrapped.step_dt:.2f}s")
    print("Hand will alternate open/close. Cube resets on drop.")

    if viewer_choice == "native":
        NativeMujocoViewer(env, policy).run()
    else:
        ViserPlayViewer(env, policy).run()

    env.close()


if __name__ == "__main__":
    main()
