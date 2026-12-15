# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Play a ``GaiaproHand_PoseReach_WM`` checkpoint in viser, with the WM's guess.

The policy is the runner's ``Actor``, restored from a ``WorldModelRunner``
checkpoint. The environment is the real simulator -- this is a *playback* of
what the policy does, not an imagination loop, so nothing here depends on the
world model being right. With ``--overlay`` (the default when the checkpoint has
one) a translucent ghost of the whole scene is additionally drawn at the state
the world model predicts, re-anchored on the truth every ``--overlay-horizon``
steps so the ghost shows the model's error at a readable horizon instead of the
sum of every error since the episode began.

Why not ``scripts/play/play_rsl_rl.py``: that path loads the policy through
``load_runner_cls``, i.e. it needs an ``MjlabOnPolicyRunner`` checkpoint and an
``rl_cfg.agent``. The world-model runner writes neither.

Examples:
  env -u PYTHONPATH ./.pixi/envs/deploy/bin/python scripts/play/play_wm.py \\
      --checkpoint logs/wm/gaiapro_pose_reach/<run>/model_200.pt
"""

from __future__ import annotations

import argparse
import os
import traceback

import stella_reorientation.tasks  # noqa: F401 -- registers the tasks
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViserPlayViewer
from stella_reorientation.rl.world_model.networks import Actor, WorldModel
from stella_reorientation.rl.world_model.overlay import WorldModelOverlay
from stella_reorientation.rl.world_model.playback import WorldModelTracker
from stella_reorientation.rl.world_model.training import IMAGINATION_HORIZON

DEFAULT_TASK = "GaiaproHand_PoseReach_WM"


class ActorPolicy:
  """``observation dict -> action``: all the viewer asks of a policy."""

  def __init__(self, actor: Actor):
    self.actor = actor

  @torch.no_grad()
  def __call__(self, observations) -> torch.Tensor:
    return self.actor(observations["policy"])


def _give_reward_terms_a_debug_flag(env) -> None:
  """Stop the viewer from dying while it *builds* its per-reward checkboxes.

  ``ViserPlayViewer._create_reward_debug_vis_gui`` reads
  ``func._debug_vis_enabled`` for every class-based reward term that defines a
  ``debug_vis`` method; mjlab's own terms set that flag in their ``__init__``.
  ``CageEscapePenalty`` defines the method but never the flag, so the viewer
  raises ``AttributeError`` inside ``setup()`` -- before a single frame runs,
  which is why this looks like a playback bug rather than a term bug.

  The flag is set to ``False`` deliberately. That ``debug_vis`` was written for
  the native MuJoCo viewer (it bails out unless its argument has a ``scn``
  attribute, which the viser scene does not), so ticking the box would draw
  nothing at all. False keeps the checkbox honest.

  Fixing it at the source is a one-liner in ``mdp/cage.py`` --
  ``self._debug_vis_enabled = False`` in ``CageEscapePenalty.__init__`` -- which
  would also fix the PPO task's ``--viser`` playback. That file is off limits to
  this port, so the shim lives here.
  """
  for _name, func in env.reward_manager.get_visualizable_terms():
    if not hasattr(func, "_debug_vis_enabled"):
      func._debug_vis_enabled = False


class WorldModelPlayViewer(ViserPlayViewer):
  """The stock viser viewer, with the world model's prediction slipped in."""

  def __init__(self, env, policy, tracker=None, **kwargs):
    super().__init__(env, policy, **kwargs)
    self.tracker = tracker
    self.overlay: WorldModelOverlay | None = None

  def setup(self) -> None:
    # Before ``super()``: the base builds the reward-term GUI inside ``setup``.
    _give_reward_terms_a_debug_flag(self.env.unwrapped)
    super().setup()
    if self.tracker is not None:
      self.overlay = WorldModelOverlay(self._scene, self.tracker)

  def _execute_step(self) -> bool:
    if self.tracker is None:
      return super()._execute_step()
    self.tracker.observe()
    ok = super()._execute_step()
    if not ok:
      return False
    try:
      with torch.no_grad():
        self.tracker.predict()
        # The env auto-resets finished episodes inside ``step``, so a done env's
        # prediction is already describing the episode that just ended.
        done = self.env.unwrapped.reset_buf.nonzero(as_tuple=False).flatten()
        if done.numel():
          self.tracker.resync(done)
    except Exception:
      # A non-finite prediction is a diagnostic, not a crash: keep the rollout
      # usable and let the user look at the screen, as the upstream viewer does.
      self._last_error = traceback.format_exc()
      print(self._last_error, flush=True)
      self.pause()
      return False
    return True

  def _queue_debug_visualizers(self) -> None:
    super()._queue_debug_visualizers()
    if self.overlay is None:
      return
    with self._sim_lock:
      # ``super()`` already clears the scene queues whenever
      # ``debug_visualization_enabled`` is on (its ``update_visualizers`` gate is
      # satisfied by ``ManagerBasedRlEnv``). This clear covers the other state:
      # with the toggle off nothing drains the ghost queue, so without it a
      # frame's stale ghosts would still be sitting there when it is turned
      # back on. Order matters -- the ghost goes in *after* the clear, or it
      # would be cleared along with the arrows.
      self._scene._queued_ghosts.clear()
      self.overlay.update()

  def reset_environment(self) -> None:
    super().reset_environment()
    if self.tracker is not None:
      self.tracker.resync()


def load_policy(path: str, device: str | torch.device):
  """``(actor, world or None, checkpoint)`` from a ``WorldModelRunner`` file."""
  checkpoint = torch.load(path, map_location=device, weights_only=False)
  meta = checkpoint["meta"]
  config = meta["config"]
  actor = Actor(
    meta["obs_dim"], meta["action_dim"], hidden=tuple(config["actor_hidden"])
  ).to(device)
  actor.load_state_dict(checkpoint["actor"])
  actor.eval()
  if "world" not in checkpoint:
    return actor, None, checkpoint
  world = WorldModel(
    meta["dynamics"],
    control_dim=meta["action_dim"],
    contact_dim=meta["contact_dim"],
    hidden=tuple(config["wm_hidden"]),
  ).to(device)
  world.load_state_dict(checkpoint["world"])
  world.eval()
  return actor, world, checkpoint


def _check_matches_env(tracker: WorldModelTracker, checkpoint) -> None:
  """Refuse to overlay a model fitted on a different MDP.

  The context width is the giveaway: it is the domain-randomisation event set,
  so a checkpoint from a task whose DR changed would otherwise fail deep inside
  a matrix multiply with a shape message that says nothing about the cause.
  """
  trained = checkpoint["meta"]["dynamics"]
  if tracker.layout.state.num_joints != trained.state.num_joints:
    raise ValueError(
      f"checkpoint has {trained.state.num_joints} joints, the environment has "
      f"{tracker.layout.state.num_joints}"
    )
  if tracker.layout.context_dim != trained.context_dim:
    raise ValueError(
      f"checkpoint context is {trained.context_dim} wide, the environment's "
      f"domain randomisation gives {tracker.layout.context_dim}; the "
      "checkpoint was fitted on a different event set"
    )


def playback_env_cfg(task: str, num_envs: int, seed: int):
  """The **training** cfg, with only the knobs a viewer cares about changed.

  ``play=True`` is not usable here, and the reason is specific rather than
  stylistic: play mode strips the startup domain randomisation
  (``_PLAY_DISABLED_EVENTS``), and that randomisation *is* the world model's
  startup context. On the play cfg ``probe_context_spec`` raises outright, and if
  it did not, the model would be fed a vector of nominal 1.0s for an environment
  whose physics it has never been trained on -- an overlay of the wrong physics.
  The disturbances stay too, because they are the ``auxiliary`` block the model
  is given every step.

  So: everything that shapes the physics stays as trained. What changes is what
  makes a window watchable -- a handful of envs, no observation noise, and the
  goal drawn in the viewer.

  The episode length is the one setting here that the MDP can see: it moves the
  time-out horizon and, because ``Episode_Reward`` divides by the nominal
  ``max_episode_length_s``, every logged reward. Neither matters for a playback
  -- nothing is trained and no number is compared against a training run -- and
  the reward is only ever shown, never optimised.
  """
  from stella_reorientation.tasks.pose_reach.config.pose_reach_config import (
    PLAY_EPISODE_LENGTH_S,
  )

  cfg = load_env_cfg(task, play=False)
  cfg.scene.num_envs = int(num_envs)
  cfg.episode_length_s = PLAY_EPISODE_LENGTH_S
  cfg.observations["policy"].enable_corruption = False
  cfg.commands["pose_reach_command"].debug_vis = True
  cfg.seed = seed
  return cfg


def main() -> int:
  args = _parse()
  os.environ.setdefault("MUJOCO_GL", "egl")
  configure_torch_backends()
  # A **string**, not ``torch.device``: ``Simulation.__init__`` hands this
  # straight to ``warp.get_device``, whose lookup is a dict keyed on names and
  # which raises ``Invalid device identifier: cuda:0`` for a ``torch.device``
  # (it only special-cases ``wp.Device`` and ``None``). Everything downstream --
  # ``torch.load(map_location=...)``, ``.to(...)`` -- accepts the string too.
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = playback_env_cfg(args.task, args.num_envs, args.seed)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  try:
    actor, world, checkpoint = load_policy(args.checkpoint, device)

    # ``RslRlVecEnvWrapper.__init__`` resets the environment. Do it before the
    # tracker exists: a reset re-samples the startup domain randomisation, so a
    # tracker built first would hold the previous episode's context.
    wrapped = RslRlVecEnvWrapper(env)
    # One step primes the contact sensors -- they have no buffers until their
    # first update (``sensor/contact_sensor.py:139``) and the probes below read
    # their shapes. The second reset leaves a clean episode to look at.
    env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=device))
    env.reset()

    tracker = None
    if world is not None and args.overlay:
      tracker = WorldModelTracker(env, world, horizon=args.overlay_horizon)
      _check_matches_env(tracker, checkpoint)
      print(
        f"[WM] overlay on: horizon={tracker.horizon} steps "
        f"({tracker.horizon * env.step_dt:.2f} s), alpha={args.overlay_alpha}",
        flush=True,
      )
    elif world is None:
      print("[WM] checkpoint has no world model; playing the actor alone.", flush=True)

    viewer = WorldModelPlayViewer(
      wrapped,
      ActorPolicy(actor),
      tracker=tracker,
      frame_rate=args.frame_rate,
    )
    viewer.run()
  finally:
    env.close()
  return 0


def _parse() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--task", default=DEFAULT_TASK)
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--device", default=None, help="default: cuda:0 when present")
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--frame-rate", type=float, default=60.0)
  parser.add_argument(
    "--overlay",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="draw the world model's prediction as a translucent ghost",
  )
  parser.add_argument(
    "--overlay-horizon",
    type=int,
    default=IMAGINATION_HORIZON,
    help="steps between re-anchoring the ghost on the truth",
  )
  parser.add_argument("--overlay-alpha", type=float, default=0.45)
  return parser.parse_args()


if __name__ == "__main__":
  raise SystemExit(main())
