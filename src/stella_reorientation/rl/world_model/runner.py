# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The loop that makes the world model a simulator: collect, fit, imagine, improve.

One iteration is the whole algorithm:

1. **collect** ``collect_steps`` control steps from the real environment into the
   replay buffer, with the actor deciding and exploration noise on top;
2. **fit** the world model on that buffer (and the failure head, on the same
   rows, from the model's own rollout);
3. **imagine** ``horizon`` control steps from the live state, with the *real*
   reward manager paying for every predicted transition, and backpropagate the
   return into the actor through the (frozen) world model;
4. **fit** the critic on that imagined trajectory with ``lambda``-returns, so the
   tail the horizon does not cover has a value to bootstrap from.

**The policy update starts from the live environment, not from the buffer.** This
is the one place where the port deliberately departs from upstream, and the
reason is a missing column rather than a judgement: a reward cannot be paid
without the *goal*, and the goal is per-episode command state that the replay
buffer does not record. Neither are the command machine's twelve counters, the
action term's EMA target, the three-deep raw-action history, or the episode
clock. Seeding those from the live environment and then rolling from a row
collected in a different episode would pay every reward against the wrong
target -- a systematic error, not noise, and one that leaves no trace in any
metric. So the rollout starts where the state is: the batch of ``num_envs``
states the collector has just left behind, whose episode state is exactly the one
``ImaginationEnv.seed_from_env`` copies.

The cost is that a policy update sees one start per environment rather than a
uniform draw from the whole buffer, and that those starts are all at whatever
episode age the environments happen to be at. Making buffer starts possible means
recording the goal and the command/action/episode state as buffer columns and
adding a per-row setter to ``ImaginationEnv``; the reward's correctness then
depends on that schema staying in step with ``mdp/commands.py``. That is a stage
of its own, not a refactor of this file.

**No ``max_common_steps``, contrary to the plan.** Upstream needs it to schedule
its *own* disturbance events inside imagination. Here the disturbance is the
task's own interval event, it is not resampled in imagination at all (the cached
impulse is held constant across the window, as ``imagination.py`` documents), and
nothing in this repo reads the attribute. Adding one would be a second clock with
no consumer.

**Everything the actor must not move is frozen, not detached.** Freezing the
world model's parameters leaves its *graph* intact, which is the whole point:
``x_{j+1}`` has to remain a differentiable function of ``a_j`` or the actor gets
no gradient at all. A run whose first update produces a zero gradient is
therefore an error here and not a quiet plateau -- see
:meth:`WorldModelRunner._update_actor`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from stella_reorientation.rl.curriculum_state import (
  CURRICULUM_STATE_KEY,
  curriculum_state,
  restore_from_checkpoint,
)
from stella_reorientation.rl.world_model.buffer import ReplayBuffer
from stella_reorientation.rl.world_model.collection import Collector
from stella_reorientation.rl.world_model.failure import fit_failure_head
from stella_reorientation.rl.world_model.imagination import Imagination
from stella_reorientation.rl.world_model.networks import (
  Actor,
  Critic,
  FailureHead,
  WorldModel,
)
from stella_reorientation.rl.world_model.observations import auxiliary
from stella_reorientation.rl.world_model.task_spec import probe_task_spec
from stella_reorientation.rl.world_model.training import (
  DEFAULT_WINDOW,
  IMAGINATION_HORIZON,
  fit_world_model,
)

__all__ = ["WorldModelRunner", "WorldModelRunnerCfg"]


@dataclass
class WorldModelRunnerCfg:
  """Every number the loop uses, in one place and with no task coupling.

  The defaults are a *starting point measured against wall time*, not tuned
  results: the world model fit is the expensive part and the policy update is
  cheap, so ``wm_fit_steps`` is where a bigger budget first goes.
  """

  seed: int = 0

  iterations: int = 200
  """Rounds of collect / fit / imagine. Overridden by ``learn(iterations=...)``."""

  # -- collection ------------------------------------------------------------
  collect_steps: int = 24
  """Control steps recorded per iteration. 0.4 s of task time at 20 Hz."""
  buffer_steps: int = 96
  """Ring capacity in steps; must be at least ``collect_steps``."""
  holdout_fraction: float = 0.15
  """Share of environments held out of every fit. They still act."""
  action_noise: float = 0.3
  """Gaussian noise added to the collected action, in units of the action box.

  Without it the buffer is a quiet grasp: an untrained actor commands almost
  nothing (``Actor``'s last layer starts at gain 0.01), the object never moves,
  and the world model never sees the transitions the cage and the failure head
  are about.

  The action term's EMA (``alpha = 0.5``) already low-passes this, so a white
  draw here reaches the simulator as a smooth walk rather than as jitter.
  """

  # -- world model -----------------------------------------------------------
  wm_fit_steps: int = 150
  wm_batch: int = 256
  wm_window: int = DEFAULT_WINDOW
  wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
  wm_lr: float = 3e-4
  wm_weight_decay: float = 1e-4
  stratified_fraction: float = 0.25
  wm_only_iterations: int = 5
  """Iterations spent fitting the model before the actor is allowed to use it.

  Not a formality: the first policy update backpropagates through whatever the
  model currently is, and a model fitted on one iteration of data is close enough
  to "nothing changes" that the actor learns that holding still pays.
  """

  # -- failure head ----------------------------------------------------------
  failure_hidden: tuple[int, ...] = (256, 128)
  failure_fit_steps: int = 40
  failure_batch: int = 256
  failure_lr: float = 3e-4
  failure_warmup_iterations: int = 5
  failure_clip: float = 0.1
  """Cap on the imagined drop probability, as upstream.

  The head is a *ranking* device used as a weight; a confident 0.95 would delete
  a step's reward on the strength of a classifier, and the actor would be trained
  on a rollout the world model never disagreed with.
  """

  # -- policy ----------------------------------------------------------------
  horizon: int = IMAGINATION_HORIZON
  gamma: float = 0.99
  lam: float = 0.95
  policy_lr: float = 1e-4
  critic_lr: float = 3e-4
  actor_hidden: tuple[int, ...] = (512, 256, 128)
  critic_hidden: tuple[int, ...] = (512, 256, 128)
  critic_epochs: int = 4
  critic_minibatches: int = 4
  grad_clip: float = 1.0

  # -- observation groups ----------------------------------------------------
  policy_group: str = "policy"
  critic_group: str = "critic"

  # -- bookkeeping -----------------------------------------------------------
  save_interval: int = 20
  log_interval: int = 1


class WorldModelRunner:
  """``collect -> fit_world_model -> policy_update``, on an unwrapped env.

  ``env`` must be a ``ManagerBasedRlEnv`` built with ``auto_reset=False``: the
  collector resets done environments itself, after the terminal row is written.
  """

  def __init__(self, env, cfg: WorldModelRunnerCfg, log_dir, device=None):
    self.env = env
    self.cfg = cfg
    self.device = torch.device(device or env.device)
    self.log_dir = Path(log_dir)
    self.log_dir.mkdir(parents=True, exist_ok=True)

    self.task = probe_task_spec(env)
    # ``env.obs_buf`` is an empty dict until the first ``reset``
    # (``manager_based_rl_env.py:190``), so the widths come from the manager's
    # own term table -- which the manager builds in its constructor by calling
    # every term once.
    self.obs_dim = _group_width(env, cfg.policy_group)
    self.critic_dim = _group_width(env, cfg.critic_group)

    self.actor = Actor(
      self.obs_dim, int(self.task.action_dim), hidden=tuple(cfg.actor_hidden)
    ).to(self.device)
    self.critic = Critic(
      self.critic_dim, hidden=tuple(cfg.critic_hidden)
    ).to(self.device)
    self.actor_optimizer = torch.optim.Adam(
      self.actor.parameters(), lr=cfg.policy_lr
    )
    self.critic_optimizer = torch.optim.Adam(
      self.critic.parameters(), lr=cfg.critic_lr
    )

    self.buffer = ReplayBuffer(
      cfg.buffer_steps, env.num_envs, self.device, cfg.holdout_fraction
    )
    self.generator = torch.Generator(device=self.device).manual_seed(cfg.seed)
    self.collector = Collector.from_env(
      env, self.buffer, self._choose_action, task=self.task
    )
    dynamics = self.collector.spec.dynamics
    self.world = WorldModel(
      dynamics,
      control_dim=int(self.task.action_dim),
      contact_dim=int(self.collector.spec.reader.contact.width),
      hidden=tuple(cfg.wm_hidden),
    ).to(self.device)
    self.failure = FailureHead(
      dynamics.state.dim,
      dynamics.context_dim,
      hidden=tuple(cfg.failure_hidden),
    ).to(self.device)

    # Built on the first iteration, after the collector has reset and stepped:
    # the fake reads contact-sensor buffers that do not exist before that.
    self.imagination: Imagination | None = None
    self.iteration = 0
    self.history: list[dict[str, float]] = []
    #: Reset by :meth:`learn`; initialised here so ``_iteration`` cannot raise on
    #: an unset attribute if it is ever driven directly.
    self._started = time.perf_counter()

  # -- the actor, as the collector sees it -----------------------------------

  def _choose_action(self, obs_buf) -> torch.Tensor:
    """The action the collector records: the actor, plus exploration noise."""
    observation = obs_buf[self.cfg.policy_group].to(self.device)
    # The actor normalises with running statistics it never updates itself, and
    # the sample that matters is the *live* observation distribution -- not the
    # imagined one, which is the actor's own rollout and would let it drift.
    self.actor.norm.update(observation)
    with torch.no_grad():
      action = self.actor(observation)
    noise = torch.randn(action.shape, generator=self.generator, device=action.device)
    return (action + self.cfg.action_noise * noise).clamp(-1.0, 1.0)

  # -- the loop --------------------------------------------------------------

  def learn(self, iterations: int | None = None) -> None:
    """Run ``iterations`` rounds of collect / fit / imagine."""
    total = self.cfg.iterations if iterations is None else int(iterations)
    started = time.perf_counter()
    self._started = started
    self.collector.reset(seed=self.cfg.seed)
    # One step before the fake is built: ``ImaginationEnv.from_env`` probes the
    # contact sensors, and those have no buffers until they have been updated.
    self.collector.step()
    self.imagination = Imagination.from_env(self.env, self.task, self.world)

    for _ in range(total):
      self._iteration()
      self.iteration += 1
      if self.cfg.save_interval and self.iteration % self.cfg.save_interval == 0:
        self.save()
    self.save()
    print(
      f"finished {self.iteration} iterations in "
      f"{time.perf_counter() - started:.1f} s; wrote {self.log_dir}"
    )

  def _iteration(self) -> None:
    cfg = self.cfg
    t0 = time.perf_counter()
    metrics: dict[str, float] = {"iteration": float(self.iteration)}

    self.collector.run(cfg.collect_steps)
    metrics["buffer/steps"] = float(len(self.buffer))

    self.world.requires_grad_(True)
    report = fit_world_model(
      self.world,
      self.buffer,
      self.collector.context,
      steps=cfg.wm_fit_steps,
      batch_size=cfg.wm_batch,
      window=min(cfg.wm_window, len(self.buffer)),
      lr=cfg.wm_lr,
      weight_decay=cfg.wm_weight_decay,
      stratified_fraction=cfg.stratified_fraction,
      generator=self.generator,
    )
    metrics["wm/loss"] = report.settled()

    if cfg.failure_fit_steps > 0:
      self.failure.requires_grad_(True)
      failure = fit_failure_head(
        self.failure,
        self.buffer,
        self.collector.context,
        world_model=self.world,
        steps=cfg.failure_fit_steps,
        batch_size=cfg.failure_batch,
        window=min(IMAGINATION_HORIZON, len(self.buffer)),
        lr=cfg.failure_lr,
        generator=self.generator,
      )
      metrics["failure/loss"] = failure.settled()
      metrics["failure/positives"] = float(failure.positives)

    if self.iteration >= cfg.wm_only_iterations:
      metrics.update(self._policy_update())

    # Wall time belongs in the metrics, not only in the final print: a 200
    # iteration run is judged by whether it will finish, and the only way to know
    # is the per-iteration cost as it goes. ``elapsed`` is what a resume needs to
    # extrapolate the remaining iterations from.
    metrics["time/iteration_s"] = time.perf_counter() - t0
    metrics["time/elapsed_s"] = time.perf_counter() - self._started
    self.history.append(metrics)
    if cfg.log_interval and self.iteration % cfg.log_interval == 0:
      self._write(metrics)
      print(_format(metrics))

  def _policy_update(self) -> dict[str, float]:
    """One imagined rollout, one actor step, then the critic on its trajectory."""
    cfg = self.cfg
    env = self.env
    reader = self.collector.reader
    horizon = int(cfg.horizon)

    x0 = reader.state(env)
    contact0 = reader.contact(env)
    context = self.collector.context
    disturbance = auxiliary(env).to(self.device).unsqueeze(1).expand(-1, horizon, -1)

    self.imagination.seed(env)
    self.world.eval()
    for module in (self.world, self.critic, self.failure):
      module.requires_grad_(False)
    try:
      rollout = self.imagination.roll(
        x0,
        contact0=contact0,
        context=context,
        disturbance=disturbance,
        actor=self.actor,
        horizon=horizon,
        discount=1.0,
      )
      # Computed once and shared: the failure head's forward is the same in both
      # uses, and a second one would be a second draw on a distribution that is
      # deterministic but expensive.
      survival, continuation = self._survival(rollout, context)
      actor_loss, objective, grad_norm = self._update_actor(
        rollout, survival, continuation
      )
    finally:
      for module in (self.world, self.critic, self.failure):
        module.requires_grad_(True)
      self.world.train()

    # Outside the frozen block on purpose: the critic is one of the modules the
    # actor's step freezes (its value is a constant as far as the actor is
    # concerned), and it needs its own parameters back to be trained here.
    critic_loss = self._update_critic(rollout, continuation)

    return {
      "policy/actor_loss": float(actor_loss.detach()),
      "policy/objective": float(objective.detach().mean()),
      "policy/grad_norm": float(grad_norm),
      "policy/horizon": float(rollout.rewards.shape[1]),
      "policy/mask_fraction": float(rollout.mask.mean()),
      # The fraction of environments still running at the end of the window --
      # the quantity the failure head exists to estimate. A value near zero on
      # a task that rarely drops means the head is firing on everything.
      "policy/survival_end": float(continuation.prod(1).mean()),
      "critic/loss": critic_loss,
    }

  def _update_actor(self, rollout, survival, continuation):
    """``-E[return]`` through the frozen world model and the real reward."""
    cfg = self.cfg
    rewards = rollout.rewards
    steps = int(rewards.shape[1])
    powers = torch.as_tensor(
      [cfg.gamma**j for j in range(steps)], device=rewards.device, dtype=rewards.dtype
    )
    objective = (survival * rewards * powers).sum(1)
    # A step that ended the episode has no future, so the bootstrap is weighted
    # by everything the window survived; ``continuation[:, -1]`` is exactly that.
    bootstrap = self.critic(rollout.critic_observations[:, -1])
    objective = objective + (cfg.gamma**steps) * continuation[:, -1] * bootstrap

    loss = -objective.mean()
    if not torch.isfinite(loss):
      raise FloatingPointError(
        f"policy loss became non-finite at iteration {self.iteration}"
      )
    self.actor_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_clip)
    if not torch.isfinite(norm):
      raise FloatingPointError(
        f"policy gradient became non-finite at iteration {self.iteration}"
      )
    if float(norm) == 0.0:
      # Not a plateau: a zero here means either the reward is not a
      # differentiable function of the action through the world model (a
      # ``detach`` on the predicted state, a reward term reading the live
      # simulator, a frozen input) or every step of the window was masked away.
      # Both make the run produce plausible-looking logs while learning nothing,
      # so this is an error rather than a warning.
      raise RuntimeError(
        "the policy update produced a zero gradient: the imagined reward is not "
        f"differentiable in the action, or all {steps} steps were masked "
        f"(mask fraction {float(rollout.mask.mean()):.3f}). Check that nothing "
        "detaches the world model's predicted state on its way to the reward "
        "manager."
      )
    self.actor_optimizer.step()
    return loss, objective, norm

  def _survival(self, rollout, context: torch.Tensor):
    """``(survival, continuation)``, both ``(B, steps)``.

    ``continuation[:, t]`` is the probability the episode is still running after
    step ``t``: the recorded mask (a drop, a time-out or a goal switch the
    rollout cannot follow) times the failure head's opinion of the predicted
    state. ``survival[:, t]`` is the product *before* step ``t`` -- what multiplies
    that step's reward.
    """
    cfg = self.cfg
    mask = rollout.mask
    continuation = mask
    if self.iteration >= cfg.failure_warmup_iterations:
      steps = int(mask.shape[1])
      features = self.failure.features(
        rollout.states.reshape(-1, rollout.states.shape[-1]),
        context.repeat_interleave(steps, 0),
      )
      probability = torch.sigmoid(self.failure(features)).reshape(mask.shape)
      # Clamped and detached: a weight on the reward, not a differentiable term.
      continuation = mask * (1.0 - probability.clamp(max=cfg.failure_clip).detach())
    survival = torch.cat(
      (torch.ones_like(continuation[:, :1]), continuation.cumprod(1)[:, :-1]), 1
    )
    return survival.detach(), continuation.detach()

  def _update_critic(self, rollout, continuation) -> float:
    """``lambda``-returns on the imagined trajectory, then a few epochs of MSE."""
    cfg = self.cfg
    rewards = rollout.rewards
    steps = int(rewards.shape[1])
    features = rollout.critic_observations.detach()
    with torch.no_grad():
      # The running statistics have to be fed explicitly: ``Critic.forward``
      # normalises with them and never updates them.
      self.critic.norm.update(features[:, :-1].reshape(-1, self.critic_dim))
      values = self.critic(features)
      returns = values[:, -1]
      targets: list[torch.Tensor] = []
      for t in reversed(range(steps)):
        returns = rewards[:, t] + cfg.gamma * continuation[:, t] * (
          (1.0 - cfg.lam) * values[:, t + 1] + cfg.lam * returns
        )
        targets.append(returns)
      targets_t = torch.stack(targets[::-1], 1)
    flat_features = features[:, :-1].reshape(-1, self.critic_dim)
    flat_targets = targets_t.reshape(-1)
    count = flat_features.shape[0]
    minibatch = max(count // max(cfg.critic_minibatches, 1), 1)
    loss = torch.zeros((), device=flat_features.device)
    for _ in range(max(cfg.critic_epochs, 0)):
      permutation = torch.randperm(count, device=flat_features.device)
      for index in range(cfg.critic_minibatches):
        ids = permutation[index * minibatch : (index + 1) * minibatch]
        if not ids.numel():
          continue
        loss = (self.critic(flat_features[ids]) - flat_targets[ids]).square().mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip)
        self.critic_optimizer.step()
    return float(loss.detach())

  # -- persistence -----------------------------------------------------------

  def save(self, name: str | None = None) -> Path:
    """Weights, optimisers and the curriculum ladder, in one file.

    The curriculum rides in the checkpoint's ``infos`` under the same key
    ``StellaOnPolicyRunner`` uses, for the same reason: a sibling file is a
    second write whose name ``get_checkpoint_path``'s prefix ``re.match`` would
    happily pick up instead of the checkpoint.
    """
    path = self.log_dir / (name or f"model_{self.iteration}.pt")
    state = {
      "iteration": self.iteration,
      "world": self.world.state_dict(),
      "actor": self.actor.state_dict(),
      "critic": self.critic.state_dict(),
      "failure": self.failure.state_dict(),
      "actor_optimizer": self.actor_optimizer.state_dict(),
      "critic_optimizer": self.critic_optimizer.state_dict(),
      "meta": {
        "obs_dim": self.obs_dim,
        "critic_dim": self.critic_dim,
        "action_dim": int(self.task.action_dim),
        "contact_dim": int(self.collector.spec.reader.contact.width),
        "dynamics": self.collector.spec.dynamics,
        "config": asdict(self.cfg),
      },
      "infos": {},
    }
    ladder = curriculum_state(self.env)
    if ladder is not None:
      state["infos"][CURRICULUM_STATE_KEY] = ladder
    torch.save(state, path)
    return path

  def load(self, path: str | Path) -> None:
    """Restore everything :meth:`save` wrote, including the curriculum ladder."""
    path = Path(path)
    state = torch.load(path, map_location=self.device, weights_only=False)
    for key, module in (
      ("world", self.world),
      ("actor", self.actor),
      ("critic", self.critic),
      ("failure", self.failure),
    ):
      module.load_state_dict(state[key])
    self.actor_optimizer.load_state_dict(state["actor_optimizer"])
    self.critic_optimizer.load_state_dict(state["critic_optimizer"])
    self.iteration = int(state["iteration"])
    restore_from_checkpoint(state.get("infos"), path, self.env)
    print(f"resumed from {path} at iteration {self.iteration}")

  # -- logging ---------------------------------------------------------------

  def _write(self, metrics: dict[str, float]) -> None:
    with (self.log_dir / "metrics.jsonl").open("a") as handle:
      handle.write(json.dumps(metrics, sort_keys=True) + "\n")


def _format(metrics: dict[str, float]) -> str:
  ordered = [
    "iteration",
    "wm/loss",
    "failure/loss",
    "policy/actor_loss",
    "critic/loss",
    "policy/survival_end",
    "time/iteration_s",
  ]
  parts = [f"{key}={metrics[key]:.4g}" for key in ordered if key in metrics]
  return "  ".join(parts)


def _group_width(env, group: str) -> int:
  """The flattened width of an observation group, from the manager's term table.

  ``group_obs_dim`` is the shape the group's terms concatenate to, built in the
  manager's constructor -- so it is available before the first ``reset``, which
  is earlier than ``env.obs_buf`` exists (``manager_based_rl_env.py:190``).
  """
  dims = getattr(env.observation_manager, "group_obs_dim", None) or {}
  if group not in dims:
    raise ValueError(
      f"no observation group {group!r}; the task registers {sorted(dims)}"
    )
  shape = dims[group]
  if not isinstance(shape, tuple):
    raise TypeError(f"observation group {group!r} is not concatenated: {shape!r}")
  return int(math.prod(shape))
