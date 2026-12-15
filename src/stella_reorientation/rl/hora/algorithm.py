# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""HORA stage-2 algorithm: latent regression in place of the PPO update.

Stage 2 fits ``adapt_tconv`` -- an estimator of the extrinsics latent from
proprioception history -- against the frozen stage-1 ``env_mlp`` teacher. The
policy itself does not change; only the estimator is learned.

Why this subclasses PPO rather than reusing rsl-rl's ``Distillation``
--------------------------------------------------------------------
``rsl_rl.algorithms.Distillation`` regresses the STUDENT'S ACTIONS against a
teacher's actions and holds two independent model instances. Stage 2 is a
different shape of problem:

  * the regression target is an 8-dim latent INSIDE one model, not an action;
  * the actor MLP is frozen and SHARED between teacher and student, because
    preserving the stage-1 policy exactly is the entire point;
  * a loss in action space is strictly weaker than one on the latent -- two
    different latents that happen to produce similar actions in the states
    visited would be treated as equivalent;
  * ``Distillation.save()`` writes ``student_state_dict``/``teacher_state_dict``,
    a third checkpoint format that none of the seven evaluation scripts reads.

Subclassing PPO instead means ``OnPolicyRunner.learn`` is reused unchanged and
the checkpoint stays ``actor_state_dict``/``critic_state_dict`` -- the format
every existing tool already understands.

Two deliberate departures from the HORA reference (``padapt.py``)
-----------------------------------------------------------------
* **Batched from the rollout buffer.** The reference does one forward/backward
  per environment step. Here the same samples arrive as mini-batches over
  ``num_steps_per_env x num_envs``, which is the same gradient signal at a
  fraction of the Python overhead; with 4096 environments the data is free.
* **The actor keeps acting stochastically during rollout.** The reference clamps
  ``mu`` and steps deterministically, which trains the estimator only on the
  teacher's on-distribution states. The student must instead see the states its
  own (initially wrong) latents lead to, or it learns extrinsics estimation
  exactly where it will not need it. This is the DAgger-correct choice and costs
  nothing here.
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_optimizer


class HoraStage2(PPO):
  """PPO with the surrogate objective replaced by extrinsics-latent regression.

  Everything about rollout collection, storage and logging is inherited. Only
  :meth:`update` differs, and ``__init__`` narrows the optimizer to the
  adaptation module.
  """

  def __init__(
    self,
    actor,
    critic,
    storage,
    *args,
    adaptation_learning_rate: float = 3.0e-4,
    teacher_checkpoint: str = "",
    **kwargs,
  ) -> None:
    super().__init__(actor, critic, storage, *args, **kwargs)
    if getattr(actor, "stage", None) != "stage2":
      raise ValueError(
        "HoraStage2 requires a stage-2 actor (one that owns an adapt_tconv); "
        f"got stage={getattr(actor, 'stage', None)!r}. Set stage='stage2' on "
        "the actor cfg."
      )
    # Consumed by the runner, which needs it before learn() starts.
    self.teacher_checkpoint = teacher_checkpoint
    self.adaptation_learning_rate = adaptation_learning_rate
    # Replace PPO's optimizer over actor+critic. Restricting the parameter set
    # is not on its own sufficient -- ``freeze_stage1`` also clears
    # ``requires_grad`` -- but the two together mean a stray gradient can
    # neither be computed nor applied.
    self.optimizer = resolve_optimizer("adam")(
      self.actor.adaptation_parameters(), lr=adaptation_learning_rate
    )
    self.actor.freeze_stage1()

  def update(self) -> dict[str, float]:
    """Fit ``adapt_tconv`` to the frozen teacher latent. Returns loss stats."""
    total_loss = 0.0
    total_error = 0.0
    num_batches = 0

    generator = self.storage.mini_batch_generator(
      self.num_mini_batches, self.num_learning_epochs
    )
    for batch in generator:
      obs = batch.observations
      with torch.no_grad():
        # The teacher reads priv_info through the FROZEN env_mlp. Detached
        # explicitly as well as being inside no_grad: the target must never
        # pull on the teacher, or the two would meet in the middle and the
        # stage-1 policy would no longer be the thing that was validated.
        target = self.actor.teacher_extrinsics(obs).detach()
      predicted = torch.tanh(self.actor.adapt_tconv(self.actor.normalized_history(obs)))
      loss = torch.nn.functional.mse_loss(predicted, target)

      self.optimizer.zero_grad()
      loss.backward()
      if self.max_grad_norm:
        torch.nn.utils.clip_grad_norm_(
          self.actor.adaptation_parameters(), self.max_grad_norm
        )
      self.optimizer.step()

      total_loss += loss.item()
      # Mean absolute error on a latent whose components live in (-1, 1), so
      # this reads directly as "how far off is the estimate", unlike the MSE.
      total_error += (predicted - target).abs().mean().item()
      num_batches += 1

    self.storage.clear()
    denom = max(num_batches, 1)
    return {
      "latent_mse": total_loss / denom,
      "latent_mae": total_error / denom,
    }

  def compute_returns(self, obs) -> None:
    """Still needed: the runner calls it, and the critic is kept for stage 3.

    Inherited unchanged. The values it writes are unused by :meth:`update` but
    cost one critic forward pass per iteration, which buys the option of a
    later fine-tune without a fresh value function.
    """
    super().compute_returns(obs)
