# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""HORA two-stage actor for the tip-spin task.

The idea, from `In-Hand Object Rotation via Rapid Motor Adaptation` (HORA):
a blind policy cannot observe the physics it is manipulating, so give it an
explicit *extrinsics latent* and train something to estimate that latent from
proprioception alone.

  * **stage 1** — the actor sees ``cat[proprio, tanh(env_mlp(priv_info))]``,
    where ``priv_info`` is ground-truth object pose and DR parameters. It learns
    a policy conditioned on knowing the physics.
  * **stage 2** — every stage-1 weight is frozen and a temporal conv
    (``adapt_tconv``) is trained to regress the SAME latent from a window of
    proprioception. The actor MLP never moves, so the policy is preserved
    exactly and only the estimator is learned.

The stage-2 product is a blind policy with the same deployment contract as the
existing tip-spin policies — one proprioception tensor in, joint targets out —
but with an explicit online system-identification module inside it.

Reference: ``thirdparty/RevoLab/source/BrainCo_DexHand/BrainCo_DexHand/algo/
hora/models/models.py`` (``ActorCritic``, ``ProprioAdaptTConv``).

Integration
-----------
``HoraActor`` subclasses rsl-rl's ``MLPModel`` and overrides five things. It is
selected through ``RslRlModelCfg.class_name``, which ``PPO.construct_algorithm``
resolves with ``resolve_callable`` — so neither rsl-rl nor mjlab is forked. The
inherited distribution/logging/state-dict machinery is used unchanged, which is
what keeps a HORA checkpoint readable by the existing evaluation tools.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization
from tensordict import TensorDict

# Kernel/stride geometry of the reference temporal aggregation, kept verbatim.
_TCONV_LAYERS: tuple[tuple[int, int], ...] = ((9, 2), (5, 1), (5, 1))


def temporal_out_len(history_length: int) -> int:
  """Temporal width the conv stack leaves, for a ``history_length``-frame input.

  MEASURED by running the stack (kernels 9/5/5, strides 2/1/1):

      T:  24 -> RuntimeError (input shorter than the kernel)
      T:  25 -> 1     T: 29 -> 3     T: 30 -> 3     T: 32 -> 4     T: 40 -> 8

  The reference hardcodes ``Linear(32 * 3, 8)``, which is a T=30 artifact rather
  than a property of the architecture. Computing it means a different window can
  be swept without silently building a projection of the wrong width -- which
  would surface as a shape error at construction, but only after the config had
  already been written and the run launched.
  """
  length = int(history_length)
  for kernel, stride in _TCONV_LAYERS:
    length = (length - kernel) // stride + 1
    if length < 1:
      raise ValueError(
        f"history_length={history_length} is too short for the HORA temporal "
        f"conv stack (kernels/strides {_TCONV_LAYERS}); it needs at least 25 "
        "frames. See tip_spin_hora_constants.HORA_HISTORY_LENGTH."
      )
  return length


class ProprioAdaptTConv(nn.Module):
  """Estimate the extrinsics latent from a window of proprioception.

  Per-frame channel transform, then a temporal 1D conv stack, then a linear
  projection to the latent width. Copied from the HORA reference except that the
  projection width is computed from ``history_length`` rather than hardcoded.

  The conv initialization (``normal_(0, sqrt(2 / fan_out))``, zero bias) is the
  one non-default choice in the reference and is preserved.
  """

  def __init__(
    self,
    obs_per_step: int,
    history_length: int,
    latent_dim: int,
    channels: int = 32,
  ) -> None:
    super().__init__()
    self.channel_transform = nn.Sequential(
      nn.Linear(obs_per_step, channels),
      nn.ReLU(inplace=True),
      nn.Linear(channels, channels),
      nn.ReLU(inplace=True),
    )
    layers: list[nn.Module] = []
    for kernel, stride in _TCONV_LAYERS:
      layers.append(nn.Conv1d(channels, channels, (kernel,), stride=(stride,)))
      layers.append(nn.ReLU(inplace=True))
    self.temporal_aggregation = nn.Sequential(*layers)
    self.low_dim_proj = nn.Linear(
      channels * temporal_out_len(history_length), latent_dim
    )

    for module in self.modules():
      if isinstance(module, nn.Conv1d):
        fan_out = module.kernel_size[0] * module.out_channels
        module.weight.data.normal_(mean=0.0, std=np.sqrt(2.0 / fan_out))
        if getattr(module, "bias", None) is not None:
          nn.init.zeros_(module.bias)
      if isinstance(module, nn.Linear) and getattr(module, "bias", None) is not None:
        nn.init.zeros_(module.bias)

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    """``(N, T, obs_per_step)`` -> ``(N, latent_dim)``."""
    x = self.channel_transform(history)
    x = x.permute(0, 2, 1)
    x = self.temporal_aggregation(x)
    return self.low_dim_proj(x.flatten(1))


def unflatten_history(
  flat: torch.Tensor, num_terms: int, history_length: int
) -> torch.Tensor:
  """Recover ``(N, T, num_terms * D)`` from mjlab's flattened history vector.

  **The one thing in this file that is easy to get silently wrong.** mjlab's
  ``ObservationManager`` reshapes each term's ``(N, H, D)`` buffer to ``(N, H*D)``
  and only THEN concatenates the terms, so the vector is term-major with each
  term internally time-major:

      [ angles(t0..tH) | qpos_err(t0..tH) | action(t0..tH) ]

  and NOT the frame-major ``[ frame_t0 | frame_t1 | ... ]`` the shape suggests.
  A bare ``view(N, T, -1)`` produces exactly the right shape and completely wrong
  semantics -- each "frame" would mix three different timestamps of one term.
  Nothing raises; the policy just trains to a mediocre result. VERIFIED against a
  synthetic tensor encoding ``(term, time, joint)`` in
  ``tests/test_hora_model.py``.

  Args:
    flat: ``(N, num_terms * history_length * D)``, the ``policy`` group.
    num_terms: how many observation terms the group concatenates.
    history_length: frames per term.
  """
  n, width = flat.shape
  block = num_terms * history_length
  if width % block:
    raise ValueError(
      f"observation width {width} is not divisible by num_terms x "
      f"history_length = {num_terms} x {history_length}; the policy group's "
      "layout does not match what this model was configured for"
    )
  per_joint = width // block
  return (
    flat.view(n, num_terms, history_length, per_joint)
    .permute(0, 2, 1, 3)
    .reshape(n, history_length, num_terms * per_joint)
  )


class HoraActor(MLPModel):
  """Actor whose input is proprioception plus an extrinsics latent.

  Overrides exactly five things; everything else (the distribution, entropy, KL,
  log-prob, reset, train/eval, state_dict) is inherited and unmodified, which is
  what keeps a HORA checkpoint compatible with the existing runner and
  evaluation tooling.

  Args:
    obs: the environment's observation TensorDict, supplied by
      ``PPO.construct_algorithm``.
    obs_groups: observation-set mapping. ``obs_groups["actor"]`` must name
      exactly two groups, the proprioception one and the privileged one.
    obs_set: which set to build from, always ``"actor"`` here.
    output_dim: action dimension.
    stage: ``"stage1"`` conditions on ``priv_info`` through ``env_mlp``;
      ``"stage2"`` conditions on ``adapt_tconv`` over the proprioception
      history. Selected by which task is launched, never mutated at runtime.
    priv_group: name of the privileged group. Must be in ``obs_groups["actor"]``.
    priv_mlp_units: ``env_mlp`` layer widths; the last is the latent width.
    history_length: frames in the proprioception group. This is the window the
      ADAPTATION MODULE reads.
    actor_frames: how many of the MOST RECENT frames the actor MLP itself sees.
      Defaults to 3, the HORA reference's value.

      **These are deliberately different numbers**, and conflating them is the
      mistake this parameter exists to prevent. In the reference the actor reads
      ``obs_buf`` = the last 3 frames while ``adapt_tconv`` reads a separate
      30-frame ``proprio_hist_buf`` (``revo3_hand_hora_env.py:475,483``). The
      long window is what an estimator needs to identify physics; the actor
      needs only enough context to act, and giving it all 30 inflates its first
      layer 5.8x (126,976 -> 741,376 parameters at 512 hidden units) for context
      it cannot use.

      MEASURED, that inflation is not benign: a stage-1 run with the actor
      reading all 30 frames reached 43 % of envs within 30 deg of the commanded
      axis at coherence 0.261 by iteration 250, against 100 % / 0.591 for the
      +Z_slow baseline at the same iteration -- the incoherent-agitation
      signature this task has to watch for. An ablation ruled out the physics:
      the released +Z_slow policy scores coherence 0.650 / 100 % aligned in the
      tendon environment at the 1.0 rad/s target, i.e. a good gait exists there
      and the training simply failed to find it.
    num_proprio_terms: how many terms that group concatenates. Together with
      ``history_length`` this fixes the un-flattening; see
      :func:`unflatten_history`.
  """

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    stage: str = "stage1",
    priv_group: str = "priv_info",
    priv_mlp_units: tuple[int, ...] = (256, 128, 8),
    history_length: int = 30,
    actor_frames: int = 3,
    num_proprio_terms: int = 3,
  ) -> None:
    if stage not in ("stage1", "stage2"):
      raise ValueError(f"stage must be 'stage1' or 'stage2', got {stage!r}")
    if not 1 <= actor_frames <= history_length:
      raise ValueError(
        f"actor_frames must be in [1, history_length={history_length}], got "
        f"{actor_frames}"
      )
    # Plain attributes only: these are read by ``_get_obs_dim``/``_get_latent_dim``,
    # which ``MLPModel.__init__`` calls. Assigning a SUBMODULE before
    # ``nn.Module.__init__`` has run raises AttributeError, so ``env_mlp`` and
    # ``adapt_tconv`` are built after ``super().__init__()``.
    self._stage = stage
    self._priv_group = priv_group
    self._priv_mlp_units = tuple(priv_mlp_units)
    self._latent_dim = int(self._priv_mlp_units[-1])
    self._history_length = int(history_length)
    self._actor_frames = int(actor_frames)
    self._num_proprio_terms = int(num_proprio_terms)
    self._proprio_dim = 0
    self._priv_dim = 0
    # Set by ``freeze_stage1``. A plain flag rather than the normalizers'
    # ``.training`` mode, which ``actor.train()`` resets every iteration.
    self._stage1_frozen = False

    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
    )

    self.env_mlp = MLP(
      self._priv_dim, self._latent_dim, list(self._priv_mlp_units[:-1]), "elu"
    )
    # Note a deliberate difference from the reference. HORA's ``MLP`` appends an
    # activation after EVERY layer including the last, so its latent is
    # ``tanh(elu(z))``; rsl-rl's ``MLP`` leaves the last layer linear, giving
    # ``tanh(z)``. The linear version is the right one here: MEASURED,
    # ``tanh(elu(.))`` is bounded to (-0.762, 1.0) -- asymmetric, because ELU
    # floors at -1 -- whereas ``adapt_tconv`` ends in a bare Linear whose
    # ``tanh`` spans the full (-1, 1). Keeping the reference's shape would give
    # the stage-2 estimator a wider output range than the teacher it regresses
    # onto, making 24 % of its reachable range provably unreachable target.
    # Separate normalizers per branch. Folding priv_info into the proprio
    # normalizer would let privileged statistics drift the proprioception
    # normalization, and stage 2 -- which never sees priv_info -- would then be
    # normalizing its input differently from the teacher it is imitating.
    self.priv_normalizer: nn.Module = (
      EmpiricalNormalization(self._priv_dim)
      if obs_normalization
      else nn.Identity()
    )
    self.hist_normalizer: nn.Module = (
      EmpiricalNormalization((self._history_length, self._frame_dim))
      if obs_normalization
      else nn.Identity()
    )
    if stage == "stage2":
      self.adapt_tconv = ProprioAdaptTConv(
        obs_per_step=self._frame_dim,
        history_length=self._history_length,
        latent_dim=self._latent_dim,
      )

  # --- geometry -------------------------------------------------------------

  @property
  def stage(self) -> str:
    return self._stage

  @property
  def latent_dim(self) -> int:
    return self._latent_dim

  @property
  def _frame_dim(self) -> int:
    """Width of one proprioception frame."""
    return self._proprio_dim // self._history_length

  @property
  def actor_input_dim(self) -> int:
    """Width of the proprioception slice the actor MLP actually reads."""
    return self._actor_frames * self._frame_dim

  def _get_obs_dim(
    self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
  ) -> tuple[list[str], int]:
    """Split the actor's groups into proprioception and privileged.

    Returns the width of the ACTOR'S SLICE (``actor_frames`` frames) as
    ``obs_dim``, not the full history: the inherited ``obs_normalizer`` is sized
    from this, and the actor only ever sees the recent frames. The full window
    goes to ``hist_normalizer`` and ``adapt_tconv`` instead.
    """
    active = list(obs_groups[obs_set])
    if len(active) != 2 or self._priv_group not in active:
      raise ValueError(
        f"HoraActor needs exactly two actor observation groups, one of them "
        f"{self._priv_group!r}; got {active}. Check obs_groups in the runner cfg."
      )
    # Split by NAME, not by position: the concatenation order of obs_groups is
    # not something the caller should have to get right.
    proprio_group = next(g for g in active if g != self._priv_group)
    for group in active:
      if obs[group].dim() != 2:
        raise ValueError(
          f"HoraActor expects flat observation groups, got shape "
          f"{tuple(obs[group].shape)} for {group!r}."
        )

    self._proprio_dim = int(obs[proprio_group].shape[-1])
    self._priv_dim = int(obs[self._priv_group].shape[-1])
    block = self._num_proprio_terms * self._history_length
    if self._proprio_dim % block:
      raise ValueError(
        f"proprioception group {proprio_group!r} has width {self._proprio_dim}, "
        f"which is not divisible by num_proprio_terms x history_length = "
        f"{self._num_proprio_terms} x {self._history_length}. The model would "
        "un-flatten the history incorrectly."
      )
    # Ordered proprio-first, matching the concatenation in ``get_latent``.
    return [proprio_group, self._priv_group], self.actor_input_dim

  def _get_latent_dim(self) -> int:
    """The actor's recent-frame slice plus the extrinsics latent."""
    return self.actor_input_dim + self._latent_dim

  # --- forward --------------------------------------------------------------

  def extrinsics(self, obs: TensorDict) -> torch.Tensor:
    """The extrinsics latent for this stage, ``(N, latent_dim)``, tanh-squashed."""
    if self._stage == "stage2":
      return torch.tanh(self.adapt_tconv(self.normalized_history(obs)))
    return torch.tanh(self.env_mlp(self.priv_normalizer(obs[self._priv_group])))

  def teacher_extrinsics(self, obs: TensorDict) -> torch.Tensor:
    """The stage-1 latent, i.e. the regression target stage 2 imitates.

    Available in both stages, because stage 2 needs the frozen teacher's value
    at every step to compute its loss.
    """
    return torch.tanh(self.env_mlp(self.priv_normalizer(obs[self._priv_group])))

  def normalized_history(self, obs: TensorDict) -> torch.Tensor:
    """Proprioception history as ``(N, T, frame_dim)``, normalized."""
    history = unflatten_history(
      obs[self.obs_groups[0]], self._num_proprio_terms, self._history_length
    )
    return self.hist_normalizer(history)

  def actor_frames_flat(self, obs: TensorDict) -> torch.Tensor:
    """The most recent ``actor_frames`` frames, flattened, ``(N, actor_frames*D)``.

    The actor's own input. Mirrors the reference's ``obs_buf``, which is
    ``obs_buf_lag_history[:, -3:]`` (``revo3_hand_hora_env.py:475``) -- the tail
    of the same buffer the estimator reads in full.
    """
    history = unflatten_history(
      obs[self.obs_groups[0]], self._num_proprio_terms, self._history_length
    )
    return history[:, -self._actor_frames :].reshape(history.shape[0], -1)

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state=None,
  ) -> torch.Tensor:
    proprio = self.obs_normalizer(self.actor_frames_flat(obs))
    return torch.cat([proprio, self.extrinsics(obs)], dim=-1)

  # --- normalization --------------------------------------------------------

  def update_normalization(self, obs: TensorDict) -> None:
    """Update each branch's normalizer from its own group.

    The inherited version concatenates every actor group into one normalizer,
    which does not apply here: the three branches have different widths and
    different freezing rules (see :meth:`freeze_stage1`).
    """
    if not self.obs_normalization:
      return
    # Once frozen, the two stage-1 normalizers stop accumulating. Gated on an
    # explicit flag rather than on ``module.training``: ``PPO.train_mode()``
    # calls ``actor.train()`` every iteration, and ``nn.Module.train`` recurses
    # into every submodule, so a ``.eval()`` set at freeze time is undone on the
    # next iteration. MEASURED -- a 20-iteration stage-2 smoke run left all 8
    # weight tensors bit-identical to the teacher but drifted every
    # ``obs_normalizer``/``priv_normalizer`` buffer, which moves the teacher's
    # latent and makes the regression target non-stationary. The flag is not
    # touched by ``train()``.
    if not self._stage1_frozen:
      self.obs_normalizer.update(self.actor_frames_flat(obs))  # type: ignore[operator]
      self.priv_normalizer.update(obs[self._priv_group])  # type: ignore[operator]
    if self._stage == "stage2":
      history = unflatten_history(
        obs[self.obs_groups[0]], self._num_proprio_terms, self._history_length
      )
      self.hist_normalizer.update(history)  # type: ignore[operator]

  def freeze_stage1(self) -> None:
    """Freeze everything except ``adapt_tconv`` and its input normalizer.

    Preserving the stage-1 policy EXACTLY is the whole point of stage 2 — the
    latent estimator is being fitted to a fixed teacher, and a teacher that
    drifts turns the regression target into a moving one.

    Two independent things have to be frozen, and they need different
    mechanisms:

    * **weights** — ``requires_grad = False``, which survives ``train()``;
    * **normalizer statistics** — the ``_stage1_frozen`` flag read by
      :meth:`update_normalization`. Calling ``.eval()`` on them is NOT
      sufficient: ``PPO.train_mode()`` calls ``actor.train()`` at the start of
      every iteration and ``nn.Module.train`` recurses into all submodules, so
      the mode is restored immediately. MEASURED on a stage-2 smoke run before
      this was a flag: weights held, all 12 normalizer buffers drifted.

    ``hist_normalizer`` deliberately keeps accumulating — it normalizes the
    adaptation module's input, which is the one thing stage 2 is learning. That
    split is the one the HORA reference documents in ``padapt.py``.

    Deliberately a separate method rather than something done inside ``train()``
    for the same reason: that hook is called every iteration and is the wrong
    place for a one-time state change.
    """
    if self._stage != "stage2":
      raise RuntimeError(
        f"freeze_stage1() is only meaningful in stage 2; this actor is {self._stage}"
      )
    for name, param in self.named_parameters():
      param.requires_grad = name.startswith("adapt_tconv.")
    self._stage1_frozen = True

  def adaptation_parameters(self) -> list[nn.Parameter]:
    """The parameters stage 2 optimizes."""
    return list(self.adapt_tconv.parameters())

  # --- export ---------------------------------------------------------------

  def as_jit(self) -> nn.Module:
    raise NotImplementedError(
      "HoraActor cannot use the inherited JIT export: it copies only "
      "obs_normalizer + mlp and would silently drop the extrinsics branch, "
      "producing a model with the wrong input width. Use "
      "stella_reorientation.tasks.tip_spin.tooling.hora_onnx_export."
    )

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    raise NotImplementedError(
      "HoraActor cannot use the inherited ONNX export: it copies only "
      "obs_normalizer + mlp and would silently drop the extrinsics branch, "
      "producing a model with the wrong input width. Use "
      "stella_reorientation.tasks.tip_spin.tooling.hora_onnx_export "
      "(stage 2 only -- a stage-1 actor reads privileged state that does not "
      "exist on hardware)."
    )
