# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Config dataclasses for the HORA actor.

``RslRlModelCfg`` is a plain dataclass that ``PPO.construct_algorithm`` splats
into the actor constructor, so a subclass with extra fields needs no special
handling anywhere: ``asdict`` flattens it, ``class_name`` picks the class, and
the extra keys arrive as keyword arguments.
"""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg, RslRlPpoAlgorithmCfg

# Import path for ``resolve_callable``. The colon form is the explicit one
# rsl-rl recommends -- the dotted form is resolved by scanning the rsl_rl
# package, which would not find a class outside it.
HORA_ACTOR_CLASS = "stella_reorientation.rl.hora.models:HoraActor"


@dataclass
class HoraModelCfg(RslRlModelCfg):
  """Actor config for the HORA two-stage policy.

  ``stage`` is fixed at registration time and never mutated at runtime: stage 1
  and stage 2 are separate registered tasks, so which one you get is decided by
  which task you launch. That also means a checkpoint's stage is recoverable
  from the run's serialized ``agent.yaml``.
  """

  class_name: str = HORA_ACTOR_CLASS

  stage: str = "stage1"
  """``"stage1"`` conditions the actor on ``priv_info``; ``"stage2"`` conditions
  it on a temporal conv over the proprioception history."""

  priv_group: str = "priv_info"
  """Observation group holding the extrinsics. Must appear in
  ``obs_groups["actor"]`` alongside the proprioception group."""

  priv_mlp_units: tuple[int, ...] = (256, 128, 8)
  """``env_mlp`` widths; the last entry is the latent width, i.e. the whole
  information bottleneck between the two stages. From the HORA reference."""

  history_length: int = 30
  """Frames in the proprioception group, i.e. the window the ADAPTATION MODULE
  reads. Must match the env's ``history_length`` or the model un-flattens the
  history wrongly."""

  actor_frames: int = 3
  """How many of the most recent frames the actor MLP itself reads.

  Deliberately much smaller than ``history_length``, matching the HORA reference
  where the actor reads a 3-frame ``obs_buf`` while ``adapt_tconv`` reads a
  separate 30-frame buffer. Giving the actor the full window inflates its first
  layer 5.8x and MEASURED produced incoherent agitation (43 % of envs aligned,
  coherence 0.261 at iteration 250, against 100 % / 0.591 for the +Z_slow
  baseline). See ``HoraActor``."""

  num_proprio_terms: int = 3
  """Terms the proprioception group concatenates (noisy_joint_angles,
  qpos_error, action_history). Needed with ``history_length`` to recover the
  per-frame layout; see ``models.unflatten_history``."""


@dataclass
class HoraStage2AlgorithmCfg(RslRlPpoAlgorithmCfg):
  """PPO algorithm cfg with the stage-2 distillation knobs.

  A dataclass SUBCLASS rather than attributes tacked onto an instance:
  ``asdict`` walks declared fields only, so a dynamically-set attribute is
  silently dropped on the way to ``construct_algorithm`` -- the run would start
  with the teacher path missing and the default learning rate, and the only
  symptom would be the runner's no-teacher error at a confusing moment.
  """

  class_name: str = "stella_reorientation.rl.hora.algorithm:HoraStage2"

  adaptation_learning_rate: float = 3.0e-4
  """Adam lr for ``adapt_tconv``. The HORA reference's value (``padapt.py``)."""

  teacher_checkpoint: str = ""
  """Stage-1 ``.pt`` to distil from. Empty means the runner refuses to start —
  a stage 2 begun from random stage-1 weights trains happily and produces
  garbage, so this is a hard requirement rather than a default."""



