# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Shape-family event terms: which family each env holds, and holding the rest still.

Split from ``episode.py`` because these are about the *geometry* a run is
training on rather than about episode state. The two halves are:

  * :func:`shape_sampler` -- startup. Publishes ``env.active_shape_ids``, which
    :mod:`...mdp.active_object` reads to resolve every object access. Nothing
    else writes that attribute, and it is written once because a family is fixed
    per env for the whole run.
  * :func:`park_inactive_shapes` -- reset. Puts the eight families an env is *not*
    holding out of the way.

Why parking is an event and not a model property is the whole reason this module
is careful: ``sim.reset`` restores ``qpos0``, and ``qpos0`` is authored by the
asset XML, so all instances of one asset share it bit-for-bit. A park pose written
into ``init_state`` reaches only the keyframe (which ``sim.reset`` overwrites) and
is therefore not enough -- the reset event has to rewrite **every** family, every
reset. Writing only the active one leaves the other eight sitting at their shared
``qpos0``, which is an interpenetration explosion on step one, not a subtle bias.
"""

from __future__ import annotations

import torch

from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  SHAPE_FAMILIES,
  SHAPE_NAMES,
  shape_ids_for,
)
from stella_reorientation.tasks.pose_reach.mdp.active_object import (
  get_active_object_layout,
)


def shape_sampler(
  env,
  env_ids: torch.Tensor | None = None,
  families: tuple[str, ...] = SHAPE_NAMES,
  verbose: bool = True,
) -> None:
  """Startup: assign each env a shape family and publish ``env.active_shape_ids``.

  ``families`` names the families the scene was built with; the ids are their
  indices in the full registry, so a scene holding a subset still addresses the
  same channels as a full one. Defaults to all nine.

  Startup-only, with no ``env_ids`` filtering: family assignment is per-env and
  constant for the run, so re-running it on a reset subset would only be a way to
  get it wrong. ``env_ids`` is accepted because the event manager passes it.
  """
  ids = shape_ids_for(env.num_envs, families)
  env.active_shape_ids = torch.tensor(ids, device=env.device, dtype=torch.long)

  if verbose:
    counts = {name: ids.count(i) for i, name in enumerate(SHAPE_NAMES) if i in ids}
    spread = ", ".join(f"{name}x{n}" for name, n in counts.items())
    print(f"[pose_reach] shape families over {env.num_envs} envs: {spread}")


def park_inactive_shapes(
  env,
  env_ids: torch.Tensor | None = None,
  families: tuple[str, ...] = SHAPE_NAMES,
) -> None:
  """Reset: place every family an env is *not* holding at its park pose, at rest.

  Per-env, not global: "inactive" is relative to the env's own ``shape_id``, so
  one call parks eight different families across the batch in the same pass.

  Two things this must not do, both silent if it did:

  * **Write the active family.** Its pose is the grasp-cache reset's job (or the
    tuned grasp's, with no cache); parking it here would depend on event ordering
    to be correct, and reset-event order is not something a reader should have to
    hold in their head.
  * **Skip a family because ``sim.reset`` already placed it.** ``sim.reset``
    restores the asset-authored ``qpos0``, and same-asset families share that
    value bit-for-bit -- so "already placed" means "all sitting on the same spot".
    Every inactive family is rewritten, every reset.

  Velocities are zeroed alongside the pose: ``Entity.reset`` clears only actuator
  targets, so a body parked this reset would otherwise keep last episode's motion.
  """
  layout = get_active_object_layout(env)
  ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
  if len(ids) == 0:
    return
  active = layout.shape_ids[ids]

  for index, family in enumerate(SHAPE_FAMILIES):
    if not layout.present[index]:
      continue
    sel = ids[active != index]
    if len(sel) == 0:
      continue
    pose = torch.zeros((len(sel), 7), device=env.device, dtype=torch.float32)
    pose[:, :3] = torch.tensor(
      family.park_pos(index), device=env.device, dtype=torch.float32
    )
    pose[:, 3] = 1.0  # park pose is a position, not a grasp: identity rotation
    q_adr = layout.q_adr[index].unsqueeze(0).expand(len(sel), 7)
    v_adr = layout.v_adr[index].unsqueeze(0).expand(len(sel), 6)
    env.sim.data.qpos[sel[:, None], q_adr] = pose
    env.sim.data.qvel[sel[:, None], v_adr] = 0.0


__all__ = ["park_inactive_shapes", "shape_sampler"]
