# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The per-env physical parameters that make the same state evolve differently.

Two environments with the same ``x`` and the same action do not have the same
``x1``: one hand is softer, one object is heavier, one palm is pitched 20 deg
further. A world model trained without that information has to average over it
and will look accurate in distribution while being wrong for every individual
env -- which is exactly the error a policy trained inside it would exploit. So
the context is a *required input*, alongside ``x`` and the action.

Where the values come from
--------------------------
They are read back out of the simulator, not re-sampled. Every startup
domain-randomisation event in this task is a scale or an offset applied to a
MuJoCo model field, and mjlab keeps both numbers: the world-expanded
``env.sim.model`` holds what each env actually got, and
``env.sim.get_default_field`` holds the authored value it was applied to. Their
ratio *is* the draw. Re-running the sampler would mean a second copy of every
range and distribution in the task config, kept in step by hand, and would still
be wrong the moment an event is added -- whereas reading the model cannot drift
from what physics uses, by construction.

The one thing that is not a model field is ``encoder_bias``: it lives on the
robot entity (``data.encoder_bias``) because it is a sensing error, and it
reaches the actuators through the action term rather than the model. It is
included here for the reason described in ``task_spec.ActuatorGains``: without
it the action-to-torque chain is wrong by a per-joint constant.

``shape_sampler`` is the second: it writes no model field at all, it assigns each
env a shape family, and the family decides which object that env is holding. A
categorical draw cannot be read back as a ratio, so it is one-hot encoded --
the world model can learn to interpolate a friction scale, but not the
difference between a hammer and a strawberry.

Plus one derived quantity: ``gravity_palm``, world gravity expressed in the palm
frame. The reset event randomises the root pitch over -20..+10 deg
(``RESET_PITCH_RANGE``), so this differs per episode even when every startup
draw is identical. It is read at the *episode's* pose, not at construction,
which is why :meth:`StartupContext.read` must run after the reset has been
written to the sim.

Coverage is enforced, not documented
------------------------------------
:data:`_EVENT_SOURCES` maps each ``mode="startup"`` event term to the model
fields it writes. :func:`probe_context_spec` walks the live event manager and
fails loudly -- at env construction, not at training time -- when

* a startup event has no entry (a new randomisation the WM cannot see),
* an entry names an event the scene no longer registers (a stale table),
* the entry's field list disagrees with the ``model_fields`` the event declares
  through mjlab's ``@requires_model_fields`` (the event now writes something
  else).

A source whose columns are *all* degenerate is not an error -- a scale event on
an identically-zero field is a real (if inert) configuration -- so it is dropped
from the layout, recorded in :attr:`ContextSpec.inert` and warned about.

Deciding *which* parameters belong in a context is the interesting part of the
upstream method; keeping that list honest as the task evolves is this module's
job. A silently incomplete context is the one bug that cannot be found later --
the model just learns to be slightly wrong everywhere.

Zero defaults are dropped, not divided
--------------------------------------
``geom_size`` of a capsule is ``(radius, half_length, 0)``, so a *scale* event
on it leaves the third component identically zero: the ratio would be ``0/0``.
The same holds for any joint whose authored ``frictionloss`` is 0. Those
columns carry no information about the draw -- they are constant across envs by
construction -- so they are dropped at probe time and listed in
:attr:`ContextSpec.dropped` rather than turned into NaN.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable

import torch

from stella_reorientation.rl.world_model.rotations import matrix_from_quat

__all__ = [
  "CONTEXT_VERSION",
  "ContextSpec",
  "Source",
  "StartupContext",
  "probe_context_spec",
]

#: Bump when a segment is added, removed or reordered. A context vector is
#: indexed by position in the world model's input layer, so a reordered one is a
#: silently different task.
CONTEXT_VERSION = 1

#: Event terms a scene may or may not register, so their absence is not a sign of
#: a renamed or deleted entry -- the probe would fail on every run:
#:
#: * ``object_size`` is only built for primitive-collision families.
#:   ``randomize_geom_size_uniform`` raises on a mesh geom, so a hammer scene has
#:   no such event at all (``pose_reach_terms.py:799``).
#: * ``robot_geom_size`` is popped outright by the gaiapro_hand config
#:   (``config/gaiapro_hand/env_cfgs.py:338``).
_OPTIONAL_EVENTS = frozenset({"object_size", "robot_geom_size"})

#: Fields that ``@requires_model_fields`` adds automatically because mjlab
#: recomputes them from the field that was drawn -- the table at
#: ``mjlab/managers/event_manager.py:53`` plus ``geom_rbound``/``geom_aabb``,
#: which ``_recompute_geom_bounds`` derives from ``geom_size``. They are never
#: independent draws, so they are not context; they are kept here so that a
#: *newly declared* field fails the probe instead of being ignored.
_NOT_INDEPENDENTLY_DRAWN = frozenset(
  {
    "body_subtreemass",
    "dof_invweight0",
    "body_invweight0",
    "tendon_length0",
    "tendon_invweight0",
    "geom_rbound",
    "geom_aabb",
  }
)


@dataclass(frozen=True)
class Source:
  """One contiguous block of the context vector.

  ``ids`` and ``columns`` are paired element-wise, so a source contributes
  ``width == len(ids)`` numbers: one per (row id, component) pair that survived
  the zero-default screen. Order within a block is the order of the table entry,
  row-major over (id, column) -- fixed, because the WM's input layer is indexed
  by it.
  """

  name: str
  """Stable identifier, e.g. ``"robot_friction/geom_friction"``."""
  start: int
  width: int
  transform: str
  """``ratio`` (scale DR), ``offset`` (add DR) or ``absolute`` (a measurement)."""
  kind: str = "model"
  """``model`` (a MuJoCo field), ``encoder_bias`` or ``gravity``."""
  field: str | None = None
  ids: torch.Tensor | None = None
  """``(width,)`` row ids into the field's entity axis, or ``(num_envs, width)``
  when the rows are the per-env active object."""
  columns: torch.Tensor | None = None
  """``(width,)`` component index per row. ``None`` for one-dimensional fields."""
  dropped: tuple[str, ...] = ()
  """Pairs removed by the zero-default screen, as ``"id:column"`` labels."""

  @property
  def stop(self) -> int:
    return self.start + self.width

  def _label_ids(self) -> torch.Tensor:
    """The id each column is labelled with.

    For per-env ids (the active object) the label comes from env 0. In a
    mixed-family run the columns are then labelled with whichever object that
    env happens to hold -- the names are for reading diagnostics, and the block
    stays positional, so this is a cosmetic choice rather than an ambiguity in
    the data.
    """
    return self.ids[0] if self.ids.dim() == 2 else self.ids

  def column_names(self) -> list[str]:
    if self.kind == "gravity":
      return [f"{self.name}/{axis}" for axis in ("x", "y", "z")]
    if self.kind == "one_hot":
      return [f"{self.name}/{i}" for i in range(self.width)]
    ids = self._label_ids()
    if self.kind == "encoder_bias":
      return [f"{self.name}/{int(i)}" for i in ids]
    return [
      f"{self.name}/{int(i)}:{int(c)}"
      for i, c in zip(ids.tolist(), self.columns.tolist(), strict=True)
    ]


@dataclass(frozen=True)
class ContextSpec:
  """The context layout: which sources, in which order, at which offsets.

  Env-invariant by construction -- the *values* are per env, the *shape* is not
  -- so one spec describes the whole run and can be saved beside a checkpoint.
  """

  sources: tuple[Source, ...]
  version: int = CONTEXT_VERSION
  inert: tuple[str, ...] = ()
  """Sources whose every column was degenerate, so they carry no information.

  A scale event on a field that is identically zero -- ``dof_damping`` and
  ``dof_frictionloss`` in this task, where passive damping is zero and all
  damping comes from the PD ``kd`` -- multiplies zero and changes nothing. Such a
  source is dropped rather than recorded as a constant block, but its name is
  kept here because an inert randomisation is worth seeing: it can equally mean
  the event was wired to the wrong field.
  """

  @property
  def width(self) -> int:
    return sum(source.width for source in self.sources)

  def slice(self, name: str) -> slice:
    """The columns of ``name``, under the name it was probed with."""
    for source in self.sources:
      if source.name == name:
        return slice(source.start, source.stop)
    known = ", ".join(source.name for source in self.sources)
    raise KeyError(f"no context source {name!r}; have: {known}")

  def names(self) -> list[str]:
    return [name for source in self.sources for name in source.column_names()]

  @property
  def dropped(self) -> dict[str, tuple[str, ...]]:
    return {
      source.name: source.dropped for source in self.sources if source.dropped
    }

  def numpy(self) -> dict[str, Any]:
    """A JSON-friendly description, for diagnostics and checkpoint metadata."""
    return {
      "version": self.version,
      "width": self.width,
      "inert": list(self.inert),
      "sources": [
        {
          "name": source.name,
          "start": source.start,
          "width": source.width,
          "transform": source.transform,
          "kind": source.kind,
          "field": source.field,
          "dropped": list(source.dropped),
        }
        for source in self.sources
      ],
      "columns": self.names(),
    }


# ---------------------------------------------------------------------------
# Id resolvers. Each takes the event's resolved params plus a context dict and
# returns model-axis ids. ``slice(None)`` params mean "all of them" and index a
# tensor directly, which is why the entity's indexing vector is the entry point.
# ---------------------------------------------------------------------------


def _entity(params: dict[str, Any]) -> Any:
  """``SceneEntityCfg`` under whichever key this event uses.

  Not a stylistic choice: ``randomize_contact_params`` calls its parameter
  ``robot_cfg`` while everything from mjlab's ``dr`` namespace calls it
  ``asset_cfg``.
  """
  for key in ("asset_cfg", "robot_cfg"):
    if key in params:
      return params[key]
  raise KeyError(f"event params have no asset config: {sorted(params)}")


def _robot_geom_ids(params: dict[str, Any], ctx: dict[str, Any]) -> torch.Tensor:
  cfg = _entity(params)
  return ctx["robot"].indexing.geom_ids[cfg.geom_ids].long()


def _robot_body_ids(params: dict[str, Any], ctx: dict[str, Any]) -> torch.Tensor:
  cfg = _entity(params)
  return ctx["robot"].indexing.body_ids[cfg.body_ids].long()


def _robot_dof_ids(params: dict[str, Any], ctx: dict[str, Any]) -> torch.Tensor:
  """Dof-indexed fields (damping / armature / frictionloss) use ``joint_v_adr``."""
  cfg = _entity(params)
  return ctx["robot"].indexing.joint_v_adr[cfg.joint_ids].long()


def _robot_joint_ids(params: dict[str, Any], ctx: dict[str, Any]) -> torch.Tensor:
  """``data.encoder_bias`` is indexed by joint, not by dof or actuator."""
  cfg = _entity(params)
  return ctx["robot"].indexing.joint_ids[cfg.joint_ids].long()


def _actuator_ids(params: dict[str, Any], ctx: dict[str, Any]) -> torch.Tensor:
  """``actuator_gainprm``/``actuator_biasprm`` rows are *global actuator* ids.

  ``pd_gains`` selects actuators through ``asset_cfg.actuator_ids`` and writes
  each one's ``global_ctrl_ids``, so the mapping has to go through the actuators
  rather than reuse ``indexing.ctrl_ids`` -- the two coincide in this task (one
  ctrl per actuator) and would stop coinciding silently.
  """
  cfg = _entity(params)
  robot = ctx["robot"]
  selected = cfg.actuator_ids
  # ``robot.actuators`` holds *groups* (one entry can drive several mj actuators),
  # which is what ``pd_gains`` indexes; ``num_actuators`` counts the mj ones and
  # is not the list's length.
  if isinstance(selected, slice):
    selected = range(len(robot.actuators))
  elif isinstance(selected, int):
    selected = [selected]
  return torch.cat([robot.actuators[int(i)].global_ctrl_ids for i in selected]).long()


def _active_body_ids(params: dict[str, Any], ctx: dict[str, Any]) -> torch.Tensor:
  """``(num_envs, 1)``: the object each env holds, which can differ per env.

  The 2-D shape *is* the signal -- :func:`_select_pairs` reads a leading env
  axis as "each env reads its own row" and a flat vector as "all envs read these
  rows". Returning a flattened ``(num_envs,)`` here would silently become
  ``num_envs`` shared rows, i.e. every env reading env 0's body.
  """
  return ctx["active_body_id"].reshape(-1, 1)


def _active_geom_ids(params: dict[str, Any], ctx: dict[str, Any]) -> torch.Tensor:
  return ctx["active_geom_id"].reshape(-1, 1)


#: event name -> [(field, id resolver, component columns, transform)].
_EVENT_SOURCES: dict[str, list[tuple[str, Callable, tuple[int, ...], str]]] = {
  "object_com": [("body_ipos", _active_body_ids, (0, 1, 2), "offset")],
  # Tangential only: ``dr.geom_friction`` writes ``params["axes"]`` and defaults
  # to ``[0]``. Reading the other two would add columns that are exactly 1.0 in
  # every env, because no draw ever touches them.
  "robot_friction": [("geom_friction", _robot_geom_ids, (0,), "ratio")],
  "robot_geom_size": [("geom_size", _robot_geom_ids, (0, 1, 2), "ratio")],
  # Two groups, deliberately separate sources: the palm/thumb pads are soft
  # (2-5 mm) and the fingers rigid (1-2 mm), so the two events draw from
  # different ranges and are different physical parameters even on the same
  # field. Merging them would also merge their ids.
  "contact_params_palm_thumb": [
    ("geom_solref", _robot_geom_ids, (0, 1), "ratio"),
    ("geom_solimp", _robot_geom_ids, (0, 2), "ratio"),
  ],
  "contact_params_fingers": [
    ("geom_solref", _robot_geom_ids, (0, 1), "ratio"),
    ("geom_solimp", _robot_geom_ids, (0, 2), "ratio"),
  ],
  "object_mass": [
    ("body_mass", _active_body_ids, (0,), "ratio"),
    # ``randomize_body_mass_and_inertia`` scales both; inertia is what the
    # rotation feels, so recording only the mass would lose it.
    ("body_inertia", _active_body_ids, (0, 1, 2), "ratio"),
  ],
  "pd_gains": [
    ("actuator_gainprm", _actuator_ids, (0,), "ratio"),
    # A position actuator stores ``-kd`` in ``biasprm[2]``; dividing by the
    # default keeps the sign, so the ratio is still positive.
    ("actuator_biasprm", _actuator_ids, (2,), "ratio"),
  ],
  "robot_dof_damping": [("dof_damping", _robot_dof_ids, (0,), "ratio")],
  "robot_dof_armature": [("dof_armature", _robot_dof_ids, (0,), "ratio")],
  "robot_dof_frictionloss": [("dof_frictionloss", _robot_dof_ids, (0,), "ratio")],
  "encoder_bias": [("encoder_bias", _robot_joint_ids, (), "absolute")],
  "robot_link_inertia": [("body_inertia", _robot_body_ids, (0, 1, 2), "ratio")],
  "robot_link_mass": [("body_mass", _robot_body_ids, (0,), "ratio")],
  "object_size": [("geom_size", _active_geom_ids, (0, 1, 2), "ratio")],
}

#: Components a draw touches when the event leaves ``axes`` unset. mjlab's
#: ``dr.geom_friction`` documents axis 0 (tangential) as its default; the other
#: fields read here have a single component, so they need no entry.
_DEFAULT_COMPONENTS: dict[str, tuple[int, ...]] = {"geom_friction": (0,)}

#: Startup events that draw something which is not a model field.
#:
#: ``shape_sampler`` assigns each env a shape family and publishes
#: ``env.active_shape_ids``; the family picks *which object the env holds*, so it
#: is as much a part of "which environment am I" as the friction is, but it is
#: categorical and the WM cannot interpolate it. One-hot, over the full registry
#: rather than the scene's subset, so a scene that adds a family keeps the same
#: channel meaning. The block is constant while the run holds a single family --
#: that is a property of the run, not a mistake, and the degeneracy test exempts
#: it for that reason.
def _num_shape_families() -> int:
  from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
    SHAPE_NAMES,
  )

  return len(SHAPE_NAMES)


_CATEGORICAL_EVENTS: dict[str, Callable[[], int]] = {
  "shape_sampler": _num_shape_families,
}

#: Sources that are not an event: (kind, width, transform). Kept separate so the
#: coverage check can tell "every event is covered" from "every covered thing is
#: an event".
_DERIVED_SOURCES: list[tuple[str, int, str]] = [
  ("gravity_palm", 3, "absolute"),
]


def _context_ids(env) -> dict[str, Any]:
  """The entities the id resolvers need, fetched once."""
  from stella_reorientation.tasks.pose_reach import mdp

  return {
    "robot": env.scene["robot"],
    "active_body_id": mdp.active_object.active_body_id(env).long(),
    "active_geom_id": mdp.active_object.active_collision_geom_id(env).long(),
  }


def _palm_body_id(env, command_term: str) -> torch.Tensor:
  """The palm body the command term itself uses.

  Read off the live command term rather than re-matching ``.*_palm_link``: the
  state ``x`` is expressed in *that* frame, and a second pattern would be a
  second definition of it.
  """
  term = env.command_manager.get_term(command_term)
  return torch.tensor([int(term.palm_body_id)], device=env.device, dtype=torch.long)


def probe_context_spec(env, command_term: str = "pose_reach_command") -> ContextSpec:
  """Walk the live event manager and build the layout.

  Every failure here means "the task changed under the world model", and every
  one of them is silent at training time if not caught at construction.
  """
  startup = list(env.event_manager.active_terms.get("startup", ()))
  cfgs = {name: env.event_manager.get_term_cfg(name) for name in startup}

  unknown = sorted(set(startup) - set(_EVENT_SOURCES) - set(_CATEGORICAL_EVENTS))
  if unknown:
    raise ValueError(
      "startup domain randomisation with no context source: "
      f"{unknown}. Add each to _EVENT_SOURCES (a model field) or "
      "_CATEGORICAL_EVENTS (a discrete draw) in startup_context.py -- a world "
      "model that cannot see a randomised parameter predicts the population "
      "average instead of this environment."
    )
  known = set(_EVENT_SOURCES) | set(_CATEGORICAL_EVENTS)
  stale = sorted(known - set(startup) - _OPTIONAL_EVENTS)
  if stale:
    raise ValueError(
      f"_EVENT_SOURCES names events this scene does not register: {stale}. "
      "Either the event was renamed (update the table) or dropped (remove it)."
    )
  if not startup:
    raise ValueError("no startup events to read; is this the training env?")

  ctx = _context_ids(env)
  sources: list[Source] = []
  inert: list[str] = []
  cursor = 0
  # Table order, not event order: the layout must be reproducible across scenes
  # that register the optional events differently.
  for event_name, entries in _EVENT_SOURCES.items():
    if event_name not in cfgs:
      continue
    cfg = cfgs[event_name]
    _check_declared_fields(event_name, cfg, {e[0] for e in entries})
    for field, resolve, columns, transform in entries:
      _check_declared_components(event_name, cfg.params, field, columns)
      # Shape matters: ``(num_envs, 1)`` means "each env reads its own row" and
      # must stay 2-D through the selection.
      ids = resolve(cfg.params, ctx).long()
      if not columns:
        sources.append(
          Source(
            name=f"{event_name}/{field}",
            start=cursor,
            width=ids.numel(),
            transform=transform,
            kind="encoder_bias" if field == "encoder_bias" else "model",
            field=None if field == "encoder_bias" else field,
            ids=ids.detach().clone(),
          )
        )
        cursor += ids.numel()
        continue
      pair_ids, pair_cols, dropped = _select_pairs(
        env, field, ids, columns, transform
      )
      width = pair_ids.shape[-1]
      if width == 0:
        inert.append(f"{event_name}/{field}")
        continue
      sources.append(
        Source(
          name=f"{event_name}/{field}",
          start=cursor,
          width=width,
          transform=transform,
          kind="model",
          field=field,
          ids=pair_ids.detach().clone(),
          columns=pair_cols.detach().clone(),
          dropped=dropped,
        )
      )
      cursor += width
  for event_name, width_of in _CATEGORICAL_EVENTS.items():
    if event_name not in cfgs:
      continue
    width = width_of()
    sources.append(
      Source(
        name=f"{event_name}/one_hot",
        start=cursor,
        width=width,
        transform="absolute",
        kind="one_hot",
      )
    )
    cursor += width
  for name, width, transform in _DERIVED_SOURCES:
    sources.append(
      Source(
        name=f"derived/{name}",
        start=cursor,
        width=width,
        transform=transform,
        # ``gravity_palm`` is the only derived source, and its ``kind`` is what
        # ``read`` dispatches on; the table entry's name is just its label.
        kind="gravity",
        ids=_palm_body_id(env, command_term),
      )
    )
    cursor += width
  spec = ContextSpec(sources=tuple(sources), inert=tuple(inert))
  if spec.width != cursor:  # pragma: no cover -- arithmetic guard
    raise RuntimeError(f"layout arithmetic drifted: {spec.width} != {cursor}")
  if inert:
    warnings.warn(
      "domain randomisation with no observable effect: "
      f"{sorted(inert)}. The event scaled a field that is identically zero, so "
      "the draw changes nothing about the physics -- or the entry names the "
      "wrong field. Dropped from the context; see ContextSpec.inert.",
      stacklevel=2,
    )
  return spec


def _check_declared_components(
  event_name: str, params: dict[str, Any], field: str, columns: tuple[int, ...]
) -> None:
  """Reconcile the table's columns with the components the event writes.

  ``geom_friction`` is the only field here whose draw picks components: mjlab's
  wrapper writes ``params["axes"]`` and defaults to the tangential one, so a
  table listing all three would add two columns that are exactly 1.0 in every
  env, and a config that turned torsional DR on would need a wider block than
  the table gives. Both directions are silent at training time, so both raise.
  """
  default = _DEFAULT_COMPONENTS.get(field)
  axes = params.get("axes") or default
  if axes is None:
    return
  declared = tuple(int(axis) for axis in axes)
  if declared != tuple(columns):
    raise ValueError(
      f"{event_name}/{field}: the event writes components {declared} but "
      f"_EVENT_SOURCES lists {columns}. Update the table: the components the "
      "event does not write stay at their default and carry nothing, and the "
      "ones it does write would be missing from the context."
    )


def _check_declared_fields(event_name: str, cfg, mine: set[str]) -> None:
  """The event declares what it writes; the table must agree with it.

  ``@requires_model_fields`` is the only machine-readable statement of "this
  event changes the physics of X", so it is the right thing to hold the table
  against. Task-local wrappers around mjlab functions are not decorated and
  carry no attribute -- for those the check is skipped rather than guessed.
  """
  declared = getattr(cfg.func, "model_fields", None)
  if declared is None:
    return
  expected = set(declared) - _NOT_INDEPENDENTLY_DRAWN
  if expected != mine:
    raise ValueError(
      f"{event_name}: the event declares model fields {sorted(expected)} but "
      f"_EVENT_SOURCES reads {sorted(mine)}. A missing field means the context "
      "is blind to part of the draw; an extra one means the table is stale. If "
      "a declared field is recomputed rather than drawn, add it to "
      "_NOT_INDEPENDENTLY_DRAWN."
    )


def _select_pairs(
  env,
  field: str,
  ids: torch.Tensor,
  columns: tuple[int, ...],
  transform: str,
) -> tuple[torch.Tensor, torch.Tensor, tuple[str, ...]]:
  """Expand ``(ids x columns)`` and drop the pairs a ratio cannot represent.

  ``ids`` is either ``(num_ids,)`` -- every env reads the same rows, the usual
  case -- or ``(num_envs, num_ids)`` for the active object, where each env reads
  *its own* row. The two produce different widths: the first contributes
  ``num_ids * len(columns)`` numbers per env, the second only ``len(columns)``,
  because the per-env part is already carried by the row index. Flattening the
  second into the first would give every env N copies of the same block.

  ``geom_size`` of a capsule is ``(radius, half_length, 0)``, so a scale event
  leaves the third component at 0/0; the same happens for every joint whose
  authored ``frictionloss`` is zero. Those pairs are constant across envs by
  construction -- they are not information the WM is losing -- so they are
  dropped and reported instead of poisoning the vector with NaN.

  Offsets keep their zeros: an additive draw still moves a zero component.
  """
  cols = torch.as_tensor(columns, device=ids.device, dtype=torch.long)
  pair_ids = ids.repeat_interleave(cols.numel(), dim=-1)
  pair_cols = cols.repeat(ids.shape[-1])

  if transform != "ratio":
    return pair_ids, pair_cols, ()

  default = env.sim.get_default_field(field)
  # A one-component field (``body_mass``, ``dof_damping``) has no component
  # axis at all, so the ``(0,)`` column in the table is a placeholder rather
  # than an index.
  selected = default[pair_ids] if default.ndim == 1 else default[pair_ids, pair_cols]
  ok = torch.isfinite(selected) & (selected != 0)
  # Per-env ids give one row per env; a pair survives only if it is nonzero for
  # *every* env, or some env would divide by zero.
  per_env = pair_ids.dim() == 2
  if per_env:
    ok = ok.all(dim=0)
  labels = (pair_ids[0] if per_env else pair_ids).tolist()
  dropped = tuple(
    f"{int(i)}:{int(c)}"
    for i, c, keep in zip(labels, pair_cols.tolist(), ok.tolist(), strict=True)
    if not keep
  )
  if per_env:
    return pair_ids[:, ok], pair_cols[ok], dropped
  return pair_ids[ok], pair_cols[ok], dropped


class StartupContext:
  """Reads the context vector for every env.

  :meth:`read` runs once per episode, after the reset has been written to the
  sim, and the result is stored in the replay buffer. So it must be cheap, and
  it is never on the gradient path.

  "After the reset" is not decoration: every startup field is written in the
  constructor, but ``gravity_palm`` reads a *pose*, and ``ManagerBasedRlEnv``'s
  constructor does not reset. Called before the first reset it returns the
  authored root pose -- identical in every env, and far outside the pitch range
  the task draws from -- which looks like a plausible constant rather than an
  error.
  """

  def __init__(self, spec: ContextSpec, num_envs: int, device=None):
    self.spec = spec
    self.num_envs = int(num_envs)
    self._device = device
    for source in spec.sources:
      if source.ids is not None and source.kind == "model":
        if source.ids.dim() == 2 and source.ids.shape[0] not in (1, self.num_envs):
          raise ValueError(
            f"{source.name}: {source.ids.shape[0]} id rows for {self.num_envs} "
            "envs; per-env ids cannot be broadcast across a mismatch."
          )

  def read(self, env) -> torch.Tensor:
    """``(num_envs, spec.width)`` on the env's device."""
    num_envs = env.num_envs
    device = self._device or env.device
    blocks: list[torch.Tensor] = []
    for source in self.spec.sources:
      if source.kind == "gravity":
        blocks.append(self._gravity_palm(env, source, device))
      elif source.kind == "one_hot":
        ids = env.active_shape_ids.to(device)
        blocks.append(
          torch.nn.functional.one_hot(ids, source.width).to(device).float()
        )
      elif source.kind == "encoder_bias":
        bias = env.scene["robot"].data.encoder_bias
        blocks.append(bias[:, source.ids.to(device)].to(device).float())
      else:
        blocks.append(self._model_block(env, source, num_envs, device))
    out = torch.cat(blocks, dim=-1)
    if out.shape != (num_envs, self.spec.width):  # pragma: no cover -- layout drift
      raise RuntimeError(
        f"context has shape {tuple(out.shape)}, expected "
        f"{(num_envs, self.spec.width)}; the spec and the env disagree"
      )
    return out

  def _rows(self, source: Source, num_envs: int, device) -> torch.Tensor | None:
    """World axis to read each env from, or ``None`` when all envs share rows.

    A 2-D ``ids`` means "this env's ids", so the world axis is simply the env
    axis -- *not* ``ids`` itself. Indexing ``value[ids, ids, columns]`` would
    read env ``i``'s ids out of world ``i``'s id axis, i.e. the wrong entity.
    """
    ids = source.ids.to(device)
    if ids.dim() == 1:
      return None
    if ids.shape[0] not in (1, num_envs):
      raise RuntimeError(
        f"{source.name}: per-env ids of shape {tuple(ids.shape)} do not match "
        f"{num_envs} envs"
      )
    return torch.arange(num_envs, device=device).reshape(-1, 1)

  def _model_block(self, env, source: Source, num_envs: int, device):
    value = getattr(env.sim.model, source.field)
    default = env.sim.get_default_field(source.field)
    expanded = value.ndim == default.ndim + 1
    if not expanded:
      # mjlab skips expansion entirely for ``num_envs == 1``
      # (``sim/randomization.py``). Reading a per-env field as shared across a
      # batch would give every env the same value -- plausible numbers, wrong
      # physics -- so anything but a single env is an error.
      if num_envs != 1:
        raise RuntimeError(
          f"{source.name}: {source.field} was not expanded per world, so it "
          f"cannot be read for {num_envs} envs. Did the startup event not run?"
        )
      value = value.unsqueeze(0)
    ids = source.ids.to(device)
    columns = source.columns.to(device)
    rows = self._rows(source, num_envs, device)
    # ``body_mass``/``dof_damping`` are one-component fields: the ``(0,)`` column
    # in the table names the component but there is no axis to index with.
    flat = default.ndim == 1
    # ``base`` must be gathered with the *same* (ids, columns) pair as ``raw``:
    # ``default[ids]`` alone would take every component of the selected rows and
    # the ratio would broadcast wrongly (or not at all).
    base_index = (ids,) if flat else (ids, columns)
    if rows is None:
      raw = value[:, ids] if flat else value[:, ids, columns]
      base = default[base_index]
    else:
      raw = value[rows, ids] if flat else value[rows, ids, columns]
      base = default[base_index]
    raw = raw.to(device).float()
    base = base.to(device).float()
    if source.transform == "ratio":
      block = raw / base
    elif source.transform == "offset":
      block = raw - base
    else:
      raise ValueError(f"{source.name}: unknown transform {source.transform!r}")
    return block.reshape(num_envs, source.width)

  def _gravity_palm(self, env, source: Source, device) -> torch.Tensor:
    """World gravity in the palm frame, ``R_palm^T @ [0, 0, -g]``.

    Uses the palm *body's* rotation rather than the root's. They are rigidly
    attached in this hand -- the palm has no joint -- so the two differ by a
    constant, but the constant is real and the state ``x`` is expressed in the
    palm frame; using the root would bury it in a fixed offset.
    """
    palm_id = int(source.ids.reshape(-1)[0])
    quat_wxyz = env.scene["robot"].data.body_link_pose_w[:, palm_id, 3:7]
    gravity_w = torch.tensor(
      [0.0, 0.0, -9.81], device=quat_wxyz.device, dtype=quat_wxyz.dtype
    ).expand(quat_wxyz.shape[0], 3)
    rotation = matrix_from_quat(quat_wxyz)
    # ``R^T g``, written as an explicit contraction so the convention is visible:
    # the result is world gravity *expressed in* the palm frame.
    return torch.einsum("nji,nj->ni", rotation, gravity_w).to(device).float()
