# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Labels and inputs out of the real environment: ``x``, contact, context, reward.

This is the only module in the package that reads a live ``ManagerBasedRlEnv``
for training data, and it exists so that the *instant* each quantity is taken at
is stated once instead of being re-derived by every caller.

**Which instant, and why it is the reward one.** ``ManagerBasedRlEnv.step``
(``mjlab/envs/manager_based_rl_env.py:399``) runs the decimation loop, then
increments the episode length, then terminations, then rewards. The world model
is trained on the transition that the reward at step *t* was paid on, so the
labels have to be the ones that call saw. Two of them -- the weighted reward and
the per-term values, and ``cage_drop`` -- exist only inside
``reward_manager.compute`` and cannot be recovered afterwards, so
:meth:`SimReader.install` wraps that call, snapshots there, and
:meth:`SimReader.take` retrieves it; the wrap forwards to the original and
changes nothing else. ``x`` and contact happen to be identical at both call
sites (``qpos``/``qvel`` and ``sensordata`` are untouched by the ``sim.forward()``,
command update, events and ``sim.sense()`` that follow), which
``tests/test_sim_reader.py`` asserts rather than assumes -- the point of taking
them here is that no step-tail side effect can ever leak into a label.

**No extra forward pass, and no staleness either.** The upstream reader keeps a
``sim.step`` counter and reads state inside the reward hook, because a forward
pass there would perturb the environment. Ours needs neither: the hand is
fixed-base, so the palm pose lives in the model rather than in ``qpos`` and does
not move during an episode, and the object state is read from ``qpos``/``qvel``
directly -- both exact at the reward instant. The one stale side (``xpos``,
``body_link_pose_w``, which trail ``qpos`` by a 2.5 ms substep) is the palm frame,
and a fixed body makes the lag irrelevant. ``parity_oracle``'s docstring has the
measured size of that lag.

**Contact is refreshed by ``mj_step`` and by nothing else.** ``sim.sense()``
(``mjlab/sim/sim.py:383``) runs the *extra* sensor pipeline -- BVH refit, cameras,
raycasting -- and never recomputes ``sensordata``; that is filled by the forward
pass inside every substep. So contact at the reward instant is one 2.5 ms substep
behind ``qpos``, exactly like ``xpos``, and reading it after ``step`` returns
gives the same numbers. There is no instant to choose here, only a lag to be
aware of -- and ``palm_contact_penalty`` carries the same lag, which is why
:meth:`SimReader.contact` is the right label regardless.

**The recorded action is ``processed_action``, not the policy's output.**
``ActionManager.apply_action`` consumes the term's processed target; the term
subtracts ``encoder_bias`` from it on the way to ``ctrl``, which is the
quantity :mod:`task_model`'s torque model expects. Recording the raw action
instead would leave the torque prediction off by ``gain * encoder_bias`` -- a
per-``(env, joint)`` constant, invisible in any per-step average. ``prev_action``
is no help either: ``ActionManager.reset`` zeroes its buffer, so on the step
after a reset it is not the action that step consumed.

**Memory is not here.** The command/action memory the world model consumes at
``t0`` is assembled in ``observations.py`` from the same quantities, because its
layout is a property of the *network's* input rather than of the environment.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from stella_reorientation.rl.world_model.startup_context import (
  ContextSpec,
  StartupContext,
)
from stella_reorientation.rl.world_model.state import (
  PalmFrame,
  PhysicalState,
  StateLayout,
  free_joint_angvel_world,
  pack,
  palm_frame,
  to_palm,
)

__all__ = [
  "CONTACT_NAMES",
  "ContactLayout",
  "ReaderSpec",
  "RewardSnapshot",
  "SimReader",
  "probe_contact_layout",
  "probe_reader_spec",
]

#: Contact channel names, in order. Five tips, then "something touches the palm",
#: then "something touches a distal phalanx", then the normalised palm force.
CONTACT_NAMES = (
  "tip_thumb",
  "tip_index",
  "tip_middle",
  "tip_ring",
  "tip_little",
  "palm_found",
  "distal_found",
  "palm_force",
)


@dataclass(frozen=True)
class ContactLayout:
  """The eight channels the contact head predicts, and where each comes from.

  Seven are booleans straight out of the task's own contact sensors, in the
  order their primaries were resolved; the eighth is
  ``min(|F_palm| / F_ref, 1)`` -- the *already normalised and clamped* quantity
  ``palm_contact_penalty`` consumes, so the world model predicts what the reward
  reads instead of newtons it would have to rescale itself.

  ``finger_collision`` is deliberately absent: nothing in this task's reward or
  termination set reads it, so predicting those 20 channels would be capacity
  spent on a label no downstream computation uses.
  """

  tip_sensor: str
  palm_sensor: str
  distal_sensor: str
  force_sensor: str
  force_ref_n: float
  tip_names: tuple[str, ...]

  @property
  def width(self) -> int:
    return len(CONTACT_NAMES)


@dataclass(frozen=True)
class ReaderSpec:
  """Everything the reader needs that is fixed for a run."""

  state: StateLayout
  contact: ContactLayout
  context: ContextSpec
  palm_body_id: int
  action_term: str


@dataclass(frozen=True)
class RewardSnapshot:
  """The reward-instant labels, as published by :class:`SimReader`.

  ``state`` is ``x_{t+1}``; ``action`` is the processed control ``u_t`` the
  action term produced (what :mod:`task_model` consumes, not the policy's raw
  output); ``reward`` is the weighted sum the environment paid
  (``reward_manager.compute``'s return value); ``contact`` is the sensor reading
  at the same instant the reward term consumed; ``cage_drop`` is the termination
  term's own boolean, so it is the same event that ended the episode, not a
  predicate re-derived from the counter.
  """

  state: torch.Tensor
  action: torch.Tensor
  contact: torch.Tensor
  cage_drop: torch.Tensor
  nan: torch.Tensor
  reward: torch.Tensor
  terms: dict[str, torch.Tensor]


def probe_contact_layout(env, reward_term: str = "palm_contact") -> ContactLayout:
  """Read the contact channels off the live scene.

  ``force_ref_n`` is taken from the reward term's own parameters rather than
  from the function's default: the task scales it with the object's nominal
  weight, and a copy of the number here would be a second scale factor that
  drifts the moment the object family changes.
  """
  sensors = env.scene.sensors
  for name in ("tip_object_contact", "palm_object_found", "distal_finger_object_found", "palm_object_contact"):
    if name not in sensors:
      raise ValueError(
        f"contact sensor {name!r} is missing; the contact head is built from "
        f"these four and the scene has {sorted(sensors)[:8]}..."
      )
  tips = sensors["tip_object_contact"]
  found = tips.data.found
  if found is None:  # pragma: no cover -- contact sensors always publish found
    raise RuntimeError("tip_object_contact has not been updated yet")
  width = int(found.shape[-1])
  # The resolved primary list is only exposed privately (``_slots``), and the
  # names are cosmetic here -- the width comes from the tensor -- so a missing
  # list degrades to indices rather than failing the probe.
  slots = getattr(tips, "_slots", ())
  tip_names = tuple(
    str(getattr(slot, "primary_name", f"tip{i}")) for i, slot in enumerate(slots)
  )
  if len(tip_names) != width:
    tip_names = tuple(f"tip{i}" for i in range(width))
  if width != len(CONTACT_NAMES) - 3:
    raise ValueError(
      f"tip_object_contact resolves to {width} primaries, but the contact head "
      f"has {len(CONTACT_NAMES) - 3} tip channels. A hand with a different "
      "finger count needs a new channel layout, not a truncation."
    )
  force_ref = _force_reference(env, reward_term)
  return ContactLayout(
    tip_sensor="tip_object_contact",
    palm_sensor="palm_object_found",
    distal_sensor="distal_finger_object_found",
    force_sensor="palm_object_contact",
    force_ref_n=force_ref,
    tip_names=tip_names,
  )


def probe_reader_spec(
  env,
  *,
  state_layout: StateLayout,
  context: ContextSpec,
  palm_body_id: int,
  reward_term: str = "palm_contact",
) -> ReaderSpec:
  return ReaderSpec(
    state=state_layout,
    contact=probe_contact_layout(env, reward_term),
    context=context,
    palm_body_id=int(palm_body_id),
    action_term=_probe_action_term(env),
  )


def _probe_action_term(env) -> str:
  """The single action term whose ``processed_action`` is the control ``u``.

  One term, not a concatenation: this task commands joint targets through
  ``joint_pos`` alone, and a second term would make the layout of ``u`` -- which
  the world model's input and the torque model both index by position -- depend
  on an order nothing here defines.
  """
  terms = tuple(env.action_manager.active_terms)
  if len(terms) != 1:
    raise ValueError(
      f"expected one action term, found {list(terms)}: the control vector's "
      "layout is a concatenation nothing here defines."
    )
  return terms[0]


class SimReader:
  """Reads ``x``/contact/context, and captures the reward-instant labels."""

  def __init__(self, spec: ReaderSpec, env, device=None):
    self.spec = spec
    self.num_envs = env.num_envs
    self.device = device or env.device
    self.context_reader = StartupContext(spec.context, env.num_envs, device=self.device)
    self._original_compute = None
    self._pending: dict[str, torch.Tensor] | None = None
    #: ``x`` at the top of the current step, i.e. what the transition starts from.
    self._last_state: torch.Tensor | None = None

  # -- reads ----------------------------------------------------------------

  def palm(self, env) -> PalmFrame:
    robot = env.scene["robot"]
    pose = robot.data.body_link_pose_w[:, self.spec.palm_body_id]
    return palm_frame(pose[:, :3], pose[:, 3:7])

  def state(self, env, frame: PalmFrame | None = None) -> torch.Tensor:
    """``x`` as ``(num_envs, 60)``, exact at whatever instant it is called.

    Joint state and object state both come from ``sim.data.qpos``/``qvel`` -- the
    integrated side, which is exact -- rather than from the derived arrays, which
    trail by one physics substep. The object's free-joint addresses come from
    ``mdp.active_object``, the one module allowed to name an object entity.
    """
    from stella_reorientation.tasks.pose_reach import mdp

    frame = self.palm(env) if frame is None else frame
    data = env.sim.data
    robot = env.scene["robot"]
    q = data.qpos[:, robot.indexing.joint_q_adr.long()]
    qd = data.qvel[:, robot.indexing.joint_v_adr.long()]
    obj_qpos = data.qpos.gather(1, mdp.active_q_adr(env).long())
    obj_qvel = data.qvel.gather(1, mdp.active_v_adr(env).long())
    # ``qvel[3:6]`` is the *body-frame* angular velocity; everything else in this
    # function is world-frame, so it has to be rotated before ``to_palm`` sees it.
    angvel_w = free_joint_angvel_world(obj_qpos[:, 3:7], obj_qvel[:, 3:6])
    pos, rot, lin, ang = to_palm(
      frame, obj_qpos[:, :3], obj_qpos[:, 3:7], obj_qvel[:, :3], angvel_w
    )
    return pack(
      self.spec.state,
      PhysicalState(
        joint_pos=q,
        joint_vel=qd,
        obj_pos=pos,
        obj_rot=rot,
        obj_lin_vel=lin,
        obj_ang_vel=ang,
      ),
    ).to(self.device)

  def contact(self, env) -> torch.Tensor:
    """``(num_envs, 8)``: seven contact flags plus the normalised palm force.

    The two "any" channels sum their primaries rather than taking one: the palm
    sensor's primaries are the palm face *and* every finger's proximal links, and
    a cube pinched against a finger root is contact too. Only the force channel
    is palm-face-only, because that is the one the reward charges.
    """
    scene = env.scene
    layout = self.spec.contact
    tips = (scene[layout.tip_sensor].data.found > 0).float()
    palm = (scene[layout.palm_sensor].data.found > 0).any(-1, keepdim=True).float()
    distal = (scene[layout.distal_sensor].data.found > 0).any(-1, keepdim=True).float()
    force = scene[layout.force_sensor].data.force
    if force is None:
      # ``force`` is ``None`` only before the first sensor update. Zero is the
      # right value there: no contact has been sensed yet, and the reward term
      # makes the same substitution.
      palm_force = torch.zeros(
        (env.num_envs, 1), device=tips.device, dtype=tips.dtype
      )
    else:
      force_n = torch.linalg.vector_norm(force, dim=-1).sum(dim=-1, keepdim=True)
      palm_force = torch.clamp(force_n / layout.force_ref_n, max=1.0)
    return torch.cat((tips, palm, distal, palm_force), -1).to(self.device)

  def context(self, env) -> torch.Tensor:
    """The per-episode startup context. Read once per reset, not once per step."""
    return self.context_reader.read(env)

  # -- reward-instant capture ------------------------------------------------

  def install(self, env) -> None:
    """Wrap ``reward_manager.compute`` to snapshot the reward instant.

    Idempotent, and :meth:`remove` restores the original bound method, so a
    collector that raises still leaves the environment usable.
    """
    if self._original_compute is not None:
      return
    manager = env.reward_manager
    original = manager.compute
    self._original_compute = original
    term_names = tuple(manager.active_terms)
    cage_name = self._cage_term(env)
    cage_index = term_names.index(cage_name)
    nan_name = self._nan_term(env)

    def compute(dt):
      # Before the original runs, so the cage term's own counter update cannot
      # be confused with the state the reward was computed on.
      state = self.state(env)
      contact = self.contact(env)
      action = (
        env.action_manager.get_term(self.spec.action_term)
        .processed_action.detach()
        .clone()
      )
      result = original(dt)
      step_reward = manager._step_reward
      self._pending = {
        "state": state,
        "action": action,
        "contact": contact,
        "reward": result.detach().clone(),
        "terms": {
          name: step_reward[:, i].detach().clone()
          for i, name in enumerate(term_names)
        },
        # ``cage_escape`` returns ``drop_indicator * weight`` and the weight is
        # non-zero, so "the term paid" and "the object dropped" are the same
        # boolean. Reading the term rather than re-deriving the predicate from
        # the counter is what makes this the event the episode ended on.
        "cage_drop": (step_reward[:, cage_index] != 0).detach(),
        "nan": env.termination_manager.get_term(nan_name).detach().clone(),
      }
      return result

    manager.compute = compute

  def remove(self, env) -> None:
    if self._original_compute is not None:
      env.reward_manager.compute = self._original_compute
      self._original_compute = None

  def take(self) -> RewardSnapshot:
    """Pop the snapshot captured during the last ``step``."""
    if self._pending is None:
      raise RuntimeError(
        "no reward snapshot: install() the reader before stepping the env"
      )
    pending = self._pending
    self._pending = None
    return RewardSnapshot(**pending)

  # -- term names ------------------------------------------------------------

  @staticmethod
  def _cage_term(env) -> str:
    """The reward term whose value is the drop indicator (``mdp.cage.drop_indicator``)."""
    for name in env.reward_manager.active_terms:
      if name == "cage_escape":
        return name
    raise ValueError(
      f"no cage_escape reward term among {tuple(env.reward_manager.active_terms)}: "
      "the drop label has no source."
    )

  @staticmethod
  def _nan_term(env) -> str:
    for name in env.termination_manager.active_terms:
      if name == "nan_detection":
        return name
    raise ValueError(
      f"no nan_detection termination term among "
      f"{tuple(env.termination_manager.active_terms)}"
    )


def _force_reference(env, reward_term: str) -> float:
  cfg = env.reward_manager.get_term_cfg(reward_term)
  value = cfg.params.get("force_ref_n")
  if value is None:
    from stella_reorientation.tasks.pose_reach.mdp.rewards import (
      DEFAULT_PALM_FORCE_REF_N,
    )

    return float(DEFAULT_PALM_FORCE_REF_N)
  return float(value)
