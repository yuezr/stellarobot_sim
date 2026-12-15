# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Record a reference rollout of the real pose_reach env, for world-model parity.

**Why this file is the first thing the world-model stack needs.** The WM stack
trains on labels produced by :mod:`stella_reorientation.rl.world_model.sim_reader`
and scores imagined steps with reward/cage/command logic re-derived in
:mod:`stella_reorientation.rl.world_model.task_model`. Both are *second*
implementations of semantics the simulator already defines, and a world model
that fits the wrong MDP looks perfect on every world-model metric: state error
goes down, contact logits calibrate, and the policy learns to optimise a reward
the environment does not pay. There is no signal anywhere in the WM losses that
says "you modelled the wrong reward". This recorder is that signal -- which is
why it is written *before* any of that code. An oracle captured later is an
oracle captured against whatever the code already believes.

**What is captured, and at which instant.** ``ManagerBasedRlEnv.step`` runs
(``mjlab/envs/manager_based_rl_env.py:399``)::

    process_action -> decimation x {apply_action, write, sim.step, scene.update}
    -> episode_length_buf++ -> terminations -> rewards -> ..
    -> sim.forward() -> command_manager.compute -> step/interval events
    -> sim.sense() -> observations

so three instants matter and they are not interchangeable:

``pre``
    The state at the top of a step -- what the WM runner reads as ``x_t``.
``reward``
    Captured *inside* ``reward_manager.compute``, i.e. the last moment before
    ``sim.forward()``. This is the WM target ``x_{t+1}``: the state whose reward
    the environment actually pays. Terminations have already run and the
    step-mode events have not.
``post``
    After ``step`` returns: post-command-update, post-event, post-sense. Its
    observations are the ones the actor sees, computed against the
    *pre-update* command state -- which is what makes the reward an honest
    function of the goal the actor was acting on.

**The staleness this file exists to measure.** ``mj_step`` runs forward
kinematics before integration, so at the ``reward`` instant every *derived*
quantity (``xpos``/``xquat``/``cvel``/``body_link_pose_w``/``sensordata``) trails
``qpos``/``qvel`` by one 2.5 ms substep, while ``qpos``/``qvel`` are exact
(mjlab documents the lag at ``manager_based_rl_env.py:385``). The whole reward
set reads the derived side -- the cage is an AABB of ``body_link_pose_w`` plus
``read_active_root_pos_w`` (``mdp/cage.py:100-126``), and ``palm_contact`` reads
the contact sensor -- whereas a differentiable-FK shim over predicted ``q`` is
exact by construction. So the recorder keeps **both** readings at the ``reward``
instant and :func:`summarize_staleness` reports the gap in physical units.

**Measured, 2026-10-26, 64 envs x 200 steps, ``seed=0``, grasp cache, smooth
stratified actions -- and the answer is: do not model the lag.** Over 12 800
env-steps the gap between the stale and the exact reading was

=========================  =========  =========  =========  =========
                           mean       p99        max        threshold
=========================  =========  =========  =========  =========
object position            0.32 mm    5.66 mm    8.08 mm    10 mm window
object orientation         0.33 deg   2.53 deg   12.30 deg   10 deg window
body position              0.04 mm    0.37 mm    1.61 mm    10 mm cage margin
body orientation           0.09 deg   0.54 deg    2.03 deg   --
=========================  =========  =========  =========  =========

and 0.00 % of steps exceeded 10 mm, 0.01 % exceeded 10 deg. The gap is a
fast-motion effect: it lives in the loud amplitude groups (mean 0.07 mm in group
0, 0.49 mm in group 3) and vanishes in the first ten steps of an episode
(p99 0.55 mm). Two things make that harmless rather than merely small:

* the discrete decisions do **not** read stale object pose at all.
  ``within_threshold``/``success_achieved`` are computed by
  ``command_manager.compute``, which ``step`` calls *after* ``sim.forward()``
  (``manager_based_rl_env.py:445`` then ``:447``), so they were never stale; the
  reward merely reads them one step late, which their own docstrings state. Only
  the continuous ``pose_reach`` kernel consumes the stale pose directly, and an
  exponential kernel has no sign to flip.
* the one counter that *does* read stale geometry, the cage, reads **body**
  poses: 1.61 mm worst case against a 10 mm margin.

Reproduce with ``scripts/tools/record_wm_parity_oracle.py``; the numbers move if
the action schedule, the grasp cache or the reward set changes, which is why the
comparison lives in a recorded artifact rather than in a comment.

Capturing the exact side costs one extra ``env.sim.forward()`` inside the reward
hook. That is the only thing this recorder perturbs, and it is inert: ``step``
calls ``forward`` again before sensing, and nothing between the two reads
derived state except ``metrics_manager.compute`` -- which only feeds logged
episode metrics, not rewards, terminations or observations.

Object addressing never names an entity: :mod:`...pose_reach.mdp.active_object`
is the only module allowed to do that (``tests/test_no_direct_object_literal.py``),
and it already exposes the per-env ``qpos``/``qvel`` addresses and the derived
reads used here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from stella_reorientation.rl.world_model.task_spec import probe_encoder_bias

__all__ = [
  "ORACLE_VERSION",
  "OracleConfig",
  "build_env",
  "load",
  "record",
  "save",
  "summarize_staleness",
]

ORACLE_VERSION = 3
"""Bumped when the recorded field set or the meaning of an instant changes.

A dump is a binary contract: tests index it by field name and compare against
code they run today. Adding a field is safe, changing what ``reward/obj_qpos``
refers to is not, and the file cannot tell the difference -- hence the version,
checked on load.

``2`` added the ``startup`` block (see :func:`_startup_snapshot`). Without it
``qfrc_actuator`` cannot be reproduced at all: ``pd_gains`` is a ``startup``
event, so the per-env ``kp``/``kd`` are nowhere in the base ``MjModel`` that the
old dump implied, and a PD law built from the base gains is off by up to
0.13 N m -- tens of percent of the actuator's own limit, not a rounding error.

``3`` added ``actuator/encoder_bias`` and ``post/ctrl``. The first closes the
same kind of gap one layer up: the action term writes
``ctrl = processed_action - encoder_bias``, and a torque model fed the processed
target directly is wrong by ``gain0 * encoder_bias`` -- a per-``(env, joint)``
constant, up to 8.8e-3 N m here. The second is the simulator's own ``ctrl``, so
that identity is checked against what the actuator consumed rather than against
a re-derivation of it.
"""


@dataclass(frozen=True)
class OracleConfig:
  """How much rollout to record and how hard to push it.

  The action schedule is stratified by environment rather than random: the WM has
  to fit the quiet hold regime (where ``palm_contact`` and the cage counter live)
  *and* the violent regime that actually drops the object, and one amplitude
  produces replay with almost no failures in it.
  """

  num_envs: int = 64
  steps: int = 200
  seed: int = 0
  device: str = "cpu"
  use_grasp_cache: bool = True
  action_mode: Literal["smooth", "zero"] = "smooth"
  action_scale: float = 0.8
  smooth: float = 0.9
  num_amplitudes: int = 4


#: Environment amplitudes, spread over ``num_amplitudes`` groups by ``env_id``.
#: Quiet enough that group 0 mostly holds the grasp; loud enough that the last
#: group saturates the action box and drops objects through the cage.
_AMPLITUDE_MIN = 0.15
_AMPLITUDE_MAX = 1.0


def build_env(cfg: OracleConfig):
  """The real training env, on the settings the WM runner will use.

  ``auto_reset=False`` is the important one: the WM collect loop resets done
  environments itself so it can record the terminal transition, and with
  ``auto_reset=True`` that transition's returned observation would already be
  the *next* episode's. Matching the runner keeps every recorded instant
  meaningful.

  ``env_cfg.seed`` is the second: the constructor seeds every RNG (including
  **warp's**, which ``torch.manual_seed`` does not touch) *before* it applies the
  startup events, and every domain-randomisation draw -- friction, mass, PD
  gains, the shape sampler -- happens in those startup events. Passing the seed
  on ``reset()`` alone is too late for all of them, and the failure is silent:
  two runs then differ from the very first recorded step, which on a CPU happens
  to look reproducible and on a GPU does not.
  """
  # Imported lazily: building the scene is the expensive part, tests that only
  # read a dump should not pay for it, and importing the task config at module
  # scope here closes an import cycle (``mdp.active_object`` -> task config ->
  # ``mdp.cage`` -> ``mdp.active_object``) that only resolves when the task
  # package is imported first, which is not true for a plain script entry point.
  from mjlab.envs import ManagerBasedRlEnv

  from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.env_cfgs import (
    gaiapro_hand_pose_reach_env_cfg,
  )

  env_cfg = gaiapro_hand_pose_reach_env_cfg(
    play=False,
    num_envs=cfg.num_envs,
    use_grasp_cache=cfg.use_grasp_cache,
  )
  env_cfg.auto_reset = False
  env_cfg.seed = cfg.seed
  return ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)


def record(cfg: OracleConfig | None = None) -> dict:
  """Roll the env out; return ``{"meta": ..., "data": {...}, "resets": [...]}``.

  Dense fields are stacked over the step dimension and live on the CPU:
  ``data["pre/..."]``, ``data["reward/..."]`` and ``data["post/..."]`` all index
  by control step. ``data["pre/*"][0]`` is the post-reset state, and
  ``data["pre/*"][t]`` for ``t > 0`` is the previous step's ``post`` state --
  exactly the sequence the runner sees.

  ``resets`` is a list, not a tensor: a reset touches a variable number of rows.
  Each entry is ``{"step": t, "ids": ..., "pre/<field>": ...}`` holding the
  post-reset state of just those environments.

  ``startup`` holds the per-env model parameters (``actuator/*``) that no step
  dimension can express: they are drawn once per environment at construction and
  are what makes ``qfrc_actuator`` reproducible at all. See
  :func:`_startup_snapshot`.
  """
  cfg = OracleConfig() if cfg is None else cfg

  # Belt and braces around ``env_cfg.seed``: this one covers anything drawn
  # between here and the constructor. It cannot replace the seed on the cfg,
  # because the constructor re-seeds at its own start.
  torch.manual_seed(cfg.seed)
  env = build_env(cfg)
  recorder = _Recorder(env)
  try:
    obs, _ = env.reset(seed=cfg.seed)
    recorder.install()
    startup = {
      key: value.detach().to("cpu") for key, value in _startup_snapshot(env).items()
    }
    actions = _rollout_actions(cfg, env)
    for t in range(cfg.steps):
      recorder.capture_pre(t)
      obs, reward, terminated, truncated, _ = env.step(actions[t].to(env.device))
      done = terminated | truncated
      recorder.capture_reward(t, reward, done)
      recorder.capture_post(t, obs, done)
      ids = done.nonzero(as_tuple=False).squeeze(-1)
      if ids.numel():
        env.reset(env_ids=ids)
        recorder.capture_reset(t + 1, ids)
    recorder.remove()
    data = recorder.stack()
    meta = _meta(cfg, env, sorted(data), recorder.dropped)
  finally:
    recorder.remove()
    env.close()

  return {"meta": meta, "data": data, "resets": recorder.resets, "startup": startup}


def save(payload: dict, path: str | Path) -> Path:
  """Write a recording; returns the path actually written."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(payload, path)
  return path


def load(path: str | Path) -> dict:
  """Read a recording, refusing one whose layout this code does not know."""
  payload = torch.load(Path(path), map_location="cpu", weights_only=False)
  version = payload.get("meta", {}).get("version")
  if version != ORACLE_VERSION:
    raise ValueError(
      f"{path} was recorded with oracle version {version}, this code reads "
      f"{ORACLE_VERSION}. Re-run the recorder rather than reinterpreting it."
    )
  return payload


def summarize_staleness(payload: dict) -> dict[str, dict[str, float]]:
  """Gap between the exact and derived readings at the ``reward`` instant.

  Reported in physical units per group. What matters is whether the gap can flip
  a discrete decision: the goal window is 10 mm / 10 deg and the cage margin is
  10 mm, so a millimetre-level gap on a body whose true motion is larger is the
  difference between "free to compute exactly" and "must model the lag".
  """
  data = payload["data"]
  out: dict[str, dict[str, float]] = {}

  pos_exact = data["reward_exact/obj_pos_w"]
  pos_derived = data["reward/obj_pos_w"]
  out["object_pos_m"] = _abs_stats((pos_exact - pos_derived).norm(dim=-1))
  out["object_quat_rad"] = _abs_stats(
    _quat_angle(data["reward_exact/obj_quat_w"], data["reward/obj_quat_w"])
  )

  body_exact = data["reward_exact/body_link_pose_w"]
  body_derived = data["reward/body_link_pose_w"]
  out["body_pos_m"] = _abs_stats(
    (body_exact[..., :3] - body_derived[..., :3]).norm(dim=-1)
  )
  out["body_quat_rad"] = _abs_stats(
    _quat_angle(body_exact[..., 3:7], body_derived[..., 3:7])
  )
  return out


# --------------------------------------------------------------------------- #
# Recording
# --------------------------------------------------------------------------- #


class _Recorder:
  """Accumulates per-step CPU snapshots, including the reward-time hook.

  The hook exists because the ``reward`` instant is not observable from outside
  ``step``: by the time it returns, ``sim.forward()`` has refreshed every derived
  quantity. It wraps ``reward_manager.compute`` and forwards to the original, so
  no environment logic changes.
  """

  def __init__(self, env):
    self.env = env
    self.buckets: dict[int, dict[str, torch.Tensor]] = {}
    self.resets: list[dict] = []
    self.dropped: list[str] = []
    self._original_compute = None
    self._pending_reward: dict[str, torch.Tensor] | None = None

  # -- hook ----------------------------------------------------------------

  def install(self) -> None:
    manager = self.env.reward_manager
    self._original_compute = manager.compute
    original = self._original_compute
    pending: dict[str, torch.Tensor] = {}

    def compute(dt):
      # Read the derived side *before* the original runs: the cage term mutates
      # its own counter during the call, but derived kinematics are untouched,
      # so the order only matters for keeping "stale" honest.
      stale = _derived_snapshot(self.env, "reward")
      value = original(dt)
      # Refresh to get the exact side. See the module docstring for why this is
      # inert to everything the environment consumes afterwards.
      self.env.sim.forward()
      exact = _derived_snapshot(self.env, "reward_exact")
      pending.clear()
      pending.update(stale)
      pending.update(exact)
      pending["reward/step_reward"] = manager._step_reward.clone()
      pending["reward/cage_counter"] = _cage_counter(self.env)
      self._pending_reward = pending
      return value

    manager.compute = compute

  def remove(self) -> None:
    if self._original_compute is not None:
      self.env.reward_manager.compute = self._original_compute
      self._original_compute = None

  # -- captures ------------------------------------------------------------

  def capture_pre(self, index: int) -> None:
    self._store(index, _state_snapshot(self.env, "pre"))

  def capture_reward(
    self, index: int, reward: torch.Tensor, done: torch.Tensor
  ) -> None:
    # The hook filled ``self._pending_reward`` on this same call.
    pending = self._pending_reward
    if pending is None:  # pragma: no cover -- install() always wraps compute
      raise RuntimeError("reward snapshot missing: was install() called?")
    self._pending_reward = None
    pending = dict(pending)
    pending["reward/reward"] = reward.detach().clone()
    pending["reward/done"] = done.detach().clone()
    self._store(index, pending)

  def capture_post(self, index: int, obs: dict, done: torch.Tensor) -> None:
    env = self.env
    snapshot = _state_snapshot(env, "post")
    snapshot["post/episode_length"] = env.episode_length_buf.detach().clone()
    snapshot["post/done"] = done.detach().clone()
    for group, value in obs.items():
      if isinstance(value, torch.Tensor):
        snapshot[f"post/obs/{group}"] = value.detach().clone()
    self._store(index, snapshot)

  def capture_reset(self, index: int, env_ids: torch.Tensor) -> None:
    """Post-reset state of the environments that just ended.

    Only the reset rows are meaningful; the untested rows are the untouched
    state of other environments and are left out rather than recorded and
    masked.

    Deliberately kept out of ``buckets``: a reset after the final step would
    create a bucket at index ``steps`` holding only ``reset/*`` keys, and
    :meth:`stack`'s intersection would then report an empty field set for the
    whole dump.
    """
    entry: dict = {"step": index, "ids": env_ids.detach().to("cpu")}
    for key, value in _state_snapshot(self.env, "reset").items():
      entry[key] = value[env_ids].detach().to("cpu")
    self.resets.append(entry)

  # -- storage -------------------------------------------------------------

  def _store(self, index: int, snapshot: dict[str, torch.Tensor]) -> None:
    target = self.buckets.setdefault(index, {})
    target.update({k: v.detach().to("cpu") for k, v in snapshot.items()})

  def stack(self) -> dict[str, torch.Tensor]:
    """Dense ``(steps, ...)`` tensors over the step indices seen.

    Every index carries the three instants by construction (``pre`` and ``post``
    around each ``step``, ``reward`` from inside it), so the field sets agree.
    A field that is missing at some index would silently shorten or drop a
    column, which is the one failure a parity artifact must not have -- so it is
    reported in ``dropped`` instead of being papered over, and the caller can
    see it in ``meta``.
    """
    indices = sorted(self.buckets)
    common = set(self.buckets[indices[0]])
    for index in indices[1:]:
      common &= set(self.buckets[index])
    every = {key for index in indices for key in self.buckets[index]}
    self.dropped = sorted(every - common)
    return {
      key: torch.stack([self.buckets[index][key] for index in indices])
      for key in sorted(common)
    }


# --------------------------------------------------------------------------- #
# Snapshots
# --------------------------------------------------------------------------- #


def _startup_snapshot(env) -> dict[str, torch.Tensor]:
  """Per-env model parameters fixed for the whole dump by ``startup`` events.

  Recorded once, not per step, because that is what they are: ``pd_gains`` is a
  ``mode="startup"`` event (``pose_reach_terms.py:719``), so ``kp``/``kd`` differ
  *across environments* and never change *within* one. The base ``mj_model``
  carries the authored gains, which no environment uses -- ``randomize_pd_gains``
  rescales them per env with a log-uniform draw -- so reading the base model is
  the specific mistake this block exists to prevent.

  ``actuator_force = gainprm[0]*ctrl + biasprm[0] + biasprm[1]*qpos
  + biasprm[2]*qvel``, clamped to ``forcerange`` and projected by ``gear``
  (``mdp/reward``'s ``torque`` term reads the projection, ``qfrc_actuator``).
  The affine coefficients are captured raw rather than as ``(kp, kd)`` so that
  :mod:`task_model` reproduces the law instead of assuming a PD law with the
  right signs; ``biasprm[1] == -gainprm[0]`` is then a property the parity test
  checks, not one it presumes.

  ``encoder_bias`` is here for a different reason: it is not part of the law,
  but it is what turns the action term's processed target into the ``ctrl`` the
  law consumes (``apply_actions`` subtracts it). Leaving it out is what makes
  the residual a per-``(env, joint)`` constant of ``gain0 * encoder_bias`` --
  large enough to fail a 1e-6 tolerance by four orders of magnitude, and
  invisible in any per-step average.

  This is also the first slice of the world model's startup context: the DR
  scalars are what makes the same ``x`` predict differently in different
  environments, and Stage 2 grows this dict into the full set.
  """
  robot = env.scene["robot"]
  ctrl_ids = robot.indexing.ctrl_ids.long()
  model = env.sim.model
  # ``sim.model`` is the world-expanded view -- shape (num_envs, ...) -- while
  # ``sim.mj_model`` is the single authored model shared by everyone.
  force = model.actuator_forcerange[:, ctrl_ids]
  ctrl = model.actuator_ctrlrange[:, ctrl_ids]
  return {
    "actuator/gain0": model.actuator_gainprm[:, ctrl_ids, 0].clone(),
    "actuator/bias0": model.actuator_biasprm[:, ctrl_ids, 0].clone(),
    "actuator/bias1": model.actuator_biasprm[:, ctrl_ids, 1].clone(),
    "actuator/bias2": model.actuator_biasprm[:, ctrl_ids, 2].clone(),
    "actuator/force_min": force[..., 0].clone(),
    "actuator/force_max": force[..., 1].clone(),
    "actuator/ctrl_min": ctrl[..., 0].clone(),
    "actuator/ctrl_max": ctrl[..., 1].clone(),
    "actuator/gear": model.actuator_gear[:, ctrl_ids, 0].clone(),
    "actuator/encoder_bias": probe_encoder_bias(env),
  }


def _state_snapshot(env, instant: str) -> dict[str, torch.Tensor]:
  """Fields whose meaning is stable across instants.

  Derived quantities appear under their own names (``*_derived_w``); the exact
  versions are captured separately by :func:`_derived_snapshot` so a test can
  tell which side it is comparing.
  """
  mdp = _mdp()
  robot = env.scene["robot"]
  data = robot.data
  q_adr = mdp.active_q_adr(env).long()
  v_adr = mdp.active_v_adr(env).long()

  snapshot = {
    f"{instant}/joint_pos": data.joint_pos.clone(),
    f"{instant}/joint_vel": data.joint_vel.clone(),
    f"{instant}/qfrc_actuator": data.qfrc_actuator.clone(),
    # The control vector the actuator actually saw, after the action term's
    # ``processed - encoder_bias`` and MuJoCo's ``ctrlrange`` clamp. Recording
    # it lets the parity test check the pipeline against the simulator's own
    # value instead of against a second implementation of the same arithmetic.
    f"{instant}/ctrl": env.sim.data.ctrl[:, robot.indexing.ctrl_ids.long()].clone(),
    f"{instant}/obj_qpos": env.sim.data.qpos.gather(1, q_adr).clone(),
    f"{instant}/obj_qvel": env.sim.data.qvel.gather(1, v_adr).clone(),
    f"{instant}/obj_pos_derived_w": mdp.read_active_root_pos_w(env).clone(),
    f"{instant}/obj_quat_derived_w": mdp.read_active_root_quat_w(env).clone(),
    f"{instant}/obj_linvel_derived_w": mdp.read_active_root_lin_vel_w(env).clone(),
    f"{instant}/obj_angvel_derived_w": mdp.read_active_root_ang_vel_w(env).clone(),
    f"{instant}/body_link_pose_w": data.body_link_pose_w.clone(),
    f"{instant}/site_pose_w": data.site_pose_w.clone(),
    f"{instant}/root_link_pose_w": data.root_link_pose_w.clone(),
    f"{instant}/action": env.action_manager.action.clone(),
    f"{instant}/prev_action": env.action_manager.prev_action.clone(),
  }

  term = env.action_manager.get_term("joint_pos")
  snapshot[f"{instant}/processed_action"] = term.processed_action.clone()
  snapshot[f"{instant}/warmup_target"] = term._warmup_target.clone()

  for name, sensor in env.scene.sensors.items():
    # ``BuiltinSensor`` returns a bare tensor from ``.data``; only contact
    # sensors return the structured ``ContactData``. The task's reward and
    # metric code reads the latter as ``<sensor>.data.found``, so keep that
    # shape rather than a flattened union.
    payload = sensor.data
    if isinstance(payload, torch.Tensor):
      snapshot[f"{instant}/sensor/{name}/value"] = payload.clone()
      continue
    found = getattr(payload, "found", None)
    if found is not None:
      snapshot[f"{instant}/sensor/{name}/found"] = found.clone()
    force = getattr(payload, "force", None)
    if force is not None:
      snapshot[f"{instant}/sensor/{name}/force"] = force.clone()

  command = env.command_manager.get_term("pose_reach_command")
  for attr in _COMMAND_FIELDS:
    value = getattr(command, attr, None)
    if isinstance(value, torch.Tensor):
      snapshot[f"{instant}/command/{attr}"] = value.detach().clone()
  snapshot[f"{instant}/cage_counter"] = _cage_counter(env)
  return snapshot


def _derived_snapshot(env, instant: str) -> dict[str, torch.Tensor]:
  """The derived-quantity side on its own, exact and one-substep-stale alike."""
  mdp = _mdp()
  return {
    f"{instant}/obj_pos_w": mdp.read_active_root_pos_w(env).clone(),
    f"{instant}/obj_quat_w": mdp.read_active_root_quat_w(env).clone(),
    f"{instant}/obj_linvel_w": mdp.read_active_root_lin_vel_w(env).clone(),
    f"{instant}/obj_angvel_w": mdp.read_active_root_ang_vel_w(env).clone(),
    f"{instant}/body_link_pose_w": env.scene["robot"].data.body_link_pose_w.clone(),
  }


_COMMAND_FIELDS = (
  "goal_quat_w",
  "goal_pos_w",
  "within_threshold",
  "success_achieved",
  "hold_counter",
  "goal_timer",
  "goal_reach_count",
)
"""Command state worth recording.

Read by attribute rather than by a fixed shape list so a term that grows a field
is picked up by adding one name here, and a term that lacks one contributes
nothing instead of raising -- the port has to work against whichever version of
the command is current. Error scalars are deliberately absent: they are
recomputed by the parity tests from ``goal_*`` and the state, so recording them
would only let a bug agree with itself.
"""


def _cage_counter(env) -> torch.Tensor:
  counter = _mdp().read_cage_penalty_counter(env)
  if counter is None:
    return torch.zeros(env.num_envs, device=env.device)
  return counter.detach().clone()


def _mdp():
  """The task's ``mdp`` namespace, imported on first use.

  Module-scope import closes a cycle (``mdp.active_object`` -> task config ->
  ``mdp.cage`` -> ``mdp.active_object``); see :func:`build_env`. After the first
  call this is a ``sys.modules`` lookup.
  """
  from stella_reorientation.tasks.pose_reach import mdp

  return mdp


# --------------------------------------------------------------------------- #
# Actions and statistics
# --------------------------------------------------------------------------- #


def _rollout_actions(cfg: OracleConfig, env) -> torch.Tensor:
  """A deterministic, stratified action schedule: ``(steps, num_envs, dim)``.

  Low-pass filtered so consecutive actions are correlated, which is what real
  policy output looks like and what makes the EMA target and ``action_rate``
  exercise their actual dynamics; white noise would spend the rollout at the
  corners of the action box.
  """
  dim = env.action_manager.total_action_dim
  if cfg.action_mode == "zero":
    return torch.zeros(cfg.steps, cfg.num_envs, dim)

  generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 1)
  noise = torch.randn(cfg.steps, cfg.num_envs, dim, generator=generator)

  filtered = torch.empty_like(noise)
  state = torch.zeros(cfg.num_envs, dim)
  for t in range(cfg.steps):
    state = cfg.smooth * state + (1.0 - cfg.smooth) * noise[t]
    filtered[t] = state

  filtered = filtered / filtered.reshape(-1, dim).std(dim=0).clamp_min(1e-6)

  groups = max(cfg.num_amplitudes, 1)
  amplitude = _AMPLITUDE_MIN + (_AMPLITUDE_MAX - _AMPLITUDE_MIN) * (
    (torch.arange(cfg.num_envs) % groups).float() / max(groups - 1, 1)
  )
  return (filtered * (cfg.action_scale * amplitude)[None, :, None]).clamp(-1.0, 1.0)


def _abs_stats(values: torch.Tensor) -> dict[str, float]:
  flat = values.reshape(-1).abs()
  return {
    "mean": float(flat.mean()),
    "p50": float(flat.median()),
    "p99": float(flat.quantile(0.99)),
    "max": float(flat.max()),
  }


def _quat_angle(q_a: torch.Tensor, q_b: torch.Tensor) -> torch.Tensor:
  """Magnitude of the rotation between two (wxyz) quaternion batches, radians."""
  a = q_a / q_a.norm(dim=-1, keepdim=True).clamp_min(1e-9)
  b = q_b / q_b.norm(dim=-1, keepdim=True).clamp_min(1e-9)
  dot = (a * b).sum(dim=-1).abs().clamp(max=1.0)
  return 2.0 * torch.acos(dot)


def _meta(
  cfg: OracleConfig, env, captured: list[str], dropped: list[str]
) -> dict:
  command = env.command_manager.get_term("pose_reach_command")
  manager = env.reward_manager
  return {
    "version": ORACLE_VERSION,
    "config": {
      "num_envs": cfg.num_envs,
      "steps": cfg.steps,
      "seed": cfg.seed,
      "device": cfg.device,
      "use_grasp_cache": cfg.use_grasp_cache,
      "action_mode": cfg.action_mode,
      "action_scale": cfg.action_scale,
      "smooth": cfg.smooth,
      "num_amplitudes": cfg.num_amplitudes,
    },
    "env": {
      "step_dt": float(env.step_dt),
      "physics_dt": float(env.physics_dt),
      "decimation": int(env.cfg.decimation),
      "max_episode_length": int(env.max_episode_length),
      "num_bodies": int(env.scene["robot"].data.body_link_pose_w.shape[1]),
      "num_joints": int(env.scene["robot"].data.joint_pos.shape[1]),
      "action_dim": int(env.action_manager.total_action_dim),
      "sensor_names": list(env.scene.sensors.keys()),
      "reward_terms": list(manager.active_terms),
      "reward_weights": {
        name: float(manager.get_term_cfg(name).weight) for name in manager.active_terms
      },
      "observation": {
        group: {
          "names": list(env.observation_manager._group_obs_term_names[group]),
          "dims": [
            list(dim) for dim in env.observation_manager._group_obs_term_dim[group]
          ],
        }
        for group in env.observation_manager._group_obs_term_names
      },
    },
    "command": {
      "success_hold_steps": int(getattr(command.cfg, "success_hold_steps", -1)),
      "goal_switch_delay": int(getattr(command.cfg, "goal_switch_delay", -1)),
      "goal_switch_timeout": int(getattr(command.cfg, "goal_switch_timeout", -1)),
      "success_threshold": _jsonable(getattr(command.cfg, "success_threshold", None)),
    },
    "captured": captured,
    # Usually empty. A non-empty list means some field was absent at some step
    # (the contact sensor's ``force`` is ``None`` until the first sensor update,
    # for instance); the dump is still usable but nothing may compare that field
    # across steps.
    "dropped": dropped,
  }


def _jsonable(value):
  """Config values are floats, sequences, dataclasses or tensors; keep the rest."""
  if value is None or isinstance(value, (bool, int, float, str)):
    return value
  if isinstance(value, torch.Tensor):
    return [float(x) for x in value.reshape(-1)]
  if isinstance(value, (list, tuple)):
    return [_jsonable(x) for x in value]
  return repr(value)
