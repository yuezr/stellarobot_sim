# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Does the imagined return order states the way the real one does?

Stage 5's pre-acceptance. Stage 4 asks whether the predicted *state* is
accurate; this asks the question that actually decides whether imagination is
worth running at all: **ranked by the return imagination pays, do the windows
come out in the order the environment would have ranked them?**

A good state model does not imply a good answer, and a mediocre one does not
imply a bad one. The reward is a nonlinear function of the state -- an
exponential pose kernel, a clamp, a contact term -- so a model with a small
position error can still order two windows wrongly, and one with a larger error
can order them correctly. The ordering is what the actor's gradient reads: a
return that is uniformly 20 % low but correctly ordered points the same way,
while one with the right scale and no ordering points anywhere.

**Measured online, because a replay buffer cannot answer it.** An imagined step
is not a function of ``(x, u)`` alone: the reward also reads a goal state
machine, a cage counter, an action-EMA history, a warmup target and the clock,
and none of them is recorded per step (see ``ImaginationEnv.seed_from_env``). So
the gate builds a live environment, seeds the fake from the episode, records the
window the environment really ran under a given action sequence, and then rolls
the same window with the same actions. Real and imagined returns then cover the
same interval, the same goal and the same action history, which is the only
footing on which a Spearman means anything.

**Three arms, and the first one is the ceiling.**

``environment``
    The rollout fed the states the environment actually reached -- the world
    model is skipped, everything else runs. Its return *is* the real one up to
    the reward/state lag (``imagination.py``), so its correlation with the real
    return is what this pipeline can achieve. When this arm is already low, the
    ceiling is the reward or the termination, and no world model will beat it.
``model``
    The checkpoint.
``no change``
    ``x1 = x``, contact held: what imagination is worth with no world model at
    all. Not obviously weak here -- a hand that does not move keeps the goal
    error it started with, so this arm already carries part of the ranking.

**The verdict is "beat no-change", not an absolute coefficient.** The same
argument as the accuracy gate: a threshold invented at the keyboard is a
statement about the author. What is required is that rolling the world model
orders windows better than not rolling anything -- the alternative an actor gets
for free -- and that the coefficient is positive rather than inverted. Both are
printed with their standard error, and the ceiling is printed beside them so a
low verdict can be read as "the model" or as "the question".

**A high coefficient is not evidence on its own, so the control is removed
too.** The windows are ranked against each other, and most of what separates
them is where they *started*: a window that begins near the goal pays well
under any dynamics, and eight scripted steps move the object a few millimetres.
``no change`` reproduces exactly that part, which is why it scores well while
modelling nothing. So the same coefficient is reported again with the no-change
ordering regressed out of both sides (``partial_spearman``): that second number
is the part the dynamics decided, which is the part an actor's gradient reads.
The verdict is still the plain one -- changing the criterion after seeing the
number would make it no criterion at all -- but the partial is what says
whether the pass meant anything.

**Held out by construction.** The environment is built with its own seed, so
every startup draw -- friction, PD gains, mass, the grasp the cache hands out --
is one the checkpoint never saw. That is the buffer's ``holdout_fraction`` split
made a different way: there, unseen *environments*; here, unseen *draws*.

Examples:
  env -u PYTHONPATH ./.pixi/envs/deploy/bin/python \\
      scripts/tools/wm_return_rank_gate.py --model logs/wm/gate5_long/world_model.pt
  env -u PYTHONPATH ./.pixi/envs/deploy/bin/python \\
      scripts/tools/wm_return_rank_gate.py \\
      --model logs/wm/gate5_long/world_model.pt --num-envs 256 --rounds 64
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from stella_reorientation.rl.world_model.collection import ScriptedPolicy
from stella_reorientation.rl.world_model.diagnostics import (
  partial_spearman,
  spearman,
)
from stella_reorientation.rl.world_model.imagination import Imagination
from stella_reorientation.rl.world_model.networks import WorldModel
from stella_reorientation.rl.world_model.observations import auxiliary
from stella_reorientation.rl.world_model.parity_oracle import OracleConfig, build_env
from stella_reorientation.rl.world_model.sim_reader import (
  CONTACT_NAMES,
  SimReader,
  probe_reader_spec,
)
from stella_reorientation.rl.world_model.startup_context import probe_context_spec
from stella_reorientation.rl.world_model.task_spec import probe_task_spec
from stella_reorientation.rl.world_model.training import IMAGINATION_HORIZON

#: The window the comparison is made over. Imported, never written here: it is
#: the horizon imagination runs, and a gate that checked a different one would be
#: scoring a quantity training never uses.
HORIZON = IMAGINATION_HORIZON

#: A goal counts as moved past this much, in metres or quaternion components. The
#: command machine re-expresses the same palm-frame goal into the world every
#: step, so an unmoved goal differs by float dust; a *switch* moves it by
#: centimetres. The same tolerance the rollout's own test uses.
_GOAL_EPS = 1e-6

#: Report key and display name, in the order they are printed: ceiling first.
_ARMS = (
  ("environment", "environment"),
  ("model", "model"),
  ("no_change", "no change"),
)


def main() -> int:
  args = _parse()
  device = torch.device(args.device)
  torch.manual_seed(args.env_seed)
  checkpoint = torch.load(args.model, map_location=device, weights_only=False)
  dynamics = checkpoint["dynamics"]

  env = build_env(
    OracleConfig(
      num_envs=args.num_envs,
      steps=1,
      seed=args.env_seed,
      device=str(device),
      use_grasp_cache=not args.no_grasp_cache,
    )
  )
  try:
    env.reset(seed=args.env_seed)
    task = probe_task_spec(env)
    reader = SimReader(
      probe_reader_spec(
        env,
        state_layout=dynamics.state,
        context=probe_context_spec(env),
        palm_body_id=task.cage.palm_body_id,
      ),
      env,
    )
    model = _load(checkpoint, args, device, task, reader)
    _check_layout(dynamics, reader, task)
    policy = ScriptedPolicy(
      args.num_envs,
      task.action_dim,
      scale=args.action_scale,
      seed=args.env_seed,
      device=device,
    )
    _warm_up(env, policy, args.warmup_steps)
    # One fake per arm. A rollout advances the fake's episode state -- the action
    # history, the cage counter, the goal counters -- so a second arm rolled on
    # the same fake would start where the first one stopped. Three fakes seeded
    # from the same instant keep the arms a comparison.
    arms = {
      key: Imagination.from_env(env, task, model if key == "model" else None)
      for key, _ in _ARMS
    }
    windows = _sample(env, reader, arms, policy, args.rounds)
  finally:
    env.close()

  report, passed, arrays = _report(windows)
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  (out / "rank_gate.json").write_text(json.dumps(report, indent=2, sort_keys=True))
  # The per-window returns, so a question asked later about this run does not
  # cost another rollout. A few thousand floats per arm; the json keeps the
  # verdict readable and this keeps the evidence.
  torch.save({key: value.cpu() for key, value in arrays.items()}, out / "windows.pt")
  print(f"\nwrote {out / 'rank_gate.json'} and {out / 'windows.pt'}")
  return 0 if passed else 1


# -- setup -------------------------------------------------------------------


def _parse() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument(
    "--model",
    default="logs/wm/gate5_long/world_model.pt",
    help="a checkpoint from the accuracy gate: model, dynamics and meta",
  )
  parser.add_argument("--num-envs", type=int, default=64)
  parser.add_argument(
    "--rounds",
    type=int,
    default=24,
    help="windows to compare. Each costs one real window plus three imagined "
    "ones; the Spearman's resolution is about 1/sqrt(n) over the surviving "
    "rows, so raise this until the standard error is well under the gap being "
    "judged",
  )
  parser.add_argument(
    "--warmup-steps",
    type=int,
    default=12,
    help="steps before sampling starts: past the 0.4 s action-EMA warmup, so "
    "the imagined and real action pipelines agree from the first window",
  )
  parser.add_argument(
    "--action-scale",
    type=float,
    default=0.6,
    help="the scripted policy's amplitude. Stratified per env from 0.15x to "
    "1.0x of this, so the quiet holds that survive the window and the violent "
    "ones that drop the object are both represented",
  )
  parser.add_argument(
    "--env-seed",
    type=int,
    default=12345,
    help="the environment's own seed. Deliberately not the collection seed: "
    "every startup draw is then one the checkpoint never saw",
  )
  parser.add_argument("--hidden", type=int, nargs="+", default=[2048, 2048, 2048])
  parser.add_argument("--no-grasp-cache", action="store_true")
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  parser.add_argument("--out", default="logs/wm/rank_gate")
  return parser.parse_args()


def _load(checkpoint, args, device, task, reader) -> WorldModel:
  """Rebuild the checkpoint's network around this environment's shapes.

  The widths that are not in the checkpoint -- the hidden layers -- come from
  ``--hidden``. The two that are (control and contact) are checked against the
  live probe first: a state-dict shape error names a tensor, and the sentence
  below names the reason.
  """
  meta = checkpoint.get("meta") or {}
  control_dim = int(meta.get("control_dim", task.action_dim))
  contact_dim = int(meta.get("contact_dim", len(CONTACT_NAMES)))
  if control_dim != task.action_dim:
    raise SystemExit(
      f"the checkpoint was fitted on {control_dim}-wide actions, this task's "
      f"are {task.action_dim}"
    )
  if contact_dim != reader.spec.contact.width:
    raise SystemExit(
      f"the checkpoint predicts {contact_dim} contact channels, the scene "
      f"publishes {reader.spec.contact.width}"
    )
  model = WorldModel(
    checkpoint["dynamics"],
    control_dim=control_dim,
    contact_dim=contact_dim,
    hidden=tuple(args.hidden),
  ).to(device)
  model.load_state_dict(checkpoint["model"])
  model.eval()
  print(f"loaded {args.model} (gate_passed={checkpoint.get('gate_passed')})")
  return model


def _check_layout(dynamics, reader, task) -> None:
  """Refuse a checkpoint whose layouts this environment does not reproduce."""
  problems = []
  if dynamics.state.num_joints != task.num_joints:
    problems.append(
      f"the checkpoint has {dynamics.state.num_joints} joints, the task "
      f"{task.num_joints}"
    )
  if dynamics.context_dim != reader.spec.context.width:
    problems.append(
      f"the checkpoint's context is {dynamics.context_dim} wide, the task "
      f"probes {reader.spec.context.width}: it was fitted on a different set "
      "of domain randomisations"
    )
  if problems:
    raise SystemExit("this checkpoint does not fit this task:\n  " + "\n  ".join(problems))


def _warm_up(env, policy, steps: int) -> None:
  """Step the env, resetting what finishes, so the episode state is not zeros."""
  for _ in range(int(steps)):
    _, _, terminated, truncated, _ = env.step(policy(env.obs_buf))
    done = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
    if done.numel():
      env.reset(env_ids=done)
      policy.reset(done)


# -- one window --------------------------------------------------------------


@dataclass(frozen=True)
class Window:
  """One real window and the three imagined returns rolled over it.

  ``survived`` marks the envs that ran all ``HORIZON`` steps without ending or
  having their goal replaced. Only those are ranked: on the others the real
  return covers a different interval from the imagined one -- a new episode or a
  new goal -- and comparing them would be comparing two different questions.
  """

  real: torch.Tensor
  model: torch.Tensor
  environment: torch.Tensor
  no_change: torch.Tensor
  survived: torch.Tensor
  paid_steps: torch.Tensor


@dataclass(frozen=True)
class _Recorded:
  """The inputs a rollout needs, as recorded over the real window."""

  x0: torch.Tensor
  contact: torch.Tensor
  context: torch.Tensor
  disturbance: torch.Tensor
  actions: torch.Tensor


def _sample(env, reader, arms, policy, rounds: int) -> list[Window]:
  reader.install(env)
  try:
    return [_window(env, reader, arms, policy) for _ in range(int(rounds))]
  finally:
    reader.remove(env)


@torch.no_grad()
def _window(env, reader, arms, policy) -> Window:
  """Run one window for real, then roll the same window once per arm."""
  # Seeded *before* the environment moves: each fake takes a private copy of the
  # episode state machines at the instant the window starts from. Seeding after
  # the window instead would hand every arm the end-of-window state.
  for arm in arms.values():
    arm.seed(env)
  x0 = reader.state(env)
  contact0 = reader.contact(env)
  context = reader.context(env)
  goal = _goal(env)

  actions: list[torch.Tensor] = []
  disturbances: list[torch.Tensor] = []
  states: list[torch.Tensor] = []
  contacts: list[torch.Tensor] = []
  real = torch.zeros(env.num_envs, device=env.device)
  alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  alive_at: list[torch.Tensor] = []

  for _ in range(HORIZON):
    alive_at.append(alive.clone())
    action = policy()
    disturbances.append(auxiliary(env).detach().clone())
    actions.append(action.detach().clone())
    _, _, terminated, truncated, _ = env.step(action)
    snapshot = reader.take()
    states.append(snapshot.state)
    contacts.append(snapshot.contact)
    # The same rule ``Imagination.roll`` applies to its own mask: a step is paid
    # while the env was still in the window at the top of it, and the window
    # ends where the episode does or where the goal is replaced.
    paid = alive & torch.isfinite(snapshot.reward)
    real = real + torch.where(paid, snapshot.reward, torch.zeros_like(real))

    # Read before the reset below: a reset runs the command machine over the
    # whole batch (``manager_based_rl_env.py:449``) and would make every env
    # look as if its goal had just moved.
    switched = (_goal(env) - goal).abs().amax(-1) > _GOAL_EPS
    done = terminated | truncated
    alive = alive & ~done & ~switched

    ids = done.nonzero(as_tuple=False).squeeze(-1)
    if ids.numel():
      env.reset(env_ids=ids)
      policy.reset(ids)
    goal = _goal(env)

  recorded = _Recorded(
    x0=x0,
    contact=contact0,
    context=context,
    disturbance=torch.stack(disturbances, 1),
    actions=torch.stack(actions, 1),
  )
  # The two stub arms are rebuilt every window: the replay's cursor and the
  # held grip are properties of this window, not of the run.
  arms["environment"].world_model = _Replay(states, contacts)
  arms["no_change"].world_model = _NoChange(contact0)
  imagined = {
    key: _roll(arms[key], recorded) for key, _ in _ARMS
  }
  return Window(
    real=real,
    model=imagined["model"].returns,
    environment=imagined["environment"].returns,
    no_change=imagined["no_change"].returns,
    # Alive at the *top* of the last step, which is "paid the whole window". A
    # drop or a goal switch during the last step moves nothing: the window ends
    # before the state it would have affected.
    survived=alive_at[-1],
    paid_steps=imagined["model"].mask.sum(1),
  )


def _roll(arm, recorded: _Recorded):
  """Roll one window on one arm's own fake, from the state it was seeded at."""
  return arm.roll(
    recorded.x0,
    contact0=recorded.contact,
    context=recorded.context,
    disturbance=recorded.disturbance,
    actions=recorded.actions,
    horizon=HORIZON,
    discount=1.0,
  )


class _Replay:
  """The rollout fed the states the environment actually reached.

  The ceiling arm: the world model is skipped, so a low correlation here belongs
  to the reward pipeline, the termination model or the command machine, and no
  amount of state accuracy would fix it.
  """

  def __init__(self, states, contacts):
    self._states = states
    self._contacts = contacts
    self._step = 0

  def step(self, state, u, context, disturbance):
    j = self._step
    self._step += 1
    # ``logit`` of an exact 0 or 1 is an exact infinity, which ``sigmoid`` maps
    # back exactly: a merely large finite logit would leave dust that flips
    # ``found``-style terms near the boundary.
    return self._states[j], torch.logit(self._contacts[j])


class _NoChange:
  """``x1 = x`` and the grip it started with: imagination with no model at all."""

  def __init__(self, contact):
    self._contact = contact

  def step(self, state, u, context, disturbance):
    return state, torch.logit(self._contact)


def _goal(env) -> torch.Tensor:
  """The command term's goal in the world, ``(num_envs, 7)``: position, quaternion."""
  terms = env.command_manager.active_terms
  if len(terms) != 1:  # pragma: no cover - one command term in this task
    raise SystemExit(f"expected one command term, found {list(terms)}")
  term = env.command_manager.get_term(terms[0])
  return torch.cat((term.goal_pos.detach(), term.goal_quat.detach()), -1).clone()


# -- the verdict -------------------------------------------------------------


def _report(
  windows: list[Window],
) -> tuple[dict, bool, dict[str, torch.Tensor]]:
  real = torch.cat([w.real for w in windows])
  survived = torch.cat([w.survived for w in windows])
  arms = {key: torch.cat([getattr(w, key) for w in windows]) for key, _ in _ARMS}
  keep = survived & torch.isfinite(real)
  for value in arms.values():
    keep &= torch.isfinite(value)
  count = int(keep.sum())
  whole = int(survived.sum())
  error = 1.0 / math.sqrt(max(count - 1, 1))

  report: dict[str, float] = {
    "windows": len(real),
    "whole_window": whole,
    "ranked": count,
    "survived_fraction": whole / max(len(real), 1),
    "horizon": HORIZON,
  }
  print(
    f"\n{len(real)} windows of {HORIZON} steps; {whole} ran the whole window "
    f"under one goal ({100 * whole / max(len(real), 1):.1f} %), {count} ranked "
    f"(the rest carry a non-finite return)"
  )
  if count:
    chosen = real[keep]
    report["real/median"] = float(chosen.median())
    report["real/q25"] = float(chosen.quantile(0.25))
    report["real/q75"] = float(chosen.quantile(0.75))
    print(
      f"real return: median {report['real/median']:.3f}, interquartile "
      f"{report['real/q25']:.3f} .. {report['real/q75']:.3f}"
      "   (this spread is what a ranking has to resolve)"
    )
  paid = torch.cat([w.paid_steps for w in windows])[keep] if count else None
  report["paid_steps/mean"] = float(paid.float().mean()) if paid is not None else float("nan")
  print(
    f"imagined steps paid: {report['paid_steps/mean']:.1f} of {HORIZON}"
    "   (a model that predicts a drop early shortens its own return)"
  )

  print(f"\nspearman against the real {HORIZON}-step return, {count} windows")
  for key, label in _ARMS:
    value = spearman(arms[key], real, mask=keep)
    report[f"spearman/{key}"] = value
    note = (
      "  <- the ceiling: no world model, everything else real"
      if key == "environment"
      else ""
    )
    print(f"  {label:<12} {value:>7.3f} +-{error:.3f}{note}")

  # The share of the ranking that is actually there to be recovered. A model
  # that "beats no-change" by 0.02 on a question whose ceiling is 0.95 has done
  # very little, and the raw coefficients do not make that visible.
  recoverable = report["spearman/environment"] - report["spearman/no_change"]
  report["captured"] = (
    (report["spearman/model"] - report["spearman/no_change"]) / recoverable
    if recoverable > 0
    else float("nan")
  )
  if recoverable > 0:
    print(
      f"\nthe model captures {100 * report['captured']:.0f} % of the ranking "
      f"that is there to be captured ({recoverable:.3f} between no-change and "
      "the ceiling)"
    )

  # The same question with the starting state taken out. Over eight steps most
  # of a window's return is the goal error it began with, which no-change
  # reproduces for free -- so the plain coefficients above can be high while the
  # model contributes nothing. Regressing the no-change ordering out of both
  # sides leaves the part the dynamics decided. No-change's own partial is zero
  # by construction (it *is* the control), so the arms are compared against that
  # rather than against a share of a band.
  print(
    f"\nspearman with the no-change ordering removed, {count} windows"
    "\n  (what the dynamics decided, as opposed to where the window started)"
  )
  for key, label in _ARMS:
    if key == "no_change":
      print(f"  {label:<12} {'--':>7}     (it is the control)")
      continue
    value = partial_spearman(arms[key], real, arms["no_change"], mask=keep)
    report[f"partial/{key}"] = value
    print(f"  {label:<12} {value:>7.3f} +-{error:.3f}")
  ceiling_partial = report.get("partial/environment", float("nan"))
  model_partial = report.get("partial/model", float("nan"))
  if math.isfinite(ceiling_partial) and ceiling_partial > 0:
    report["partial/captured"] = model_partial / ceiling_partial
    print(
      f"\nof that, the model captures "
      f"{100 * report['partial/captured']:.0f} %"
      "   (against a no-change baseline of exactly zero)"
    )
  elif math.isfinite(ceiling_partial):
    print(
      "\n  !! the ceiling's own partial is not positive: even exact states "
      "leave no return ordering for the dynamics to explain, so this window "
      "length cannot test the model"
    )

  passed = _gate(report)
  report["passed"] = passed
  arrays = {"real": real, "survived": survived, **arms}
  return report, passed, arrays


def _gate(report: dict) -> bool:
  """Beat doing nothing, and point the right way.

  No absolute coefficient is required, for the same reason the accuracy gate
  carries no millimetre threshold: the number would be a statement about the
  author. What is required is that the model's ordering is better than the one
  an actor gets for free by assuming nothing changes, and that it is positive
  rather than inverted.

  The ceiling is checked too, but as an *explanation* rather than a criterion:
  when the environment arm does not beat no-change either, the ordering is not
  there to be recovered, and the model is not what failed.
  """
  model = report["spearman/model"]
  no_change = report["spearman/no_change"]
  ceiling = report["spearman/environment"]
  checks = {
    f"ranked rather than inverted: {model:.3f} > 0": model > 0,
    f"beats assuming nothing changes: {model:.3f} > {no_change:.3f}": (
      model > no_change
    ),
  }
  print()
  for name, ok in checks.items():
    print(f"  [{'ok' if ok else 'XX'}] {name}")
  if ceiling <= no_change:
    print(
      f"  !! the ceiling itself does not beat no-change ({ceiling:.3f} <= "
      f"{no_change:.3f}): the return over this window is not recoverable from "
      "the state at all, so what failed is the pipeline or the question, not "
      "the world model"
    )
  return all(checks.values())


if __name__ == "__main__":
  raise SystemExit(main())
