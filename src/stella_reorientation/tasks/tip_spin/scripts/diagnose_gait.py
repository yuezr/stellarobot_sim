#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Is the learned behaviour a single rotation stroke, or a sustained gait?

User observation from watching the video: the policy gets one good rotation in,
then over-squeezes or loses the re-balance position and drops -- i.e. it never
learned a repeatable cycle. The aggregate metrics cannot distinguish those two
stories: a sustained 1.09 rad/s over 4.3 s and a fast opening stroke followed by
a stall both integrate to ~0.7 revolutions per episode.

Binning spin rate by step-WITHIN-episode separates them. A gait holds its rate
roughly flat across the episode; a single stroke peaks early and decays.

Also logs, per step-within-episode: how many fingertips are in contact (does the
grip progressively close = over-squeezing?) and the joint-space distance from the
initial grasp (does the hand ratchet away and never return?).
"""

import argparse
import math
from dataclasses import asdict

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from stella_reorientation.tasks.reorient.mdp.metrics import fingertip_contact_count
from stella_reorientation.tasks.tip_spin.mdp import metrics as tm
from stella_reorientation.tasks.tip_spin.mdp.spin_state import get_tip_spin_state
from stella_reorientation.tasks.tip_spin.tooling.task_resolution import infer_task

_P = argparse.ArgumentParser(description=__doc__)
_P.add_argument("checkpoint")
_P.add_argument("--num-envs", type=int, default=512)
_P.add_argument("--steps", type=int, default=900)
_P.add_argument("--bins", type=int, default=10)
_P.add_argument(
  "--task",
  default=None,
  help="reference env task id; default: inferred from the checkpoint path. "
  "The env sets which axis spin is measured about, so a +X policy evaluated "
  "in the +Z env reports its rotation about the wrong axis.",
)
_A = _P.parse_args()
CK, N, STEPS, NBIN = _A.checkpoint, _A.num_envs, _A.steps, _A.bins

TASK = _A.task or infer_task(CK)
print(f"reference env: {TASK}")

_cfg = load_env_cfg(TASK)
_cfg.scene.num_envs = N
env = ManagerBasedRlEnv(cfg=_cfg, device="cuda:0")
agent_cfg = load_rl_cfg(TASK)
wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(
  wrapped, asdict(agent_cfg), device="cuda:0"
)
runner.load(CK, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

# Bin edges must follow the env's real horizon. Hardcoding 100 silently folded
# every step past 90 into the last bin once the episode became 300 steps, which
# made a sustained policy read as a decayed one.
EP_STEPS = float(round(env.max_episode_length))
print(f"episode length: {EP_STEPS:.0f} steps ({NBIN} bins of {EP_STEPS/NBIN:.0f})")

robot = env.scene["robot"]
q0 = robot.data.default_joint_pos.clone()

acc = {k: [[] for _ in range(NBIN)] for k in ("rate", "tips", "qdist", "tilt", "alive")}
obs, _ = wrapped.reset()

for t in range(STEPS):
  with torch.no_grad():
    a = policy(obs)
  obs, _, dones, _ = wrapped.step(a)

  step_in_ep = env.episode_length_buf.clone()
  st = get_tip_spin_state(env)
  rate = tm.spin_rate_rad_s(env)
  tips = fingertip_contact_count(env)
  qd = (robot.data.joint_pos - q0).abs().mean(dim=-1)
  tilt = torch.acos(st.cos_tilt.clamp(-1, 1)) * 180.0 / math.pi

  if t > 150:  # let the synchronized start wash out
    b = (step_in_ep.float() / EP_STEPS * NBIN).long().clamp(0, NBIN - 1)
    for i in range(NBIN):
      m = b == i
      if m.any():
        acc["rate"][i].append(float(rate[m].mean()))
        acc["tips"][i].append(float(tips[m].mean()))
        acc["qdist"][i].append(float(qd[m].mean()))
        acc["tilt"][i].append(float(tilt[m].mean()))
        acc["alive"][i].append(int(m.sum()))

print()
print("SPIN RATE AND GRIP vs POSITION WITHIN EPISODE")
print(f"{'ep step':>10} {'rate':>8} {'tips':>7} {'|q-q0|':>8} {'tilt':>7} {'n':>8}")
print("-" * 56)
for i in range(NBIN):
  if not acc["rate"][i]:
    continue
  lo, hi = int(i * EP_STEPS / NBIN), int((i + 1) * EP_STEPS / NBIN)
  print(
    f"{lo:>4}-{hi:<5} {np.mean(acc['rate'][i]):8.3f} {np.mean(acc['tips'][i]):7.2f} "
    f"{np.mean(acc['qdist'][i]):8.4f} {np.mean(acc['tilt'][i]):7.1f} "
    f"{int(np.sum(acc['alive'][i])):8d}"
  )

r = [np.mean(acc["rate"][i]) for i in range(NBIN) if acc["rate"][i]]
print()
print(f"rate  first bin={r[0]:.3f}  peak={max(r):.3f}  last bin={r[-1]:.3f}")
print(f"      last/peak = {r[-1] / max(r):.2f}   (near 1.0 = sustained gait,")
print("                                    well below 1.0 = single stroke)")
tp = [np.mean(acc["tips"][i]) for i in range(NBIN) if acc["tips"][i]]
qd = [np.mean(acc["qdist"][i]) for i in range(NBIN) if acc["qdist"][i]]
print(f"tips  {tp[0]:.2f} -> {tp[-1]:.2f}   (rising = progressive squeeze)")
print(f"|q-q0| {qd[0]:.4f} -> {qd[-1]:.4f}   (rising = hand ratchets away from grasp)")
