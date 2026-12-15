# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Stage-0 GPU probe: the four mechanisms the nine-family scene rests on.

Every assertion here was written *after* measuring the mechanism, and each one
locks in a fact that is invisible on CPU and silent in the sim if it regresses:

  1. **Per-world collision masking does not exist.** The collision-pair list is
     built once at ``put_model`` from the host model, with no world axis, and
     ``geom_contype`` tiles to ``(nworld,)`` -- which cannot even *express* a
     per-(world, geom) value. So deactivation cannot be "turn off object 3's
     contacts"; it has to be parking (tests 3-4).
  2. **``ngravcomp`` is frozen at spec compile.** Writing ``body_gravcomp`` on the
     compiled ``MjModel`` leaves it at 0, ``passive.py:871`` then never launches
     the kernel, and the per-world buffer is dead -- which looks exactly like
     "the parked object fell out of the world".
  3. **Parking holds and does not disturb the grasped object.**
  4. **The budget is known before flipping to K=9**, against mjwarp's 250 000
     broadphase threshold (``io.py:371``) and ``nconmax=180``.

One measurement shapes how the third one is written: **the sim is not
bit-reproducible run to run.** Rebuilding the identical K=1 scene three times and
stepping it 200 steps gave 4, 4 and 6 cube contacts; resetting one ``Simulation``
four times gave 7, 6, 5 and 6, with positions up to 1.7e-3 apart. Warm-start *is*
cleared on reset (``io.py:1621``), so this is contact-slot allocation being
atomically ordered, not stale state. Any "unchanged, bit-for-bit" claim about two
runs of this sim is unmeasurable; comparisons have to be calibrated against the
noise the sim shows against itself.

``slow`` because it builds real CUDA-graph sims and pollutes mujoco_warp global
state; skipped without a GPU.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.slow

if not torch.cuda.is_available():  # pragma: no cover - depends on the machine
  pytest.skip("requires CUDA", allow_module_level=True)

import mujoco_warp as mjwarp  # noqa: E402
from mjlab.scene import Scene, SceneCfg  # noqa: E402
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg  # noqa: E402

from stella_reorientation.assets.objects.inhand_object import object_cfg  # noqa: E402
from stella_reorientation.assets.robots import get_gaiapro_hand_cfg  # noqa: E402
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (  # noqa: E402
  GAIAPRO_POSE_REACH_CUBE_EDGE_M,
  GAIAPRO_POSE_REACH_CUBE_INIT_STATE,
  GAIAPRO_POSE_REACH_CUBE_MASS_KG,
  GAIAPRO_POSE_REACH_CUBE_ROBOT_INIT_STATE,
)

DEVICE = "cuda:0"
NUM_ENVS = 4
K = 2
# The tuned grasp is a pose, not a position: placing the cube at the grip *point*
# with an identity rotation leaves it sitting at an angle and the hand closes on
# nothing. Take both from the tuned state.
GRIP = (
  tuple(GAIAPRO_POSE_REACH_CUBE_INIT_STATE.pos),
  tuple(GAIAPRO_POSE_REACH_CUBE_INIT_STATE.rot),
)
PARK_POS = (0.0, 0.15, 0.85)
IDENTITY = (1.0, 0.0, 0.0, 0.0)
PARKED = (PARK_POS, IDENTITY)

BROADPHASE_NXN_LIMIT = 250_000  # mujoco_warp/_src/io.py:371
NCONMAX = 180  # pose_reach_env_cfg.py:184


class Probe:
  """A K-object GaiaPro scene plus the handles the assertions need."""

  def __init__(self, *, num_objects=K, gravcomp_in_spec=True, num_envs=NUM_ENVS):
    cfg = SceneCfg(num_envs=num_envs, env_spacing=2.0)
    cfg.entities = {"robot": get_gaiapro_hand_cfg()}
    for i in range(num_objects):
      # Deliberately the cube, from the *cube ladder* group rather than the
      # trained-family group: this probe is about K-object broadphase/BPS
      # capacity, and a primitive box keeps the collision maths out of the
      # measurement. The trained object can be a mesh (today a hammer) without
      # this scene changing.
      cfg.entities[f"object_{i}"] = object_cfg.get_inhand_object_cfg(
        edge_m=GAIAPRO_POSE_REACH_CUBE_EDGE_M,
        mass_kg=GAIAPRO_POSE_REACH_CUBE_MASS_KG,
      )
      cfg.entities[f"object_{i}"].init_state = copy.deepcopy(
        GAIAPRO_POSE_REACH_CUBE_INIT_STATE
      )
    # The *cube's* hand pose, not the trained family's: this scene's object is a
    # cube, and the cube's rollouts were validated at this grip. Taking the trained
    # group's robot state here silently downgraded the control grip to a generic
    # placeholder the day the trained object stopped being the cube -- and a scene
    # that grips loosely is a scene whose contact-slot noise swamps the comparison.
    cfg.entities["robot"].init_state = GAIAPRO_POSE_REACH_CUBE_ROBOT_INIT_STATE

    if gravcomp_in_spec:
      base_hook = cfg.spec_fn

      def spec_fn(spec, base_hook=base_hook):
        if base_hook is not None:
          base_hook(spec)
        for body in spec.bodies:  # MjsBody handles, not names
          if body.name.startswith("object_"):
            body.gravcomp = 1.0

      cfg.spec_fn = spec_fn

    self.scene = Scene(cfg, device=DEVICE)
    self.mj_model = self.scene.compile()
    self.sim = Simulation(
      num_envs=num_envs,
      cfg=SimulationCfg(
        nconmax=NCONMAX,
        njmax=1500,
        mujoco=MujocoCfg(timestep=0.01, iterations=10, ls_iterations=20),
      ),
      model=self.mj_model,
      device=DEVICE,
    )
    self.scene.initialize(
      mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data
    )
    self.q_adr = {}
    self.body_id = {}
    # Ordinal, NOT the global body id. ``set_gravcomp`` compares an env's active
    # object against this; comparing against ``body_id`` (24 for the cube here)
    # silently leaves every object at gravcomp=1, and the "parked" object floats
    # up out of the hand -- which reads as "the grip broke", not as "the write
    # missed".
    self.ordinal = {f"object_{i}": i for i in range(num_objects)}
    for i in range(num_objects):
      name = f"object_{i}"
      jid = next(
        j for j in range(self.mj_model.njnt)
        if self.mj_model.joint(j).name == f"{name}/cube_freejoint"
      )
      self.q_adr[name] = int(self.mj_model.jnt_qposadr[jid])
      self.body_id[name] = next(
        b for b in range(self.mj_model.nbody)
        if self.mj_model.body(b).name == f"{name}/cube"
      )
    self.geom_ids = {
      name: [
        g for g in range(self.mj_model.ngeom)
        if (self.mj_model.geom(g).name or "").startswith(f"{name}/")
      ]
      for name in self.body_id
    }
    # qvel is 6 per free joint and starts after the robot's 21 hinge dofs.
    self.v_adr = {n: a - 21 for n, a in self.q_adr.items()}

  def place(self, poses, env_ids=None):
    """Write free-joint poses and zero their velocities -- the reset-event write."""
    ids = torch.arange(self.sim.num_envs, device=DEVICE) if env_ids is None else env_ids
    for name, (pos, quat) in poses.items():
      a, v = self.q_adr[name], self.v_adr[name]
      q = torch.zeros((len(ids), 7), device=DEVICE)
      q[:, :3] = torch.tensor(pos, device=DEVICE)
      q[:, 3:] = torch.tensor(quat, device=DEVICE)
      self.sim.data.qpos[ids[:, None], torch.arange(a, a + 7, device=DEVICE)] = q
      self.sim.data.qvel[ids[:, None], torch.arange(v, v + 6, device=DEVICE)] = 0.0

  def set_gravcomp(self, active_of_env):
    """Per-world gravcomp: the object an env *holds* is not held up by antigravity.

    ``active_of_env[e]`` is the ordinal of the object env ``e`` grips; every other
    object is parked and gets ``gravcomp = 1``. This is the one per-world write in
    the design, and the reason parking works at all (``passive.py:291``).
    """
    self.sim.expand_model_fields(["body_gravcomp"])
    active = torch.as_tensor(active_of_env, device=DEVICE)
    for name, body in self.body_id.items():
      self.sim.model.body_gravcomp[:, body] = (active != self.ordinal[name]).float()

  def reset(self, poses, env_ids=None):
    """``sim.reset`` + the scene keyframe + explicit object poses.

    ``sim.reset`` alone restores ``qpos0``, which for the robot is *all-zero joint
    angles* (a wide-open hand, not the grasp) -- the tuned grip lives in the
    keyframe. In the real env the ``reset_robot_joints`` event does this; here it
    is done inline because the probe has no managers.
    """
    ids = torch.arange(self.sim.num_envs, device=DEVICE) if env_ids is None else env_ids
    self.sim.reset(ids)
    key = torch.tensor(self.mj_model.key_qpos[0], dtype=torch.float32, device=DEVICE)
    self.sim.data.qpos[ids] = key
    if poses:
      self.place(poses, ids)
    self.sim.forward()

  def step(self, n):
    for _ in range(n):
      self.sim.step()

  def contacts(self, names):
    """``(geom_pairs, dists)`` for contacts touching any geom of ``names``."""
    nacon = int(self.sim.data.nacon.cpu().numpy()[0])
    if nacon == 0:
      return np.zeros((0, 2), dtype=np.int64), np.zeros(0)
    geom = self.sim.data.contact.geom.cpu().numpy()[:nacon]
    dist = self.sim.data.contact.dist.cpu().numpy()[:nacon]
    wanted = {g for name in names for g in self.geom_ids[name]}
    hit = np.isin(geom[:, 0], list(wanted)) | np.isin(geom[:, 1], list(wanted))
    return geom[hit], dist[hit]

  def park(self, names):
    """Hold ``names`` stationary at the park pose, with only ``object_0`` gripped."""
    self.place({name: PARKED for name in names})
    self.set_gravcomp([self.ordinal["object_0"]] * self.sim.num_envs)


# ---------------------------------------------------------------------------
# 1. Per-world collision masking does not exist
# ---------------------------------------------------------------------------


def test_pair_list_has_no_world_axis() -> None:
  """There is no per-world collision-pair list to mask.

  ``nxn_geom_pair_filtered`` is 1-D: every world evaluates the *same* geom pairs.
  A per-env ``contype`` would have nothing to index into.
  """
  probe = Probe()
  pairs = probe.sim.wp_model.nxn_geom_pair_filtered
  assert pairs.ndim == 1, (
    f"nxn_geom_pair_filtered has shape {pairs.shape}; if a world axis appeared, "
    f"per-world pair masking may have become possible -- revisit the parking design"
  )
  assert pairs.shape[0] > 0


def test_contype_cannot_be_expressed_per_world() -> None:
  """mjlab's own expansion cannot tile ``geom_contype`` per (world, geom).

  ``expand_model_fields`` sets ``new_shape[0] = nworld``, so a 1-D field loses its
  geom axis: ``geom_contype`` comes out ``(nworld,)``, not ``(nworld, ngeom)``.
  Even the machinery for expressing the idea does not exist.
  """
  probe = Probe()
  assert probe.sim.wp_model.geom_contype.shape == (probe.mj_model.ngeom,)
  probe.sim.expand_model_fields(["geom_contype", "body_gravcomp"])
  assert probe.sim.wp_model.geom_contype.shape == (NUM_ENVS,)
  # body_gravcomp, which IS per-world, keeps its body axis.
  assert probe.sim.wp_model.body_gravcomp.shape == (NUM_ENVS, probe.mj_model.nbody)


def test_contype_is_consumed_once_at_model_load() -> None:
  """Positive control: contype *works*, just once, at ``put_model`` time.

  Zeroing the collision geom's contype/conaffinity on the host model and rebuilding
  drops exactly the pairs that geom contributed -- proof the field is live at load
  and frozen afterwards, which is why parking (not masking) is the mechanism.
  """
  probe = Probe()
  before = probe.sim.wp_model.nxn_geom_pair_filtered.shape[0]
  geom = probe.geom_ids["object_1"]
  assert geom, "object_1 has no collision geom to mask"
  for g in geom:
    probe.mj_model.geom_contype[g] = 0
    probe.mj_model.geom_conaffinity[g] = 0
  after = mjwarp.put_model(probe.mj_model).nxn_geom_pair_filtered.shape[0]
  assert after < before, (
    f"zeroing contype left the pair count at {after}; contype is not being consumed "
    f"at load and this probe is not measuring what it claims"
  )


# ---------------------------------------------------------------------------
# 2. gravcomp must be authored in the spec
# ---------------------------------------------------------------------------


def test_gravcomp_needs_the_spec_and_the_per_world_buffer_is_live() -> None:
  """``ngravcomp`` gates the kernel at compile time; the per-world value then holds.

  Both directions in one test, so it doubles as its own sensitivity check: the
  gravcomp'd worlds hold to *exactly* zero drift over 300 steps, and the world
  where the same body is switched back to 0 falls.
  """
  off = Probe(gravcomp_in_spec=False)
  assert off.mj_model.ngravcomp == 0, (
    "ngravcomp is already non-zero without the spec hook -- some asset now authors "
    "gravcomp, and the hook may be redundant"
  )

  probe = Probe(gravcomp_in_spec=True)
  assert probe.mj_model.ngravcomp == K, (
    f"ngravcomp={probe.mj_model.ngravcomp}; the spec hook did not take"
  )

  # Envs 0 and 2 grip object_0, so object_1 is parked there; envs 1 and 3 grip
  # object_1, so it is the one *not* compensated -- and must fall.
  probe.set_gravcomp([0, 1, 0, 1])
  probe.reset({"object_1": PARKED})
  start = probe.sim.data.xpos[:, probe.body_id["object_1"]].clone()
  probe.step(300)
  end = probe.sim.data.xpos[:, probe.body_id["object_1"]]
  drift = (end - start).abs().max(dim=1).values.cpu().numpy()

  held = [0, 2]
  free = [1, 3]
  assert (drift[held] < 1e-9).all(), f"parked drift {drift[held]} is not zero"
  assert (drift[free] > 0.1).all(), (
    f"drift {drift[free]} -- the un-gravcomp'd worlds should have fallen, so this "
    f"probe would not have detected a broken gravcomp"
  )


# ---------------------------------------------------------------------------
# 3. Parking holds, and does not disturb the grasp
# ---------------------------------------------------------------------------


def test_parked_object_never_enters_the_contact_table() -> None:
  """The parked peer is invisible to the solver -- and the scene really is gripping.

  The grip assertion is not decoration: a scene where the hand holds nothing has
  zero contacts for *every* object, so without it this test passes for the wrong
  reason exactly when the parking setup breaks.
  """
  probe = Probe()
  probe.set_gravcomp([0, 0, 0, 0])
  probe.reset({"object_0": GRIP, "object_1": PARKED})
  probe.step(200)
  held, _ = probe.contacts(["object_0"])
  parked, _ = probe.contacts(["object_1"])
  assert len(held) > 0, "the control scene is not even gripping anything"
  assert len(parked) == 0, f"parked object_1 appears in {len(parked)} contacts"


REBUILDS = 4


def _grasp_after(num_objects, steps=200):
  """Step a fresh scene and report where the grasped cube ended up."""
  probe = Probe(num_objects=num_objects)
  poses = {"object_0": GRIP}
  if num_objects > 1:
    poses["object_1"] = PARKED
  probe.set_gravcomp([0] * NUM_ENVS)
  probe.reset(poses)
  probe.step(steps)
  held, _ = probe.contacts(["object_0"])
  parked = probe.contacts(["object_1"])[0] if num_objects > 1 else None
  xpos = probe.sim.data.xpos[:, probe.body_id["object_0"]].cpu().numpy().copy()
  return xpos, held, parked


def test_parking_does_not_perturb_the_grasped_object() -> None:
  """A parked peer must move the grasp no more than the sim moves itself.

  This test was first written as "the active object's contacts are **bit-identical**
  to the K=1 baseline", and measurement killed that criterion: rebuilding the
  *identical* K=1 scene three times and stepping it gave 4, 4 and 6 cube contacts
  and final positions up to 1.5e-3 apart, and resetting one ``Simulation`` four
  times gave 7, 6, 5 and 6 contacts. Warm-start is cleared on reset
  (``io.py:1621``), so this is contact-slot allocation being atomically ordered --
  mjwarp simply is not bit-reproducible run to run. Nothing about parking, and no
  test that compares two runs of it, can be exact.

  So the test calibrates against the sim's own noise: rebuild the solo scene and
  the parked-peer scene ``REBUILDS`` times each, and require the parked peer to
  shift the grasp by no more than twice the spread the sim shows against *itself*.
  If the sim ever becomes deterministic the noise floor goes to zero and the
  comparison becomes exact again, which is the right way for this to tighten.

  What it catches is the failure that matters: the parked body drifting into the
  hand and quietly altering the grasp.
  """
  def spread(runs):
    return max(
      float(np.abs(a[0] - b[0]).max())
      for i, a in enumerate(runs)
      for b in runs[i + 1:]
    )

  solo = [_grasp_after(1) for _ in range(REBUILDS)]
  peer = [_grasp_after(2) for _ in range(REBUILDS)]

  for _, held, _ in solo:
    assert len(held) > 0, "the control scene is not even gripping anything"
  for _, held, parked in peer:
    assert len(held) > 0, "the scene with a parked peer is not gripping anything"
    assert len(parked) == 0, f"parked object entered {len(parked)} contacts"

  noise = spread(solo)
  cross = spread(solo + peer)
  assert cross <= 2 * noise + 1e-9, (
    f"adding a parked peer moved the grasped cube {cross:.3e} m, beyond twice the "
    f"{noise:.3e} m the sim moves an *identical* scene rebuilt from scratch -- "
    f"parking is perturbing the grasp"
  )


# ---------------------------------------------------------------------------
# 4. Budget, before flipping to K=9
# ---------------------------------------------------------------------------


def test_pair_and_contact_budget_stays_under_the_broadphase_switch() -> None:
  """Nine families must not push mjwarp onto the SAP broadphase.

  Crossing 250 000 pairs (``io.py:371``) silently changes the broadphase *and* the
  contact ordering, which would make a K=9 run incomparable with the K=1 baseline.
  The measured K=9 count is far below the gate -- this test keeps it that way.
  """
  from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
    NUM_SHAPES,
  )

  probe = Probe()
  pairs_k = probe.sim.wp_model.nxn_geom_pair_filtered.shape[0]
  # Each extra object contributes a fixed number of filtered pairs; extrapolate
  # rather than building a nine-object scene on every test run.
  per_object = pairs_k - Probe(num_objects=1).sim.wp_model.nxn_geom_pair_filtered.shape[0]
  projected = pairs_k + per_object * (NUM_SHAPES - K)
  assert projected < BROADPHASE_NXN_LIMIT, (
    f"K={NUM_SHAPES} projects to ~{projected} geom pairs, at or above mjwarp's "
    f"{BROADPHASE_NXN_LIMIT} switch to SAP_TILE -- broadphase and contact ordering "
    f"would change"
  )

  peak = 0
  probe2 = Probe()
  probe2.set_gravcomp([0, 0, 0, 0])
  probe2.reset({"object_0": GRIP, "object_1": PARKED})
  for _ in range(200):
    probe2.sim.step()
    peak = max(peak, int(probe2.sim.data.nacon.cpu().numpy()[0]))
  assert peak < NCONMAX * NUM_ENVS, (
    f"peak nacon {peak} over {NUM_ENVS} worlds approaches nconmax={NCONMAX}/world"
  )
  print(
    f"\n  budget: K={NUM_SHAPES} projects to ~{projected} geom pairs "
    f"(< {BROADPHASE_NXN_LIMIT}); peak nacon {peak} over {NUM_ENVS} envs "
    f"({peak / NUM_ENVS:.1f}/world vs nconmax {NCONMAX})"
  )
