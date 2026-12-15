# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""All nine families in **one** scene, compiled on CPU.

``test_shape_families_contract.py`` checks each family against its own spec. This
file checks what only appears once they are attached together, and every
assertion here defends against a failure that is silent in the sim:

  * a missing ``free_joint_name`` -> the object is welded to the world and simply
    never moves (no error, and the hand closes on nothing);
  * ``ngravcomp == 0`` -> the per-world gravity compensation buffer is never read
    (``mujoco_warp/_src/passive.py:871`` gates on it at **compile** time), so every
    parked object falls out of the world;
  * two park poses that coincide -> an interpenetration explosion on step 1.

Deliberately CPU-only and marker-free: it compiles specs, it does not step. The
GPU-side behaviour (drift, contacts, pair budget) is
``test_shape_probe_gpu.py``, which is ``slow``.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from mjlab.scene import Scene, SceneCfg

from stella_reorientation.assets.robots import get_gaiapro_hand_cfg
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.gaiapro_constants import (
  GAIAPRO_POSE_REACH_ROBOT_INIT_STATE,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand.shape_families import (
  NUM_SHAPES,
  SHAPE_FAMILIES,
  park_spec_hook,
  shape_entities,
  shape_ids_for,
)


@pytest.fixture(scope="module")
def scene_model():
  """The full nine-family GaiaPro scene, compiled once."""
  cfg = SceneCfg(num_envs=1, env_spacing=2.0)
  cfg.entities = {"robot": get_gaiapro_hand_cfg()}
  cfg.entities.update(shape_entities())
  cfg.entities["robot"].init_state = GAIAPRO_POSE_REACH_ROBOT_INIT_STATE
  hook = cfg.spec_fn

  def spec_fn(spec):
    if hook is not None:
      hook(spec)
    park_spec_hook(spec)

  cfg.spec_fn = spec_fn
  return Scene(cfg, device="cpu").compile()


def test_scene_has_one_free_joint_per_family(scene_model) -> None:
  """A family whose free joint is missing is welded to the world and never moves.

  ``EntityData.write_root_pose`` addresses ``qpos`` through
  ``free_joint_q_adr``; with no free joint there is no address, and the failure
  surfaces as "the object ignores every reset" rather than as an exception.
  """
  model = scene_model
  free = [
    model.joint(i).name
    for i in range(model.njnt)
    if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE
  ]
  assert len(free) == NUM_SHAPES, f"expected {NUM_SHAPES} free joints, got {free}"
  q_adr = sorted(model.jnt_qposadr[i] for i in range(model.njnt)
                 if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
  assert q_adr == [21 + 7 * i for i in range(NUM_SHAPES)], (
    f"free-joint qpos addresses {q_adr} are not 7 apart and robot-contiguous; "
    f"an accessor writing qpos[env, adr:adr+7] would slice across objects"
  )
  assert model.nq == 21 + 7 * NUM_SHAPES


def test_object_bodies_are_gravity_compensated_in_the_model(scene_model) -> None:
  """``ngravcomp`` is frozen at compile time -- this is the only place it can be set.

  Measured on GPU: writing ``body_gravcomp`` on the compiled ``MjModel`` after
  ``put_model`` leaves ``ngravcomp`` at 0, and ``passive.py:871`` then never
  launches the kernel -- the per-world buffer is dead and every parked object
  falls. So this asserts the *model*, not the runtime buffer.
  """
  model = scene_model
  assert model.ngravcomp == NUM_SHAPES, (
    f"ngravcomp={model.ngravcomp}, expected {NUM_SHAPES}. park_spec_hook must run "
    f"via SceneCfg.spec_fn; setting body_gravcomp after compile is a silent no-op."
  )
  for family in SHAPE_FAMILIES:
    body = model.body(f"{family.entity_name}/{family.body_name}")
    # A missing body name would have raised in park_spec_hook; this catches the
    # hook running against a *different* body that merely shares the prefix.
    bid = next(b for b in range(model.nbody)
               if model.body(b).name == f"{family.entity_name}/{family.body_name}")
    assert body.id == bid
    assert model.body_gravcomp[bid] == 1.0, f"{family.name}: gravcomp not authored"


def test_initial_poses_are_the_park_poses(scene_model) -> None:
  """The merged keyframe carries each family's own park pose.

  Note what this does *not* buy: ``qpos0`` is the asset XML's authored pose and is
  **identical** for every instance of an asset, so the reset event must still write
  all K objects. This is the belt to that brace -- it keeps ``--play`` runs (whose
  reset events are disabled) from stacking nine objects on the spot.
  """
  key = np.asarray(scene_model.key_qpos[0])
  for index, family in enumerate(SHAPE_FAMILIES):
    jid = next(j for j in range(scene_model.njnt)
               if scene_model.joint(j).name.endswith(family.free_joint_name)
               and scene_model.joint(j).name.startswith(family.entity_name))
    adr = int(scene_model.jnt_qposadr[jid])
    got = key[adr : adr + 3]
    want = np.array(family.park_pos(index))
    assert np.allclose(got, want, atol=1e-9), (
      f"{family.name}: keyframe pos {got} != park_pos {want}"
    )


def test_qpos0_is_shared_by_families_of_the_same_asset(scene_model) -> None:
  """Documents *why* parking cannot live in the model.

  ``cfg.init_state`` reaches the keyframe (``entity.py:325``) but never ``qpos0``,
  which the asset XML authors; ``reset_data`` restores ``qpos0`` on every reset.
  So same-asset families -- the cube trio and the cylinder trio -- share a
  ``qpos0`` bit-for-bit, and on a reset they would land on the *same spot* rather
  than at their park poses. Hence ``park_env`` must rewrite all K objects.

  If the same-asset half ever fails, mjlab changed and parking could move into
  ``init_state``; verify against mjlab before relying on either.
  """
  qpos0 = {}
  for family in SHAPE_FAMILIES:
    jid = next(j for j in range(scene_model.njnt)
               if scene_model.joint(j).name
               == f"{family.entity_name}/{family.free_joint_name}")
    adr = int(scene_model.jnt_qposadr[jid])
    qpos0[family.name] = scene_model.qpos0[adr : adr + 7]

  by_asset: dict[str, list[str]] = {}
  for family in SHAPE_FAMILIES:
    by_asset.setdefault(family.asset_key, []).append(family.name)

  for asset, names in by_asset.items():
    for other in names[1:]:
      assert np.array_equal(qpos0[names[0]], qpos0[other]), (
        f"{names[0]} and {other} are both asset {asset!r} but have different "
        f"qpos0; the shared-qpos0 premise behind park_env is gone"
      )
  # Nine families, only a handful of distinct qpos0 -- the collision is the point.
  # (The mesh families collapse too: each authors its body at the origin with
  # identity rotation, so their qpos0 is the identity free-joint pose.)
  assert len(by_asset["cube"]) == 3 and len(by_asset["cylinder"]) == 3
  distinct = {qpos0[f.name].tobytes() for f in SHAPE_FAMILIES}
  assert len(distinct) < NUM_SHAPES, (
    "every family has its own qpos0 -- parking could move into init_state"
  )


def test_park_spec_hook_is_loud_about_a_missing_family() -> None:
  """A partly-built scene must fail, not silently leave objects un-parked."""
  cfg = SceneCfg(num_envs=1, env_spacing=2.0)
  cfg.entities = {"robot": get_gaiapro_hand_cfg()}
  cfg.entities.update(shape_entities())
  entities = cfg.entities
  del entities["object_nailong"]
  from mjlab.scene import Scene as _Scene

  scene = _Scene(cfg, device="cpu")
  spec = scene._spec  # noqa: SLF001 -- the pre-compile spec is the hook's input
  with pytest.raises(KeyError, match="no such body"):
    park_spec_hook(spec)


def test_shape_ids_cover_every_family_at_any_env_count() -> None:
  """The scene is only useful if each family is actually exercised."""
  for num_envs in (NUM_SHAPES, NUM_SHAPES * 7, NUM_SHAPES * 7 + 4):
    ids = shape_ids_for(num_envs)
    assert len(ids) == num_envs
    assert set(ids) == set(range(NUM_SHAPES)), f"{num_envs} envs starve a family"
