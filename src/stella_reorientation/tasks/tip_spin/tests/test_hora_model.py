# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contracts for the HORA two-stage actor.

All CPU, no simulation. The expensive failures this guards against are the
quiet ones: a history tensor un-flattened with the right shape and the wrong
semantics, or a stage-2 run whose "frozen" teacher is quietly still learning.
Both train without error and produce a worse policy, so neither shows up
anywhere except in a result that is hard to attribute.
"""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from stella_reorientation.rl.hora.models import (
  HoraActor,
  ProprioAdaptTConv,
  temporal_out_len,
  unflatten_history,
)

_T = 30
_ACTOR_FRAMES = 5
_TERMS = 3
_JOINTS = 16
_PROPRIO = _TERMS * _T * _JOINTS  # 1440, the full history group
_ACTOR_IN = _ACTOR_FRAMES * _TERMS * _JOINTS  # 240, what the actor MLP reads
_PRIV = 9
_ACTIONS = 16
_DIST = {"class_name": "SoftplusGaussianDistribution", "init_std": 0.5, "min_std": 0.2}


def _obs(n: int = 4) -> TensorDict:
  return TensorDict(
    {
      "policy": torch.randn(n, _PROPRIO),
      "priv_info": torch.randn(n, _PRIV),
      "critic": torch.randn(n, 556),
    },
    batch_size=[n],
  )


def _actor(stage: str = "stage1", **kwargs) -> HoraActor:
  kwargs.setdefault("actor_frames", _ACTOR_FRAMES)
  return HoraActor(
    _obs(),
    {"actor": ["policy", "priv_info"], "critic": ["critic"]},
    "actor",
    _ACTIONS,
    hidden_dims=(64, 32),
    obs_normalization=True,
    distribution_cfg=dict(_DIST),
    stage=stage,
    history_length=_T,
    num_proprio_terms=_TERMS,
    **kwargs,
  )


# --- history layout -------------------------------------------------------


def test_unflatten_recovers_frames_not_just_shape():
  """The one silent-failure mode in this file.

  mjlab flattens each term's ``(N, H, D)`` history to ``(N, H*D)`` and only then
  concatenates terms, so the vector is TERM-major with each term internally
  time-major. A bare ``view(N, T, -1)`` yields the correct shape while mixing
  three different timestamps into every "frame" -- nothing raises, and the
  policy simply trains worse.

  Encodes ``(term, time, joint)`` as ``100*term + 10*time + joint`` so a wrong
  regrouping is arithmetically visible rather than merely unequal.
  """
  n, terms, t, joints = 2, 3, 4, 3
  per_term = []
  for term in range(terms):
    buf = torch.zeros(n, t, joints)
    for time in range(t):
      for joint in range(joints):
        buf[:, time, joint] = 100 * term + 10 * time + joint
    per_term.append(buf.reshape(n, -1))  # mjlab's per-term flatten
  flat = torch.cat(per_term, dim=-1)  # then concatenate terms

  out = unflatten_history(flat, num_terms=terms, history_length=t)

  assert out.shape == (n, t, terms * joints)
  for time in range(t):
    expected = torch.tensor(
      [100 * term + 10 * time + joint for term in range(terms) for joint in range(joints)],
      dtype=torch.float,
    )
    torch.testing.assert_close(out[0, time], expected)


def test_unflatten_rejects_a_width_that_does_not_divide():
  with pytest.raises(ValueError, match="not divisible"):
    unflatten_history(torch.zeros(2, 100), num_terms=3, history_length=30)


# --- temporal conv geometry ----------------------------------------------


@pytest.mark.parametrize(
  "history_length,expected", [(25, 1), (29, 3), (30, 3), (32, 4), (40, 8)]
)
def test_temporal_out_len_matches_the_measured_stack(history_length, expected):
  """MEASURED by running the conv stack; the reference's hardcoded 3 is T=30."""
  assert temporal_out_len(history_length) == expected

  conv = ProprioAdaptTConv(obs_per_step=48, history_length=history_length, latent_dim=8)
  assert conv(torch.zeros(2, history_length, 48)).shape == (2, 8)


def test_temporal_out_len_rejects_too_short_a_window():
  with pytest.raises(ValueError, match="at least 25"):
    temporal_out_len(24)


# --- construction ---------------------------------------------------------


def test_stage1_has_no_adaptation_module_and_stage2_does():
  assert not hasattr(_actor("stage1"), "adapt_tconv")
  assert hasattr(_actor("stage2"), "adapt_tconv")


def test_actor_mlp_consumes_recent_frames_plus_latent_not_the_whole_history():
  """The actor's window and the estimator's are DIFFERENT numbers.

  Matching the HORA reference, where the actor reads a 3-frame ``obs_buf`` while
  ``adapt_tconv`` reads a separate 30-frame buffer. Giving the actor the full
  window inflates its first layer 5.8x, and MEASURED that produced incoherent
  agitation: 43 % of envs within 30 deg of the commanded axis at coherence 0.261
  by iteration 250, against 100 % / 0.591 for the +Z_slow baseline. An ablation
  ruled out the physics, so this is the assertion that pins the cause.
  """
  actor = _actor("stage1")

  assert actor.actor_input_dim == _ACTOR_IN
  assert actor.obs_dim == _ACTOR_IN  # normalizer sized for the slice
  assert actor._get_latent_dim() == _ACTOR_IN + actor.latent_dim
  assert actor.mlp[0].in_features == _ACTOR_IN + actor.latent_dim
  # The whole point: strictly smaller than the full history.
  assert actor.mlp[0].in_features < _PROPRIO


def test_the_actor_reads_the_newest_frames_not_the_oldest():
  """Slicing the wrong end would feed the actor 1.25 s-stale observations."""
  actor = _actor("stage1", actor_frames=2)
  n = 3
  # Encode the frame index in every element so the slice is identifiable.
  hist = torch.zeros(n, _T, _TERMS * _JOINTS)
  for t in range(_T):
    hist[:, t, :] = float(t)
  flat = (
    hist.reshape(n, _T, _TERMS, _JOINTS)
    .permute(0, 2, 1, 3)
    .reshape(n, -1)
  )
  obs = TensorDict({"policy": flat, "priv_info": torch.zeros(n, _PRIV)}, batch_size=[n])

  frames = actor.actor_frames_flat(obs).reshape(n, 2, _TERMS * _JOINTS)
  assert frames[0, 0, 0].item() == float(_T - 2)
  assert frames[0, 1, 0].item() == float(_T - 1)


def test_the_adaptation_module_still_reads_the_full_window():
  """The long window must reach the estimator even though the actor is short."""
  actor = _actor("stage2")
  history = actor.normalized_history(_obs(4))
  assert history.shape == (4, _T, _TERMS * _JOINTS)


def test_actor_frames_must_fit_inside_the_history():
  with pytest.raises(ValueError, match="actor_frames"):
    _actor("stage1", actor_frames=31)
  with pytest.raises(ValueError, match="actor_frames"):
    _actor("stage1", actor_frames=0)


def test_obs_groups_are_split_by_name_not_position():
  """Reversing the declared order must not swap which branch is which."""
  actor = HoraActor(
    _obs(),
    {"actor": ["priv_info", "policy"], "critic": ["critic"]},
    "actor",
    _ACTIONS,
    hidden_dims=(64, 32),
    distribution_cfg=dict(_DIST),
    history_length=_T,
    actor_frames=_ACTOR_FRAMES,
    num_proprio_terms=_TERMS,
  )
  assert actor.obs_groups == ["policy", "priv_info"]
  assert actor.obs_dim == _ACTOR_IN


def test_rejects_an_actor_set_without_the_privileged_group():
  with pytest.raises(ValueError, match="exactly two actor observation groups"):
    HoraActor(
      _obs(),
      {"actor": ["policy"], "critic": ["critic"]},
      "actor",
      _ACTIONS,
      distribution_cfg=dict(_DIST),
      history_length=_T,
    )


def test_rejects_a_history_length_the_group_cannot_hold():
  with pytest.raises(ValueError, match="not divisible"):
    HoraActor(
      _obs(),
      {"actor": ["policy", "priv_info"], "critic": ["critic"]},
      "actor",
      _ACTIONS,
      distribution_cfg=dict(_DIST),
      history_length=7,
      num_proprio_terms=_TERMS,
    )


def test_rejects_an_unknown_stage():
  with pytest.raises(ValueError, match="stage1"):
    _actor("stage3")


# --- forward and gradients ------------------------------------------------


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_forward_produces_actions(stage):
  actor = _actor(stage)
  out = actor(_obs(5))
  assert out.shape == (5, _ACTIONS)
  assert torch.isfinite(out).all()


def test_stage1_gradient_reaches_the_privileged_encoder():
  actor = _actor("stage1")
  actor(_obs(4)).sum().backward()
  assert actor.env_mlp[0].weight.grad is not None
  assert actor.env_mlp[0].weight.grad.abs().sum() > 0


def test_stage2_freeze_leaves_only_the_adaptation_module_trainable():
  """The most likely stage-2 bug, and it presents as 'stage 2 works great'.

  If the actor MLP is still learning, stage 2 is quietly fine-tuning the policy
  rather than fitting an estimator to a fixed teacher -- the loss falls faster
  and the validated stage-1 behaviour is gone.
  """
  actor = _actor("stage2")
  actor.freeze_stage1()

  trainable = {n for n, p in actor.named_parameters() if p.requires_grad}
  assert trainable, "nothing is trainable"
  assert all(n.startswith("adapt_tconv.") for n in trainable), sorted(trainable)

  actor(_obs(4)).sum().backward()
  assert actor.adapt_tconv.low_dim_proj.weight.grad is not None
  for name, param in actor.named_parameters():
    if not name.startswith("adapt_tconv."):
      assert param.grad is None, name


def test_train_mode_does_not_undo_the_freeze():
  """``PPO.train_mode()`` calls ``actor.train()`` every iteration.

  Putting the freeze inside ``train()`` would therefore be silently reverted on
  the next one, which is why it is a separate explicit method.

  This checks BOTH halves of the freeze. The first version of this test only
  checked ``requires_grad`` and passed against an implementation whose
  normalizer freeze was ``.eval()`` -- which ``nn.Module.train`` recurses into
  and undoes. MEASURED on a 20-iteration stage-2 run: all 8 weight tensors held,
  all 12 normalizer buffers drifted, i.e. the teacher's latent was still moving.
  """
  actor = _actor("stage2")
  actor.freeze_stage1()
  actor.train()  # what PPO does at the start of every iteration

  trainable = {n for n, p in actor.named_parameters() if p.requires_grad}
  assert all(n.startswith("adapt_tconv.") for n in trainable), sorted(trainable)

  before = actor.obs_normalizer._mean.clone()
  priv_before = actor.priv_normalizer._mean.clone()
  for _ in range(5):
    actor.update_normalization(_obs(8))
  assert torch.equal(actor.obs_normalizer._mean, before)
  assert torch.equal(actor.priv_normalizer._mean, priv_before)


def test_freeze_is_rejected_on_a_stage1_actor():
  with pytest.raises(RuntimeError, match="only meaningful in stage 2"):
    _actor("stage1").freeze_stage1()


def test_frozen_normalizers_stop_updating_but_the_history_one_does_not():
  """HORA's documented split (``padapt.py``): stage-1 statistics are frozen,
  the adaptation module's input statistics keep accumulating."""
  actor = _actor("stage2")
  actor.freeze_stage1()
  before = actor.obs_normalizer.count.clone()
  priv_before = actor.priv_normalizer.count.clone()
  hist_before = actor.hist_normalizer.count.clone()

  actor.update_normalization(_obs(8))

  assert torch.equal(actor.obs_normalizer.count, before)
  assert torch.equal(actor.priv_normalizer.count, priv_before)
  assert actor.hist_normalizer.count > hist_before


def test_latent_ranges_match_between_teacher_and_student():
  """Both branches end in a bare Linear, so both tanh outputs span (-1, 1).

  The HORA reference activates its ``env_mlp``'s last layer, giving a teacher
  bounded to (-0.762, 1.0) against a student spanning (-1, 1) -- 24 % of the
  student's range would be unreachable target. Guarded by construction here.
  """
  actor = _actor("stage2")
  obs = _obs(64)
  teacher = actor.teacher_extrinsics(obs)
  student = actor.extrinsics(obs)
  assert teacher.shape == student.shape == (64, actor.latent_dim)
  assert teacher.abs().max() <= 1.0 and student.abs().max() <= 1.0
  # The teacher must be able to go as negative as the student can.
  assert isinstance(actor.env_mlp[-1], torch.nn.Linear)


# --- checkpoint compatibility --------------------------------------------


def test_stage1_checkpoint_round_trips_strictly():
  a, b = _actor("stage1"), _actor("stage1")
  b.load_state_dict(a.state_dict(), strict=True)
  torch.testing.assert_close(a.mlp[0].weight, b.mlp[0].weight)


def test_stage1_into_stage2_needs_strict_false_and_preserves_the_policy():
  """How the stage-2 runner loads its teacher, and why strict is wrong there."""
  teacher = _actor("stage1")
  student = _actor("stage2")

  with pytest.raises(RuntimeError):
    student.load_state_dict(teacher.state_dict(), strict=True)

  result = student.load_state_dict(teacher.state_dict(), strict=False)
  assert not result.unexpected_keys
  assert all(
    k.startswith("adapt_tconv.") or k.startswith("hist_normalizer.")
    for k in result.missing_keys
  ), sorted(result.missing_keys)
  torch.testing.assert_close(teacher.mlp[0].weight, student.mlp[0].weight)
  torch.testing.assert_close(teacher.env_mlp[0].weight, student.env_mlp[0].weight)


def test_state_dict_keeps_the_plain_mlp_key_layout():
  """The evaluation tooling and the ONNX exporter both key off these names."""
  keys = set(_actor("stage1").state_dict())
  assert any(k.startswith("mlp.") for k in keys)
  assert any(k.startswith("obs_normalizer.") for k in keys)
  assert any(k.startswith("env_mlp.") for k in keys)


# --- export ---------------------------------------------------------------


@pytest.mark.parametrize("method", ["as_onnx", "as_jit"])
def test_inherited_export_is_refused_and_names_the_alternative(method):
  """Inherited export copies obs_normalizer + mlp only.

  For this model that silently drops the extrinsics branch and builds a graph
  whose input width is wrong, so it must fail loudly rather than produce a
  plausible file.
  """
  actor = _actor("stage2")
  with pytest.raises(NotImplementedError, match="hora_onnx_export"):
    getattr(actor, method)() if method == "as_jit" else actor.as_onnx(False)


# --- the PPO actor API ----------------------------------------------------


@pytest.mark.parametrize(
  "attr",
  [
    "get_output_log_prob",
    "get_kl_divergence",
    "update_normalization",
    "reset",
    "is_recurrent",
    "get_hidden_state",
    "detach_hidden_state",
  ],
)
def test_satisfies_the_ppo_actor_api(attr):
  """Cheap, and it catches an upstream rename at test time rather than 90
  minutes into a training run."""
  assert hasattr(_actor("stage1"), attr)


def test_distribution_properties_work_after_a_stochastic_forward():
  """``output_*`` are properties over the LIVE distribution.

  They raise until a stochastic forward has populated it -- which is exactly how
  PPO uses them (``act`` then reads them), so they are exercised in that order
  rather than probed with ``hasattr``, which would swallow the AttributeError
  and pass vacuously.
  """
  actor = _actor("stage1")
  obs = _obs(4)
  actions = actor(obs, stochastic_output=True)

  assert actions.shape == (4, _ACTIONS)
  assert actor.output_entropy.shape[0] == 4
  assert actor.output_std.shape[-1] == _ACTIONS
  assert len(actor.output_distribution_params) >= 1
  assert actor.get_output_log_prob(actions).shape[0] == 4
