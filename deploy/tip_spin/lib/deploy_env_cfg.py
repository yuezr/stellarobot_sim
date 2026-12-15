# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Build the tip-spin deploy env cfg by trimming the training cfg.

Same strategy as ``deploy/reorient/lib/real_hand_env_cfg.py`` -- start from the
exact training configuration so the observation pipeline is bit-identical, then
empty the managers that only make sense in simulation.

The trim list is shorter here because the policy is blind: there is no command
term to replace and no observation function to swap for a ZMQ-fed variant. The
policy's three terms (``noisy_joint_angles``, ``qpos_error``, ``action_history``)
are computed from ``robot.data.joint_pos`` and the action manager, both of which
the real-hand env populates from encoder reads.
"""

from __future__ import annotations

# Sidecar keys that are intrinsic to the trained checkpoint. Applying them means
# the deploy env is built FROM the policy, so a mismatch is impossible by
# construction rather than caught by a later cross-check.
_ACTION_TERM_KEYS = (
  ("action_scale", "action_scale"),
  ("ema_alpha", "ema_alpha"),
  ("warmup_time_s", "warmup_time_s"),
  # The per-step rate limit. Listed here so a slow policy's speed cap is enforced
  # on hardware because the checkpoint declares it, not because someone
  # remembered to set it.
  ("max_target_delta", "max_target_delta"),
)


def _apply_policy_config_overrides(cfg, policy_config: dict) -> None:
  """Align the env with the checkpoint's sidecar ``config.json``.

  Raises rather than warning on a blind-policy violation: if a checkpoint ever
  claims it needs vision or object pose, silently deploying it against an
  encoder-only observation pipeline would feed the policy garbage.
  """
  if policy_config.get("requires_vision") or policy_config.get(
    "requires_object_pose"
  ):
    raise ValueError(
      "Checkpoint sidecar declares it requires exteroception "
      "(requires_vision/requires_object_pose), but the tip-spin deploy path is "
      "encoder-only. Refusing to deploy."
    )

  action_term = cfg.actions["joint_pos"]
  for key, attr in _ACTION_TERM_KEYS:
    if key in policy_config:
      val = policy_config[key]
      # The per-joint EMA lag table (``SPIN_EMA_ALPHA``) serialises to a JSON
      # list; convert it back to a ``tuple[float, ...]`` so the action term's
      # ``_resolve_ema_alpha`` accepts it, rather than float()-ing a sequence.
      if isinstance(val, (list, tuple)):
        val = tuple(float(x) for x in val)
      else:
        val = float(val)
      setattr(action_term, attr, val)

  if "control_mode" in policy_config:
    mode = policy_config["control_mode"]
    if mode != "absolute":
      raise ValueError(
        f"Only control_mode='absolute' is supported on hardware; got {mode!r}"
      )

  if "ctrl_dt" in policy_config:
    sim_dt = cfg.sim.mujoco.timestep
    cfg.decimation = max(1, int(round(float(policy_config["ctrl_dt"]) / sim_dt)))

  if "history_len" in policy_config:
    target = int(policy_config["history_len"])
    for group_cfg in cfg.observations.values():
      terms = getattr(group_cfg, "terms", None)
      if not terms:
        continue
      for term_cfg in terms.values():
        if getattr(term_cfg, "history_length", 0):
          term_cfg.history_length = target

  # The obs vector is a concatenation, so term ORDER is part of the contract.
  expected = policy_config.get("policy_obs_terms")
  if expected:
    actual = list(cfg.observations["policy"].terms)
    if actual != list(expected):
      raise ValueError(
        f"Policy obs term order mismatch.\n  checkpoint: {list(expected)}\n"
        f"  env:        {actual}\n"
        "The observation vector is a concatenation; a reordering silently feeds "
        "the network permuted inputs."
      )


def _base_cfg(task_id: str):
  """The registered training cfg for ``task_id``, by deep copy, before trimming.

  Loaded from the task registry rather than rebuilt from per-object regexes. The
  deploy cfg is the *exact* training cfg with the sim-only managers emptied, so
  any object wired into ``config/gaia20_hand/__init__.py`` -- nailong, the
  agility ball, the cube, and whatever else joins the spin chain -- becomes
  deployable here with no further edit. That is the same "add an object = add
  one registry entry" property the training chain has, and it removes the hole
  the previous per-object regex tower reopened every time an object was
  registered (the cube reached ``ValueError: cannot infer task`` this way).

  The registry import stays inside this function so the module is cheap to
  import, and ``mjlab`` is imported first so its eager task-scanner does not
  collide with the asset layer (``cube_cfg`` imports ``mjlab.entity``) mid-import.
  """
  import mjlab  # noqa: F401
  import stella_reorientation.tasks.tip_spin.config.gaia20_hand  # noqa: F401
  from mjlab.tasks.registry import list_tasks, load_env_cfg

  tip_spin = [t for t in list_tasks() if "_tip_" in t]
  if task_id not in tip_spin:
    # Refuse rather than guess: loading a slow/HORA/other-axis checkpoint from
    # the wrong env would deploy the wrong speed limit (or a different hand
    # linkage) on hardware.
    raise ValueError(f"Unknown tip-spin task_id {task_id!r}.")
  return load_env_cfg(task_id)


def make_tip_spin_deploy_env_cfg(
  robot_variant: str = "gaia20_hand",
  policy_config: dict | None = None,
  task_id: str = "gaia20_nailong_tip_z",
  disable_action_ema: bool = True,
):
  """Construct the real-hand env cfg for the tip-spin policy.

  Args:
    robot_variant: only ``"gaia20_hand"`` is available.
    policy_config: the ONNX sidecar dict (``ONNXPolicy.config``). When given,
      checkpoint-intrinsic parameters override the config so the env matches the
      trained model exactly.
    task_id: which tip-spin task the checkpoint belongs to. Only the action term
      and observation pipeline survive the trim, so the axis itself does not
      matter here -- but the ``_slow`` tasks also change the action term's
      defaults, and building a slow policy's env from the fast config would leave
      the hand unlimited on hardware whenever the sidecar happens to be missing
      its ``max_target_delta`` (a checkpoint exported before that key existed).
      ``tooling.task_resolution.infer_task`` produces the right value from a
      checkpoint path.
    disable_action_ema: when True (the default), zero out the client-side EMA
      action smoothing (``ema_alpha`` -> 1.0) so the real hand is commanded the
      raw target. The EMA is the SIM's stand-in for the hand's own lag (firmware
      LPF + motor); the real hand already has that lag, so re-applying the EMA on
      hardware double-counts it. This is the same "no params -> off" default as
      ``--smooth-level -1`` for the firmware LPF. ``max_target_delta`` still
      rate-limits every step, so nothing is left unbounded.
  """
  if robot_variant != "gaia20_hand":
    raise ValueError(f"Unsupported robot_variant={robot_variant!r}")

  cfg = _base_cfg(task_id)
  cfg.scene.num_envs = 1

  # Sim-only managers. mjlab falls back to its Null* managers on an empty dict.
  cfg.events = {}
  cfg.rewards = {}
  cfg.terminations = {}
  cfg.curriculum = {}
  cfg.metrics = {}
  cfg.recorders = {}
  cfg.scene.sensors = ()

  # Contact sensors exist only for rewards/metrics; the policy reads none of them.
  # Dropping them also drops the training-time contact regexes, which are
  # robot-variant specific.

  # Critic obs is privileged (object pose in palm frame, spin state, DR params) --
  # none of it is obtainable on hardware, and nothing consumes it at inference.
  cfg.observations = {"policy": cfg.observations["policy"]}

  # The real encoder IS the observation on hardware; do not inject the
  # training-time per-step sensor noise (``joint_pos_noise``) over it. This
  # matches the ``play=True`` eval cfg, which strips ``enable_corruption`` for
  # exactly this reason -- a policy is trained robust to noise but evaluated
  # clean, and the real hand supplies its own real noise.
  cfg.observations["policy"].enable_corruption = False

  # No goal to inject: the spin axis is palm-fixed and lives inside the (now
  # removed) reward term. The deployed hand simply spins about its own palm frame.
  cfg.commands = {}

  if policy_config is not None:
    _apply_policy_config_overrides(cfg, policy_config)

  if disable_action_ema:
    # Default the real hand to no client-side EMA smoothing, matching the
    # firmware LPF's own "off by default" (`--smooth-level -1`). The sidecar's
    # ``ema_alpha`` (scalar or the per-joint τ table) is a SIM modelling choice;
    # re-applying it over the real hand's own lag double-counts. ``max_target_delta``
    # remains the sole per-step rate guard.
    cfg.actions["joint_pos"].ema_alpha = 1.0

  return cfg
