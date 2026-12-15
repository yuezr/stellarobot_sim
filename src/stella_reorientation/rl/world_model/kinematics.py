# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Differentiable forward kinematics of the hand, from predicted joint angles.

The world model predicts ``q``/``qd``; the task's reward and observation code
never reads ``q``. It reads *body poses* -- the cage is an AABB of
``body_link_pose_w`` (``mdp/cage.py``), the critic's ``fingertip_positions`` is
``body_link_pos_w`` of five tip bodies -- so any imagined state has to be
turned into body poses before the real ``mdp`` functions can be run on it. That
is this module, and it has to be differentiable because the actor is trained by
backpropagating a reward through it.

**Why not ``mj_kinematics``.** MuJoCo's forward kinematics is a C/Warp kernel
over the whole model: no gradient through ``q``, no batching over states that
did not come from the simulator, and one forward pass per imagined state. The
recursion here is the same arithmetic in torch, so an imagined ``q`` produces
the same numbers by construction rather than by a second physics engine.

**Which model, and why the check in** :meth:`from_env`. The static geometry
(``body_pos``/``body_quat``/``jnt_axis``/``jnt_pos``/``site_pos``) is read from
the *authored* ``mj_model``, because the expanded per-env view has a leading
world axis and so cannot be indexed the same way for both one and many
worlds. Reading the authored copy is only safe if domain randomisation never
moves geometry, which is not an assumption worth making silently: ``from_env``
compares the expanded rows against the authored ones and raises if they ever
disagree. That turns "a new DR event randomises ``body_pos``" from a world model
that is quietly wrong into an error at construction.

**Frames.** :meth:`forward` returns poses in the **root body's frame**, exactly
like the simulator's own tree recursion (the root is at the origin with the
identity rotation), because that is the frame the fixed transforms are written
in. The two frames callers actually want are one :meth:`in_frame` away: the
world frame (root world pose, for ``body_link_pose_w``) and the palm frame (the
palm body, for the state and the cage).
"""

from __future__ import annotations

import numpy as np
import torch

from stella_reorientation.rl.world_model.rotations import matrix_from_quat

__all__ = ["HandKinematics", "KinematicState", "TipState"]


class KinematicState:
  """Per-body pose and velocity, ``(..., num_bodies, ...)``.

  Rotations stay matrices: the caller is either a 6D feature or a frame change,
  and both want ``(3, 3)`` rather than a quaternion whose sign is ambiguous.
  """

  __slots__ = ("pos", "rot", "lin_vel", "ang_vel")

  def __init__(
    self,
    pos: torch.Tensor,
    rot: torch.Tensor,
    lin_vel: torch.Tensor,
    ang_vel: torch.Tensor,
  ):
    self.pos = pos
    self.rot = rot
    self.lin_vel = lin_vel
    self.ang_vel = ang_vel

  def __repr__(self) -> str:  # pragma: no cover - debugging aid
    return (
      f"KinematicState(pos={tuple(self.pos.shape)}, "
      f"rot={tuple(self.rot.shape)})"
    )

  def __getitem__(self, index) -> KinematicState:
    """Slice the batch axis, so ``state[0:1]`` is a one-env state."""
    return KinematicState(
      self.pos[index], self.rot[index], self.lin_vel[index], self.ang_vel[index]
    )


class TipState:
  """Fingertip site positions and velocities, ``(..., num_tips, 3)``."""

  __slots__ = ("pos", "lin_vel")

  def __init__(self, pos: torch.Tensor, lin_vel: torch.Tensor):
    self.pos = pos
    self.lin_vel = lin_vel

  def __getitem__(self, index) -> TipState:
    """Slice the batch axis, so ``tips[0:1]`` is a one-env set."""
    return TipState(self.pos[index], self.lin_vel[index])


def _skew(axis: torch.Tensor) -> torch.Tensor:
  """``(..., 3)`` -> ``(..., 3, 3)`` cross-product matrix."""
  zero = torch.zeros_like(axis[..., 0])
  x, y, z = torch.unbind(axis, -1)
  return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
    axis.shape[:-1] + (3, 3)
  )


def _axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
  """Rodrigues about a **unit** ``axis`` (``(E, 3)``) by per-sample ``angle``.

  Unlike ``rotations.so3_exp`` there is no 0/0 at zero and no branch: the axis
  is supplied, so ``sin``/``cos`` are the exact coefficients at every angle.
  """
  k = _skew(axis)
  sin = torch.sin(angle)[..., None, None]
  cos = torch.cos(angle)[..., None, None]
  eye = torch.eye(3, device=axis.device, dtype=axis.dtype).expand_as(k)
  return eye + sin * k + (1.0 - cos) * (k @ k)


def _apply(rot: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
  """``rot @ vec`` for ``(..., 3, 3)`` and ``(..., 3)``, broadcasting."""
  return torch.einsum("...ij,...j->...i", rot, vec)


class HandKinematics:
  """The hand's kinematic tree, flattened into one batched recursion.

  Construction reads the model once and bakes every fixed quantity into
  tensors: relative offsets, fixed rotations, joint axes and joint anchors.
  Afterwards the whole per-step cost is the recursion itself.

  The levels are grouped by depth rather than walked body by body. Five finger
  chains of four links each become four launches instead of seventeen, which
  matters because this runs once per imagined step inside the policy's
  gradient.
  """

  def __init__(
    self,
    model,
    body_ids,
    joint_ids,
    tip_site_ids,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
  ):
    import mujoco

    self.device = torch.device(device)
    self.dtype = dtype
    self.body_ids = [int(b) for b in body_ids]
    self.joint_ids = [int(j) for j in joint_ids]
    if not self.body_ids:
      raise ValueError("a kinematic tree needs at least a root body")
    self.root = self.body_ids[0]

    joints = {jid: i for i, jid in enumerate(self.joint_ids)}
    local = {body: i for i, body in enumerate(self.body_ids)}

    def tensor(value, shape=None) -> torch.Tensor:
      out = torch.as_tensor(
        np.array(value), dtype=self.dtype, device=self.device
      )
      return out if shape is None else out.reshape(shape)

    self.entries: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for body in self.body_ids[1:]:
      parent = int(model.body_parentid[body])
      if parent not in local:
        raise ValueError(
          f"body {body} hangs off body {parent}, which is outside the entity: "
          "the kinematics module needs one connected subtree rooted at "
          f"{self.body_ids[0]}."
        )
      count = int(model.body_jntnum[body])
      adr = int(model.body_jntadr[body])
      if count > 1:
        raise ValueError(
          f"body {body} carries {count} joints; this recursion assumes at most "
          "one joint per body."
        )
      if count and int(model.jnt_type[adr]) != int(mujoco.mjtJoint.mjJNT_HINGE):
        raise ValueError(
          f"joint {adr} on body {body} is not a hinge; only hinge joints have "
          "a scalar coordinate this recursion can read out of q."
        )
      self.entries.append(
        (
          local[parent],
          joints[adr] if count else -1,
          tensor(model.body_pos[body], (3,)),
          matrix_from_quat(tensor(model.body_quat[body], (4,))),
          tensor(model.jnt_axis[adr] if count else (0.0, 0.0, 1.0), (3,)),
          tensor(model.jnt_pos[adr] if count else (0.0, 0.0, 0.0), (3,)),
        )
      )

    tip_site_ids = [int(s) for s in tip_site_ids]
    if tip_site_ids:
      site_body = [int(model.site_bodyid[s]) for s in tip_site_ids]
      if any(b not in local for b in site_body):
        raise ValueError(
          "a tip site is attached to a body outside the entity; the tip "
          "positions would be silently dropped by the body gather."
        )
      self.tip_bodies = [local[b] for b in site_body]
      self.tip_offset = tensor(model.site_pos[tip_site_ids], (len(tip_site_ids), 3))
    else:
      self.tip_bodies = []
      self.tip_offset = torch.zeros((0, 3), dtype=self.dtype, device=self.device)

    # Order the bodies by depth so each recursion level is one batched op.
    depths = [0]
    for parent, *_ in self.entries:
      depths.append(depths[parent] + 1)
    order = sorted(range(len(self.body_ids)), key=lambda i: depths[i])
    position = {body: i for i, body in enumerate(order)}
    # ``restore[k]`` is where original body ``k`` lands in the batched order.
    self.restore = [position[i] for i in range(len(order))]
    self.levels = []
    for depth in range(1, max(depths) + 1):
      entries = [self.entries[i - 1] for i in order if depths[i] == depth]
      parents, joints, off, rot, axis, anchor = zip(*entries, strict=True)
      self.levels.append(
        {
          "parent": torch.tensor(
            [position[p] for p in parents], device=self.device
          ),
          "joint": torch.tensor(
            [max(0, j) for j in joints], device=self.device
          ),
          "moving": torch.tensor(
            [j >= 0 for j in joints], device=self.device
          ),
          "off": torch.stack(off),
          "rot": torch.stack(rot),
          "axis": torch.stack(axis),
          "anchor": torch.stack(anchor),
        }
      )

  # -- construction ----------------------------------------------------------

  @classmethod
  def from_env(cls, env, tip_site_names, device=None) -> HandKinematics:
    """Build from a live env's robot entity.

    The body and joint lists are the entity's own (``robot.indexing``), so a
    hand with more fingers or a wrist joint needs no change here -- only a hand
    whose tree branches in a way this recursion cannot express raises.

    ``tip_site_names`` are resolved through ``robot.site_names`` rather than
    matched as regular expressions: a tip that silently matched nothing would
    leave the critic's fingertip feature reading an empty body list.
    """
    robot = env.scene["robot"]
    names = list(robot.site_names)
    missing = [n for n in tip_site_names if n not in names]
    if missing:
      raise ValueError(
        f"tip site(s) {missing} are not on the robot; it has {names}."
      )
    tip_ids = [
      int(robot.indexing.site_ids[names.index(n)]) for n in tip_site_names
    ]
    kinematics = cls(
      env.sim.mj_model,
      robot.indexing.body_ids.tolist(),
      robot.indexing.joint_ids.tolist(),
      tip_ids,
      device=device or env.device,
    )
    kinematics._check_geometry_matches(env)
    return kinematics

  def _check_geometry_matches(self, env) -> None:
    """Refuse to build on geometry the expanded model has changed.

    The expanded view is the one the simulator integrates, so if a domain
    randomisation event touched a field that forward kinematics reads, the
    constants baked above would be stale -- and nothing downstream would say
    so. Exact equality, not a tolerance: these are copies of the same numbers.
    """
    model = env.sim.model
    ids = torch.tensor(self.body_ids, device=env.device)
    for field in ("body_pos", "body_quat", "site_pos"):
      expanded = getattr(model, field, None)
      if expanded is None:  # pragma: no cover - every mjWarp model has these
        continue
      authored = getattr(env.sim.mj_model, field)
      authored = torch.as_tensor(authored, dtype=expanded.dtype, device=expanded.device)
      # Compared over the same rows: the hand is 23 of the model's 26 bodies
      # (the object and the env origins are the rest), so indexing only the
      # expanded side would compare different lengths and pass or fail on
      # whether the scene happens to contain anything but the hand.
      if field in ("body_pos", "body_quat"):
        rows, reference = expanded[:, ids], authored[ids]
      else:
        rows, reference = expanded, authored
      if not torch.equal(rows, reference.unsqueeze(0).expand_as(rows)):
        raise ValueError(
          f"{field} differs between the authored model and the expanded one: "
          "a domain-randomisation event now randomises geometry that forward "
          "kinematics reads. The kinematics constants would be stale."
        )

  # -- queries ---------------------------------------------------------------

  def body_position(self, local_id: int) -> int:
    """Index into :meth:`forward`'s body axis for an *entity-local* body id.

    The recursion sorts the bodies by depth internally -- one batched operation
    per level -- and undoes that sort with ``restore`` before returning, so the
    axis a caller holds is entity-local order and this translation is the
    identity. It stays a method rather than callers indexing by local id
    directly because the *same* bodies also have model-global ids (``body_ids``
    are model-global: the entity's ``indexing.body_ids`` follows
    ``env.sim.model.body_pos``, which starts with the object and the env
    origins), and a mix-up between the two numbering schemes reads a
    neighbouring body's pose with no shape error to catch it.
    """
    local_id = int(local_id)
    if not 0 <= local_id < len(self.body_ids):
      raise IndexError(
        f"body {local_id} is outside the entity, which has "
        f"{len(self.body_ids)} bodies"
      )
    return local_id

  # -- kinematics ------------------------------------------------------------

  @staticmethod
  def place(
    kin: KinematicState,
    root_pos: torch.Tensor,
    root_rot: torch.Tensor,
  ) -> KinematicState:
    """Lift the root-frame recursion into world coordinates.

    :meth:`forward` is written in the root body's frame because that is where
    the fixed transforms are authored; the caller that needs ``body_link_pose_w``
    supplies the root's world pose (``env_origins`` plus the fixed root body's
    placement). A fixed base does not move during an episode, so this is a
    rotation and a translation only -- there is no ``omega x r`` term to add, and
    adding one would be adding a velocity that is exactly zero.
    """
    # ``root_rot[..., None, :, :]`` everywhere, including the terms that go
    # through ``_apply``: without it a *per-env* root rotation ``(B, 3, 3)`` and a
    # per-body state ``(B, L, 3)`` put ``B`` and ``(B, L)`` in the same einsum
    # ellipsis slot and raise. With it, a single root pose ``(3, 3)`` gains a
    # leading singleton that broadcasts away, so both call shapes work.
    root_rot = root_rot[..., None, :, :]
    return KinematicState(
      pos=_apply(root_rot, kin.pos) + root_pos[..., None, :],
      rot=root_rot @ kin.rot,
      lin_vel=_apply(root_rot, kin.lin_vel),
      ang_vel=_apply(root_rot, kin.ang_vel),
    )

  def forward(self, q: torch.Tensor, qd: torch.Tensor) -> KinematicState:
    """Body poses/velocities in the root body frame.

    ``q``/``qd`` are ``(..., num_joints)`` in ``joint_ids`` order -- which is
    ``robot.data.joint_pos`` order, i.e. the order ``sim_reader`` packs into
    ``x``.
    """
    shape = q.shape[:-1]
    p = q.new_zeros(*shape, 1, 3)
    v = torch.zeros_like(p)
    w = torch.zeros_like(p)
    r = torch.eye(3, device=q.device, dtype=q.dtype).expand(*shape, 1, 3, 3)
    for level in self.levels:
      parent, joint = level["parent"], level["joint"]
      pp = p[..., parent, :]
      rp = r[..., parent, :, :]
      vp = v[..., parent, :]
      wp = w[..., parent, :]
      off, rot, axis, anchor = (
        level[k] for k in ("off", "rot", "axis", "anchor")
      )
      moving = level["moving"]
      angle = q[..., joint] * moving
      speed = qd[..., joint, None] * moving.unsqueeze(-1)
      rr = _axis_angle_to_mat(axis, angle)
      base = rp @ rot
      ri = base @ rr
      # Rotate about the joint anchor, not about the parent origin: the anchor
      # is where MuJoCo puts ``jnt_pos``, and ignoring it puts every finger off
      # by the link offset.
      local_p = off + _apply(rot, anchor - _apply(rr, anchor))
      pi = pp + _apply(rp, local_p)
      joint_p = pp + _apply(rp, off + _apply(rot, anchor))
      angular = _apply(base, axis) * speed
      wi = wp + angular
      vi = (
        vp
        + torch.cross(wp, pi - pp, dim=-1)
        + torch.cross(angular, pi - joint_p, dim=-1)
      )
      p = torch.cat((p, pi), -2)
      r = torch.cat((r, ri), -3)
      v = torch.cat((v, vi), -2)
      w = torch.cat((w, wi), -2)
    ids = self.restore
    return KinematicState(
      pos=p[..., ids, :],
      rot=r[..., ids, :, :],
      lin_vel=v[..., ids, :],
      ang_vel=w[..., ids, :],
    )

  def tips(self, kin: KinematicState) -> TipState:
    """Fingertip site poses, in the same frame as ``kin``."""
    if not self.tip_bodies:
      empty = kin.pos.new_zeros(*kin.pos.shape[:-2], 0, 3)
      return TipState(pos=empty, lin_vel=empty)
    ids = self.tip_bodies
    offset = _apply(kin.rot[..., ids, :, :], self.tip_offset)
    return TipState(
      pos=kin.pos[..., ids, :] + offset,
      lin_vel=kin.lin_vel[..., ids, :]
      + torch.cross(kin.ang_vel[..., ids, :], offset, dim=-1),
    )

  @staticmethod
  def in_frame(kin: KinematicState, index: int) -> KinematicState:
    """Re-express every body in body ``index``'s frame.

    One rigid transform, used for both frames a caller needs: index 0 with the
    root's world pose gives world coordinates, and the palm body gives the palm
    frame the state vector and the cage are written in.
    """
    ref_pos = kin.pos[..., index : index + 1, :]
    inv = kin.rot[..., index : index + 1, :, :].transpose(-1, -2)
    # ``inv`` keeps its singleton body axis: ``einsum`` and ``matmul`` both
    # broadcast it across the whole body axis, so nothing is materialised.
    return KinematicState(
      pos=_apply(inv, kin.pos - ref_pos),
      rot=inv @ kin.rot,
      lin_vel=_apply(inv, kin.lin_vel),
      ang_vel=_apply(inv, kin.ang_vel),
    )
