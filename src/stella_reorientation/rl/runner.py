# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Stella-specific extension of mjlab's on-policy runner.

Two things, both about what survives a checkpoint:

* W&B artifact uploads are restricted to the final-iteration checkpoint only.
  Local ``.pt`` files are still written on every ``save_interval`` boundary
  (disk-only, useful for crash recovery); W&B receives just the terminal
  ``model_{N-1}.pt``.
* Curriculum state is folded into each checkpoint's ``infos`` and read back on
  :meth:`~StellaOnPolicyRunner.load`. mjlab saves the environment clock and not
  the curriculum, so without this a resume restarts every ladder from its first
  rung; see :mod:`stella_reorientation.rl.curriculum_state`.

Subclasses that emit their own artifacts (e.g. an ``.onnx`` export
alongside the ``.pt``) must call :meth:`StellaOnPolicyRunner.should_upload_artifact`
before invoking ``self.logger.save_model`` so they honor the same gate.
"""

from __future__ import annotations

from mjlab.rl import MjlabOnPolicyRunner

from stella_reorientation.rl.curriculum_state import (
  CURRICULUM_STATE_KEY,
  curriculum_state,
  restore_from_checkpoint,
)


class StellaOnPolicyRunner(MjlabOnPolicyRunner):
  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    self._final_iteration = (
      self.current_learning_iteration + num_learning_iterations - 1
    )
    super().learn(num_learning_iterations, init_at_random_ep_len)

  def save(self, path: str, infos=None) -> None:
    # Temporarily flip cfg["upload_model"] so the parent's save() handles
    # the W&B upload conditionally. This avoids re-implementing the parent's
    # local-checkpoint logic, which is fragile against upstream mjlab changes.
    original = self.cfg.get("upload_model")
    self.cfg["upload_model"] = self.should_upload_artifact()
    # Built before the call, because the parent folds ``infos`` into the dict it
    # writes: the ladder then has no existence apart from the weights it belongs
    # to. A sibling file could not make that promise -- it is a second write, so
    # a crash between them pairs one iteration's weights with another's ladder.
    state = curriculum_state(self.env.unwrapped)
    if state is not None:
      infos = {**(infos or {}), CURRICULUM_STATE_KEY: state}
    try:
      super().save(path, infos)
    finally:
      self.cfg["upload_model"] = original

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    """``MjlabOnPolicyRunner.load``, then the curriculum state if the file has it.

    Order matters: the parent restores ``common_step_counter``, and a term that
    re-opens its decision window on load timestamps that window off it. Signature
    is copied from the parent so a positional call site cannot silently bind a
    different argument.
    """
    infos = super().load(path, load_cfg, strict, map_location)
    restore_from_checkpoint(infos, path, self.env.unwrapped)
    return infos

  def should_upload_artifact(self) -> bool:
    """Whether the current iteration is eligible for a W&B artifact upload.

    True iff ``upload_model`` is set in the cfg, ``learn()`` has been
    called (so ``_final_iteration`` is known), and the current iteration
    has reached the final one of the training session. The comparison
    uses ``>=`` (not ``==``) so a one-off counter shift in upstream rsl-rl
    — e.g. the loop incrementing ``current_learning_iteration`` past
    ``N-1`` before the final ``save()`` — surfaces as an extra upload
    rather than a silently-dropped final ckpt.

    Subclasses that emit their own artifacts (e.g. ONNX exports) should
    gate ``self.logger.save_model`` calls on this predicate.
    """
    if not self.cfg.get("upload_model"):
      return False
    final = getattr(self, "_final_iteration", None)
    if final is None:
      return False
    return self.current_learning_iteration >= final
