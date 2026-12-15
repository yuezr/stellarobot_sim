# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The repo's PPO runner, resolved lazily.

``StellaOnPolicyRunner`` is imported on first access rather than here, and the
reason is a genuine cycle rather than tidiness. ``rl.runner`` imports
``mjlab.rl``, and importing ``mjlab`` runs its entry-point loader, which imports
the ``stella_reorientation`` task package -- which imports
``stella_reorientation.rl.runner`` for this very name. That is harmless while the
first import in the process is ``mjlab``; it is not when it is
``stella_reorientation.rl.world_model.<anything>``, because importing any
submodule initialises this package first, and the loader then finds
``rl.runner`` half-executed::

    [WARN] Failed to load task package stella_reorientation: cannot import name
    'StellaOnPolicyRunner' from partially initialized module
    'stella_reorientation.rl.runner'

Deferring costs one attribute lookup and removes the order dependence. The tasks
package keeps importing ``stella_reorientation.rl.runner`` directly, so nothing
else has to change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
  from .runner import StellaOnPolicyRunner

__all__ = ["StellaOnPolicyRunner"]


def __getattr__(name: str) -> Any:
  if name == "StellaOnPolicyRunner":
    from .runner import StellaOnPolicyRunner

    return StellaOnPolicyRunner
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
