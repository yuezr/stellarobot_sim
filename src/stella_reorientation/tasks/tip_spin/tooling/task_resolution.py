# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Resolving which tip-spin task a checkpoint belongs to.

Every evaluation tool needs this and none of them can afford to guess. The
reference environment decides which axis ``spin_rate`` projects onto, so
evaluating a +X policy in the +Z environment measures its rotation about the
wrong axis and reports ~0 — a confident, entirely wrong "total failure". That
is not hypothetical: `evaluate_checkpoint.py` and `diagnose_gait.py` both
hardcoded the +Z config, and produced exactly that verdict for +X and +Y before
it was noticed.

Lives here rather than in one script because four tools now need it
(`evaluate_checkpoint`, `diagnose_gait`, `evaluate_robustness`,
`record_angle_grid`), and a copy-pasted regex in four places is how the original
bug spread.

**Why this reads the task registry rather than a regex.** The previous
implementation was ``re.search(r"gaia20_nailong_tip_([xyz])(_slow)?")``, and
every new variant suffix reopened the same hole one level down: MEASURED, a path
containing ``gaia20_nailong_tip_z_slow_hora`` resolved to
``gaia20_nailong_tip_z_slow``, because ``search`` is happy to match a prefix.
That is strictly worse than raising — the tool proceeds and scores the policy in
a neighbouring environment. Matching registered ids **longest-first** removes the
whole class: an id can only shadow another if it is a strict prefix of it, and
the longer one always wins.

The cost is that this module now imports the task registry, which it previously
avoided. That is deliberate. The alternative — a hand-maintained list of ids —
drifts out of sync with the registrations, which is the same bug arriving more
slowly.
"""

from __future__ import annotations

import re
from pathlib import Path

# Every tip-spin task id carries this marker: ``gaia20_<object>_tip_<axis><suffix>``.
# Matching the marker rather than a hand-maintained list of object prefixes means
# a new object registered in the chain resolves here with no further edit -- the
# same "add an object = add one registry entry" property the rest of the
# tip-spin tooling has. ``known_tasks`` still filters on it because it must
# exclude the reorient / cartpole tasks, but it no longer needs to know which
# objects exist.
_TIP_MARKER = "_tip_"

# Recovers the axis (and any variant suffix) from a resolved task id, for
# labelling only. Never used to decide WHICH task a checkpoint belongs to.
_AXIS_RE = re.compile(r"_tip_([xyz])(?:_(.+))?$")

DEFAULT_TASK = "gaia20_nailong_tip_z"


def known_tasks() -> list[str]:
  """Registered tip-spin task ids, longest first.

  The ordering is load-bearing, not cosmetic: ``..._z_slow_hora`` contains both
  ``..._z_slow`` and ``..._z`` as prefixes, so any other order resolves a
  checkpoint of the longer task to the shorter one's environment.
  """
  # Imported lazily: importing the registry at module import time would make
  # every consumer of this helper pay for task registration.
  import stella_reorientation.tasks.tip_spin.config.gaia20_hand  # noqa: F401
  from mjlab.tasks.registry import list_tasks

  tip_spin = [t for t in list_tasks() if _TIP_MARKER in t]
  return sorted(tip_spin, key=len, reverse=True)


def infer_task(checkpoint: Path | str, default: str | None = None) -> str:
  """Recover the task id from a checkpoint path.

  Args:
    checkpoint: path to a ``.pt``/``.onnx`` under a task-named directory.
    default: returned when the path carries no task id. Leave as ``None`` to
      raise instead — silently defaulting is what produced the wrong verdict, so
      a caller has to opt in to guessing.

  Raises:
    ValueError: no task id in the path and no ``default`` given.
  """
  text = str(checkpoint)
  for task in known_tasks():
    if task in text:
      return task
  if default is not None:
    return default
  raise ValueError(
    f"cannot infer task from {checkpoint}; pass --task explicitly. The reference "
    "environment sets which axis spin is measured about, so guessing it would "
    "silently score the policy on an axis it was never trained for."
  )


def axis_label(task: str) -> str:
  """``gaia20_nailong_tip_x`` -> ``+X``, for labelling output.

  Variants get a marker: they are a different environment, and a table row that
  reads just ``+Y`` next to a fast one invites exactly the comparison the
  objective does not support.
  """
  m = _AXIS_RE.search(task)
  if not m:
    return "?"
  suffix = m.group(2)
  return f"+{m.group(1).upper()}" + (f" {suffix.replace('_', ' ')}" if suffix else "")


def axis_slug(task: str) -> str:
  """``gaia20_nailong_tip_z_slow`` -> ``z_slow``, for filenames.

  Separate from :func:`axis_label` because that one is formatted for tables and
  can return ``"?"``. Callers were indexing into it to build paths
  (``axis_label(task)[1].lower()``), which produces an ``IndexError`` on ``"?"``
  and a misleading filename on anything else.
  """
  m = _AXIS_RE.search(task)
  if not m:
    raise ValueError(
      f"cannot derive a filename slug from {task!r}: it is not a tip-spin task id"
    )
  suffix = m.group(2)
  return m.group(1) + (f"_{suffix}" if suffix else "")
