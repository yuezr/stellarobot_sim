# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""No pose_reach runtime module may name the object entity itself.

pose_reach is one object entity per family now (nine of them, one held per env).
Every consumer used to reach for the single ``"object"`` entity by name, and the
cheapest way to make nine families work would have been to keep that name as an
alias for "whichever family this env holds" -- which mjlab's ``Scene`` cannot
express, since entities are scene-wide and not per-env. A surviving alias would
therefore have to resolve per env somewhere, and every consumer that read it
would silently get one family's state for all of them: the trained cube's pose
returned for an env holding the cylinder, with the same shapes, no exception, and
a policy that trains on garbage.

So there is deliberately no alias (``env.scene["object"]`` raises ``KeyError``),
and ``mdp/active_object.py`` is the one module allowed to name an object entity:
it resolves ``shape_id -> body/geom/qpos address`` and gathers. This test is what
keeps that true -- a new consumer written the old way fails here, at review time,
instead of at 3 a.m. in a training run that looks fine.

**Scope.** The runtime tree only: ``mdp/``, ``config/``, ``pose_reach_terms.py``,
``pose_reach_env_cfg.py``, the rsl_rl configs. ``tooling/`` and ``scripts/`` are
deliberately **not** scanned yet: they build a *standalone* MuJoCo scene offline
(``tooling/scene_builder.py`` attaches the object under its own ``"object/"``
prefix and parameterises the cube by edge length, which the registry bakes in),
so they name model objects for reasons the runtime no longer has. They migrate
with the eval path (Stage 4) and the viewer (Stage 7); the scan root below is
widened to the whole package when they do.
"""

from __future__ import annotations

import re
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[1]

#: Directories whose contents are scanned. ``tooling`` and ``scripts`` are absent
#: on purpose -- see the module docstring.
_SCANNED_DIRS = ("mdp", "config")

#: Individual modules scanned alongside ``_SCANNED_DIRS``.
_SCANNED_FILES = (
  "pose_reach_terms.py",
  "pose_reach_env_cfg.py",
  "pose_reach_rl_cfg.py",
)

#: The one module that may name an object entity. Nothing else gets an exemption:
#: a file that needs an entity name asks this module for it (``family_entity`` /
#: ``present_families``), which is the point.
_WHITELIST = frozenset({"mdp/active_object.py"})

#: Each entry is a regex and the reason it is banned. They are the ways one writes
#: "the object entity" without going through the accessor; the registry's own
#: names (``"object_cube_43"`` is not among them, because it *is* the accessor's
#: answer) are what a migrated consumer ends up writing instead.
_FORBIDDEN = (
  (
    r"""scene\s*\[\s*["']object["']\s*\]""",
    'env.scene["object"] -- the entity that no longer exists; use the accessor',
  ),
  (
    r"""SceneEntityCfg\(\s*["']object["']""",
    'SceneEntityCfg("object") -- resolve the family through shape_families first',
  ),
  (
    r"""entity\s*=\s*["']object["']""",
    'entity="object" -- a contact sensor naming a family literally',
  ),
  (
    r"""pattern\s*=\s*["']cube["']""",
    'pattern="cube" -- the trained family\'s geom/body name, not every family\'s',
  ),
  (
    r"""["']object/cube""",
    '"object/cube..." -- the pre-registry entity prefix',
  ),
)

_BINARY_SUFFIXES = {".pyc", ".so", ".stl", ".STL", ".obj", ".png", ".npy"}


def _scanned_paths() -> list[Path]:
  paths: list[Path] = []
  for name in _SCANNED_DIRS:
    paths.extend(sorted((_PACKAGE / name).rglob("*.py")))
  paths.extend(_PACKAGE / name for name in _SCANNED_FILES if (_PACKAGE / name).exists())
  return [
    p
    for p in paths
    if p.suffix not in _BINARY_SUFFIXES
    and p.relative_to(_PACKAGE).as_posix() not in _WHITELIST
    and "__pycache__" not in p.parts
  ]


def test_scan_covers_the_runtime_tree() -> None:
  """A scan root that matched nothing would make every assertion below vacuous."""
  found = {p.relative_to(_PACKAGE).as_posix() for p in _scanned_paths()}
  assert "mdp/active_object.py" not in found, "the whitelist is not applied"
  assert {
    "mdp/observations.py",
    "mdp/rewards.py",
    "mdp/commands.py",
    "config/gaiapro_hand/env_cfgs.py",
    "pose_reach_terms.py",
  } <= found, f"scan root is missing runtime modules; found {sorted(found)}"


def test_no_runtime_module_names_an_object_entity() -> None:
  """Walk the runtime tree and report every literal, with its line number."""
  leaks: list[str] = []
  for path in _scanned_paths():
    text = path.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), start=1):
      # The accessor's own docstring quotes the old spellings to explain what it
      # replaced; that file is whitelisted, so a comment anywhere else is the only
      # remaining way to trip this -- and a comment that spells out the pattern is
      # indistinguishable from code to a regex. Comments are therefore skipped.
      if line.lstrip().startswith("#"):
        continue
      for pattern, why in _FORBIDDEN:
        if re.search(pattern, line):
          leaks.append(f"{path.relative_to(_PACKAGE)}:{lineno}: {why}\n    {line.strip()}")

  assert leaks == [], "object entity literals outside mdp/active_object.py:\n" + "\n".join(
    leaks
  )


def test_the_forbidden_patterns_actually_match() -> None:
  """Guard the guard: a typo'd regex would silently pass every other test."""
  samples = {
    'obj = env.scene["object"]': 'scene["object"]',
    "cfg = SceneEntityCfg('object')": "SceneEntityCfg",
    'secondary=ContactMatch(mode="body", pattern="cube", entity="object")': "entity=",
    'secondary=ContactMatch(mode="geom", pattern="cube", entity=NAME)': "pattern=",
    'mesh = "object/cube_mesh"': "object/cube",
  }
  for source, label in samples.items():
    hits = [
      why for pattern, why in _FORBIDDEN if re.search(pattern, source)
    ]
    assert hits, f"no pattern matched {label!r}: {source}"
