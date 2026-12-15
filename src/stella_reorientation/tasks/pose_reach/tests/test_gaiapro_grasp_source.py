# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""The GaiaPro pose_reach init pose comes from one of two places. Pin both.

``gaiapro_constants`` resolves each family's initial grasp from that family's
``cache/<object>_initial_state_gaiapro.npy`` -- the pose a human tuned in
``pose_editor`` -- and falls back to a geometric placeholder when that file is
absent. ``cache/*.npy`` is gitignored (`.gitignore`), so **CI only ever takes the
fallback**, while a tuned checkout always takes the npy. That split is exactly
where a silent break lives: if the npy branch rots, every local run still works
and every teammate's first run trains on a hand that is not gripping anything.

So the fallback is not "the leftover branch" here -- it is the one under test,
and the npy branch is exercised against a synthetic file rather than the real
gitignored one.

Two axes are tested, and they are independent:

  * **branch** -- npy present vs absent (above);
  * **family** -- ``TRAINED_FAMILY`` (a hammer today) vs the cube ladder's own
    anchor (``cube_43``, which must NOT follow the trained object).

Crossing them is what catches the failure this module was split for: a swap of
the trained object that silently drags the cube rungs with it.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from stella_reorientation.assets.robots.Gaiapro_Right.joint_names import (
  GAIA_PRO_SIM_JOINT_NAMES_21,
)
from stella_reorientation.tasks.pose_reach.config.gaiapro_hand import (
  gaiapro_constants as gc,
)

N = len(GAIA_PRO_SIM_JOINT_NAMES_21)

# The cube ladder's own family, used wherever a test needs "a family with a
# well-defined edge length". The trained family may be a mesh, whose
# ``object_edge_m`` is deliberately ``None``.
CUBE = "cube_43"


def _write_grasp_npy(path, *, y_deg=-90.0, scale=1.0, mass=0.100, q_value=0.25):
  """A synthetic pose_editor file: q + pos3 + quat4 + 4 scalars."""
  q = np.full(N, q_value, dtype=np.float64)
  arr = np.concatenate(
    [q, [-0.1, 0.0, 0.55], [1.0, 0.0, 0.0, 0.0], [y_deg, scale, mass, 0.0]]
  )
  assert arr.size == N + 11
  np.save(path, arr)
  return path


# ---------------------------------------------------------------------------
# The fallback branch: what CI and a fresh clone actually get.
# ---------------------------------------------------------------------------


def test_missing_npy_falls_back_instead_of_raising(tmp_path):
  r = gc.resolve_grasp(tmp_path / "not_there.npy", CUBE, verbose=False)
  assert r["source"] == "fallback"
  assert r["robot_root_pos"] == gc._FALLBACK_ROBOT_ROOT_POS
  assert r["cube_init_pos"] == gc._FALLBACK_CUBE_INIT_POS
  assert r["object_edge_m"] == gc._FALLBACK_OBJECT_EDGE_M
  assert r["object_mass_kg"] == gc._FALLBACK_OBJECT_MASS_KG


def test_fallback_is_the_documented_43mm_50g_pose_reach_cube():
  """The cube ladder's placeholder must still be the tuned cube.

  A fallback at the wrong edge length would not error -- it would train fine and
  simply not match the geometry every reward margin in ``pose_reach_terms`` was
  tuned against. It must also match ``shape_families._CUBE_EDGES_M[1]``, which is
  what ``test_shape_families_contract`` checks from the compiled side.
  """
  r = gc.resolve_grasp("/nonexistent/grasp.npy", CUBE, verbose=False)
  assert r["object_edge_m"] == pytest.approx(0.043)
  assert r["object_mass_kg"] == pytest.approx(0.050)


def test_fallback_joint_pos_covers_every_gaiapro_joint():
  """``scene_builder`` raises if any joint name is unmatched -- so must this."""
  r = gc.resolve_grasp("/nonexistent/grasp.npy", CUBE, verbose=False)
  joint_pos = r["joint_pos"]
  for name in GAIA_PRO_SIM_JOINT_NAMES_21:
    assert any(re.fullmatch(p, name) for p in joint_pos), name
  # ...and with 21 joints, exact coverage means exactly 21 keys (no strays).
  assert len(joint_pos) == N


def test_fallback_hand_root_is_palm_up():
  """R_y(-90) puts the palm +X (palm normal) on world +Z."""
  r = gc.resolve_grasp("/nonexistent/grasp.npy", CUBE, verbose=False)
  w, x, y, z = r["robot_root_rot"]
  # Half-angle -45 deg about Y.
  assert (w, x, y, z) == pytest.approx(
    (np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4), 0.0), abs=1e-6
  )


def test_fallback_init_states_are_usable_entity_cfgs():
  r = gc.resolve_grasp("/nonexistent/grasp.npy", CUBE, verbose=False)
  assert r["robot_init_state"].joint_pos == r["joint_pos"]
  assert r["robot_init_state"].joint_vel == {".*": 0.0}
  assert r["cube_init_state"].pos == r["cube_init_pos"]
  assert r["cube_init_state"].rot == r["cube_init_rot"]


# ---------------------------------------------------------------------------
# Per-family resolution: the trained family and the cube ladder move separately.
# ---------------------------------------------------------------------------


def test_the_trained_family_has_its_own_fallback_entry():
  """``_FALLBACK_BY_FAMILY`` must cover ``TRAINED_FAMILY``, or import explodes.

  A missing key means the module cannot resolve at import time at all -- which is
  loud, and therefore the easy case. The *hard* case is a key that exists but
  carries the previous object's pose, which is silent: the hand is placed where
  the old object used to sit, the fingers close on air, and every reward margin
  still computes a finite number.
  """
  assert gc.TRAINED_FAMILY in gc._FALLBACK_BY_FAMILY
  assert gc.TRAINED_FAMILY in gc.TUNED_GRASP_NPY_BY_FAMILY
  trained = gc.resolve_grasp("/nonexistent/grasp.npy", gc.TRAINED_FAMILY, verbose=False)
  cube = gc.resolve_grasp("/nonexistent/grasp.npy", CUBE, verbose=False)
  assert trained["cube_init_pos"] != pytest.approx(cube["cube_init_pos"]), (
    "the trained family's fallback pose is the cube's -- the swap did not take"
  )
  # The size convention, not the mass, is the second discriminator. Mass *can*
  # collide, and did: from the 2026-10-12 swap to the 50 g hammer until the
  # 2026-10-14 swap to the 66 g ``画个锤子 v2``, the trained family weighed exactly
  # what ``_FALLBACK_OBJECT_MASS_KG`` -- the cube's 0.050 kg -- weighs. Today's
  # 0.066 kg tells them apart again, which is precisely why nothing here is
  # asserted on it: the discriminating assertion has to survive the next swap,
  # and ``edge_m`` does, because a mesh family's is ``None`` by construction.
  assert trained["object_edge_m"] is None
  assert cube["object_edge_m"] is not None


def test_a_mesh_family_reports_no_edge_length_rather_than_a_fake_one():
  """``None`` is the correct answer for a hammer, and it must stay ``None``.

  The fallback's ``edge_m`` drives ``_edge()``, which the *cube* ladder reads to
  size its rungs. A mesh family with no edge length must not be given a plausible
  stand-in: a wrong number would silently re-size every cube rung, while ``None``
  fails loudly at the first arithmetic that touches it. This is why the guard is
  on the value and not on a comment.
  """
  assert gc._FALLBACK_BY_FAMILY[gc.TRAINED_FAMILY]["edge_m"] is None
  r = gc.resolve_grasp("/nonexistent/grasp.npy", gc.TRAINED_FAMILY, verbose=False)
  assert r["object_edge_m"] is None


def test_resolve_grasp_rejects_an_unregistered_family():
  """An unknown family must not silently resolve to somebody else's fallback."""
  with pytest.raises(KeyError, match="no fallback registered"):
    gc.resolve_grasp("/nonexistent/grasp.npy", "no_such_family", verbose=False)


def test_the_fallback_log_line_names_the_family_and_a_way_out(capsys):
  """The one line a human is told to read before training on hardware.

  The family has to be *in* the line, not merely implied: a half-done swap leaves
  this path reachable with the previous object's name, and a missing cache is
  then indistinguishable from a correct fresh checkout. The ``pose_editor`` hint
  is asserted for the same reason -- it is the difference between "something is
  wrong" and "run this next".
  """
  gc.resolve_grasp("/nonexistent/grasp.npy", gc.TRAINED_FAMILY)
  out = capsys.readouterr().out
  assert gc.TRAINED_FAMILY in out
  assert "grasp.npy" in out
  assert "pose_editor.py" in out

  # And the family really threads through: the cube's line must not say "hammer".
  gc.resolve_grasp("/nonexistent/grasp.npy", CUBE)
  cube_out = capsys.readouterr().out
  assert CUBE in cube_out
  assert gc.TRAINED_FAMILY not in cube_out


# ---------------------------------------------------------------------------
# The npy branch: what a tuned checkout gets.
# ---------------------------------------------------------------------------


def test_a_tuned_npy_overrides_every_fallback_value(tmp_path):
  path = _write_grasp_npy(tmp_path / "tuned.npy", y_deg=-60.0, scale=0.8, mass=0.062)
  r = gc.resolve_grasp(path, CUBE, verbose=False)

  assert r["source"] == "tuned.npy"
  # The object pose comes from the file, not the placeholder.
  assert r["cube_init_pos"] != pytest.approx(gc._FALLBACK_CUBE_INIT_POS)
  assert r["cube_init_pos"] == pytest.approx((-0.1, 0.0, 0.55))
  # Size and mass ride along, so a re-tune at another scale is not silently
  # trained against the old cube's geometry.
  assert r["object_edge_m"] == pytest.approx(0.043 * 0.8)
  assert r["object_mass_kg"] == pytest.approx(0.062)
  # And the hand pose is the tuned one, not the asset home keyframe.
  assert r["joint_pos"] != gc._FALLBACK_JOINT_POS
  assert set(r["joint_pos"].values()) == {0.25}


def test_a_mesh_family_ignores_the_npys_size_scale_for_its_edge(tmp_path):
  """A hammer has no edge to scale, so a stale ``size_scale`` cannot fake one.

  The npy's ``size_scale`` *is* consumed by the trained family -- the recorder
  writes it back into the cache and ``shape_families`` reads it -- but it must
  reach that path as a raw multiplier, never as ``object_edge_m``.
  """
  path = _write_grasp_npy(tmp_path / "tuned.npy", scale=0.8, mass=0.024)
  r = gc.resolve_grasp(path, gc.TRAINED_FAMILY, verbose=False)
  assert r["source"] == "tuned.npy"
  assert r["object_mass_kg"] == pytest.approx(0.024)
  assert r["object_edge_m"] is None
  assert r["size_scale"] == pytest.approx(0.8)


def test_tuned_npy_hand_y_deg_drives_the_root_rotation(tmp_path):
  path = _write_grasp_npy(tmp_path / "tuned.npy", y_deg=-90.0)
  r = gc.resolve_grasp(path, CUBE, verbose=False)
  assert r["robot_root_rot"] == pytest.approx(
    (np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4), 0.0), abs=1e-9
  )


def test_a_present_but_wrong_hand_npy_raises_rather_than_falling_back(tmp_path):
  """The dangerous middle case: the file is there, so do not quietly ignore it.

  A 31-float file means the *gaia20* cube grasp (`cache/cube_initial_state.npy`,
  a different hand and a 54 mm cube) got pointed at this name. Degrading to the
  placeholder would look like success and train on neither grasp.
  """
  path = tmp_path / "wrong_hand.npy"
  np.save(path, np.zeros(31, dtype=np.float64))
  with pytest.raises(ValueError, match="31"):
    gc.resolve_grasp(path, CUBE, verbose=False)


# ---------------------------------------------------------------------------
# The module-level constants must be exactly what resolve_grasp returns.
# ---------------------------------------------------------------------------


def test_exported_constants_match_a_fresh_resolution_of_the_same_path():
  """Guards against the module body drifting from ``resolve_grasp``.

  The trained group and the cube group are resolved from *different* paths, so
  each is checked against its own fresh resolution -- comparing the cube exports
  against ``TUNED_GRASP_NPY`` would pass only while the two objects happened to
  agree, which is exactly the coincidence the split removed.
  """
  trained = gc.resolve_grasp(gc.TUNED_GRASP_NPY, gc.TRAINED_FAMILY, verbose=False)
  assert gc.GAIAPRO_POSE_REACH_GRASP_SOURCE == trained["source"]
  assert gc.GAIAPRO_POSE_REACH_ROBOT_ROOT_POS == trained["robot_root_pos"]
  assert gc.GAIAPRO_POSE_REACH_ROBOT_ROOT_ROT == trained["robot_root_rot"]
  assert gc.GAIAPRO_POSE_REACH_OBJECT_INIT_POS == trained["cube_init_pos"]
  assert gc.GAIAPRO_POSE_REACH_OBJECT_INIT_ROT == trained["cube_init_rot"]
  assert gc.GAIAPRO_POSE_REACH_OBJECT_MASS_KG == trained["object_mass_kg"]
  assert gc.GAIAPRO_POSE_REACH_JOINT_POS == trained["joint_pos"]
  assert gc.GAIAPRO_POSE_REACH_ROBOT_INIT_STATE.joint_pos == trained["joint_pos"]
  assert gc.GAIAPRO_POSE_REACH_OBJECT_INIT_STATE.pos == trained["cube_init_pos"]

  cube = gc.resolve_grasp(gc.TUNED_GRASP_NPY_BY_FAMILY[CUBE], CUBE, verbose=False)
  assert gc.GAIAPRO_POSE_REACH_CUBE_INIT_POS == cube["cube_init_pos"]
  assert gc.GAIAPRO_POSE_REACH_CUBE_INIT_ROT == cube["cube_init_rot"]
  assert gc.GAIAPRO_POSE_REACH_CUBE_EDGE_M == cube["object_edge_m"]
  assert gc.GAIAPRO_POSE_REACH_CUBE_MASS_KG == cube["object_mass_kg"]
  assert gc.GAIAPRO_POSE_REACH_CUBE_INIT_STATE.pos == cube["cube_init_pos"]


def test_the_source_label_says_which_grasp_this_checkout_has():
  """Read this when a run's grip looks wrong: it names the branch taken."""
  assert gc.GAIAPRO_POSE_REACH_GRASP_SOURCE in ("fallback", gc.TUNED_GRASP_NPY.name)
  if not gc.TUNED_GRASP_NPY.exists():
    assert gc.GAIAPRO_POSE_REACH_GRASP_SOURCE == "fallback"


def test_per_family_cache_files_do_not_collide():
  """One npy per family, named after that family, all under ``cache/``.

  A shared path would make the second family read the first family's grip, which
  parses fine and trains against the wrong object.
  """
  for path in gc.TUNED_GRASP_NPY_BY_FAMILY.values():
    assert path.parent.name == "cache"
  names = [p.name for p in gc.TUNED_GRASP_NPY_BY_FAMILY.values()]
  assert len(set(names)) == len(names), f"two families share a cache file: {names}"
  # The gaia20 file is a different hand and a 54 mm cube -- never point at it.
  assert all(n != "cube_initial_state.npy" for n in names)
  # The trained family's own file has to name the trained family: this is the one
  # that catches a half-done swap, where ``TRAINED_FAMILY`` moved but the lookup
  # still reads the previous object's grip. The cube ladder's entry is exempt by
  # history -- ``cube_initial_state_gaiapro.npy`` predates per-family naming -- and
  # it is pinned by name in ``test_the_shipped_cube_cache_...`` above instead.
  assert gc.TRAINED_FAMILY in gc.TUNED_GRASP_NPY.name, (
    f"the trained family is {gc.TRAINED_FAMILY!r} but its grasp comes from "
    f"{gc.TUNED_GRASP_NPY.name}"
  )
  assert gc.TUNED_GRASP_NPY is gc.TUNED_GRASP_NPY_BY_FAMILY[gc.TRAINED_FAMILY]


def test_the_real_tuned_grasp_loads_when_present():
  """Skip-if-absent: the file is gitignored, so this is a local-only check."""
  if not gc.TUNED_GRASP_NPY.exists():
    pytest.skip(f"{gc.TUNED_GRASP_NPY} not present (gitignored)")
  grasp = gc.load_tuned_grasp(gc.TUNED_GRASP_NPY)
  assert grasp is not None
  assert len(grasp["robot_init_state"].joint_pos) == N
  assert grasp["mass_kg"] > 0.0
  assert grasp["size_scale"] > 0.0


def test_the_shipped_cube_cache_is_the_object_the_fallback_documents():
  """The two branches must name the *same* object, or one of them is a lie.

  ``resolve_grasp`` reaches the edge and the mass by two different routes: the
  fallback branch returns the literals, the npy branch multiplies the fallback edge
  by the file's ``size_scale`` and takes the mass straight from the file. Comparing
  the branches against each other is the only assertion that catches a **stale
  cache** -- a re-tuned npy whose recorded size and weight no longer describe the
  geometry ``shape_families`` bakes.

  ``test_shape_families_contract`` catches the *edge* half of that (it compares the
  compiled box against this constant), but not the mass half: the cube families'
  mass is ``_TUNED_MASS_KG * (edge / _TUNED_EDGE_M) ** 3``, which is *by
  construction* the npy's own mass once the edges agree, so its mass assertion
  cannot fail from a stale file. Hence this test.

  This is the **cube's** pair of branches. The trained family's own cache is not
  comparable this way -- a hammer has no edge length to cross-check -- so it is
  covered by ``test_exported_constants_match_a_fresh_resolution_of_the_same_path``
  and by ``test_the_trained_family_has_its_own_fallback_entry`` instead.
  """
  cube_path = gc.TUNED_GRASP_NPY_BY_FAMILY[CUBE]
  if not cube_path.exists():
    pytest.skip(f"{cube_path} not present (gitignored)")

  tuned = gc.resolve_grasp(cube_path, CUBE, verbose=False)
  fallback = gc.resolve_grasp("/nonexistent/grasp.npy", CUBE, verbose=False)

  assert tuned["source"] != fallback["source"]
  assert tuned["object_edge_m"] == pytest.approx(fallback["object_edge_m"]), (
    f"{cube_path.name} records size_scale={tuned['size_scale']}, which "
    f"resolves to {tuned['object_edge_m'] * 1e3:.2f} mm, but the task's documented "
    f"target edge is {fallback['object_edge_m'] * 1e3:.2f} mm -- re-tune the grasp "
    f"or move the literal, not just one of them"
  )
  assert tuned["object_mass_kg"] == pytest.approx(fallback["object_mass_kg"]), (
    f"{cube_path.name} was saved at {tuned['object_mass_kg']:.4f} kg but "
    f"the task's documented target is {fallback['object_mass_kg']:.4f} kg -- the "
    f"palm penalty's reference force and the reward margins are written for the "
    f"latter"
  )
