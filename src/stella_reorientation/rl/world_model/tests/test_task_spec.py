# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Contract test for the observation widths in the probed task spec.

The spec's observation table is where a silent off-by-a-factor lives. mjlab
stores each term's **shape tuple** with the batch axis already dropped
(``observation_manager.py``, ``obs_dims[1:]``), so a scalar term is ``()`` and a
3-vector is ``(3,)``. Reading the tuple's ``len`` -- or ``numel()`` of a tensor
built from it -- reports ``1`` for a 3-vector and for a scalar alike, and the
resulting table still looks like a table. The check below is against the
manager's own flattened group width, which is computed by a different branch of
the same file and is what the network's input layer is sized from.
"""

from __future__ import annotations

import numpy as np
import pytest

from stella_reorientation.rl.world_model.parity_oracle import OracleConfig, build_env
from stella_reorientation.rl.world_model.task_spec import probe_task_spec


@pytest.fixture(scope="module")
def env():
  built = build_env(OracleConfig(num_envs=2, steps=1, device="cpu"))
  try:
    yield built
  finally:
    built.close()


def test_every_term_width_is_its_flattened_size(env):
  spec = probe_task_spec(env)
  manager = env.observation_manager
  assert spec.observation_terms == {
    group: tuple(names) for group, names in manager.active_terms.items()
  }
  for group, dims in spec.observation_dims.items():
    assert len(dims) == len(manager.active_terms[group]), group
    assert all(dimension >= 1 for dimension in dims), (group, dims)
    assert sum(dims) == int(np.prod(manager.group_obs_dim[group])), group


def test_an_explicit_table_is_accepted_but_still_checked(env):
  """The override exists for reading a recorded run; it is not a free pass."""
  manager = env.observation_manager
  widths = {
    group: [int(np.prod(dims)) for dims in manager.group_obs_term_dim[group]]
    for group in manager.active_terms
  }
  spec = probe_task_spec(env, observation_dims=widths)
  assert spec.observation_dims == {g: tuple(w) for g, w in widths.items()}

  group = next(iter(widths))
  with pytest.raises(ValueError, match="missing groups"):
    probe_task_spec(env, observation_dims={k: v for k, v in widths.items() if k != group})
  with pytest.raises(ValueError, match="unknown groups"):
    probe_task_spec(env, observation_dims={**widths, "nonsense": [1]})
  with pytest.raises(ValueError, match="dims for"):
    probe_task_spec(env, observation_dims={**widths, group: widths[group][:-1]})
