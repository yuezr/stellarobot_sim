# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 Hand robot configuration."""

from functools import partial
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

_ASSET_DIR = Path(__file__).resolve().parent

# joint_3 -> joint_4 coupling variants. Both files are identical apart from the
# <equality>/<tendon> block; see the tendon XML's header for the measured
# difference and why a checkpoint does not transfer between them.
_COUPLING_XML: dict[str, str] = {
  "equality": "gaiahand20_right.xml",
  "tendon": "gaiahand20_right_tendon.xml",
}
DEFAULT_HAND_COUPLING = "equality"


def _resolve_gaia20_hand_xml(
  hand_side: str, coupling: str = DEFAULT_HAND_COUPLING
) -> Path:
  """Path to the Gaia20 MJCF for ``coupling``.

  ``coupling`` defaults to ``"equality"`` — the model every released checkpoint
  was trained on — and ``hand_side`` stays the first positional argument, so the
  existing call sites are unaffected.
  """
  if hand_side != "right":
    raise ValueError(
      f"Unsupported hand_side '{hand_side}'. Only 'right' is available for Gaia20."
    )
  if coupling not in _COUPLING_XML:
    # No fallback: silently loading the wrong linkage model would be measured as
    # a policy difference rather than an asset mistake.
    raise ValueError(
      f"Unknown hand coupling '{coupling}'. Valid: {sorted(_COUPLING_XML)}"
    )
  gaiahand20_right_xml = _ASSET_DIR / "mjcf" / _COUPLING_XML[coupling]
  if not gaiahand20_right_xml.exists():
    raise FileNotFoundError(f"Gaia20 right-hand MJCF not found: {gaiahand20_right_xml}")
  return gaiahand20_right_xml


def _add_assets(
  assets: dict[str, bytes], mesh_root: Path, meshdir: str, pattern: str
) -> None:
  for path in mesh_root.glob(pattern):
    if path.is_file():
      assets[f"{meshdir}/{path.name}"] = path.read_bytes()


def _get_assets(xml_path: Path, meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  mesh_root = (xml_path.parent / meshdir).resolve()
  _add_assets(assets, mesh_root, meshdir, "*.STL")
  _add_assets(assets, mesh_root, meshdir, "*.stl")
  _add_assets(assets, mesh_root, meshdir, "*.OBJ")
  _add_assets(assets, mesh_root, meshdir, "*.obj")
  return assets


def _get_spec(
  xml_path: Path,
  stiffness_scale: float = 1.0,
  force_scale: float = 1.0,
) -> mujoco.MjSpec:
  """Load the Gaia20 MJCF and optionally rescale the hand actuators.

  ``stiffness_scale`` multiplies the position-actuator stiffness (``kp``), and
  ``force_scale`` the actuator force limit (``forcerange``) -- see
  ``get_gaia20_hand_cfg``. Both default to 1.0 (no change), so every existing
  call site that does not pass them reproduces the shipped model byte-for-byte.
  """
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.assets = _get_assets(xml_path, spec.meshdir)
  if stiffness_scale != 1.0 or force_scale != 1.0:
    for actuator in spec.actuators:
      # "Stiffness" is kp. MuJoCo writes a position actuator's gains as
      # gainprm[0] = kp with the linked velocity term biasprm[1] = -kp
      # (biasprm[2] = -kv is the damping and is deliberately left untouched --
      # scaling it would be a damping-ratio change, not a stiffness change).
      # Scale both fields together so the compiled model stays consistent.
      if stiffness_scale != 1.0:
        gain = actuator.gainprm
        gain[0] *= stiffness_scale
        actuator.gainprm = gain
        bias = actuator.biasprm
        bias[1] *= stiffness_scale
        actuator.biasprm = bias
      # "Force" is the actuator effort limit, the ±forcerange clamp.
      if force_scale != 1.0:
        actuator.forcerange = actuator.forcerange * force_scale
  return spec


GAIA20_HAND_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    XmlActuatorCfg(
      target_names_expr=(".*_(thumb|index|middle|ring|little)_joint_.*",),
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)


GAIA20_HAND_HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.5),
  rot=(1.0, 0.0, 0.0, 0.0),
  joint_pos={
    # Thumb — 4 independent joints
    ".*_thumb_joint_1": 0.0,
    ".*_thumb_joint_2": 0.35,
    ".*_thumb_joint_3": 0.6,
    ".*_thumb_joint_4": 0.6,
    # Index — joint_4 is mimic of joint_3
    ".*_index_joint_1": 0.0,
    ".*_index_joint_2": 0.8,
    ".*_index_joint_3": 0.8,
    ".*_index_joint_4": 0.5,
    # Middle
    ".*_middle_joint_1": 0.0,
    ".*_middle_joint_2": 0.8,
    ".*_middle_joint_3": 0.8,
    ".*_middle_joint_4": 0.5,
    # Ring
    ".*_ring_joint_1": 0.0,
    ".*_ring_joint_2": 0.8,
    ".*_ring_joint_3": 0.8,
    ".*_ring_joint_4": 0.5,
    # Little
    ".*_little_joint_1": 0.3,
    ".*_little_joint_2": 0.8,
    ".*_little_joint_3": 0.8,
    ".*_little_joint_4": 0.5,
  },
  joint_vel={".*": 0.0},
)


def get_gaia20_hand_cfg(
  hand_side: str = "right",
  coupling: str = DEFAULT_HAND_COUPLING,
  stiffness_scale: float = 1.0,
  force_scale: float = 1.0,
) -> EntityCfg:
  """Build the Gaia20 Hand EntityCfg.

  ``coupling`` selects the joint_3 -> joint_4 linkage model and is baked into
  ``spec_fn`` here, so scene assembly never learns a variant exists. The flip
  side is that the serialized ``params/env.yaml`` does NOT record which XML was
  used -- the only readable trace is ``cfg.scene.entities["robot"].spec_fn.args``
  on a live cfg, which is what the tests assert against, and the ``hand_coupling``
  key the ONNX sidecar publishes for deployment.

  ``stiffness_scale`` / ``force_scale`` uniformly rescale the hand's position
  actuators when the MJCF is loaded (``_get_spec``): stiffness = ``kp``, force =
  ``forcerange``. Default 1.0 = the authored XML unchanged, so the checkpoints
  trained before this knob was added still reproduce. This is a deterministic
  nominal change baked into the base model, distinct from the per-episode
  ``pd_gains`` / contact DR events, which -- starting from this new nominal --
  still randomize on top of it.
  """
  xml_path = _resolve_gaia20_hand_xml(hand_side, coupling)
  return EntityCfg(
    init_state=GAIA20_HAND_HOME_KEYFRAME,
    spec_fn=partial(_get_spec, xml_path, stiffness_scale, force_scale),
    articulation=GAIA20_HAND_ARTICULATION,
  )
