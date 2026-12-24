# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Gaia20 Hand reorientation environment configuration."""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from stella_reorientation.assets.objects.inhand_object.object_cfg import (
  get_inhand_object_cfg,
)
from stella_reorientation.assets.robots.gaiahand20_right import (
  get_gaia20_hand_cfg,
)
from stella_reorientation.tasks.reorient import mdp
from stella_reorientation.tasks.reorient.config.gaia20_hand.gaia20_constants import (
  GAIA20_REORIENT_CUBE_INIT_STATE,
  GAIA20_REORIENT_ROBOT_INIT_STATE,
)
from stella_reorientation.tasks.reorient.mdp import gaia20_exit
from stella_reorientation.tasks.reorient.reorient_env_cfg import make_reorient_env_cfg
from stella_reorientation.tasks.reorient.tooling.gaia20_backlash import (
  configure_backlash_training,
)

_GAIA20_FINGERS = r"(thumb|index|middle|ring|little)"
_GAIA20_NON_THUMB_FINGERS = r"(index|middle|ring|little)"
_GAIA20_TIP_SITE_NAMES = (rf".*_{_GAIA20_FINGERS}_tip",)
_GAIA20_TIP_BODY_NAMES = (rf".*_{_GAIA20_FINGERS}_link_4",)
_GAIA20_TIP_COLLISION_GEOMS = (rf".*_{_GAIA20_FINGERS}_link_4_col",)
_GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES = (
  ".*_palm_link",
  rf".*_{_GAIA20_FINGERS}_link_[12]",
)
_GAIA20_DISTAL_OBJECT_CONTACT_BODIES = (rf".*_{_GAIA20_FINGERS}_link_[34]",)
_GAIA20_FINGER_COLLISION_GEOMS = (rf".*_{_GAIA20_FINGERS}_link_[1-4]_col",)
_GAIA20_ROBOT_CONTACT_GEOMS = (
  "right_base_link_col",
  rf".*_{_GAIA20_FINGERS}_link_[1-4]_col",
)
_GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS = (
  "right_base_link_col",
  "right_thumb_link_1_col",
  "right_thumb_link_3_col",
  "right_thumb_link_4_col",
)
_GAIA20_CONTACT_PARAMS_FINGER_GEOMS = (
  rf".*_{_GAIA20_NON_THUMB_FINGERS}_link_[2-4]_col",
)
_GAIA20_UNDESIRED_OBJECT_CONTACT_BODIES = (
  ".*_palm_link",
  ".*_thumb_link_1",
  ".*_index_link_1",
  ".*_index_link_2",
  ".*_index_link_3",
  ".*_middle_link_1",
  ".*_middle_link_2",
  ".*_middle_link_3",
  ".*_ring_link_1",
  ".*_ring_link_2",
  ".*_ring_link_3",
  ".*_little_link_1",
  ".*_little_link_2",
)
_GAIA20_CAGE_ESCAPE_BODIES = (
  ".*_palm_link",
  rf".*_{_GAIA20_FINGERS}_link_[1-4]",
)
_GAIA20_RESET_JOINT_POSITION_RANGE = {
  ".*_joint_1": (-0.3, -0.1),
  ".*_joint_2": (0.0, 0.0),
  ".*_joint_3": (-0.3, -0.1),
  ".*_joint_4": (-0.3, -0.1),
}


def gaia20_hand_reorient_env_cfg(
  play: bool = False, num_envs: int = 8192, *, thumb_index_rewards: bool = False
) -> ManagerBasedRlEnvCfg:
  """Create the Gaia20 Hand reorientation task configuration."""
  cfg = make_reorient_env_cfg(
    play=play,
    num_envs=num_envs,
    tip_site_names=_GAIA20_TIP_SITE_NAMES,
    tip_body_names=_GAIA20_TIP_BODY_NAMES,
    tip_collision_geoms=_GAIA20_TIP_COLLISION_GEOMS,
    undesired_object_contact_bodies=_GAIA20_UNDESIRED_OBJECT_CONTACT_BODIES,
    proximal_object_contact_bodies=_GAIA20_PROXIMAL_OBJECT_CONTACT_BODIES,
    distal_object_contact_bodies=_GAIA20_DISTAL_OBJECT_CONTACT_BODIES,
    finger_collision_geoms=_GAIA20_FINGER_COLLISION_GEOMS,
    robot_friction_geoms=_GAIA20_ROBOT_CONTACT_GEOMS,
    contact_params_palm_thumb_geoms=_GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS,
    contact_params_finger_geoms=_GAIA20_CONTACT_PARAMS_FINGER_GEOMS,
    dr_param_geoms=_GAIA20_ROBOT_CONTACT_GEOMS,
    cage_escape_bodies=_GAIA20_CAGE_ESCAPE_BODIES,
    reset_joint_position_range=_GAIA20_RESET_JOINT_POSITION_RANGE,
  )
  cfg.scene.entities = {
    "robot": get_gaia20_hand_cfg(),
    "object": get_inhand_object_cfg(edge_m=0.050, mass_kg=0.100),
  }
  cfg.scene.entities["robot"].init_state = GAIA20_REORIENT_ROBOT_INIT_STATE
  cfg.scene.entities["object"].init_state = GAIA20_REORIENT_CUBE_INIT_STATE
  cfg.viewer.body_name = "right_palm_link"

  if thumb_index_rewards:
    for name, func, weight in (
      ("thumb_index_outward_speed", mdp.thumb_index_outward_speed, -3.0),
      ("thumb_index_support_loss", mdp.thumb_index_support_loss, -6.0),
    ):
      cfg.rewards[name] = RewardTermCfg(
        func=func,
        weight=weight,
        params={
          "robot_cfg": SceneEntityCfg(
            "robot",
            body_names=("right_palm_link", "right_thumb_link_2", "right_index_link_2"),
            site_names=("right_thumb_tip", "right_index_tip"),
            preserve_order=True,
          ),
        },
      )

  cfg.events["contact_params_palm_thumb"] = EventTermCfg(
    mode="startup",
    func=mdp.randomize_contact_params,
    params={
      "robot_cfg": SceneEntityCfg(
        "robot",
        geom_names=_GAIA20_CONTACT_PARAMS_PALM_THUMB_GEOMS,
      ),
      "solref_timeconst_range": (1.0, 2.0),
      "solref_dampratio_range": (0.8, 1.2),
      "solimp_width_range": (2.0, 5.0),
      "solimp_dmin_range": (0.5, 1.0),
    },
  )

  cfg.events.pop("robot_geom_size", None)
  if not play:
    cfg.events.pop("geom_size_curriculum_event", None)

  return cfg


def gaia20_backlash_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = gaia20_hand_reorient_env_cfg(play=play, thumb_index_rewards=True)
  configure_backlash_training(cfg, play=play)
  return cfg


def gaia20_backlash_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Experimental clearance and directional support. Preserve policy inputs."""
  cfg = gaia20_hand_reorient_env_cfg(play=play, thumb_index_rewards=True)
  configure_backlash_training(cfg, play=play, wear_v2=True)
  cfg.scene.sensors = tuple(
    replace(s, history_length=cfg.decimation) if s.name == "palm_object_contact" else s
    for s in cfg.scene.sensors
  ) + (
    ContactSensorCfg(
      name="finger_cube_impulse",
      primary=ContactMatch(
        mode="subtree", pattern=rf"right_{_GAIA20_FINGERS}_link_1", entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="cube", entity="object"),
      fields=("force",),
      reduce="netforce",
      num_slots=1,
      history_length=cfg.decimation,
    ),
  )
  for key, func in (
    ("thumb_index_outward_speed", gaia20_exit.outward_speed),
    ("thumb_index_support_loss", gaia20_exit.support_loss),
  ):
    reward = cfg.rewards[key]
    reward.func = func
    reward.params.update(
      object_cfg=SceneEntityCfg("object", body_names=("cube",), geom_names=("cube",)),
      lookahead=0.10,
    )
  return cfg
