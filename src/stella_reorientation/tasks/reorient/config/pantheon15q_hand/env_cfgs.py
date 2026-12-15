# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Pantheon15Q Hand Reorient environment configurations.

Gaia20 per-joint kp/kv/forcerange on Pantheon15Q geometry.
Mirrors Gaia20 V3 baseline config with Pantheon-specific collision geoms.

Autoresearch-tuned best config (session train-260617-1112, round R7):
35mm/34g cube + min_std 0.25 + entropy 0.003 (set in rsl_rl/ppo.py) +
close_bonus 24 + hold_escalation 17, 50k steps -> success 81.1% / ori_error 1.04
(checkpoint 2026-06-20_10-55-44_AR_R7_35mm_10k/model_49995.pt). 35mm is the
structural floor: R8's 30mm/22g cube was flung from the hand at full curriculum.
All overrides live in this file only -- shared reorient_terms.py / PPO untouched.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from stella_reorientation.assets.objects.inhand_object.object_cfg import (
  get_inhand_object_cfg,
)
from stella_reorientation.assets.robots.pantheon15q_hand import get_pantheon15q_hand_cfg
from stella_reorientation.tasks.reorient import mdp
from stella_reorientation.tasks.reorient.config.pantheon15q_hand.pantheon15q_constants import (
  PANTHEON15Q_REORIENT_CUBE_INIT_STATE,
  PANTHEON15Q_REORIENT_ROBOT_INIT_STATE,
)
from stella_reorientation.tasks.reorient.reorient_env_cfg import make_reorient_env_cfg


def pantheon15q_hand_reorient_env_cfg(
  play: bool = False, num_envs: int = 8192
) -> ManagerBasedRlEnvCfg:
  """Create Pantheon15Q Hand Reorient task configuration."""
  cfg = make_reorient_env_cfg(play=play, num_envs=num_envs)
  cfg.scene.entities = {
    "robot": get_pantheon15q_hand_cfg(),
    "object": get_inhand_object_cfg(edge_m=0.035, mass_kg=0.034),
  }
  cfg.scene.entities["robot"].init_state = PANTHEON15Q_REORIENT_ROBOT_INIT_STATE
  cfg.scene.entities["object"].init_state = PANTHEON15Q_REORIENT_CUBE_INIT_STATE
  cfg.viewer.body_name = "right_palm_link"

  cfg.events["contact_params_palm_thumb"] = EventTermCfg(
    mode="startup",
    func=mdp.randomize_contact_params,
    params={
      "robot_cfg": SceneEntityCfg(
        "robot",
        geom_names=(
          "right_palm_collision",
          "right_finger1_link2_col",
          "right_finger1_link3_col",
          "right_finger1_link4_col",
        ),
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

  # R6 precision & holding pivot (Pantheon15Q only): ori_error plateaued ~1.12 and
  # success_env_frac stalled in the high-0.70s after the exploration-floor lever
  # tapped out. Boost the precision reward (orientation_close_bonus, margin 0.5 rad)
  # and the sustained-hold reward (hold_escalation) to push success_env_frac toward
  # the Gaia20v3 baseline. Overrides only — shared reorient_terms.py is untouched.
  cfg.rewards["orientation_close_bonus"].weight = 24.0  # was 15.0
  cfg.rewards["hold_escalation"].weight = 17.0  # was 11.4

  return cfg
