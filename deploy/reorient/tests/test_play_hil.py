# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

from deploy.reorient.scripts import play_hil


def test_main_replaces_frozen_play_config_for_single_native_env(monkeypatch):
    captured = {}
    env_cfg = object()
    agent_cfg = object()

    monkeypatch.setattr(
        play_hil.sys,
        "argv",
        [
            "play_hil.py",
            "--task",
            "Gaia20Hand_Reorient",
            "--checkpoint-file",
            "model.pt",
            "--num-envs",
            "4",
            "--viewer",
            "auto",
        ],
    )
    monkeypatch.setattr(play_hil, "list_tasks", lambda: ["Gaia20Hand_Reorient"])
    monkeypatch.setattr(
        play_hil,
        "prepare_task_cfgs",
        lambda task_id, overrides, *, play: (env_cfg, agent_cfg),
    )

    def capture_run(task_id, cfg, prepared_env_cfg, prepared_agent_cfg, **kwargs):
        captured.update(
            task_id=task_id,
            cfg=cfg,
            env_cfg=prepared_env_cfg,
            agent_cfg=prepared_agent_cfg,
            kwargs=kwargs,
        )

    monkeypatch.setattr(play_hil, "run_play_with_cfg", capture_run)

    play_hil.main()

    assert captured["task_id"] == "Gaia20Hand_Reorient"
    assert captured["cfg"].num_envs == 1
    assert captured["cfg"].viewer == "native"
    assert captured["cfg"].checkpoint_file == "model.pt"
    assert captured["env_cfg"] is env_cfg
    assert captured["agent_cfg"] is agent_cfg
