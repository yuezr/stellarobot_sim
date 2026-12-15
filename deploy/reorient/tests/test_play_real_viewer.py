# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

import mujoco
import numpy as np
import pytest
from deploy.reorient.scripts.play_real import (
    SUCCESS_OVERLAY_FONT,
    SUCCESS_OVERLAY_POSITION,
    SUCCESS_OVERLAY_TEXT,
    _AutoGoalDriver,
    _home_and_close_real_hand_env,
    _set_success_overlay,
    _success_overlay_deadline,
    _sync_success_joint_target_hold,
    _sync_viewer_with_success_overlay,
)


class _FakeViewer:
    def __init__(self):
        self.texts = None
        self.set_count = 0
        self.clear_count = 0
        self.calls = []

    def set_texts(self, texts):
        self.texts = texts
        self.set_count += 1
        self.calls.append("set_texts")

    def clear_texts(self):
        self.clear_count += 1
        self.calls.append("clear_texts")

    def sync(self):
        self.calls.append("sync")


class _FakeHoldEnv:
    def __init__(self, events=None):
        self.events = events if events is not None else []
        self.hold_active = False

    def hold_current_joint_target(self):
        self.events.append("hold")
        self.hold_active = True

    def release_joint_target_hold(self):
        self.events.append("release")
        self.hold_active = False

    def close(self):
        self.events.append("close")


class _FakeShutdownDriver:
    def __init__(self, events, home_error=None):
        self.events = events
        self.home_error = home_error

    def home(self):
        self.events.append("home")
        if self.home_error is not None:
            raise self.home_error


def test_success_overlay_is_large_top_center_text_submitted_each_visible_frame():
    viewer = _FakeViewer()

    visible = _set_success_overlay(viewer, True, False)

    font, position, text, right_text = viewer.texts
    assert visible
    assert font == SUCCESS_OVERLAY_FONT == mujoco.mjtFontScale.mjFONTSCALE_300
    assert position == SUCCESS_OVERLAY_POSITION == mujoco.mjtGridPos.mjGRID_TOP
    assert text == SUCCESS_OVERLAY_TEXT == "SUCCESS"
    assert right_text == ""
    assert viewer.set_count == 1
    assert viewer.clear_count == 0

    visible = _set_success_overlay(viewer, True, visible)
    assert visible
    assert viewer.set_count == 2

    visible = _set_success_overlay(viewer, False, visible)
    assert not visible
    assert viewer.set_count == 2
    assert viewer.clear_count == 1

    visible = _set_success_overlay(viewer, False, visible)
    assert not visible
    assert viewer.clear_count == 1


def test_success_overlay_is_submitted_after_scene_sync():
    viewer = _FakeViewer()

    visible = _sync_viewer_with_success_overlay(viewer, True, False)

    assert visible
    assert viewer.calls == ["sync", "set_texts"]

    visible = _sync_viewer_with_success_overlay(viewer, False, visible)

    assert not visible
    assert viewer.calls[-2:] == ["sync", "clear_texts"]


def test_success_deadline_starts_only_for_achievement():
    now = 12.5

    pending_until = _success_overlay_deadline(
        {
            "reason": "achievement_pending",
            "pause_sec": 3.0,
            "pause_until_sec": 15.5,
        },
        current_until=0.0,
    )
    timeout_until = _success_overlay_deadline(
        {"reason": "timeout"}, current_until=4.0
    )
    inactive_until = _success_overlay_deadline(
        None, current_until=4.0
    )

    assert pending_until == now + 3.0
    assert timeout_until == 4.0
    assert inactive_until == 4.0


def test_auto_goal_keeps_achieved_goal_until_success_pause_expires():
    initial_goal = np.array([1.0, 0.0, 0.0, 0.0])
    next_goal = np.array([0.0, 1.0, 0.0, 0.0])
    cube_quat = initial_goal.copy()
    driver = _AutoGoalDriver(
        initial_quat_wxyz=initial_goal,
        success_threshold_rad=0.3,
        hold_sec=0.1,
        min_goal_angle_rad=0.0,
        timeout_sec=0.2,
        success_pause_sec=3.0,
        ctrl_dt=0.05,
        sampler=lambda: next_goal.copy(),
    )

    assert driver.tick(cube_quat, 0.0, 0.0) is None
    pending = driver.tick(cube_quat, 0.0, 0.05)

    assert pending["reason"] == "achievement_pending"
    assert pending["pause_sec"] == 3.0
    assert pending["pause_until_sec"] == 3.05
    assert driver.success_pending()
    np.testing.assert_array_equal(driver.latest(), initial_goal)

    # Timeout is ignored while the completed success is in its display pause.
    assert driver.tick(cube_quat, 1.0, 1.0) is None
    np.testing.assert_array_equal(driver.latest(), initial_goal)

    completed = driver.tick(cube_quat, 1.0, 3.06)

    assert completed["reason"] == "achievement"
    assert completed["pause_sec"] == 3.0
    assert not driver.success_pending()
    np.testing.assert_array_equal(driver.latest(), next_goal)


def test_auto_goal_rejects_negative_success_pause():
    with pytest.raises(ValueError, match="success_pause_sec must be non-negative"):
        _AutoGoalDriver(
            initial_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            success_threshold_rad=0.3,
            hold_sec=3.0,
            min_goal_angle_rad=0.0,
            timeout_sec=20.0,
            success_pause_sec=-0.1,
            ctrl_dt=0.05,
        )


def test_success_event_latches_target_until_final_switch_event():
    env = _FakeHoldEnv()

    _sync_success_joint_target_hold(
        env,
        {"reason": "achievement_pending"},
    )
    assert env.hold_active

    _sync_success_joint_target_hold(env, None)
    assert env.hold_active

    _sync_success_joint_target_hold(env, {"reason": "achievement"})
    assert not env.hold_active
    assert env.events == ["hold", "release"]


def test_shutdown_returns_home_before_environment_close():
    events = []
    env = _FakeHoldEnv(events)
    driver = _FakeShutdownDriver(events)

    homed = _home_and_close_real_hand_env(env, driver)

    assert homed
    assert events == ["release", "home", "close"]


@pytest.mark.parametrize(
    "home_error",
    [RuntimeError("home failed"), KeyboardInterrupt()],
)
def test_shutdown_home_failure_still_closes_environment(home_error):
    events = []
    env = _FakeHoldEnv(events)
    driver = _FakeShutdownDriver(events, home_error=home_error)

    homed = _home_and_close_real_hand_env(env, driver)

    assert not homed
    assert events == ["release", "home", "close"]
