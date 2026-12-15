# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot

from types import SimpleNamespace

import pytest
from deploy.reorient.scripts.cube_world_observer import (
    _disable_realsense_auto_exposure_priority,
)


class _FakeColorSensor:
    def __init__(self, *, supported=True, readback=0.0):
        self.supported = supported
        self.readback = readback
        self.set_calls = []

    def supports(self, option):
        return self.supported

    def set_option(self, option, value):
        self.set_calls.append((option, value))

    def get_option(self, option):
        return self.readback


class _FakeProfile:
    def __init__(self, sensor):
        self._device = SimpleNamespace(first_color_sensor=lambda: sensor)

    def get_device(self):
        return self._device


def test_disables_supported_auto_exposure_priority():
    sensor = _FakeColorSensor()
    rs_module = SimpleNamespace(
        option=SimpleNamespace(auto_exposure_priority="auto_exposure_priority")
    )

    configured = _disable_realsense_auto_exposure_priority(
        rs_module, _FakeProfile(sensor)
    )

    assert configured
    assert sensor.set_calls == [("auto_exposure_priority", 0.0)]


def test_unsupported_auto_exposure_priority_is_nonfatal():
    sensor = _FakeColorSensor(supported=False)
    rs_module = SimpleNamespace(
        option=SimpleNamespace(auto_exposure_priority="auto_exposure_priority")
    )

    configured = _disable_realsense_auto_exposure_priority(
        rs_module, _FakeProfile(sensor)
    )

    assert not configured
    assert sensor.set_calls == []


def test_rejects_nonzero_auto_exposure_priority_readback():
    sensor = _FakeColorSensor(readback=1.0)
    rs_module = SimpleNamespace(
        option=SimpleNamespace(auto_exposure_priority="auto_exposure_priority")
    )

    with pytest.raises(RuntimeError, match="readback must be 0"):
        _disable_realsense_auto_exposure_priority(
            rs_module, _FakeProfile(sensor)
        )
