# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Stellarobot
"""Tip-spin task: continuous in-hand rotation of an object about its own +Z axis.

Unlike :mod:`stella_reorientation.tasks.reorient` — which chases a sequence of
discrete SO(3) goal poses — this task has **no goal pose at all**. The object is
rewarded for spinning continuously about a fixed axis, so the reward is an
angular-velocity projection (following HORA, ``thirdparty/hora``) rather than an
orientation-alignment kernel.

The policy is **blind**: its observation is pure proprioception (joint angles,
joint-target error, action history). No object pose, no AprilTag, no camera. The
prior that makes this work is that the object stays near the calibrated grasp
pose while spinning, so the hand can drive it open-loop and correct from contact
dynamics alone. Deployment therefore needs only joint encoders.

This package owns only the spin-specific terms. Everything object-agnostic
(actions, cage/drop logic, joint resets, DR, contact metrics) is imported
read-only from ``tasks.reorient.mdp`` — that task's modules are never modified.
"""
