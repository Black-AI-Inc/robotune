# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Cartesian control: EndPoseCtrl, MoveL (straight lines), MoveLRelative, CartesianVelocityCtrl."""
import time

import numpy as np

from _common import make_arm

arm = make_arm(__doc__)
start = arm.GetArmEndPoseMsgs()
print("TCP:", start)

# Straight-line square in the base XY plane, orientation kept.
for d in ([0.03, 0, 0], [0, 0.03, 0], [-0.03, 0, 0], [0, -0.03, 0]):
    arm.MoveLRelative(*d)

# Rotate the tool about its own z axis and back, TCP point fixed.
arm.MoveLRelative(drz=0.3, frame="tool")
arm.MoveLRelative(drz=-0.3, frame="tool")

# Absolute pose (IK + joint move, closest solution) and straight line back.
arm.EndPoseCtrl(start.x, start.y, start.z + 0.04, start.rx, start.ry, start.rz)
arm.MoveL(start, duration=2.0)

# Velocity streaming (e.g. teleoperation): 2 cm/s up for 1 s, then let the watchdog stop it.
for _ in range(100):
    arm.CartesianVelocityCtrl(0, 0, 0.02)
    time.sleep(0.01)
time.sleep(0.6)
print("TCP moved:", np.round((arm.GetArmEndPoseMsgs().xyz - start.xyz) * 1000, 2), "mm")
arm.MoveL(start)
arm.DisconnectPort()
