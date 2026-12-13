# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Zero-torque drag teaching: record by hand, save, replay."""
import time

from _common import make_arm
from robotune import TeachRecording

arm = make_arm(__doc__)
arm.ZeroTorqueMode(True)          # gravity + friction compensated, the arm floats
arm.StartTeachRecording()
if arm.sim_mode:
    arm.sim.push_tcp((4.0, 0, 5.0), duration=1.0)   # simulated hand
    time.sleep(2.0)
else:
    input("Move the arm by hand, press Enter to stop... ")
rec = arm.StopTeachRecording()
arm.ZeroTorqueMode(False)         # stiffness returns smoothly at the current pose
rec.save("teach_demo.json")
print(f"recorded {len(rec)} samples, {rec.duration:.1f} s")

arm.PlayTrajectory(TeachRecording.load("teach_demo.json"), speed=1.0)  # moves to the start first
arm.MoveJ(arm.rest_pose)
arm.DisconnectPort()
