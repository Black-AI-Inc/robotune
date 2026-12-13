# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""DEX1-1 gripper as joint 8: position, effort-limited grasp with detection."""
from _common import make_arm

arm = make_arm(__doc__)
if arm.sim_mode:
    arm.sim.set_object_width(0.025)   # a 25 mm object between the fingers
print(arm.GetGripperState())
arm.GripperCtrl(0.05, block=True)    # 50 mm opening
r = arm.GripperGrasp(effort=0.5)     # close with at most 0.5 N*m on the gripper motor
print("grasp:", r)
if r.grasped:
    arm.SetPayload(0.05)             # tell the dynamics about the object (kg)
arm.GripperOpen()
arm.SetPayload(0.0)
print("joint 8 (width, m):", arm.GetArmJointMsgs().gripper)
arm.DisconnectPort()
