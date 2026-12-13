# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""robotune: control SDK for joint-module robot arms. Default robot: Unitree R1-7A + DEX1-1.

    from robotune import Arm
    arm = Arm(sim=True)                          # default profile; Arm() drives the real arm
    arm = Arm(robot="example_6dof", sim=True)    # another robot profile (robotune.list_robots())
    arm.ConnectPort(); arm.EnableArm()
    arm.MoveJ(arm.rest_pose, duration=2)
"""
from . import _core
from .calibration import pivot_calibration
from .config import DEFAULT_CONFIG, list_robots, load_config, load_robot_profile
from .interface import Arm, ArmError, SimTools
from .transforms import make_pose, matrix_to_quat, matrix_to_rpy, quat_to_matrix, rpy_to_matrix
from .types import (ArmEndPose, ArmJointStates, ArmState, ArmStatus, GraspResult, GripperState, GripperStatus,
                    MotorInfo, TeachRecording)

__version__ = _core.__version__
__copyright__ = "Copyright (c) 2026 Black AI Inc."
__license__ = "MIT"
__author__ = "Black AI Inc."
RobotModel = _core.RobotModel
transport_drivers = _core.transport_drivers

__all__ = [
    "Arm", "ArmError", "SimTools", "RobotModel", "load_config", "load_robot_profile",
    "list_robots", "transport_drivers", "DEFAULT_CONFIG", "pivot_calibration",
    "ArmEndPose", "ArmJointStates", "ArmState", "ArmStatus", "GraspResult", "GripperState", "GripperStatus",
    "MotorInfo", "TeachRecording", "make_pose", "matrix_to_quat", "matrix_to_rpy", "quat_to_matrix", "rpy_to_matrix",
]
