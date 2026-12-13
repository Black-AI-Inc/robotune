# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Plain data types returned by Arm."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Sequence

import numpy as np

from .transforms import make_pose, matrix_to_quat, matrix_to_rpy


class ArmState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    IDLE = "IDLE"            # connected, motors at zero torque (arm is limp)
    ENABLED = "ENABLED"      # holding position with gravity compensation
    MOVING = "MOVING"
    TEACH = "TEACH"          # zero-torque drag teaching
    DAMPING = "DAMPING"      # soft fault latched: soft hold + gravity; Recover() resumes
    ERROR = "ERROR"          # hard fault latched: ResetFaults() then Recover()


class GripperStatus(str, Enum):
    OFFLINE = "OFFLINE"
    IDLE = "IDLE"
    MOVING = "MOVING"
    REACHED = "REACHED"
    GRASPED = "GRASPED"
    MISSED = "MISSED"


@dataclass
class ArmJointStates:
    """Joint values (rad, rad/s or N*m) for J1..Jn plus the gripper (opening width, m) as the next joint.
    Individual joints are also available as joint_1 .. joint_n."""
    values: List[float] = field(default_factory=list)
    gripper: float = 0.0
    timestamp: float = 0.0

    @classmethod
    def from_values(cls, q: Sequence[float], gripper: float, stamp: float) -> "ArmJointStates":
        return cls([float(v) for v in q], float(gripper), float(stamp))

    def __getattr__(self, name: str):
        if name.startswith("joint_") and name[6:].isdigit():
            i = int(name[6:]) - 1
            vals = self.__dict__.get("values", [])
            if 0 <= i < len(vals):
                return vals[i]
        raise AttributeError(name)

    def to_list(self, include_gripper: bool = False) -> List[float]:
        return list(self.values) + ([self.gripper] if include_gripper else [])

    def to_numpy(self) -> np.ndarray:
        return np.array(self.values)


@dataclass
class ArmEndPose:
    """TCP pose in the base frame: x, y, z (m) and roll/pitch/yaw rx, ry, rz (rad, URDF convention)."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0
    timestamp: float = 0.0

    @classmethod
    def from_matrix(cls, t: np.ndarray, stamp: float = 0.0) -> "ArmEndPose":
        rpy = matrix_to_rpy(np.asarray(t)[:3, :3])
        return cls(*[float(v) for v in t[:3, 3]], *[float(v) for v in rpy], stamp)

    def matrix(self) -> np.ndarray:
        return make_pose([self.x, self.y, self.z], [self.rx, self.ry, self.rz])

    @property
    def xyz(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    @property
    def rpy(self) -> np.ndarray:
        return np.array([self.rx, self.ry, self.rz])

    @property
    def quaternion(self) -> np.ndarray:
        """(x, y, z, w)"""
        return matrix_to_quat(self.matrix()[:3, :3])

    def to_list(self) -> List[float]:
        return [self.x, self.y, self.z, self.rx, self.ry, self.rz]


@dataclass
class MotorInfo:
    joint: int
    valid: bool
    q: float
    dq: float
    tau: float
    mode: int
    error: int
    error_str: str
    warning: int
    temp_driver: int
    temp_winding: int
    voltage: float
    age_s: float


@dataclass
class GripperState:
    status: GripperStatus
    online: bool
    width: float
    target_width: float
    effort: float
    object_width: float
    q: float
    dq: float
    tau: float


@dataclass
class GraspResult:
    grasped: bool
    width: float
    status: GripperStatus


@dataclass
class ArmStatus:
    state: ArmState
    motion: str
    faults: int
    faults_str: str
    fault_msg: str
    enabled: bool
    moving: bool
    gripper: GripperStatus
    loop_rate_hz: float
    loop_realtime: bool
    feedback_age_s: float
    recording: bool
    timestamp: float


@dataclass
class TeachRecording:
    """Joint trajectory recorded in teach mode. q is N x dof (rad); gripper_width is per sample (m, -1 = none)."""
    t: np.ndarray
    q: np.ndarray
    gripper_width: np.ndarray
    rate_hz: float = 100.0
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) else 0.0

    def save(self, path) -> None:
        data = {"format": "robotune.teach/1", "rate_hz": self.rate_hz, "meta": self.meta, "dof": int(self.q.shape[1]),
                "t": self.t.tolist(), "q": self.q.tolist(), "gripper_width": self.gripper_width.tolist()}
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path) -> "TeachRecording":
        d = json.loads(Path(path).read_text())
        if d.get("format") != "robotune.teach/1":
            raise ValueError(f"{path}: not a robotune teach recording")
        t = np.asarray(d["t"], float)
        return cls(t, np.asarray(d["q"], float).reshape(len(t), int(d.get("dof", 7))),
                   np.asarray(d["gripper_width"], float), float(d["rate_hz"]), d.get("meta", {}))

    def gripper_events(self, min_change: float = 0.003) -> List[tuple]:
        """(sample index, width) wherever the recorded gripper width changed by more than min_change."""
        ev, last = [], None
        for i, w in enumerate(self.gripper_width):
            if w < 0:
                continue
            if last is None or abs(w - last) > min_change:
                ev.append((i, float(w)))
                last = w
        return ev


def pose_from_any(pose) -> np.ndarray:
    """Accept ArmEndPose, a 4x4 matrix, (xyz, rpy) or a flat [x, y, z, rx, ry, rz]."""
    if isinstance(pose, ArmEndPose):
        return pose.matrix()
    arr = np.asarray(pose, dtype=float) if not isinstance(pose, tuple) or len(pose) != 2 else None
    if arr is not None and arr.shape == (4, 4):
        return arr
    if arr is not None and arr.shape == (6,):
        return make_pose(arr[:3], arr[3:])
    if isinstance(pose, tuple) and len(pose) == 2:
        return make_pose(pose[0], pose[1])
    raise TypeError("pose must be ArmEndPose, 4x4 matrix, (xyz, rpy) or [x, y, z, rx, ry, rz]")

