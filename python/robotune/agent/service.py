# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Agent-facing skill layer over Arm, independent of any agent protocol.

Everything here speaks JSON-friendly values in explicit units (meters, degrees, millimeters for the gripper)
and keeps named poses and teach recordings on disk. The MCP server (robotune.agent.mcp_server) is a thin
wrapper; other frameworks (OpenAI/LangChain function calling, ROS nodes, ...) can wrap ArmService directly.

    from robotune.agent import ArmService
    svc = ArmService.open(sim=True)
    svc.enable()
    plan = svc.plan_pose(xyz_m=[0.05, -0.25, 0.25], rpy_deg=[180, 0, 0], linear=True)
    svc.execute(plan)
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import yaml

from ..interface import Arm
from ..transforms import make_pose, matrix_to_rpy
from ..tuning.experiments import REALISTIC_PAYLOAD, REALISTIC_SIM
from ..types import ArmState, GripperStatus, TeachRecording

_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,48}$")
_READY = (ArmState.ENABLED,)


class AgentError(RuntimeError):
    """Anticipated refusal or failure; the message is written for the agent to read and act on."""


def default_data_dir() -> Path:
    """$XDG_DATA_HOME/robotune (defaults to ~/.local/share/robotune)."""
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "robotune"


def _deg(a) -> List[float]:
    return [round(float(v), 3) for v in np.degrees(np.asarray(a, float))]


def _r(v, n=4):
    return round(float(v), n)


def _fmt(v) -> str:
    return "[" + ", ".join(f"{float(x):g}" for x in v) + "]"


def _pose_dict(t: np.ndarray) -> dict:
    t = np.asarray(t)
    return {"xyz_m": [_r(v) for v in t[:3, 3]], "rpy_deg": _deg(matrix_to_rpy(t[:3, :3]))}


@dataclass
class MotionPlan:
    """A validated motion. Built by plan_*(); execute() runs exactly this."""
    kind: str                      # joint | pose | linear | named | playback
    description: str
    speed: float
    duration: Optional[float] = None
    q_target: Optional[np.ndarray] = None       # joint / pose / named
    tcp_target: Optional[np.ndarray] = None     # 4x4
    recording: Optional[TeachRecording] = None  # playback
    q_start: Optional[np.ndarray] = None
    tcp_start: Optional[np.ndarray] = None
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> dict:
        d = {"kind": self.kind, "description": self.description, "speed": _r(self.speed, 3)}
        if self.duration:
            d["duration_s"] = _r(self.duration, 3)
        if self.q_target is not None:
            d["target_joints_deg"] = _deg(self.q_target)
        if self.tcp_target is not None:
            d["target_tcp"] = _pose_dict(self.tcp_target)
        if self.q_start is not None and self.q_target is not None:
            d["max_joint_travel_deg"] = _r(np.degrees(np.max(np.abs(self.q_target - self.q_start))), 2)
        if self.tcp_start is not None and self.tcp_target is not None:
            d["tcp_travel_m"] = _r(np.linalg.norm(self.tcp_target[:3, 3] - self.tcp_start[:3, 3]))
        if self.recording is not None:
            d["recording_duration_s"] = _r(self.recording.duration, 2)
        if self.warnings:
            d["warnings"] = list(self.warnings)
        return d


class ArmService:
    """Thread-safe. One motion at a time; stop() and state reads never wait for a running motion."""

    def __init__(self, arm: Arm, data_dir: Optional[Path] = None, *, _config_arg=None,
                 _base_overrides: Optional[dict] = None):
        self.arm = arm
        self.hardware = not arm.sim_mode
        self._config_arg = _config_arg
        self._base_overrides = dict(_base_overrides or {})
        cfg_dir = (arm.config.get("agent") or {}).get("data_dir") or ""
        self.data_dir = Path(data_dir or cfg_dir or default_data_dir()).expanduser()
        self.recordings_dir = self.data_dir / "recordings"
        self.poses_file = self.data_dir / "poses.yaml"
        self._cmd = threading.RLock()  # serializes commands that change the arm state (shared with the tuner)
        self._teach_recording = False
        self._tuner = None

    @property
    def tuner(self):
        """robotune.tuning.Tuner on this arm (created on first use): versioned parameters, experiments, search."""
        if self._tuner is None:
            from ..tuning import Tuner
            self._tuner = Tuner(self.arm, data_dir=self.data_dir, lock=self._cmd)
        return self._tuner

    @classmethod
    def open(cls, sim: bool = True, config=None, port: Optional[str] = None, gripper: Optional[str] = None,
             robot: Optional[str] = None, overrides: Optional[dict] = None, data_dir: Optional[Path] = None,
             enable: Optional[bool] = None) -> "ArmService":
        """Create the Arm (robot profile `robot`, default from config) and connect. Hardware stays in IDLE
        until enable(); the simulator enables by default (enable=None) so it does not drop onto joint limits."""
        try:
            arm = Arm(config, robot=robot, sim=sim, port=port, gripper=gripper, overrides=overrides)
        except (RuntimeError, ValueError, FileNotFoundError, OSError) as e:
            raise AgentError(f"cannot initialize the arm: {e}") from None
        if not arm.ConnectPort():
            raise AgentError(f"cannot connect to the arm: {arm.last_error}")
        if (sim if enable is None else enable) and not arm.EnableArm():
            err = arm.last_error
            arm.DisconnectPort()
            raise AgentError(f"enable failed: {err}")
        return cls(arm, data_dir=data_dir, _config_arg=config, _base_overrides=overrides)

    def connect(self, hardware: bool = False, port: Optional[str] = None, robot: Optional[str] = None,
                gripper: Optional[str] = None, sim_realistic: bool = False,
                enable: Optional[bool] = None) -> dict:
        """Disconnect the current Arm and connect to simulator or hardware (optionally switching robot/port)."""
        with self._cmd:
            if self._tuner is not None and self._tuner.searching:
                self._tuner.stop_search()
            if self._teach_recording or self.arm.arm_state == ArmState.TEACH:
                self.teach_stop()
            target_robot = robot or self.arm.robot
            self.arm.DisconnectPort()
            ov = dict(self._base_overrides)
            if robot is not None and robot != self.arm.robot and gripper is None:
                ov.pop("gripper", None)
            if sim_realistic and not hardware:
                ov["sim"] = {**ov.get("sim", {}), **REALISTIC_SIM}
            else:
                ov.pop("sim", None)
            try:
                arm = Arm(self._config_arg, robot=target_robot, sim=not hardware, port=port, gripper=gripper,
                          overrides=ov or None)
            except (RuntimeError, ValueError, FileNotFoundError, OSError) as e:
                raise AgentError(f"cannot initialize the arm: {e}") from None
            if not arm.ConnectPort():
                raise AgentError(f"cannot connect to the arm: {arm.last_error}")
            if sim_realistic and not hardware and arm.sim is not None:
                arm.sim.set_true_payload(*REALISTIC_PAYLOAD)
            should_enable = (not hardware) if enable is None else enable
            if should_enable and not arm.EnableArm():
                err = arm.last_error
                arm.DisconnectPort()
                raise AgentError(f"enable failed: {err}")
            self.arm = arm
            self.hardware = hardware
            self._tuner = None
            return {
                "ok": True,
                "robot": arm.robot,
                "name": arm.config.get("name", arm.robot),
                "port": arm.config["arm"]["port"],
                "sim_realistic": bool(sim_realistic and not hardware),
                **self.state(),
            }

    def close(self):
        """Stop active tuning or teach recording and disconnect cleanly without moving the arm."""
        try:
            if self._tuner is not None and self._tuner.searching:
                self._tuner.stop_search()
            if self._teach_recording or self.arm.arm_state == ArmState.TEACH:
                self.teach_stop()
        finally:
            self.arm.DisconnectPort()

    # ------------------------------------------------------------------ read-only
    def info(self) -> dict:
        lo, hi = self.arm.joint_limits
        cfg = self.arm.config
        g = cfg["gripper"]
        vel = np.broadcast_to(np.asarray(cfg["limits"]["joint_vel"], float), (self.arm.dof,))
        names = list(self.arm.model.joint_names)
        return {
            "robot": self.arm.config.get("name", self.arm.robot),
            "profile": self.arm.robot,
            "description": self.arm.config.get("description", ""),
            "dof": self.arm.dof,
            "mode": "hardware" if self.hardware else "simulation",
            "port": cfg["arm"]["port"],
            "driver": cfg["arm"]["driver"],
            "sdk_version": self.arm.GetCurrentSDKVersion(),
            "units": {"position": "m", "angle": "deg", "gripper_width": "mm", "speed": "fraction of the limits"},
            "frames": {"base": "robot base, z up; all poses are TCP poses in this frame",
                       "tcp": "gripper grasp center (configurable)",
                       "rpy": "roll-pitch-yaw in degrees, fixed axes X then Y then Z (URDF convention)"},
            "joints": [{"name": names[i], "lower_deg": _r(np.degrees(lo[i]), 2), "upper_deg": _r(np.degrees(hi[i]), 2),
                        "max_vel_deg_s": _r(np.degrees(vel[i]), 1)} for i in range(self.arm.dof)],
            "rest_joints_deg": _deg(self.arm.rest_pose),
            "rest_tcp": _pose_dict(self.arm.model.fk(self.arm.rest_pose)),
            "cartesian_max_speed_m_s": cfg["limits"]["cart_lin_vel"],
            "gripper": {"present": self.arm.has_gripper, "backend": g.get("backend", "none"),
                        "max_width_mm": _r(g["open_width_m"] * 1000, 1),
                        "default_effort_nm": g["default_effort_nm"], "max_effort_nm": g["max_effort_nm"]},
            "named_poses": sorted(self._load_poses()),
            "recordings": [r["name"] for r in self.list_recordings()],
        }

    def state(self) -> dict:
        s = self.arm.GetSnapshot()
        g = s["gripper"]
        st = ArmState(s["state"])
        hints = {
            ArmState.IDLE: "arm is idle (zero torque); call enable_arm before moving",
            ArmState.DAMPING: "soft fault or stop latched (arm held softly); call recover to resume",
            ArmState.ERROR: "hard fault; call reset_faults, then recover",
            ArmState.TEACH: "teach mode: arm can be guided by hand; call teach_stop to leave",
            ArmState.MOVING: "a motion is running",
            ArmState.ENABLED: "ready for motion commands",
            ArmState.DISCONNECTED: "not connected",
        }
        return {
            "mode": "hardware" if self.hardware else "simulation",
            "state": st.value,
            "hint": hints.get(st, ""),
            "ready": st in _READY,
            "moving": st == ArmState.MOVING,
            "joints_deg": _deg(s["q"]),
            "tcp": _pose_dict(np.asarray(s["tcp"])),
            "gripper": {"online": bool(g["online"]), "status": g["status"], "width_mm": _r(g["width"] * 1000, 1),
                        "object_width_mm": _r(g["object_width"] * 1000, 1) if g["object_width"] >= 0 else None},
            "faults": s["faults_str"] if s["faults"] else "",
            "fault_message": s["fault_msg"],
            "last_motion": {"id": s["finished_id"], "ok": bool(s["finished_ok"]), "message": s["finished_msg"]},
            "recording": bool(s["recording"]),
            "loop_rate_hz": _r(s["loop"]["rate_hz"], 1),
        }

    def motors(self) -> List[dict]:
        return [{"joint": m.joint, "online": m.valid, "position_deg": _r(np.degrees(m.q), 2),
                 "velocity_deg_s": _r(np.degrees(m.dq), 2), "torque_nm": _r(m.tau, 3), "error": m.error_str,
                 "temp_driver_c": m.temp_driver, "temp_winding_c": m.temp_winding, "voltage_v": _r(m.voltage, 1),
                 "feedback_age_ms": None if not np.isfinite(m.age_s) else _r(m.age_s * 1000, 1)}
                for m in self.arm.GetMotorStates()]

    def forward_kinematics(self, joints_deg: Sequence[float]) -> dict:
        q = self._q_from_deg(joints_deg)
        return {"tcp": _pose_dict(self.arm.model.fk(q))}

    def recent_events(self) -> List[str]:
        return self.arm.GetEvents()

    # ------------------------------------------------------------------ lifecycle
    def enable(self) -> dict:
        with self._cmd:
            st = self.arm.arm_state
            if st in (ArmState.ENABLED, ArmState.MOVING):
                return self._done("already enabled")
            if st != ArmState.IDLE:
                raise AgentError(f"cannot enable from {st.value}: {self.state()['hint']}")
            speed = float(np.max(np.abs(self.arm.GetSnapshot()["dq"])))
            if speed > 0.3:
                raise AgentError(f"the arm is moving ({np.degrees(speed):.0f} deg/s): it may be "
                                 "falling or being moved by hand. Wait until it is still.")
            if not self.arm.EnableArm():
                raise AgentError(f"enable failed: {self.arm.last_error}")
            return self._done("arm enabled and holding its pose")

    def disable(self) -> dict:
        with self._cmd:
            if not self.arm.DisableArm():
                raise AgentError(f"disable failed: {self.arm.last_error}")
            return self._done("torque released")

    def stop(self) -> dict:
        """Emergency stop: latch DAMPING (soft hold + gravity compensation). Never blocked by other commands."""
        self.arm.EmergencyStop(release=False)
        self._wait_state(lambda st: st not in (ArmState.MOVING, ArmState.ENABLED, ArmState.TEACH))
        return {"ok": True, "message": "stopped: arm held softly (DAMPING). Call recover to resume.",
                "state": self.arm.arm_state.value}

    def cancel(self) -> dict:
        """Brake the running motion smoothly and keep holding (no fault latched)."""
        self.arm.cancel_motion()
        self._wait_state(lambda st: st != ArmState.MOVING, 3.0)
        return {"ok": True, "message": "motion cancelled; arm holding", "state": self.arm.arm_state.value}

    def recover(self) -> dict:
        with self._cmd:
            st = self.arm.arm_state
            if st == ArmState.ERROR:
                raise AgentError("hard fault latched: call reset_faults first")
            if st != ArmState.DAMPING:
                return self._done(f"nothing to recover (state {st.value})")
            if not self.arm.Recover():
                raise AgentError(f"recover failed: {self.arm.last_error}")
            return self._done("recovered: arm enabled and holding")

    def reset_faults(self) -> dict:
        with self._cmd:
            if not self.arm.ResetFaults():
                raise AgentError(f"reset failed: {self.arm.last_error}")
            return self._done(f"faults cleared, state {self.arm.arm_state.value}")

    # ------------------------------------------------------------------ planning (no motion)
    def plan_joints(self, joints_deg: Sequence[float], speed: Optional[float] = None,
                    duration_s: Optional[float] = None) -> MotionPlan:
        q = self._q_from_deg(joints_deg)
        return self._joint_plan("joint", f"joint move to {_fmt(joints_deg)} deg", q, speed, duration_s)

    def plan_pose(self, xyz_m: Sequence[float], rpy_deg: Sequence[float], linear: bool = False,
                  speed: Optional[float] = None, duration_s: Optional[float] = None) -> MotionPlan:
        if len(xyz_m) != 3 or len(rpy_deg) != 3:
            raise AgentError("xyz_m and rpy_deg need 3 values each")
        target = make_pose(np.asarray(xyz_m, float), np.radians(np.asarray(rpy_deg, float)))
        return self._pose_plan(target, linear, speed, duration_s,
                               f"{'straight-line' if linear else 'joint-space'} move of the TCP to "
                               f"xyz={_fmt(xyz_m)} m rpy={_fmt(rpy_deg)} deg")

    def plan_relative(self, dx_m=0.0, dy_m=0.0, dz_m=0.0, droll_deg=0.0, dpitch_deg=0.0, dyaw_deg=0.0,
                      frame: str = "base", speed: Optional[float] = None) -> MotionPlan:
        if frame not in ("base", "tool"):
            raise AgentError("frame must be 'base' or 'tool'")
        cur = self.arm.model.fk(np.asarray(self.arm.GetSnapshot()["q_ref"]))
        d = make_pose([dx_m, dy_m, dz_m], np.radians([droll_deg, dpitch_deg, dyaw_deg]))
        if frame == "tool":
            target = cur @ d
        else:
            target = cur.copy()
            target[:3, 3] += d[:3, 3]
            target[:3, :3] = d[:3, :3] @ cur[:3, :3]
        return self._pose_plan(target, True, speed, None,
                               f"straight-line offset d=({dx_m}, {dy_m}, {dz_m}) m, "
                               f"rot=({droll_deg}, {dpitch_deg}, {dyaw_deg}) deg in the {frame} frame")

    def plan_named(self, name: str, speed: Optional[float] = None) -> MotionPlan:
        poses = self._load_poses()
        if name == "rest":
            q = np.asarray(self.arm.rest_pose)
        elif name in poses:
            q = np.radians(np.asarray(poses[name]["joints_deg"], float))
        else:
            raise AgentError(f"unknown pose {name!r}; known: {sorted(['rest', *poses])}")
        return self._joint_plan("named", f"move to named pose {name!r}", q, speed, None)

    def plan_playback(self, name: str, speed: Optional[float] = None) -> MotionPlan:
        rec = TeachRecording.load(self._recording_path(name, must_exist=True))
        if len(rec) < 2:
            raise AgentError("recording is empty")
        s = self._speed(speed)
        q0 = self._q_now()
        return MotionPlan("playback", f"replay recording {name!r}", s, recording=rec, q_start=q0, q_target=rec.q[-1])

    # ------------------------------------------------------------------ execution
    def execute(self, plan: MotionPlan, timeout: Optional[float] = None,
                on_progress: Optional[Callable[[float, str], None]] = None,
                should_cancel: Optional[Callable[[], bool]] = None) -> dict:
        """Run a plan and wait for it. on_progress(fraction, message); should_cancel() -> True brakes the arm."""
        mid = self.start(plan)
        return self.wait(plan, mid, timeout, on_progress, should_cancel)

    def start(self, plan: MotionPlan) -> int:
        """Start a plan without waiting. Re-checks the plan against the arm's current pose."""
        if self._tuner is not None and self._tuner.busy:
            raise AgentError("a tuning experiment or search is running; wait for it or stop it (tune_stop)")
        with self._cmd:
            self._require_ready(plan.kind)
            q_now = self._q_now()
            if plan.q_start is not None and np.max(np.abs(q_now - plan.q_start)) > np.radians(2.0):
                raise AgentError("the arm moved since this motion was planned; plan it again")
            a = self.arm
            if plan.kind in ("joint", "named", "pose"):
                ok = a.MoveJ(plan.q_target, duration=plan.duration, speed=plan.speed, block=False)
            elif plan.kind == "linear":
                ok = a.MoveL(plan.tcp_target, duration=plan.duration, speed=plan.speed, block=False)
            elif plan.kind == "playback":
                ok = a.PlayTrajectory(plan.recording, speed=plan.speed, block=False)
            else:
                raise AgentError(f"unknown plan kind {plan.kind}")
            if not ok:
                raise AgentError(f"motion refused by the controller: {a.last_error}")
            return a.last_motion_id

    def motion_progress(self, plan: MotionPlan, mid: int, t0: float) -> Optional[float]:
        """Fraction done in [0, 1), or None once the motion has ended."""
        s = self.arm.GetSnapshot()
        if s["finished_id"] >= mid or s["state"] in ("DAMPING", "ERROR", "IDLE", "DISCONNECTED"):
            return None
        if s["motion_id"] < mid or s["state"] != "MOVING":   # queued, not picked up by the loop yet
            return None if time.monotonic() - t0 > 2.0 else 0.0
        if plan.kind == "playback":
            total = max(plan.recording.duration / max(plan.speed, 1e-3), 1e-3)
            return min(0.99, (time.monotonic() - t0) / total)
        if plan.kind == "linear" and plan.tcp_start is not None:
            d0 = np.linalg.norm(plan.tcp_target[:3, 3] - plan.tcp_start[:3, 3])
            if d0 > 1e-4:
                tcp = self.arm.model.fk(np.asarray(s["q_ref"]))
                return float(np.clip(1 - np.linalg.norm(plan.tcp_target[:3, 3] - tcp[:3, 3]) / d0, 0, 0.99))
        if plan.q_target is not None and plan.q_start is not None:
            d0 = np.max(np.abs(plan.q_target - plan.q_start))
            if d0 > 1e-6:
                return float(np.clip(1 - np.max(np.abs(plan.q_target - np.asarray(s["q_ref"]))) / d0, 0, 0.99))
        return 0.0

    def finish(self, plan: MotionPlan, mid: int) -> dict:
        """Result of a finished motion (call after motion_progress() returned None)."""
        snap = self.arm.GetSnapshot()
        ok = snap["finished_id"] >= mid and bool(snap["finished_ok"]) and snap["state"] == "ENABLED"
        msg = snap["finished_msg"] or snap["fault_msg"] or ""
        res = {"ok": ok, "motion": plan.summary(), "state": self.state()}
        if not ok:
            res["error"] = msg or f"motion ended in state {snap['state']}"
        return res

    def wait(self, plan: MotionPlan, mid: int, timeout: Optional[float] = None,
             on_progress: Optional[Callable[[float, str], None]] = None,
             should_cancel: Optional[Callable[[], bool]] = None) -> dict:
        t0 = time.monotonic()
        while True:
            p = self.motion_progress(plan, mid, t0)
            if p is None:
                return self.finish(plan, mid)
            if should_cancel and should_cancel():
                self.cancel()
            if timeout is not None and time.monotonic() - t0 > timeout:
                self.cancel()
                raise AgentError(f"motion did not finish within {timeout} s; it was cancelled")
            if on_progress:
                on_progress(p, plan.description)
            time.sleep(0.05)

    # ------------------------------------------------------------------ gripper
    def gripper(self, width_mm: Optional[float] = None, effort_nm: Optional[float] = None) -> dict:
        self._require_gripper()
        g = self.arm.config["gripper"]
        if width_mm is not None and not 0 <= width_mm <= g["open_width_m"] * 1000 + 1e-6:
            raise AgentError(f"width_mm must be in [0, {g['open_width_m'] * 1000:.0f}]")
        effort = self._effort(effort_nm)
        with self._cmd:
            ok = self.arm.GripperCtrl(None if width_mm is None else width_mm / 1000.0, effort=effort, block=True)
        st = self.arm.GetGripperState()
        if not ok:
            raise AgentError(f"gripper failed: {self.arm.last_error}")
        return {"ok": True, "status": st.status.value, "width_mm": _r(st.width * 1000, 1)}

    def grasp(self, effort_nm: Optional[float] = None, min_width_mm: float = 0.0) -> dict:
        self._require_gripper()
        effort = self._effort(effort_nm)
        with self._cmd:
            r = self.arm.GripperGrasp(effort=effort, width=max(0.0, min_width_mm) / 1000.0)
        return {"ok": r.status != GripperStatus.OFFLINE, "grasped": bool(r.grasped), "status": r.status.value,
                "width_mm": _r(r.width * 1000, 1),
                "hint": "object held" if r.grasped else "nothing caught between the fingers"}

    # ------------------------------------------------------------------ named poses
    def save_pose(self, name: str, overwrite: bool = False) -> dict:
        self._check_name(name)
        if name == "rest":
            raise AgentError("'rest' is reserved")
        poses = self._load_poses()
        if name in poses and not overwrite:
            raise AgentError(f"pose {name!r} exists; pass overwrite=true to replace it")
        q = self._q_now()
        poses[name] = {"joints_deg": _deg(q), "tcp": _pose_dict(self.arm.model.fk(q)),
                       "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self._save_poses(poses)
        return {"ok": True, "name": name, **poses[name]}

    def list_poses(self) -> Dict[str, dict]:
        poses = {"rest": {"joints_deg": _deg(self.arm.rest_pose), "tcp": _pose_dict(self.arm.model.fk(self.arm.rest_pose)),
                          "builtin": True}}
        poses.update(self._load_poses())
        return poses

    def delete_pose(self, name: str) -> dict:
        poses = self._load_poses()
        if name not in poses:
            raise AgentError(f"unknown pose {name!r}")
        del poses[name]
        self._save_poses(poses)
        return {"ok": True, "deleted": name}

    # ------------------------------------------------------------------ teach
    def teach_start(self, record: bool = True) -> dict:
        with self._cmd:
            self._require_ready("teach")
            if not self.arm.ZeroTorqueMode(True):
                raise AgentError(f"cannot enter teach mode: {self.arm.last_error}")
            if record and not self.arm.StartTeachRecording():
                self.arm.ZeroTorqueMode(False)
                raise AgentError(f"cannot start recording: {self.arm.last_error}")
            self._teach_recording = record
        return {"ok": True, "message": "teach mode on: the arm can be guided by hand"
                + (" and is being recorded" if record else "")}

    def teach_stop(self, save_as: Optional[str] = None) -> dict:
        res = {"ok": True}
        with self._cmd:
            if self._teach_recording:
                rec = self.arm.StopTeachRecording()
                self._teach_recording = False
                res["samples"] = len(rec)
                res["duration_s"] = _r(rec.duration, 2)
                if save_as:
                    path = self._recording_path(save_as)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    rec.meta["name"] = save_as
                    rec.save(path)
                    res["saved_as"] = save_as
            if self.arm.arm_state == ArmState.TEACH:
                if not self.arm.ZeroTorqueMode(False):
                    raise AgentError(f"cannot leave teach mode: {self.arm.last_error}")
                self._wait_state(lambda st: st != ArmState.TEACH)
        res["state"] = self.arm.arm_state.value
        return res

    def list_recordings(self) -> List[dict]:
        out = []
        if self.recordings_dir.is_dir():
            for p in sorted(self.recordings_dir.glob("*.json")):
                try:
                    rec = TeachRecording.load(p)
                    out.append({"name": p.stem, "duration_s": _r(rec.duration, 2), "samples": len(rec),
                                "created": rec.meta.get("created", "")})
                except (ValueError, OSError, KeyError, json.JSONDecodeError):
                    continue
        return out

    # ------------------------------------------------------------------ internals
    def _done(self, message: str) -> dict:
        return {"ok": True, "message": message, "state": self.arm.arm_state.value}

    def _wait_state(self, done: Callable[[ArmState], bool], timeout: float = 1.0) -> ArmState:
        deadline = time.monotonic() + timeout
        st = self.arm.arm_state
        while not done(st) and time.monotonic() < deadline:
            time.sleep(0.01)
            st = self.arm.arm_state
        return st

    def _require_ready(self, what: str):
        if self._tuner is not None and self._tuner.busy:
            raise AgentError("a tuning experiment or search is running; wait for it or stop it (tune_stop)")
        st = self.arm.arm_state
        if st == ArmState.MOVING:
            raise AgentError("another motion is running; wait for it, or call cancel_motion / stop")
        if st not in _READY:
            raise AgentError(f"cannot {what} in state {st.value}: {self.state()['hint']}")

    def _require_gripper(self):
        if not self.arm.has_gripper:
            raise AgentError("no gripper configured")
        if not self.arm.GetGripperState().online:
            raise AgentError("gripper is offline")

    def _speed(self, speed: Optional[float]) -> float:
        s = 1.0 if speed is None else float(speed)
        if not 0 < s <= 1.0:
            raise AgentError("speed must be in (0, 1]")
        return s

    def _effort(self, effort_nm: Optional[float]) -> float:
        g = self.arm.config["gripper"]
        if effort_nm is None:
            return float(g["default_effort_nm"])
        if not 0 < effort_nm <= g["max_effort_nm"]:
            raise AgentError(f"effort_nm must be in (0, {g['max_effort_nm']}]")
        return float(effort_nm)

    def _q_now(self) -> np.ndarray:
        return np.asarray(self.arm.GetSnapshot()["q_ref"], float)

    def _q_from_deg(self, joints_deg: Sequence[float]) -> np.ndarray:
        q = np.radians(np.asarray(joints_deg, float).reshape(-1))
        if q.shape != (self.arm.dof,):
            raise AgentError(f"need {self.arm.dof} joint angles in degrees, got {q.shape[0]}")
        lo, hi = self.arm.joint_limits
        bad = [f"J{i + 1}={np.degrees(q[i]):.1f} not in [{np.degrees(lo[i]):.1f}, {np.degrees(hi[i]):.1f}]"
               for i in range(self.arm.dof) if not lo[i] <= q[i] <= hi[i]]
        if bad:
            raise AgentError("joint target outside the limits (deg): " + "; ".join(bad))
        return q

    def _joint_plan(self, kind: str, desc: str, q: np.ndarray, speed, duration) -> MotionPlan:
        if duration is not None and duration <= 0:
            raise AgentError("duration_s must be > 0")
        q0 = self._q_now()
        return MotionPlan(kind, desc, self._speed(speed), duration, q_target=q, q_start=q0,
                          tcp_target=self.arm.model.fk(q), tcp_start=self.arm.model.fk(q0))

    def _pose_plan(self, target: np.ndarray, linear: bool, speed, duration, desc: str) -> MotionPlan:
        q0 = self._q_now()
        start = self.arm.model.fk(q0)
        q_goal = self.arm.InverseKinematics(target, seed=q0)
        if q_goal is None:
            raise AgentError(f"target pose is not reachable ({self.arm.last_error or 'IK failed'})")
        if not linear:
            plan = self._joint_plan("pose", desc, q_goal, speed, duration)
            plan.tcp_target = target
            return plan
        if duration is not None and duration <= 0:
            raise AgentError("duration_s must be > 0")
        return MotionPlan("linear", desc, self._speed(speed), duration, q_target=q_goal,
                          tcp_target=target, q_start=q0, tcp_start=start)

    @staticmethod
    def _check_name(name: str):
        if not _NAME.match(name or ""):
            raise AgentError("names may use letters, digits, '_' and '-' (max 48 characters)")

    def _recording_path(self, name: str, must_exist: bool = False) -> Path:
        self._check_name(name)
        p = self.recordings_dir / f"{name}.json"
        if must_exist and not p.is_file():
            known = [r["name"] for r in self.list_recordings()]
            raise AgentError(f"unknown recording {name!r}; known: {known}")
        return p

    def _load_poses(self) -> Dict[str, dict]:
        try:
            return dict(yaml.safe_load(self.poses_file.read_text()) or {})
        except FileNotFoundError:
            return {}

    def _save_poses(self, poses: Dict[str, dict]):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.poses_file.with_suffix(".tmp")
        tmp.write_text(yaml.safe_dump(poses, sort_keys=True))
        tmp.replace(self.poses_file)
