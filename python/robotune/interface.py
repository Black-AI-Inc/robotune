# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Arm: the user-facing API (task-level method names) on top of the C++ real-time core.

    from robotune import Arm
    with Arm(sim=True) as arm:                       # default robot profile: Unitree R1-7A + DEX1-1
        arm.EnableArm()
        arm.MoveJ(arm.rest_pose + 0.1, duration=3)
        arm.MoveLRelative(dz=-0.03)
    Arm(robot="example_6dof", sim=True)              # any robot profile (see robotune.config.list_robots())

Every motion call returns True/False (the reason is in arm.last_error and the "robotune" logger), or raises
ArmError when the arm was created with raise_on_error=True.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from . import _core
from .config import load_config
from .transforms import make_pose, matrix_to_rpy, rpy_to_matrix
from .types import (ArmEndPose, ArmJointStates, ArmState, ArmStatus, GraspResult, GripperState, GripperStatus,
                    MotorInfo, TeachRecording, pose_from_any)

log = logging.getLogger("robotune")


class ArmError(RuntimeError):
    pass


def _qn(values, n: int, name="q") -> np.ndarray:
    a = np.asarray(values, dtype=float).reshape(-1)
    if a.shape != (n,):
        raise ValueError(f"{name} needs {n} joint values, got {a.shape[0]}")
    return a


class SimTools:
    """Disturbances and fault injection for the simulator (Arm(sim=True).sim)."""

    def __init__(self, ctrl: "_core.Controller"):
        self._c = ctrl
        self._n = ctrl.dof

    def push_tcp(self, force_xyz=(0, 0, 0), moment_xyz=(0, 0, 0), duration: float = 0.5):
        """Apply a wrench at the TCP (base frame, N / N*m) for duration seconds (< 0: until cleared)."""
        self._c.sim_set_external_wrench(np.r_[force_xyz, moment_xyz].astype(float), duration)

    def push_joints(self, tau, duration: float = 0.5):
        self._c.sim_set_external_torque(_qn(tau, self._n, "tau"), duration)

    def clear_disturbance(self):
        self._c.sim_set_external_wrench(np.zeros(6), 0.0)
        self._c.sim_set_external_torque(np.zeros(self._n), 0.0)

    def inject_motor_error(self, joint: int, code: int = 0x1):
        """joint is 1-based."""
        self._c.sim_inject_motor_error(joint - 1, code)

    def feedback_dropout(self, on: bool = True):
        self._c.sim_set_feedback_dropout(on)

    def true_q(self) -> np.ndarray:
        return np.asarray(self._c.sim_true_q())

    def set_object_width(self, width: float):
        """Put an object of this width (m) between the simulated fingers; < 0 removes it."""
        self._c.sim_set_object_width(width)

    def set_true_payload(self, mass: float, com_in_tcp=(0, 0, 0)):
        """Extra mass the simulated arm really carries (to test SetPayload)."""
        self._c.sim_set_true_payload(mass, np.asarray(com_in_tcp, float))


class Arm:
    """A joint-module arm (+ optional gripper as the joint after the arm) described by a robot profile.
    Thread-safe; the real-time control loop runs in C++."""

    def __init__(self, config: Union[None, str, Dict[str, Any]] = None, *, robot: Optional[str] = None,
                 sim: bool = False, port: Optional[str] = None, gripper: Optional[str] = None,
                 overrides: Optional[Dict[str, Any]] = None, raise_on_error: bool = False):
        """
        config: YAML path or dict merged over the base defaults and the robot profile (see robotune.config).
        robot: robot profile name or path (default: `robot:` in the config, i.e. unitree_r1_7a).
        sim: run against the built-in physics simulator instead of the hardware bus.
        port: bus override (serial device or CAN interface). gripper: "dex1_dds" | "piper_can" | "mit_can" | "sim" | "none".
        """
        ov = dict(overrides or {})
        if port:
            ov.setdefault("arm", {})["port"] = port
        if gripper:
            ov.setdefault("gripper", {})["backend"] = gripper
        self._cfg, self.config = load_config(config, ov, robot=robot)
        self.sim_mode = sim
        self._c = _core.Controller(self._cfg, sim)
        self.dof: int = self._c.dof
        self.robot: str = self.config.get("robot", "")
        self.raise_on_error = raise_on_error
        self.last_error = ""
        self._pump: Optional[threading.Thread] = None
        self._pump_stop = threading.Event()
        self._last_motion = 0
        self.sim = SimTools(self._c) if sim else None

    # ------------------------------------------------------------------ helpers
    def _fail(self, msg: str) -> bool:
        self.last_error = msg
        log.error(msg)
        if self.raise_on_error:
            raise ArmError(msg)
        return False

    def _result(self, res) -> bool:
        ok, err = res
        if not ok:
            return self._fail(err)
        self.last_error = ""
        return True

    def _start_motion(self, res, block: bool, timeout: Optional[float]) -> bool:
        mid, err = res
        if not mid:
            return self._fail(err)
        self._last_motion = mid
        self.last_error = ""
        return self.wait_for_motion(timeout) if block else True

    def _event_pump(self):
        while not self._pump_stop.wait(0.1):
            for e in self._c.pop_events():
                (log.warning if ("FAULT" in e or "STOP" in e) else log.info)(e)

    @property
    def model(self) -> "_core.RobotModel":
        """Snapshot of the kinematic/dynamic model (with the current TCP and payload)."""
        return self._c.model()

    @property
    def core(self) -> "_core.Controller":
        return self._c

    @property
    def robot_info(self) -> dict:
        """Profile name, description, joint names, driver and bus of this arm."""
        return {"robot": self.robot, "name": self.config.get("name", self.robot),
                "description": self.config.get("description", ""), "dof": self.dof,
                "joint_names": list(self.model.joint_names), "driver": self._cfg.driver,
                "port": self._cfg.port, "transport": self._c.transport_name, "gripper": self._c.gripper_backend,
                "profile_dir": self.config.get("profile_dir", "")}

    def _q(self, values, name="q") -> np.ndarray:
        return _qn(values, self.dof, name)

    def __enter__(self) -> "Arm":
        if not self.ConnectPort():
            raise ArmError(self.last_error)
        return self

    def __exit__(self, *exc):
        self.DisconnectPort()

    def __del__(self):
        try:
            self.DisconnectPort()
        except Exception:
            pass

    # ------------------------------------------------------------------ lifecycle
    def ConnectPort(self, feedback_timeout: float = 1.5) -> bool:
        """Open the bus and start the control loop with the motors at zero torque (the arm stays limp)."""
        ok = self._result(self._c.connect(feedback_timeout))
        if ok and self._pump is None:
            self._pump_stop.clear()
            self._pump = threading.Thread(target=self._event_pump, name="robotune-events", daemon=True)
            self._pump.start()
        return ok

    def DisconnectPort(self):
        """Stop the loop and release torque (mode 0). Put the arm in a safe rest pose first."""
        if self._pump is not None:
            self._pump_stop.set()
            self._pump.join(timeout=1)
            self._pump = None
        self._c.disconnect()

    def get_connect_status(self) -> bool:
        return self.arm_state != ArmState.DISCONNECTED

    def EnableArm(self) -> bool:
        """Hold the current pose: stiffness and gravity ramp in over control.enable_ramp_s (blocking)."""
        return self._result(self._c.enable())

    def DisableArm(self) -> bool:
        """Zero torque on every joint. The arm falls if it is not supported."""
        return self._result(self._c.disable())

    def EmergencyStop(self, release: bool = False):
        """Default: latch DAMPING (soft hold + gravity). release=True drops all torque immediately."""
        self._c.emergency_stop(release)

    def Recover(self) -> bool:
        """DAMPING -> ENABLED, holding where the arm is now."""
        return self._result(self._c.recover())

    def ResetFaults(self) -> bool:
        """Clear motor faults; ERROR -> DAMPING. Call Recover() afterwards."""
        return self._result(self._c.reset_faults())

    @property
    def arm_state(self) -> ArmState:
        return ArmState(self._c.snapshot()["state"])

    # ------------------------------------------------------------------ joint space
    def JointCtrl(self, *q, gripper: Optional[float] = None) -> bool:
        """Streaming joint target (one value per joint, rad); smoothed by the velocity/acceleration limiter.
        Call it repeatedly (any rate). gripper: optional opening width (m) for the gripper."""
        target = self._q(q[0] if len(q) == 1 else q)
        ok = self._result(self._c.joint_stream(target))
        if ok and gripper is not None:
            ok = self.GripperCtrl(gripper)
        return ok

    def JointCtrlList(self, q: Sequence[float], gripper: Optional[float] = None) -> bool:
        return self.JointCtrl(q, gripper=gripper)

    def MoveJ(self, q: Sequence[float], duration: Optional[float] = None, speed: float = 1.0, block: bool = True,
              timeout: Optional[float] = None) -> bool:
        """Synchronised jerk-limited joint move. duration (s) slows the move down; speed in (0, 1] scales the limits."""
        return self._start_motion(self._c.move_joint(self._q(q), duration or 0.0, speed), block, timeout)

    def MoveWaypoints(self, waypoints: Iterable[Sequence[float]], durations: Optional[Sequence[float]] = None,
                      speed: float = 1.0) -> bool:
        """MoveJ through each waypoint (stops at every point). Blocking."""
        wps = [list(w) for w in waypoints]
        for i, w in enumerate(wps):
            d = durations[i] if durations is not None else None
            if not self.MoveJ(w, duration=d, speed=speed, block=True):
                return False
        return True

    def PlayTrajectory(self, recording: Union[TeachRecording, str], speed: float = 1.0, block: bool = True,
                       with_gripper: bool = True, timeout: Optional[float] = None) -> bool:
        """Replay a teach recording (smoothed, re-timed to the joint limits). Moves to its first point first."""
        if isinstance(recording, str):
            recording = TeachRecording.load(recording)
        if len(recording) < 2:
            return self._fail("recording is empty")
        if recording.q.shape[1] != self.dof:
            return self._fail(f"recording has {recording.q.shape[1]} joints, this arm has {self.dof}")
        ok = self._start_motion(self._c.play_waypoints(list(map(float, recording.t)), recording.q, speed),
                                block=False, timeout=None)
        if not ok:
            return False
        events = recording.gripper_events() if with_gripper and self.has_gripper else []
        if events:
            threading.Thread(target=self._gripper_follower, args=(recording, events, self._last_motion),
                             name="robotune-play-gripper", daemon=True).start()
        return self.wait_for_motion(timeout) if block else True

    def _gripper_follower(self, rec: TeachRecording, events: List[tuple], motion_id: int):
        """Issue the recorded gripper commands when the arm passes the matching samples (timing-independent)."""
        k, e = 0, 0
        while e < len(events):
            s = self._c.snapshot()
            if s["motion_id"] != motion_id or s["state"] not in ("MOVING", "ENABLED"):
                break
            qr = np.asarray(s["q_ref"])
            hi = min(len(rec.q), k + 60)
            k = k + int(np.argmin(np.linalg.norm(rec.q[k:hi] - qr, axis=1)))
            while e < len(events) and events[e][0] <= k:
                self._c.gripper_command(events[e][1], 0.0, 0.0, False)
                e += 1
            if s["state"] == "ENABLED" and s["finished_id"] >= motion_id:
                break
            time.sleep(0.01)

    def wait_for_motion(self, timeout: Optional[float] = None) -> bool:
        """Block until the last motion ends. False on fault, cancel or timeout. Ctrl-C cancels the motion."""
        mid = self._last_motion
        if not mid:
            return True
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            while True:
                snap = self._c.snapshot()
                if snap["finished_id"] >= mid or snap["state"] in ("DAMPING", "ERROR", "IDLE", "DISCONNECTED"):
                    ok = self._c.wait_motion(mid, 0.05)
                    if not ok:
                        return self._fail(f"motion {mid} failed: {snap['finished_msg'] or snap['fault_msg']}")
                    return True
                if self._c.wait_motion(mid, 0.1):
                    return True
                if deadline is not None and time.monotonic() > deadline:
                    return self._fail(f"motion {mid} timed out")
        except KeyboardInterrupt:
            self._c.cancel_motion()
            raise

    @property
    def last_motion_id(self) -> int:
        """Id of the last motion this object started (0 = none); compare with GetSnapshot()["finished_id"]."""
        return self._last_motion

    def is_moving(self) -> bool:
        return self._c.is_moving()

    def cancel_motion(self):
        """Brake smoothly to a stop (acceleration-limited) and hold."""
        self._c.cancel_motion()

    # ------------------------------------------------------------------ Cartesian space
    def EndPoseCtrl(self, x: float, y: float, z: float, rx: float, ry: float, rz: float,
                    duration: Optional[float] = None, speed: float = 1.0, block: bool = True) -> bool:
        """IK (global, closest to the current pose) then a joint move. RPY in radians."""
        return self._start_motion(self._c.move_pose(make_pose([x, y, z], [rx, ry, rz]), duration or 0.0, speed),
                                  block, None)

    def MovePose(self, pose, duration: Optional[float] = None, speed: float = 1.0, block: bool = True) -> bool:
        """Like EndPoseCtrl, pose as ArmEndPose / 4x4 / (xyz, rpy) / [x, y, z, rx, ry, rz]."""
        return self._start_motion(self._c.move_pose(pose_from_any(pose), duration or 0.0, speed), block, None)

    def MoveL(self, pose, duration: Optional[float] = None, speed: float = 1.0, block: bool = True,
              timeout: Optional[float] = None) -> bool:
        """Straight-line TCP motion (position lerp + orientation slerp, S-curve timing).
        The whole path is solved before the arm moves; nothing moves if any point is unreachable."""
        return self._start_motion(self._c.move_line(pose_from_any(pose), duration or 0.0, speed), block, timeout)

    def MoveLRelative(self, dx: float = 0, dy: float = 0, dz: float = 0, drx: float = 0, dry: float = 0,
                      drz: float = 0, frame: str = "base", duration: Optional[float] = None, speed: float = 1.0,
                      block: bool = True) -> bool:
        """Straight-line offset from the current reference pose. frame='base' or 'tool'."""
        cur = self.model.fk(np.asarray(self._c.snapshot()["q_ref"]))
        d = make_pose([dx, dy, dz], [drx, dry, drz])
        if frame == "tool":
            target = cur @ d
        elif frame == "base":
            target = cur.copy()
            target[:3, 3] += d[:3, 3]
            target[:3, :3] = d[:3, :3] @ cur[:3, :3]
        else:
            raise ValueError("frame must be 'base' or 'tool'")
        return self.MoveL(target, duration=duration, speed=speed, block=block)

    def CartesianVelocityCtrl(self, vx: float, vy: float, vz: float, wx: float = 0, wy: float = 0, wz: float = 0,
                              frame: str = "base") -> bool:
        """Streaming TCP twist (m/s, rad/s). Keep calling it; the arm decelerates to a stop
        limits.cart_vel_timeout (0.2 s) after the last call."""
        if frame not in ("base", "tool"):
            raise ValueError("frame must be 'base' or 'tool'")
        return self._result(self._c.cartesian_velocity(np.array([vx, vy, vz, wx, wy, wz], float), frame == "tool"))

    def StopCartesianVelocity(self) -> bool:
        return self.CartesianVelocityCtrl(0, 0, 0, 0, 0, 0)

    # ------------------------------------------------------------------ gripper (the joint after the arm)
    @property
    def has_gripper(self) -> bool:
        return self._c.gripper_backend != "none"

    def _gripper_timeout(self, speed: Optional[float]) -> float:
        g = self.config["gripper"]
        return abs(g["open_rad"] - g["closed_rad"]) / (speed or g["speed_rad_s"]) + 2.0

    def GripperCtrl(self, width: Optional[float] = None, effort: Optional[float] = None,
                    speed: Optional[float] = None, block: bool = False, timeout: Optional[float] = None) -> bool:
        """Move the fingers to an opening width (m, 0 = closed). effort = max gripper motor torque (N*m),
        speed in rad/s of the gripper motor. Default width: fully open."""
        w = self._cfg.gripper_open_width if width is None else float(width)
        if not self._result(self._c.gripper_command(w, effort or 0.0, speed or 0.0, False)):
            return False
        if not block:
            return True
        st = self._wait_gripper(timeout or self._gripper_timeout(speed))
        if st is None:
            return self._fail("gripper did not finish in time")
        return True

    def GripperOpen(self, block: bool = True) -> bool:
        return self.GripperCtrl(None, block=block)

    def GripperClose(self, effort: Optional[float] = None, block: bool = True) -> bool:
        """Close fully with the given effort limit. Ends REACHED (nothing held) or GRASPED."""
        if not self._result(self._c.gripper_command(0.0, effort or 0.0, 0.0, True)):
            return False
        return (self._wait_gripper(self._gripper_timeout(None)) is not None) if block else True

    def GripperGrasp(self, effort: Optional[float] = None, width: float = 0.0,
                     timeout: Optional[float] = None) -> GraspResult:
        """Close towards `width` with an effort limit and report whether an object was caught."""
        if not self._result(self._c.gripper_command(width, effort or 0.0, 0.0, True)):
            return GraspResult(False, -1.0, GripperStatus.OFFLINE)
        st = self._wait_gripper(timeout or self._gripper_timeout(None))
        if st is None:
            return GraspResult(False, self.GetGripperState().width, GripperStatus.MOVING)
        return GraspResult(st.status == GripperStatus.GRASPED, st.object_width if st.object_width >= 0 else st.width,
                           st.status)

    def _wait_gripper(self, timeout: float) -> Optional[GripperState]:
        deadline = time.monotonic() + timeout
        time.sleep(0.03)
        while time.monotonic() < deadline:
            st = self.GetGripperState()
            if st.status in (GripperStatus.REACHED, GripperStatus.GRASPED, GripperStatus.MISSED):
                return st
            if st.status == GripperStatus.OFFLINE:
                return None
            time.sleep(0.01)
        return None

    def GetGripperState(self) -> GripperState:
        g = self._c.snapshot()["gripper"]
        return GripperState(GripperStatus(g["status"]), g["online"], g["width"], g["target_width"], g["effort"],
                            g["object_width"], g["q"], g["dq"], g["tau"])

    # ------------------------------------------------------------------ teach mode
    def ZeroTorqueMode(self, enable: bool) -> bool:
        """Drag teaching: zero stiffness, model gravity + Coulomb friction compensation, speed-adaptive damping,
        virtual springs near the joint limits. Requires an ENABLED arm at rest."""
        return self._result(self._c.set_teach(bool(enable)))

    def StartTeachRecording(self) -> bool:
        return self._result(self._c.start_recording())

    def StopTeachRecording(self) -> TeachRecording:
        d = self._c.stop_recording()
        q = np.asarray(d["q"], float).reshape(-1, self.dof)
        return TeachRecording(np.asarray(d["t"], float), q, np.asarray(d["gripper_width"], float), d["rate_hz"],
                              {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "sim": self.sim_mode,
                               "robot": self.robot})

    # ------------------------------------------------------------------ feedback
    def GetArmJointMsgs(self) -> ArmJointStates:
        s = self._c.snapshot()
        return ArmJointStates.from_values(s["q"], s["gripper"]["width"], s["stamp"])

    def GetArmJointVelocities(self) -> ArmJointStates:
        s = self._c.snapshot()
        return ArmJointStates.from_values(s["dq"], s["gripper"]["dq"], s["stamp"])

    def GetArmJointEfforts(self) -> ArmJointStates:
        s = self._c.snapshot()
        return ArmJointStates.from_values(s["tau"], s["gripper"]["tau"], s["stamp"])

    def GetArmEndPoseMsgs(self) -> ArmEndPose:
        """TCP pose from the measured joints."""
        s = self._c.snapshot()
        return ArmEndPose.from_matrix(np.asarray(s["tcp"]), s["stamp"])

    def GetArmEndPoseMatrix(self) -> np.ndarray:
        return np.asarray(self._c.snapshot()["tcp"])

    def GetArmStatus(self) -> ArmStatus:
        s = self._c.snapshot()
        st = ArmState(s["state"])
        return ArmStatus(st, s["motion"], s["faults"], s["faults_str"], s["fault_msg"],
                         st in (ArmState.ENABLED, ArmState.MOVING, ArmState.TEACH), st == ArmState.MOVING,
                         GripperStatus(s["gripper"]["status"]), s["loop"]["rate_hz"], s["loop"]["realtime"],
                         s["loop"]["feedback_age_max"], s["recording"], s["stamp"])

    def GetArmEnableStatus(self) -> List[bool]:
        return [m["valid"] and m["mode"] == 1 for m in self._c.snapshot()["motors"]]

    def GetMotorStates(self) -> List[MotorInfo]:
        s = self._c.snapshot()
        now = s["stamp"]
        return [MotorInfo(i + 1, m["valid"], m["q"], m["dq"], m["tau"], m["mode"], m["error"], m["error_str"],
                          m["warning"], m["temp_driver"], m["temp_winding"], m["voltage"],
                          (now - m["stamp"]) if m["valid"] else float("inf"))
                for i, m in enumerate(s["motors"])]

    def GetLoopStats(self) -> dict:
        s = self._c.snapshot()
        return {**s["loop"], "bus": s["bus"]}

    def GetSnapshot(self) -> dict:
        """Everything the control loop published on its last tick (references, feed-forward, gains, ...)."""
        return self._c.snapshot()

    # ------------------------------------------------------------------ kinematics / dynamics
    def _q_or_current(self, q) -> np.ndarray:
        return np.asarray(self._c.snapshot()["q"]) if q is None else self._q(q)

    def ForwardKinematics(self, q: Optional[Sequence[float]] = None) -> ArmEndPose:
        return ArmEndPose.from_matrix(self.model.fk(self._q_or_current(q)))

    def InverseKinematics(self, pose, seed: Optional[Sequence[float]] = None) -> Optional[np.ndarray]:
        """Joint solution (closest to seed / the current reference) or None."""
        s = np.asarray(self._c.snapshot()["q_ref"]) if seed is None else self._q(seed, "seed")
        ik = _core.IKSolver(self._cfg, self._c.soft_lower, self._c.soft_upper)
        r = ik.solve(self.model, pose_from_any(pose), s, True)
        if not r["ok"]:
            self.last_error = r["msg"]
            return None
        return np.asarray(r["q"])

    def ComputeGravityTorques(self, q: Optional[Sequence[float]] = None) -> np.ndarray:
        return np.asarray(self.model.gravity_torque(self._q_or_current(q)))

    def GetJacobian(self, q: Optional[Sequence[float]] = None) -> np.ndarray:
        """6×dof, rows [linear; angular] in the base frame at the TCP."""
        return np.asarray(self.model.jacobian(self._q_or_current(q)))

    def GetMassMatrix(self, q: Optional[Sequence[float]] = None) -> np.ndarray:
        return np.asarray(self.model.mass_matrix(self._q_or_current(q)))

    def InverseDynamics(self, q, v, a) -> np.ndarray:
        return np.asarray(self.model.rnea(self._q(q), self._q(v, "v"), self._q(a, "a")))

    def ForwardDynamics(self, q, v, tau) -> np.ndarray:
        return np.asarray(self.model.forward_dynamics(self._q(q), self._q(v, "v"), self._q(tau, "tau")))

    # ------------------------------------------------------------------ parameters
    def GetTuning(self) -> Dict[str, Any]:
        """All run-time tunable control parameters as {dotted name: float or per-joint list}
        (see robotune.tuning.params.SPECS for units and meaning)."""
        return dict(self._c.tuning())

    def SetTuning(self, params: Dict[str, Any]) -> bool:
        """Change any subset of GetTuning() while the arm runs (takes effect at the next control cycle).
        Per-joint entries take a list or one number for every joint. Nothing changes if any value is invalid.
        For versioned changes with history and rollback use robotune.tuning.Tuner."""
        try:
            return self._result(self._c.set_tuning(dict(params)))
        except (KeyError, ValueError, TypeError) as e:
            return self._fail(str(e).strip('"'))

    def SetJointPD(self, joint: int, kp: float, kd: float):
        """joint is 1-based."""
        kp_all, kd_all = self._gains()
        kp_all[joint - 1], kd_all[joint - 1] = kp, kd
        self._c.set_joint_gains(kp_all, kd_all)

    def SetAllJointPD(self, kp: Sequence[float], kd: Sequence[float]):
        self._c.set_joint_gains(self._q(kp, "kp"), self._q(kd, "kd"))

    def _gains(self):
        t = self._c.tuning()
        return np.asarray(t["control.kp"], float), np.asarray(t["control.kd"], float)

    def SetFeedforward(self, gravity: float = 1.0, inertia: float = 1.0, friction: float = 0.5):
        self._c.set_feedforward(gravity, inertia, friction)

    def SetGravityFeedforwardRatio(self, ratio: float):
        t = self._c.tuning()
        self._c.set_feedforward(ratio, t["control.inertia_ff_ratio"], t["control.friction_ff_ratio"])

    def SetSpeedLimits(self, vel: Sequence[float], acc: Sequence[float], jerk: Sequence[float]):
        """Joint limits used by MoveJ / JointCtrl / playback / MoveL."""
        self._c.set_joint_limits(self._q(vel, "vel"), self._q(acc, "acc"), self._q(jerk, "jerk"))

    def SetCartesianLimits(self, lin_vel=0.1, ang_vel=0.5, lin_acc=0.5, ang_acc=2.0, lin_jerk=5.0, ang_jerk=20.0):
        self._c.set_cartesian_limits(lin_vel, ang_vel, lin_acc, ang_acc, lin_jerk, ang_jerk)

    def SetTCP(self, xyz: Sequence[float], rpy: Sequence[float] = (0, 0, 0)):
        """Flange (last link) -> TCP transform used by every Cartesian command and pose readout."""
        self._c.set_tcp(make_pose(xyz, rpy))

    def SetPayload(self, mass: float, com_in_tcp: Sequence[float] = (0, 0, 0)):
        """Grasped object (kg, COM in the TCP frame) on top of the gripper, for gravity/inertia compensation."""
        self._c.set_payload(float(mass), np.asarray(com_in_tcp, float))

    def StartLogging(self, path: str) -> bool:
        """CSV of every control tick (q, dq, tau, references, feed-forward, gains)."""
        return self._result(self._c.start_log(str(path)))

    def StopLogging(self):
        self._c.stop_log()

    def GetEvents(self) -> List[str]:
        return list(self._c.pop_events())

    # ------------------------------------------------------------------ misc
    @property
    def rest_pose(self) -> np.ndarray:
        """Configured rest pose (ik.rest_q of the robot profile)."""
        return np.asarray(self._cfg.rest_q)

    @property
    def joint_limits(self):
        """(lower, upper) soft limits actually enforced (URDF minus limit_margin)."""
        return np.asarray(self._c.soft_lower), np.asarray(self._c.soft_upper)

    def GetCurrentSDKVersion(self) -> str:
        return _core.__version__


__all__ = ["Arm", "ArmError", "SimTools", "rpy_to_matrix", "matrix_to_rpy"]
