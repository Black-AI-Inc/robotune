# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Repeatable excitation experiments. Each one records a control-loop log and returns its feature analysis, so
two parameter sets can be compared on exactly the same motion.

    step   move each joint by +amplitude and back (S-curve at `speed`), holding `hold_s` after each move
    sine   stream q = q0 + A*sin(2*pi*f*t) on the joints (amplitude ramps in over the first cycle)
    hold   stay still for hold_s (static error, chatter, model mismatch at rest)
    path   MoveJ through user-given waypoints (degrees) and back to the start

Every target is checked against the soft joint limits and, when given, the operator's workspace check before
anything moves. Amplitude and speed are capped by the TuningPolicy.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional

import numpy as np

from ..types import ArmState
from .analysis import analyze
from .data import LogData, Recorder

KINDS = ("step", "sine", "hold", "path")

# Simulator imperfections typical of a real arm (latency, more friction than modelled, an unmodelled payload),
# so tuning in simulation has something to fix: Arm(sim=True, overrides={"sim": REALISTIC_SIM}), then
# arm.sim.set_true_payload(*REALISTIC_PAYLOAD). Used by --sim-realistic.
REALISTIC_SIM = {"latency_s": 0.004, "friction_scale": 1.6}
REALISTIC_PAYLOAD = (0.4, (0.0, 0.0, 0.02))   # kg, COM in the TCP frame
PathCheck = Callable[[np.ndarray, np.ndarray], List[str]]  # (q_from, q_to) -> problems


class ExperimentError(RuntimeError):
    pass


@dataclass
class ExperimentSpec:
    kind: str = "step"
    joints: List[int] = field(default_factory=lambda: [1])   # 1-based
    amplitude_deg: float = 10.0
    speed: float = 0.5               # fraction of the joint speed limits (step / path)
    hold_s: float = 1.0              # dwell after each move (step / path), or the whole duration (hold)
    repeats: int = 1
    freq_hz: float = 0.5             # sine
    cycles: float = 3.0              # sine
    start: str = "current"           # current | rest: pose the experiment starts from
    waypoints_deg: List[List[float]] = field(default_factory=list)  # path

    def key(self) -> str:
        """Identifies 'the same experiment' for comparing costs across revisions."""
        j = "-".join(str(x) for x in self.joints)
        if self.kind == "step":
            return f"step:j{j}:a{self.amplitude_deg:g}:s{self.speed:g}"
        if self.kind == "sine":
            return f"sine:j{j}:a{self.amplitude_deg:g}:f{self.freq_hz:g}"
        if self.kind == "hold":
            return f"hold:{self.hold_s:g}s"
        return f"path:{len(self.waypoints_deg)}wp:s{self.speed:g}"

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.kind != "path":
            d.pop("waypoints_deg")
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ExperimentSpec":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ExperimentError(f"unknown experiment field(s): {', '.join(sorted(unknown))}")
        s = cls(**d)
        if isinstance(s.joints, int):
            s.joints = [s.joints]
        s.joints = [int(j) for j in s.joints]
        return s


@dataclass
class ExperimentResult:
    ok: bool
    spec: ExperimentSpec
    session: str
    analysis: dict
    error: str = ""
    duration_s: float = 0.0
    log: Optional[LogData] = field(default=None, repr=False)

    def summary(self) -> dict:
        return {"ok": self.ok, "experiment": self.spec.to_dict(), "key": self.spec.key(), "session": self.session,
                "error": self.error or None, "duration_s": round(self.duration_s, 2), "analysis": self.analysis}


def run_experiment(arm, recorder: Recorder, spec: ExperimentSpec, *, max_amplitude_deg: float = 45.0,
                   max_speed: float = 1.0, path_check: Optional[PathCheck] = None, name: Optional[str] = None,
                   meta: Optional[dict] = None, cancel: Optional[threading.Event] = None) -> ExperimentResult:
    """Run `spec` on an enabled arm and analyse it. Raises ExperimentError before moving if the request is invalid
    or unsafe; returns ok=False if the arm faulted or the motion failed while running."""
    _validate(arm, spec, max_amplitude_deg, max_speed)
    if recorder.active:
        raise ExperimentError(f"a recording ('{recorder.active}') is running; stop it first (record_stop)")
    st = arm.arm_state
    if st != ArmState.ENABLED:
        raise ExperimentError(f"the arm must be ENABLED to run an experiment (state {st.value})")
    q_start = arm.rest_pose.copy() if spec.start == "rest" else np.asarray(arm.GetArmJointMsgs().values)[:arm.dof]
    targets = _plan(arm, spec, q_start)
    lo, hi = arm.joint_limits
    prev = np.asarray(arm.GetArmJointMsgs().values)[:arm.dof]
    for q in targets:
        if np.any(q < lo - 1e-9) or np.any(q > hi + 1e-9):
            bad = [i for i in range(arm.dof) if not lo[i] <= q[i] <= hi[i]]
            room = "; ".join(f"J{i + 1} has {np.degrees(q_start[i] - lo[i]):.1f} deg below and "
                             f"{np.degrees(hi[i] - q_start[i]):.1f} deg above its start pose" for i in bad)
            raise ExperimentError(f"the experiment would take joint(s) {[i + 1 for i in bad]} outside the soft "
                                  f"limits ({room}); lower amplitude_deg to fit, or start from another pose")
        if path_check:
            problems = path_check(prev, q)
            if problems:
                raise ExperimentError("experiment path rejected: " + "; ".join(problems))
        prev = q

    if spec.start == "rest" and np.max(np.abs(q_start - np.asarray(arm.GetArmJointMsgs().values)[:arm.dof])) > 1e-3:
        if not arm.MoveJ(q_start, speed=min(spec.speed, max_speed), block=True, timeout=60):
            raise ExperimentError(f"could not reach the start pose: {arm.last_error}")
        time.sleep(0.3)

    name = name or time.strftime("exp-%Y%m%d-%H%M%S")
    name = recorder.start(name, {**(meta or {}), "experiment": spec.to_dict(), "experiment_key": spec.key()})
    t0 = time.monotonic()
    err = ""
    try:
        time.sleep(0.2)  # a little rest before the excitation
        err = _excite(arm, spec, q_start, targets, cancel)
    finally:
        log = recorder.stop({"result_error": err})
    dur = time.monotonic() - t0
    if not err and arm.arm_state in (ArmState.DAMPING, ArmState.ERROR):
        err = f"arm faulted: {arm.GetArmStatus().fault_msg or arm.arm_state.value}"
    analysis = analyze(log, spec.joints, experiment=spec.to_dict())
    return ExperimentResult(ok=not err, spec=spec, session=name, analysis=analysis, error=err, duration_s=dur,
                            log=log)


def _validate(arm, spec: ExperimentSpec, max_amp: float, max_speed: float):
    if spec.kind not in KINDS:
        raise ExperimentError(f"kind must be one of {KINDS}")
    if spec.kind in ("step", "sine"):
        if not spec.joints:
            raise ExperimentError("give at least one joint")
        for j in spec.joints:
            if not 1 <= j <= arm.dof:
                raise ExperimentError(f"joints are numbered 1..{arm.dof}")
        if not 0 < abs(spec.amplitude_deg) <= max_amp:
            raise ExperimentError(f"amplitude_deg must be in (0, {max_amp:g}] (tuning policy)")
    if not 0 < spec.speed <= max_speed:
        raise ExperimentError(f"speed must be in (0, {max_speed:g}] (tuning policy)")
    if spec.kind == "sine":
        if not 0.05 <= spec.freq_hz <= 10:
            raise ExperimentError("freq_hz must be in [0.05, 10]")
        if not 0.5 <= spec.cycles <= 50:
            raise ExperimentError("cycles must be in [0.5, 50]")
        vmax = np.radians(abs(spec.amplitude_deg)) * 2 * math.pi * spec.freq_hz
        lim = float(np.min(arm.GetTuning()["limits.joint_vel"])) * max_speed
        if vmax > lim:
            raise ExperimentError(f"the sine peaks at {vmax:.2f} rad/s, above the allowed {lim:.2f} rad/s; lower "
                                  "amplitude_deg or freq_hz")
    if not 0 <= spec.hold_s <= 30 or not 1 <= spec.repeats <= 20:
        raise ExperimentError("hold_s must be in [0, 30] and repeats in [1, 20]")
    if spec.start not in ("current", "rest"):
        raise ExperimentError("start must be 'current' or 'rest'")
    if spec.kind == "path":
        if not spec.waypoints_deg:
            raise ExperimentError("a path experiment needs waypoints_deg")
        for w in spec.waypoints_deg:
            if len(w) != arm.dof:
                raise ExperimentError(f"each waypoint needs {arm.dof} joint angles (deg)")


def _plan(arm, spec: ExperimentSpec, q0: np.ndarray) -> List[np.ndarray]:
    """Every pose the experiment reaches (for the limit / safety check)."""
    lo, hi = arm.joint_limits
    a = np.radians(spec.amplitude_deg)
    if spec.kind == "step":
        out = []
        for j in spec.joints:
            q = q0.copy()
            # go the way that has room
            q[j - 1] += a if q0[j - 1] + a <= hi[j - 1] else -a
            out += [q, q0.copy()]
        return out
    if spec.kind == "sine":
        qa, qb = q0.copy(), q0.copy()
        for j in spec.joints:
            qa[j - 1] += abs(a)
            qb[j - 1] -= abs(a)
        return [qa, qb, q0.copy()]
    if spec.kind == "path":
        return [np.radians(np.asarray(w, float)) for w in spec.waypoints_deg] + [q0.copy()]
    return [q0.copy()]


def _wait(seconds: float, cancel: Optional[threading.Event]) -> bool:
    if cancel is not None:
        return not cancel.wait(seconds)
    time.sleep(seconds)
    return True


def _excite(arm, spec: ExperimentSpec, q0, targets, cancel) -> str:
    def faulted():
        return arm.arm_state in (ArmState.DAMPING, ArmState.ERROR)

    if spec.kind in ("step", "path"):
        for _ in range(spec.repeats):
            for q in targets:
                if cancel is not None and cancel.is_set():
                    return "cancelled"
                if not arm.MoveJ(q, speed=spec.speed, block=True, timeout=60):
                    return f"motion failed: {arm.last_error}"
                if not _wait(spec.hold_s, cancel) or faulted():
                    return "cancelled" if not faulted() else f"arm faulted: {arm.GetArmStatus().fault_msg}"
        return ""
    if spec.kind == "hold":
        _wait(spec.hold_s, cancel)
        return f"arm faulted: {arm.GetArmStatus().fault_msg}" if faulted() else ""
    # sine: stream at 100 Hz
    amp = np.zeros(arm.dof)
    for j in spec.joints:
        amp[j - 1] = np.radians(abs(spec.amplitude_deg))
    w = 2 * math.pi * spec.freq_hz
    period = 1.0 / spec.freq_hz
    total = spec.cycles * period * spec.repeats
    t0 = time.monotonic()
    while True:
        t = time.monotonic() - t0
        if t >= total:
            break
        if cancel is not None and cancel.is_set():
            return "cancelled"
        env = min(1.0, t / period)  # ramp the amplitude in over one cycle
        if not arm.JointCtrlList(q0 + amp * env * math.sin(w * t)):
            return f"streaming failed: {arm.last_error}"
        if faulted():
            return f"arm faulted: {arm.GetArmStatus().fault_msg}"
        time.sleep(0.01)
    arm.MoveJ(q0, speed=spec.speed, block=True, timeout=30)
    _wait(spec.hold_s, cancel)
    return f"arm faulted: {arm.GetArmStatus().fault_msg}" if faulted() else ""
