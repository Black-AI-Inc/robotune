# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Control-loop logs: every cycle's q, dq, tau, references, feed-forward and gains (Arm.StartLogging CSV),
plus a JSON side file with what was running (robot, parameter revision, experiment).

    log = LogData.load("session.csv")
    log.q[:, 1]                      # joint 2 position, rad
    log.slice(1.0, 3.0).downsample(200)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

# C++ enum order (controller.h)
STATES = ["DISCONNECTED", "IDLE", "ENABLED", "MOVING", "TEACH", "DAMPING", "ERROR"]
MOTIONS = ["NONE", "HOLD", "TRAJECTORY", "JOINT_STREAM", "CART_VEL", "STOPPING"]
SIGNALS = ("q", "dq", "tau", "q_ref", "dq_ref", "tau_ff", "kp")
DERIVED = ("err", "tau_pd")  # q_ref - q ; tau - tau_ff (what the PD loop and the motor had to add)
UNITS = {"q": "rad", "dq": "rad/s", "tau": "N*m", "q_ref": "rad", "dq_ref": "rad/s", "tau_ff": "N*m",
         "kp": "N*m/rad", "err": "rad", "tau_pd": "N*m", "gripper_width": "m"}


@dataclass
class LogData:
    t: np.ndarray             # s from the first sample
    state: np.ndarray         # int, index into STATES
    motion: np.ndarray        # int, index into MOTIONS
    q: np.ndarray             # (N, dof)
    dq: np.ndarray
    tau: np.ndarray
    q_ref: np.ndarray
    dq_ref: np.ndarray
    tau_ff: np.ndarray
    kp: np.ndarray
    gripper_width: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def dof(self) -> int:
        return self.q.shape[1]

    def __len__(self):
        return len(self.t)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    @property
    def rate_hz(self) -> float:
        return float((len(self.t) - 1) / self.duration) if self.duration > 0 else 0.0

    @property
    def err(self) -> np.ndarray:
        return self.q_ref - self.q

    @property
    def tau_pd(self) -> np.ndarray:
        return self.tau - self.tau_ff

    def signal(self, name: str) -> np.ndarray:
        if name in SIGNALS or name in DERIVED or name == "gripper_width":
            return getattr(self, name)
        raise KeyError(f"unknown signal '{name}'. Known: {', '.join(SIGNALS + DERIVED)}, gripper_width")

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path) -> "LogData":
        path = Path(path)
        with path.open() as f:
            header = f.readline().strip().split(",")
        if header[:3] != ["t", "state", "motion"]:
            raise ValueError(f"{path} is not a robotune control-loop log (Arm.StartLogging)")
        dof = sum(1 for h in header if h.startswith("q") and h[1:].isdigit())
        raw = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        if raw.shape[0] == 0:
            raise ValueError(f"{path} has no samples")
        cols = {}
        k = 3
        for s in SIGNALS:
            cols[s] = raw[:, k:k + dof]
            k += dof
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return cls(t=raw[:, 0] - raw[0, 0], state=raw[:, 1].astype(int), motion=raw[:, 2].astype(int),
                   gripper_width=raw[:, k], meta=meta, **cols)

    def save(self, path) -> Path:
        """Write the log in the Arm.StartLogging CSV format (+ .json metadata), e.g. for an imported log.
        Missing values are written as nan."""
        path = Path(path)
        n = self.dof
        header = ["t", "state", "motion"] + [f"{s}{i}" for s in SIGNALS for i in range(1, n + 1)] + ["gripper_width"]
        data = np.column_stack([self.t, self.state, self.motion] + [getattr(self, s) for s in SIGNALS]
                               + [self.gripper_width])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, data, delimiter=",", header=",".join(header), comments="", fmt="%.9g")
        path.with_suffix(".json").write_text(json.dumps(self.meta, indent=1, default=str))
        return path

    def slice(self, t0: Optional[float] = None, t1: Optional[float] = None) -> "LogData":
        m = np.ones(len(self.t), bool)
        if t0 is not None:
            m &= self.t >= t0
        if t1 is not None:
            m &= self.t <= t1
        return self._take(np.flatnonzero(m))

    def downsample(self, max_points: int) -> "LogData":
        """At most max_points samples: per bucket the sample with the largest tracking error is kept, so peaks
        (overshoot, oscillation) survive the reduction."""
        n = len(self.t)
        if n <= max_points:
            return self
        edges = np.linspace(0, n, max_points + 1).astype(int)
        e = np.max(np.abs(self.err), axis=1)
        idx = [a + int(np.argmax(e[a:b])) for a, b in zip(edges[:-1], edges[1:]) if b > a]
        return self._take(np.asarray(idx))

    def _take(self, idx: np.ndarray) -> "LogData":
        return LogData(t=self.t[idx], state=self.state[idx], motion=self.motion[idx], q=self.q[idx], dq=self.dq[idx],
                       tau=self.tau[idx], q_ref=self.q_ref[idx], dq_ref=self.dq_ref[idx], tau_ff=self.tau_ff[idx],
                       kp=self.kp[idx], gripper_width=self.gripper_width[idx], meta=self.meta)

    def table(self, signals: Sequence[str], joints: Sequence[int], max_points: int = 200,
              t0: Optional[float] = None, t1: Optional[float] = None, degrees: bool = True) -> dict:
        """Compact columns for an LLM: {"t": [...], "err_j2": [...], ...}. Joints from 1. Angles in degrees by
        default (rad signals -> deg, rad/s -> deg/s)."""
        d = self.slice(t0, t1).downsample(max_points)
        out: Dict[str, list] = {"t": [round(float(x), 4) for x in d.t]}
        units = {"t": "s"}
        for s in signals:
            arr = d.signal(s)
            ang = degrees and UNITS.get(s, "").startswith("rad")
            for j in joints:
                if not 1 <= j <= self.dof:
                    raise ValueError(f"joints are numbered 1..{self.dof}")
                col = np.degrees(arr[:, j - 1]) if ang else arr[:, j - 1]
                key = f"{s}_j{j}"
                out[key] = [float(f"{x:.5g}") if np.isfinite(x) else None for x in col]  # None: not in the log
                units[key] = UNITS.get(s, "").replace("rad", "deg") if ang else UNITS.get(s, "")
        if "gripper_width" in signals:
            out["gripper_width"] = [round(float(x), 5) if np.isfinite(x) else None for x in d.gripper_width]
        out["state"] = [STATES[i] if 0 <= i < len(STATES) else str(i) for i in d.state]
        return {"samples": len(d.t), "of": len(self.t), "units": units, "columns": out}


class Recorder:
    """Writes control-loop logs into a directory as <name>.csv + <name>.json."""

    def __init__(self, arm, directory: Path):
        self.arm = arm
        self.dir = Path(directory)
        self.active: Optional[str] = None
        self._meta: dict = {}

    def path(self, name: str) -> Path:
        return self.dir / f"{name}.csv"

    def start(self, name: Optional[str] = None, meta: Optional[dict] = None) -> str:
        if self.active:
            raise RuntimeError(f"already recording '{self.active}'")
        self.dir.mkdir(parents=True, exist_ok=True)
        name = name or time.strftime("rec-%Y%m%d-%H%M%S")
        if "/" in name or "\\" in name or name.startswith("."):
            raise ValueError(f"invalid recording name '{name}'")
        base, k = name, 2
        while self.path(name).exists():  # never overwrite an earlier session
            name, k = f"{base}-{k}", k + 1
        if not self.arm.StartLogging(str(self.path(name))):
            raise RuntimeError(f"cannot start logging: {self.arm.last_error}")
        self.active = name
        self._meta = {"name": name, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "robot": self.arm.robot,
                      "mode": "simulation" if self.arm.sim_mode else "hardware", "dof": self.arm.dof,
                      "joint_names": list(self.arm.model.joint_names), "params": self.arm.GetTuning(),
                      **(meta or {})}
        return name

    def stop(self, extra_meta: Optional[dict] = None) -> LogData:
        if not self.active:
            raise RuntimeError("not recording")
        name, self.active = self.active, None
        self.arm.StopLogging()
        meta = {**self._meta, **(extra_meta or {})}
        self.path(name).with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
        return LogData.load(self.path(name))

    def list(self) -> List[dict]:
        out = []
        for p in sorted(self.dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
            m = p.with_suffix(".json")
            meta = json.loads(m.read_text()) if m.exists() else {}
            out.append({"name": p.stem, "started": meta.get("started"), "revision": meta.get("revision"),
                        "experiment": (meta.get("experiment") or {}).get("kind"),
                        "size_kb": round(p.stat().st_size / 1024, 1)})
        return out

    def load(self, name: str) -> LogData:
        p = self.path(name)
        if not p.exists() or "/" in name or "\\" in name:
            raise KeyError(f"no recording '{name}'")
        return LogData.load(p)
