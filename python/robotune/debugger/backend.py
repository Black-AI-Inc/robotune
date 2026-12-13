# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Debugger backend: a command worker thread, a 100 Hz sampler and the ring buffer behind the live plots.

The C++ controller is thread-safe, so the UI thread may call streaming / stop commands directly; anything
that blocks (connect, enable, planning, sequences) goes through the worker queue.
"""
from __future__ import annotations

import csv
import logging
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..interface import Arm

log = logging.getLogger("robotune.debugger")


class DataBuffer:
    """Ring buffer of the signals the monitor can plot (single writer: the sampler)."""

    JOINT_FIELDS = ("q", "q_ref", "dq", "tau", "tau_ff")   # per-joint signals

    def __init__(self, capacity: int = 6000, joints: int = 7):
        self.n = capacity
        self.joints = joints
        self.lock = threading.Lock()
        self.t = np.zeros(capacity)
        self.data = {k: np.zeros((capacity, joints)) for k in self.JOINT_FIELDS}
        self.tcp = np.zeros((capacity, 3))
        self.grip = np.zeros((capacity, 2))  # width, tau
        self.i = 0
        self.count = 0

    def append(self, s: dict):
        with self.lock:
            k = self.i % self.n
            self.t[k] = s["stamp"]
            for f in self.JOINT_FIELDS:
                self.data[f][k] = s[f]
            self.tcp[k] = np.asarray(s["tcp"])[:3, 3]
            self.grip[k] = (s["gripper"]["width"], s["gripper"]["tau"])
            self.i += 1
            self.count = min(self.count + 1, self.n)

    def window(self, seconds: float):
        """Chronological copy of the last `seconds` of data."""
        with self.lock:
            if self.count == 0:
                return None
            idx = (np.arange(self.i - self.count, self.i)) % self.n
            t = self.t[idx]
            keep = t >= t[-1] - seconds
            idx = idx[keep]
            out = {f: self.data[f][idx].copy() for f in self.JOINT_FIELDS}
            out["t"] = self.t[idx] - self.t[idx][-1]
            out["tcp"] = self.tcp[idx].copy()
            out["grip"] = self.grip[idx].copy()
            return out

    def clear(self):
        with self.lock:
            self.i = self.count = 0

    def export_csv(self, path: str):
        d = self.window(1e9)
        if d is None:
            return 0
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            head = ["t"] + [f"{k}{j + 1}" for k in self.JOINT_FIELDS for j in range(self.joints)] + ["tcp_x", "tcp_y", "tcp_z",
                                                                                                      "grip_width", "grip_tau"]
            w.writerow(head)
            for r in range(len(d["t"])):
                w.writerow([f"{d['t'][r]:.4f}"] + [f"{d[k][r][j]:.6g}" for k in self.JOINT_FIELDS for j in range(self.joints)]
                           + [f"{v:.6g}" for v in d["tcp"][r]] + [f"{v:.6g}" for v in d["grip"][r]])
        return len(d["t"])


class ArmBackend(QObject):
    """Owns the Arm. Signals are emitted from worker threads and delivered queued to the UI."""

    log_message = Signal(str, str)          # level, text
    connected_changed = Signal(bool)
    busy_changed = Signal(bool)
    task_finished = Signal(str, bool, str)  # name, ok, message

    def __init__(self, config=None, robot: Optional[str] = None, joints: int = 7):
        super().__init__()
        self.config = config
        self.robot = robot
        self.arm: Optional[Arm] = None
        self.sim = True
        self.buffer = DataBuffer(joints=joints)
        self.latest: Optional[dict] = None
        self._q: "queue.Queue" = queue.Queue()
        self._stop = threading.Event()
        self._seq_stop = threading.Event()
        self._worker = threading.Thread(target=self._work, name="debugger-worker", daemon=True)
        self._sampler = threading.Thread(target=self._sample, name="debugger-sampler", daemon=True)
        self._worker.start()
        self._sampler.start()

    # ------------------------------------------------------------------ threads
    def _work(self):
        while not self._stop.is_set():
            try:
                name, fn = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            self.busy_changed.emit(True)
            try:
                res = fn()
                ok = res is not False
                # Arm already logged the reason through the "robotune" logger.
                msg = "" if ok else ((self.arm.last_error if self.arm else "") or "failed")
            except Exception as e:  # surface everything in the log instead of killing the worker
                ok, msg = False, f"{type(e).__name__}: {e}"
                self.log_message.emit("error", f"{name}: {msg}")
            self.task_finished.emit(name, ok, msg)
            self.busy_changed.emit(not self._q.empty())

    def _sample(self):
        period = 0.01
        nxt = time.monotonic()
        while not self._stop.is_set():
            arm = self.arm
            if arm is not None and arm.get_connect_status():
                try:
                    s = arm.GetSnapshot()
                    self.latest = s
                    self.buffer.append(s)
                except Exception as e:
                    log.debug("sampler: %s", e)
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))
            if time.monotonic() - nxt > 0.5:
                nxt = time.monotonic()

    def submit(self, name: str, fn: Callable[[], object]):
        self._q.put((name, fn))

    def shutdown(self):
        self._seq_stop.set()
        if self.arm is not None:
            try:
                self.arm.DisconnectPort()
            except Exception:
                pass
        self._stop.set()

    # ------------------------------------------------------------------ connection
    @property
    def connected(self) -> bool:
        return self.arm is not None and self.arm.get_connect_status()

    def connect_arm(self, sim: bool, port: Optional[str]):
        def task():
            if self.arm is not None:
                self.arm.DisconnectPort()
            self.sim = sim
            arm = Arm(self.config, robot=self.robot, sim=sim, port=port or None)
            if not arm.ConnectPort():
                self.arm = arm
                raise RuntimeError(arm.last_error)
            self.arm = arm
            self.buffer.clear()
            mode = "SIM" if sim else f"HW {arm.config['arm']['port']}"
            self.log_message.emit("info", f"connected ({mode}), gripper backend: {arm.core.gripper_backend}")
            self.connected_changed.emit(True)
            return True

        self.submit("connect", task)

    def disconnect_arm(self):
        def task():
            if self.arm is not None:
                self.arm.DisconnectPort()
            self.latest = None
            self.connected_changed.emit(False)
            self.log_message.emit("info", "disconnected")
            return True

        self._seq_stop.set()
        self.submit("disconnect", task)

    # ------------------------------------------------------------------ helpers for panels
    def call(self, name: str, method: str, *args, **kw):
        """Queue arm.<method>(*args) and log the outcome."""
        def task():
            if self.arm is None:
                raise RuntimeError("not connected")
            r = getattr(self.arm, method)(*args, **kw)
            if r is not False:
                self.log_message.emit("info", f"{name}: ok")
            return r

        self.submit(name, task)

    def run_sequence(self, name: str, steps):
        """steps: list of callables arm -> bool, run back to back (blocking moves). Stop with stop_sequence()."""
        self._seq_stop.clear()

        def task():
            for i, step in enumerate(steps):
                if self._seq_stop.is_set():
                    self.log_message.emit("warn", f"{name}: stopped at step {i + 1}")
                    return True
                if not step(self.arm):
                    if self._seq_stop.is_set():
                        self.log_message.emit("warn", f"{name}: stopped at step {i + 1}")
                        return True
                    raise RuntimeError(f"step {i + 1}: {self.arm.last_error}")
            self.log_message.emit("info", f"{name}: {len(steps)} steps done")
            return True

        self.submit(name, task)

    def stop_sequence(self):
        self._seq_stop.set()
        if self.arm is not None:
            self.arm.cancel_motion()

    def sequence_stopped(self) -> bool:
        return self._seq_stop.is_set()
