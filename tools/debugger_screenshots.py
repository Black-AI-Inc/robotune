# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Docs utility: drive a scripted simulator session in the debugger GUI and save tab screenshots.

    python tools/debugger_screenshots.py --out docs/img
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from robotune.debugger.i18n import set_language  # noqa: E402
from robotune.debugger.main_window import MainWindow  # noqa: E402
from robotune.debugger.theme import ThemeManager  # noqa: E402


def _wait(seconds: float):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)


def _until(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    return False


def run(win: MainWindow, out_dir: str, ext: str = "jpg"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    win.resize(1440, 860)  # offscreen platforms report a tiny screen
    _wait(0.3)
    b = win.backend
    b.connect_arm(True, "")
    assert _until(lambda: b.connected), "connect failed"
    arm = b.arm
    arm.sim.set_object_width(0.03)
    b.call("enable", "EnableArm")
    assert _until(lambda: b.latest is not None and b.latest["state"] == "ENABLED", 5), "enable failed"
    q = arm.rest_pose.copy()
    q[0] += 0.5
    q[3] += 0.3
    b.call("MoveJ", "MoveJ", q, speed=0.6, block=False)
    _wait(0.5)
    shots = []

    def shot(name, tab=None):
        if tab is not None:
            win.tabs.setCurrentIndex(tab)
        _wait(0.4)
        path = out / f"debugger_{name}.{ext}"
        win.grab_with_3d().save(str(path))
        shots.append(path)

    win.monitor.sig.setCurrentIndex(0)
    shot("01_joints_movej", 0)
    _until(lambda: b.latest["state"] == "ENABLED", 10)
    win.cart.update_snapshot(b.latest)
    win.cart.read_current()
    win.cart.tgt[2].setValue(win.cart.tgt[2].value() + 40)
    b.call("MoveL", "MoveL", win.cart.target(), block=False)
    win.monitor.sig.setCurrentIndex(5)
    shot("02_cartesian_movel", 1)
    _until(lambda: b.latest["state"] == "ENABLED", 10)
    b.call("grasp", "GripperGrasp", effort=0.5)
    _until(lambda: b.latest["gripper"]["status"] in ("GRASPED", "MISSED"), 12)
    win.monitor.sig.setCurrentIndex(6)
    shot("03_gripper_grasp", 4)
    # teach: float, push the simulated hand, record, show the path
    b.call("teach", "ZeroTorqueMode", True)
    _until(lambda: b.latest["state"] == "TEACH", 5)
    arm.StartTeachRecording()
    arm.sim.push_tcp((0, 4.0, 5.0), duration=1.0)
    _wait(2.0)
    rec = arm.StopTeachRecording()
    win.teach.add_recording(rec, "demo")
    win.monitor.sig.setCurrentIndex(1)
    shot("04_teach", 3)
    b.call("teach", "ZeroTorqueMode", False)
    _until(lambda: b.latest["state"] == "ENABLED", 5)
    win.viewer.btn_drag.setChecked(True)
    t = win.viewer.drag_target
    t[1] += 0.3
    t[4] -= 0.6
    win.viewer._drag_target = t
    win.viewer.set_state(b.latest["q"], b.latest["gripper"]["width"], force=True)
    win.monitor.sig.setCurrentIndex(3)
    shot("05_diagnostics_drag", 5)
    # parameter history: a few revisions as an agent or the search would leave them
    t = win._tuner()
    t.set({"control.kd[2]": 1.8}, note="less overshoot on J2", source="agent")
    t.set({"control.kp[4]": 240.0, "control.ki": 2.0}, note="J4 static error", source="agent")
    t.tag(t.store.head, "j4-ok")
    arm.SetJointPD(6, 120.0, 1.0)  # a change made in this panel, then saved from it
    t.snapshot("J6 stiffer, saved from the GUI", "gui")
    win.params.set_values(arm.GetTuning())
    win._refresh_history()
    ThemeManager.instance().set_theme("light", QApplication.instance())
    win.tabs.setCurrentIndex(6)
    _wait(0.3)
    sa = win.tabs.currentWidget()
    if hasattr(sa, "verticalScrollBar"):
        sa.verticalScrollBar().setValue(sa.verticalScrollBar().maximum())  # show the history box
    shot("06_params_light")
    print("screenshots:", *map(str, shots), sep="\n  ")
    win.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/img")
    ap.add_argument("--robot", help="robot profile (default: unitree_r1_7a)")
    ap.add_argument("--format", choices=["jpg", "png"], default="jpg")
    args = ap.parse_args()

    os.environ["ROBOTUNE_CONFIG"] = "none"
    os.environ["XDG_DATA_HOME"] = tempfile.mkdtemp(prefix="robotune-shots-")

    app = QApplication(sys.argv[:1])
    set_language("en")
    ThemeManager.instance().set_theme("dark", app)
    win = MainWindow(robot=args.robot)
    win.show()

    def run_shot():
        try:
            run(win, args.out, args.format)
        finally:
            app.quit()

    QTimer.singleShot(300, run_shot)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
