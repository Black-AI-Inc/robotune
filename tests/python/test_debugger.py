# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Debugger smoke tests (offscreen Qt, simulator). Skipped when the GUI extras are not installed."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from robotune import RobotModel, load_config  # noqa: E402
from robotune.debugger.scene import RobotScene, revolute_delta  # noqa: E402


def test_scene_matches_sdk_model():
    cfg, _ = load_config()
    m = RobotModel.from_file(cfg.model_file)
    s = RobotScene()
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = np.asarray(m.lower) + rng.random(7) * (np.asarray(m.upper) - np.asarray(m.lower))
        assert np.allclose(s.poses(q)["arm/Link7"], m.flange_pose(q), atol=1e-9)
    assert s.joint_index_of("grip/Link1_3") == 6 and s.joint_index_of("arm/Link3") == 2


def test_scene_of_another_robot_profile():
    """The 6-DOF example profile: primitive (cylinder) visuals, no gripper, FK matches the SDK model."""
    core, cfg = load_config(robot="example_6dof")
    m = RobotModel.from_file(core.model_file)
    s = RobotScene(cfg)
    assert s.dof == 6 and s.grip is None
    shapes = [v.shape for _, v in s.visuals()]
    assert shapes and all(sh is not None and sh[0] == "cylinder" for sh in shapes)
    q = np.asarray(m.lower) * 0.3
    assert np.allclose(s.poses(q)["arm/Link6"], m.flange_pose(q), atol=1e-9)
    assert s.joint_index_of("arm/Link4") == 3


def test_main_window_for_6dof_profile():
    app = QApplication.instance() or QApplication([])
    from robotune.debugger.main_window import MainWindow

    win = MainWindow(robot="example_6dof")
    win.show()
    assert win.n == 6 and len(win.joint.sliders) == 6 and win.diag.table.rowCount() == 6
    b = win.backend
    b.connect_arm(True, "")
    assert _spin(lambda: b.connected and b.latest is not None and len(b.latest["q"]) == 6, 5)
    win.toolbar.enable_requested.emit()
    assert _spin(lambda: b.latest["state"] == "ENABLED", 5)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.02)
    win.close()


def test_revolute_delta():
    axis, pivot = np.array([0, 0, 1.0]), np.zeros(3)
    p0, p1 = np.array([1.0, 0, 0]), np.array([np.cos(0.3), np.sin(0.3), 0])
    assert revolute_delta(axis, pivot, p0, p1, np.array([0, 0, -1.0])) == pytest.approx(0.3)
    # edge-on view: linear fallback has the same sign
    assert revolute_delta(axis, pivot, p0, p1, np.array([1.0, 0, 0])) > 0


def _spin(pred, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_main_window_drives_the_simulator():
    app = QApplication.instance() or QApplication([])
    from robotune.debugger.main_window import MainWindow

    win = MainWindow()
    win.show()
    b = win.backend
    b.connect_arm(True, "")
    assert _spin(lambda: b.connected and b.latest is not None, 5)
    win.toolbar.enable_requested.emit()
    assert _spin(lambda: b.latest["state"] == "ENABLED", 5)
    assert _spin(lambda: getattr(win, "_synced", False), 2)
    # joint panel MoveJ
    q = np.asarray(b.latest["q"]).copy()
    q[0] += 0.2
    win.joint.set_target(q)
    win.joint.btn_movej.click()
    assert _spin(lambda: abs(b.latest["q"][0] - q[0]) < 3e-3 and b.latest["state"] == "ENABLED", 10)
    # live slider streaming
    win.joint.live.setChecked(True)
    q[0] -= 0.1
    win.joint.set_target(q, emit=True)
    assert _spin(lambda: abs(b.latest["q_ref"][0] - q[0]) < 1e-4, 5)
    win.joint.live.setChecked(False)
    # Cartesian step jog (+Z 5 mm)
    z0 = b.latest["tcp"][2][3]
    win.cart._jog_press(2, +1)
    assert _spin(lambda: abs(b.latest["tcp"][2][3] - (z0 + 0.005)) < 1e-3 and b.latest["state"] == "ENABLED", 10)
    # gripper and E-stop
    win.grip.grasp_requested.emit(0.5)
    assert _spin(lambda: b.latest["gripper"]["status"] in ("MISSED", "GRASPED"), 12)
    # buttons wired through PySide6 signals: waypoint capture, run, stop
    win.wps.add(b.latest["q_ref"], "MoveJ")
    assert len(win.wps.waypoints()) == 1
    win.toolbar.estop_requested.emit(False)
    assert _spin(lambda: b.latest["state"] == "DAMPING", 2)
    win.toolbar.recover_requested.emit()
    assert _spin(lambda: b.latest["state"] == "ENABLED", 5)
    # parameter history shared with robotune.tuning: apply gains, save a revision, roll back
    kd0 = b.arm.GetTuning()["control.kd"][1]
    win.params.kd[1].setValue(kd0 + 0.5)
    win.params.gains_requested.emit(np.array([s.value() for s in win.params.kp]),
                                    np.array([s.value() for s in win.params.kd]))
    win.params.save_revision_requested.emit("stiffer J2")
    t = win._tuner()
    assert t.head.note == "stiffer J2" and t.head.source == "gui"
    assert win.params.history.count() >= 2
    win.params.rollback_requested.emit(t.head.parent)
    assert b.arm.GetTuning()["control.kd"][1] == pytest.approx(kd0)
    assert win.params.kd[1].value() == pytest.approx(kd0)
    win.close()


def test_debugger_uses_pyside6_only():
    import sys

    import robotune.debugger.main_window  # noqa: F401

    assert "PySide6.QtWidgets" in sys.modules
    assert not any(m.split(".")[0] in ("PyQt6", "PyQt5") for m in sys.modules)  # PyQt is GPL: must not be pulled in
