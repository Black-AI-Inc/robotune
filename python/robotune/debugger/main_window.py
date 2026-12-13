# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Main window: toolbar on top, 3D view + live plots on the left, function tabs on the right, log below."""
from __future__ import annotations

import logging
import time

import numpy as np
from PySide6.QtCore import QObject, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QApplication, QDockWidget, QFrame, QLabel, QMainWindow, QMessageBox, QScrollArea,
                             QSplitter, QTabWidget, QTextEdit, QVBoxLayout, QWidget)

from .. import _core
from ..config import load_config
from .backend import ArmBackend
from .i18n import tr
from .scene import RobotScene
from .theme import ThemeManager, palette
from .widgets.cartesian_panel import CartesianPanel
from .widgets.diagnostics_panel import DiagnosticsPanel
from .widgets.gripper_panel import GripperPanel
from .widgets.joint_panel import JointPanel
from .widgets.monitor_panel import MonitorPanel
from .widgets.params_panel import ParamsPanel
from .widgets.teach_panel import TeachPanel
from .widgets.toolbar import Toolbar
from .widgets.viewer3d import Viewer3D
from .widgets.waypoint_panel import WaypointPanel


class _LogSignal(QObject):
    record = Signal(str, str)


class _LogBridge(logging.Handler):
    """Forwards the 'robotune' logger (SDK errors and controller events) to the log console (any thread)."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.sig = _LogSignal()

    def emit(self, rec):
        lvl = "error" if rec.levelno >= logging.ERROR else ("warn" if rec.levelno >= logging.WARNING else "info")
        try:
            self.sig.record.emit(lvl, rec.getMessage())
        except RuntimeError:  # window already gone
            pass


class MainWindow(QMainWindow):
    UI_PERIOD_MS = 33

    def __init__(self, config=None, hardware_default=False, robot=None):
        super().__init__()
        self.setWindowTitle(tr("title"))
        # Fit the screen we start on (e.g. 1440x900 logical on a 2x laptop panel).
        avail = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1680, avail.width() - 20), min(1000, avail.height() - 40))
        self.setMinimumSize(min(1000, avail.width() - 20), min(620, avail.height() - 40))
        self.core_cfg, self.cfg = load_config(config, robot=robot)
        self.setWindowTitle(f"{tr('title')} - {self.cfg.get('name', self.cfg.get('robot', ''))}")
        model = _core.RobotModel.from_file(self.core_cfg.model_file)
        self.n = model.dof
        m = self.core_cfg.limit_margin
        self.lower = np.asarray(model.lower) + m
        self.upper = np.asarray(model.upper) - m
        self.backend = ArmBackend(config, robot=robot, joints=self.n)
        self.scene = RobotScene(self.cfg)
        self._model_cache = None
        self._last_trace = 0.0
        self._build(hardware_default)
        self._wire()
        self._bridge = _LogBridge()
        self._bridge.sig.record.connect(self.log)
        logging.getLogger("robotune").addHandler(self._bridge)
        logging.getLogger("robotune").setLevel(logging.INFO)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(self.UI_PERIOD_MS)
        QTimer.singleShot(200, self._init_3d)

    # ------------------------------------------------------------------ layout
    def _build(self, hardware_default):
        self.toolbar = Toolbar(self.cfg["arm"]["port"])
        if hardware_default:
            self.toolbar.mode.setCurrentIndex(1)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(0)
        tl.addWidget(self.toolbar)
        self.banner = QLabel("")  # full-width fault / recovery message (never truncated)
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        self.banner.hide()
        tl.addWidget(self.banner)
        dock = QDockWidget("", self)
        dock.setWidget(top)
        dock.setTitleBarWidget(QWidget())
        dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, dock)

        self.viewer = Viewer3D(self.scene, self.lower, self.upper)
        self.monitor = MonitorPanel(self.backend.buffer)
        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.viewer)
        left.addWidget(self.monitor)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 2)

        g = self.cfg["gripper"]
        self.tabs = QTabWidget()
        self.joint = JointPanel(self.lower, self.upper, self.cfg["ik"]["rest_q"])
        self.cart = CartesianPanel()
        self.wps = WaypointPanel(self.n)
        self.teach = TeachPanel(self._model)
        self.grip = GripperPanel(g["open_width_m"], g["default_effort_nm"], g["max_effort_nm"], g["speed_rad_s"],
                                 g.get("backend", "none"))
        self.diag = DiagnosticsPanel(self.n)
        self.params = ParamsPanel(self.cfg, self.n)
        self._panels = []
        for w, k in ((self.joint, "tab.joint"), (self.cart, "tab.cart"), (self.wps, "tab.wp"),
                     (self.teach, "tab.teach"), (self.grip, "tab.gripper"), (self.diag, "tab.diag"),
                     (self.params, "tab.params")):
            # Each page scrolls instead of being squeezed: widgets keep their full size on small screens.
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setFrameShape(QFrame.Shape.NoFrame)
            sa.setWidget(w)
            self.tabs.addTab(sa, tr(k))
            self._panels.append(w)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        self.split = split
        self._split_done = False
        self.setCentralWidget(split)

        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setMinimumHeight(48)
        self.console.setMaximumHeight(84)
        ld = QDockWidget(tr("log"), self)
        ld.setWidget(self.console)
        ld.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, ld)
        self.statusBar().showMessage(tr("ready"))
        owner = QLabel("© 2026 Black AI Inc.")
        owner.setObjectName("sub")
        self.statusBar().addPermanentWidget(owner)
        esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        esc.activated.connect(lambda: self._estop(False))

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._split_done:
            self._split_done = True
            QTimer.singleShot(0, self._fit_split)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._split_done:
            self._fit_split()

    def _fit_split(self):
        """Give the function tabs the width they need (no horizontal scrolling), the 3D view the rest."""
        total = sum(self.split.sizes()) or self.width()
        need = max(w.minimumSizeHint().width() for w in self._panels) + 24
        right = min(max(need, int(total * 0.42)), int(total * 0.62))
        self.split.setSizes([total - right, right])

    def _init_3d(self):
        ok = self.viewer.initialize()
        self.log("info", "3D model loaded" if ok else "3D view unavailable")

    # ------------------------------------------------------------------ helpers
    @property
    def arm(self):
        return self.backend.arm if self.backend.connected else None

    def _model(self):
        a = self.arm
        return a.model if a is not None else None

    def _hw(self) -> bool:
        return self.arm is not None and not self.backend.sim

    def _confirm(self, text) -> bool:
        return QMessageBox.question(self, tr("confirm"), text) == QMessageBox.StandardButton.Yes

    def _direct(self, fn, *args, **kw):
        """Immediate (non-blocking) SDK call from the UI thread: streaming, stop, parameters."""
        a = self.arm
        if a is None:
            self.statusBar().showMessage(tr("not_connected"), 3000)
            return False
        r = fn(a, *args, **kw)
        return r

    def log(self, level: str, text: str):
        p = palette()
        stamp = f'<span style="color:#8a90aa">{time.strftime("%H:%M:%S")}</span> '
        col = {"error": p["err"], "warn": p["warn"]}.get(level)
        body = f'<span style="color:{col}">{text}</span>' if col else text  # plain text follows the theme
        self.console.append(stamp + body)
        sb = self.console.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ------------------------------------------------------------------ wiring
    def _wire(self):
        b, tb = self.backend, self.toolbar
        b.log_message.connect(self.log)
        b.connected_changed.connect(tb.set_connected)
        b.task_finished.connect(self._task_finished)
        tb.connect_requested.connect(self._connect)
        tb.disconnect_requested.connect(b.disconnect_arm)
        tb.enable_requested.connect(self._enable)
        tb.disable_requested.connect(self._disable)
        tb.recover_requested.connect(lambda: b.call(tr("tb.recover"), "Recover"))
        tb.reset_requested.connect(lambda: b.call(tr("tb.reset"), "ResetFaults"))
        tb.estop_requested.connect(self._estop)
        b.connected_changed.connect(self._on_connected)
        self.tabs.currentChanged.connect(self._tab_changed)
        tb.theme_toggled.connect(self._toggle_theme)
        tb.lang_toggled.connect(self._toggle_lang)

        # joints / 3D dragging
        self.joint.movej_requested.connect(lambda q, d, s: b.call("MoveJ", "MoveJ", q, duration=d or None, speed=s,
                                                                   block=False))
        self.joint.stream_requested.connect(lambda q: self._direct(lambda a: a.JointCtrl(q)))
        self.joint.target_edited.connect(self.viewer.set_drag_target)
        self.joint.cancel_requested.connect(self._cancel)
        self.viewer.drag_target_changed.connect(self._drag_changed)
        self.viewer.send_drag_requested.connect(lambda q: b.call("MoveJ", "MoveJ", q, speed=0.5, block=False))

        # Cartesian
        c = self.cart
        c.movel_requested.connect(lambda T, d, s: b.call("MoveL", "MoveL", T, duration=d or None, speed=s, block=False))
        c.movepose_requested.connect(lambda T, d, s: b.call("MovePose", "MovePose", T, duration=d or None, speed=s,
                                                            block=False))
        c.step_requested.connect(lambda dv, f: b.call("MoveLRelative", "MoveLRelative", *dv, frame=f, block=False))
        c.velocity_requested.connect(lambda tw, f: self._direct(lambda a: a.CartesianVelocityCtrl(*tw, frame=f)))
        c.target_changed.connect(lambda T: self._current_panel() is self.cart and self.viewer.set_target_marker(T))
        c.cancel_requested.connect(self._cancel)

        # waypoints
        self.wps.run_requested.connect(self._run_waypoints)
        self.wps.goto_requested.connect(lambda q: b.call("MoveJ", "MoveJ", q, speed=0.5, block=False))
        self.wps.stop_requested.connect(self._cancel)

        # teach
        t = self.teach
        t.teach_toggled.connect(lambda on: b.call(tr("tp.mode"), "ZeroTorqueMode", on))
        t.record_toggled.connect(self._record)
        t.play_requested.connect(lambda rec, sp, g: b.call(tr("tp.play"), "PlayTrajectory", rec, speed=sp,
                                                           with_gripper=g, block=False))
        t.stop_requested.connect(self._cancel)
        t.path_changed.connect(self.viewer.set_path)
        t.tcp_apply_requested.connect(self._apply_tcp_xyz)

        # gripper
        g = self.grip
        g.move_requested.connect(lambda w, e, s: b.call(tr("gp.move"), "GripperCtrl", w, effort=e, speed=s))
        g.open_requested.connect(lambda: b.call(tr("gp.open"), "GripperOpen", block=False))
        g.close_requested.connect(lambda e: b.call(tr("gp.close"), "GripperClose", effort=e, block=False))
        g.grasp_requested.connect(self._grasp)
        g.payload_requested.connect(lambda m: b.call("SetPayload", "SetPayload", m))

        # parameters
        p = self.params
        p.gains_requested.connect(lambda kp, kd: self._direct(lambda a: a.SetAllJointPD(kp, kd)) is not False
                                  and self.log("info", f"gains applied kp={kp.tolist()} kd={kd.tolist()}"))
        p.ff_requested.connect(lambda gr, i, f: self._direct(lambda a: a.SetFeedforward(gr, i, f)) is not False
                               and self.log("info", f"feed-forward gravity={gr} inertia={i} friction={f}"))
        p.limits_requested.connect(self._limits)
        p.tcp_requested.connect(lambda xyz, rpy: b.call("SetTCP", "SetTCP", xyz, rpy))
        p.payload_requested.connect(lambda mass, com: b.call("SetPayload", "SetPayload", mass, com))
        p.log_start_requested.connect(lambda path: b.call("StartLogging", "StartLogging", path))
        p.log_stop_requested.connect(lambda: b.call("StopLogging", "StopLogging"))
        p.save_revision_requested.connect(self._save_revision)
        p.rollback_requested.connect(self._rollback)
        p.history_refresh_requested.connect(self._refresh_history)

    # ------------------------------------------------------------------ actions
    def _connect(self, sim: bool, port: str):
        if not sim and not self._confirm(tr("tb.hw_confirm")):
            return
        self.backend.connect_arm(sim, port)

    def _enable(self):
        if self._hw() and not self._confirm(tr("tb.enable_confirm")):
            return
        self.backend.call(tr("tb.enable"), "EnableArm")

    def _disable(self):
        if not self._confirm(tr("tb.disable_confirm")):
            return
        self.backend.call(tr("tb.disable"), "DisableArm")

    def _estop(self, release: bool):
        a = self.backend.arm
        if a is None:
            return
        self.backend.stop_sequence()
        a.EmergencyStop(release)
        self.log("warn", "EMERGENCY STOP" + (" (torque released)" if release else " (damping hold)"))

    def _cancel(self):
        self.backend.stop_sequence()

    def _drag_changed(self, q):
        self.joint.set_target(q)
        if self.viewer.cb_live.isChecked():
            self._direct(lambda a: a.JointCtrl(q))

    def _run_waypoints(self, wps, loops):
        if not wps:
            return
        steps = []
        for _ in range(loops):
            for kind, q, dur in wps:
                if kind == "MoveL":
                    steps.append(lambda a, q=q, d=dur: a.MoveL(a.model.fk(q), duration=d or None, speed=0.5))
                else:
                    steps.append(lambda a, q=q, d=dur: a.MoveJ(q, duration=d or None, speed=0.5))
        self.backend.run_sequence(tr("tab.wp"), steps)

    def _record(self, on: bool):
        a = self.arm
        if a is None:
            return
        if on:
            a.StartTeachRecording()
            self.log("info", "recording…")
        else:
            rec = a.StopTeachRecording()
            self.teach.add_recording(rec)
            self.log("info", f"recorded {len(rec)} samples ({rec.duration:.1f} s)")

    def _grasp(self, effort):
        def task():
            r = self.backend.arm.GripperGrasp(effort=effort)
            text = (f"GRASPED  width {r.width * 1000:.1f} mm" if r.grasped
                    else f"{r.status.value}  (nothing caught)")
            self.backend.log_message.emit("info", f"grasp: {text}")
            return True

        self.backend.submit(tr("gp.grasp"), task)

    def _limits(self, scale: float):
        lim = self.cfg["limits"]
        s = float(scale)

        def apply(a):
            a.SetSpeedLimits(np.asarray(lim["joint_vel"]) * s, np.asarray(lim["joint_acc"]) * s * s,
                             np.asarray(lim["joint_jerk"]) * s ** 3)
            a.SetCartesianLimits(lim["cart_lin_vel"] * s, lim["cart_ang_vel"] * s, lim["cart_lin_acc"] * s * s,
                                 lim["cart_ang_acc"] * s * s, lim["cart_lin_jerk"] * s ** 3, lim["cart_ang_jerk"] * s ** 3)
            self.log("info", f"speed limits scaled ×{s:.2f}")

        self._direct(apply)

    def _apply_tcp_xyz(self, xyz):
        self.params.set_tcp_xyz(xyz)
        self.backend.call("SetTCP", "SetTCP", xyz, (0, 0, 0))

    def _on_connected(self, on: bool):
        self._synced = False  # joint targets follow the robot once the first snapshot arrives
        self._tuner_obj = None
        if on:
            QTimer.singleShot(0, self._refresh_history)

    # ------------------------------------------------------------------ parameter history (robotune.tuning)
    def _tuner(self):
        a = self.arm
        if a is None:
            self.statusBar().showMessage(tr("not_connected"), 3000)
            return None
        t = getattr(self, "_tuner_obj", None)
        if t is None or t.arm is not a:
            from ..tuning import Tuner
            t = self._tuner_obj = Tuner(a)
        return t

    def _refresh_history(self):
        t = self._tuner()
        if t is not None:
            self.params.set_history(t.history(30))

    def _save_revision(self, note: str):
        t = self._tuner()
        if t is None:
            return
        try:
            r = t.snapshot(note, "gui")
        except Exception as e:  # noqa: BLE001
            return QMessageBox.critical(self, tr("error"), str(e))
        self.log("info", tr("pp.rev_saved", rev=r["revision"]))
        self._refresh_history()

    def _rollback(self, rev: int):
        t = self._tuner()
        if t is None:
            return
        if self._hw() and not self._confirm(tr("pp.rollback") + f": #{rev}"):
            return
        try:
            r = t.rollback(rev, "from the debugger")
        except Exception as e:  # noqa: BLE001
            return QMessageBox.critical(self, tr("error"), str(e))
        self.params.set_values(t.arm.GetTuning())
        self.log("info", tr("pp.rev_restored", rev=rev, new=r["revision"]))
        self._refresh_history()

    def _current_panel(self):
        i = self.tabs.currentIndex()
        return self._panels[i] if 0 <= i < len(self._panels) else None

    def _tab_changed(self, _i):
        QTimer.singleShot(0, self._fit_split)
        w = self._current_panel()
        self.viewer.set_target_marker(self.cart.target() if w is self.cart else None)
        if w is self.joint and self.arm is not None:
            self.joint.sync_from_feedback()

    def _task_finished(self, name, ok, msg):
        self.statusBar().showMessage(f"{name}: {tr('ok') if ok else tr('failed')} {msg}", 6000)
        if name == "connect" and not ok:
            QMessageBox.critical(self, tr("error"), msg)

    def _toggle_theme(self):
        tm = ThemeManager.instance()
        tm.set_theme("light" if tm.name == "dark" else "dark", QApplication.instance())
        from PySide6.QtCore import QSettings
        QSettings("robotune", "debugger").setValue("theme", tm.name)

    def _toggle_lang(self):
        from PySide6.QtCore import QSettings
        from .i18n import language
        st = QSettings("robotune", "debugger")
        from .i18n import LANGS
        st.setValue("lang", LANGS[(LANGS.index(language()) + 1) % len(LANGS)])
        QMessageBox.information(self, tr("tb.lang"), tr("tb.lang_restart"))

    # ------------------------------------------------------------------ periodic UI update
    def _tick(self):
        s = self.backend.latest if self.backend.connected else None
        self.toolbar.set_state(s)
        msg = self.toolbar.fault_text
        if msg:
            p = palette()
            col = p["err"] if s is not None and s["state"] == "ERROR" else p["warn"]
            self.banner.setStyleSheet(f"background: {col};")
            if self.banner.text() != msg:
                self.banner.setText(msg)
        self.banner.setVisible(bool(msg))
        if s is None:
            return
        if not getattr(self, "_synced", True):
            self._synced = True
            self.joint.update_snapshot(s)
            self.joint.set_target(s["q"])
            self.cart.update_snapshot(s)
            self.cart.read_current()
        self.viewer.set_state(s["q"], s["gripper"]["width"] if s["gripper"]["online"] else 0.07, q_ref=s["q_ref"],
                              tcp=s["tcp"])
        now = time.monotonic()
        if now - self._last_trace > 0.25:
            self._last_trace = now
            d = self.backend.buffer.window(10.0)
            self.viewer.set_trace(d["tcp"][::3] if d is not None else None)
        w = self._current_panel()
        if hasattr(w, "update_snapshot"):
            w.update_snapshot(s)
        if w is not self.teach:
            self.teach.update_snapshot(s)  # keeps the teach/record buttons consistent

    # ------------------------------------------------------------------ screenshots (docs / tests)
    def grab_with_3d(self) -> QImage:
        """Window grab with the VTK view composited in (a plain grab shows the GL area black on some drivers)."""
        img = self.grab().toImage()
        pl = self.viewer.plotter
        if pl is not None and self.viewer._actors:
            try:
                pl.render()
                arr = np.ascontiguousarray(pl.screenshot(None, return_img=True))
                h, w, _ = arr.shape
                q = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                q = q.scaled(pl.width(), pl.height())
                p = QPainter(img)
                p.drawImage(pl.mapTo(self, QPoint(0, 0)), q)
                p.end()
            except Exception as e:  # no GL framebuffer on some offscreen platforms: keep the plain grab
                logging.getLogger("robotune.debugger").warning("3D capture unavailable: %s", e)
        return img

    def closeEvent(self, ev):
        s = self.backend.latest if self.backend.connected else None
        if self._hw() and s is not None and s["state"] not in ("IDLE", "DISCONNECTED"):
            if not self._confirm(tr("close_confirm")):
                ev.ignore()
                return
        self.timer.stop()
        logging.getLogger("robotune").removeHandler(self._bridge)
        self.backend.shutdown()
        self.viewer.close()
        super().closeEvent(ev)

