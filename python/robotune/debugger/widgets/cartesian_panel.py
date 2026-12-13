# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Cartesian panel: measured TCP, target pose (MoveL / MovePose), step and continuous jogging."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                             QRadioButton, QVBoxLayout, QWidget)

from ...transforms import make_pose, matrix_to_quat, matrix_to_rpy
from ..i18n import tr
from .common import spin, sub_label, value_label

AXES = ["X", "Y", "Z", "Rx", "Ry", "Rz"]


class CartesianPanel(QWidget):
    movel_requested = Signal(object, float, float)      # 4x4, duration, speed
    movepose_requested = Signal(object, float, float)
    step_requested = Signal(object, str)                # [dx,dy,dz,drx,dry,drz] (m, rad), frame
    velocity_requested = Signal(object, str)            # twist (m/s, rad/s), frame
    target_changed = Signal(object)                     # 4x4 for the 3D marker
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tcp = np.eye(4)
        lay = QVBoxLayout(self)

        cur = QGroupBox(tr("cp.current"))
        g = QGridLayout(cur)
        self.cur = []
        for i, a in enumerate(AXES):
            r, col = (i // 3) * 2, i % 3
            g.addWidget(sub_label(a + (" mm" if i < 3 else " °")), r, col)
            v = value_label("—", 70)
            g.addWidget(v, r + 1, col)
            self.cur.append(v)
        self.quat = value_label("q = —")
        self.quat.setWordWrap(True)
        g.addWidget(self.quat, 4, 0, 1, 3)
        lay.addWidget(cur)

        tgt = QGroupBox(tr("cp.target"))
        g = QGridLayout(tgt)
        self.tgt = []
        for i, a in enumerate(AXES):
            r, col = (i // 3) * 2, i % 3
            g.addWidget(sub_label(a), r, col)
            s = spin(-1000, 1000, 0, 1.0, 2, " mm") if i < 3 else spin(-180, 180, 0, 1.0, 2, "°")
            s.valueChanged.connect(self._emit_target)
            g.addWidget(s, r + 1, col)
            self.tgt.append(s)
        row = QHBoxLayout()
        row2 = QHBoxLayout()
        b_read = QPushButton(tr("cp.read"))
        b_read.clicked.connect(self.read_current)
        self.duration = spin(0, 60, 0, 0.5, 1, " s", 80)
        self.speed = spin(0.05, 1.0, 0.5, 0.05, 2, "", 70)
        b_l = QPushButton(tr("cp.movel"))
        b_l.setObjectName("primary")
        b_l.clicked.connect(lambda: self.movel_requested.emit(self.target(), self.duration.value(), self.speed.value()))
        b_p = QPushButton(tr("cp.movep"))
        b_p.clicked.connect(lambda: self.movepose_requested.emit(self.target(), self.duration.value(),
                                                                 self.speed.value()))
        b_stop = QPushButton(tr("jp.cancel"))
        b_stop.clicked.connect(lambda: self.cancel_requested.emit())
        row.addWidget(b_read)
        row.addWidget(QLabel(tr("jp.duration")))
        row.addWidget(self.duration)
        row.addWidget(QLabel(tr("jp.speed")))
        row.addWidget(self.speed)
        row.addStretch()
        for b in (b_l, b_p, b_stop):
            row2.addWidget(b)
        row2.addStretch()
        g.addLayout(row, 4, 0, 1, 3)
        g.addLayout(row2, 5, 0, 1, 3)
        lay.addWidget(tgt)

        jog = QGroupBox(tr("cp.jog"))
        v = QVBoxLayout(jog)
        top = QHBoxLayout()
        self.r_step = QRadioButton(tr("cp.step"))
        self.r_cont = QRadioButton(tr("cp.cont"))
        self.r_step.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.r_step)
        grp.addButton(self.r_cont)
        self.frame = QComboBox()
        self.frame.addItem(tr("cp.base"), "base")
        self.frame.addItem(tr("cp.tool"), "tool")
        top.addWidget(self.r_step)
        top.addWidget(self.r_cont)
        top.addStretch()
        top.addWidget(QLabel(tr("cp.frame")))
        top.addWidget(self.frame)
        v.addLayout(top)
        prm = QGridLayout()
        self.step_lin = spin(0.1, 100, 5, 1, 1)
        self.step_ang = spin(0.1, 90, 5, 1, 1)
        self.vel_lin = spin(1, 100, 20, 5, 0)
        self.vel_ang = spin(1, 60, 10, 5, 0)
        for i, (k, w) in enumerate((("cp.step_lin", self.step_lin), ("cp.step_ang", self.step_ang),
                                    ("cp.vel_lin", self.vel_lin), ("cp.vel_ang", self.vel_ang))):
            prm.addWidget(QLabel(tr(k)), i // 2, (i % 2) * 2)
            prm.addWidget(w, i // 2, (i % 2) * 2 + 1)
        prm.setColumnStretch(4, 1)
        v.addLayout(prm)
        grid = QGridLayout()
        for i, a in enumerate(AXES):
            for j, sgn in enumerate((-1, +1)):
                b = QPushButton(f"{a}{'−' if sgn < 0 else '+'}")
                b.setMinimumHeight(34)
                b.pressed.connect(lambda k=i, s=sgn: self._jog_press(k, s))
                b.released.connect(self._jog_release)
                grid.addWidget(b, i % 3, (i // 3) * 2 + j)
        v.addLayout(grid)
        lay.addWidget(jog)
        lay.addStretch()

        self._jog = None
        self._jog_timer = QTimer(self)
        self._jog_timer.setInterval(50)
        self._jog_timer.timeout.connect(self._jog_tick)

    # ------------------------------------------------------------------
    def target(self) -> np.ndarray:
        v = [s.value() for s in self.tgt]
        return make_pose(np.array(v[:3]) / 1000.0, np.radians(v[3:]))

    def _emit_target(self):
        self.target_changed.emit(self.target())

    def read_current(self):
        xyz = self._tcp[:3, 3] * 1000
        rpy = np.degrees(matrix_to_rpy(self._tcp[:3, :3]))
        for s, val in zip(self.tgt, list(xyz) + list(rpy)):
            s.blockSignals(True)
            s.setValue(float(val))
            s.blockSignals(False)
        self._emit_target()

    def _twist(self, k, sgn):
        t = np.zeros(6)
        t[k] = sgn * (self.vel_lin.value() / 1000.0 if k < 3 else math.radians(self.vel_ang.value()))
        return t

    def _jog_press(self, k, sgn):
        if self.r_step.isChecked():
            d = np.zeros(6)
            d[k] = sgn * (self.step_lin.value() / 1000.0 if k < 3 else math.radians(self.step_ang.value()))
            self.step_requested.emit(d, self.frame.currentData())
        else:
            self._jog = (k, sgn)
            self._jog_tick()
            self._jog_timer.start()

    def _jog_tick(self):
        if self._jog is not None:
            self.velocity_requested.emit(self._twist(*self._jog), self.frame.currentData())

    def _jog_release(self):
        if self._jog is not None:
            self._jog = None
            self._jog_timer.stop()
            self.velocity_requested.emit(np.zeros(6), self.frame.currentData())

    def update_snapshot(self, s):
        self._tcp = np.asarray(s["tcp"])
        xyz = self._tcp[:3, 3] * 1000
        rpy = np.degrees(matrix_to_rpy(self._tcp[:3, :3]))
        for lab, val in zip(self.cur, list(xyz) + list(rpy)):
            lab.setText(f"{val:8.2f}")
        q = matrix_to_quat(self._tcp[:3, :3])
        self.quat.setText(f"quat xyzw = [{q[0]:+.4f} {q[1]:+.4f} {q[2]:+.4f} {q[3]:+.4f}]")
