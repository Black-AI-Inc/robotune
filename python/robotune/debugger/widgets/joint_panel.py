# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Joint panel: per-joint slider + spin box (deg), feedback, MoveJ / live JointCtrl, presets."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QSlider,
                             QVBoxLayout, QWidget)

from ..i18n import tr
from ..theme import JOINT_COLORS
from .common import spin, sub_label, value_label

SCALE = 10  # slider ticks per degree


class JointPanel(QWidget):
    movej_requested = Signal(object, float, float)   # q, duration, speed
    stream_requested = Signal(object)                # q (live JointCtrl)
    target_edited = Signal(object)                   # q (for the 3D ghost)
    cancel_requested = Signal()

    def __init__(self, lower, upper, rest_q, parent=None):
        super().__init__(parent)
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        self.rest_q = np.asarray(rest_q)
        self.n = len(self.lower)
        self._q = np.zeros(self.n)
        self._block = False
        self._dirty = False
        self._flush = QTimer(self)
        self._flush.setInterval(33)  # live JointCtrl at <= 30 Hz, always ends on the last slider value
        self._flush.timeout.connect(self._flush_stream)
        self._flush.start()
        lay = QVBoxLayout(self)
        box = QGroupBox(tr("jp.target"))
        grid = QGridLayout(box)
        grid.addWidget(sub_label(""), 0, 0)
        grid.addWidget(sub_label(tr("jp.target") + " °"), 0, 2)
        grid.addWidget(sub_label(tr("jp.feedback") + " °"), 0, 3)
        grid.addWidget(sub_label("ref °"), 0, 4)
        self.sliders, self.spins, self.fb, self.ref = [], [], [], []
        for i in range(self.n):
            name = QLabel(f"J{i + 1}")
            name.setStyleSheet(f"color: {JOINT_COLORS[i]}; font-weight: 700;")
            lo, hi = math.degrees(self.lower[i]), math.degrees(self.upper[i])
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(int(lo * SCALE), int(hi * SCALE))
            sl.setToolTip(f"[{lo:.1f}°, {hi:.1f}°]")
            sp = spin(lo, hi, 0.0, 0.5, 2, "°")
            sl.valueChanged.connect(lambda v, k=i: self._slider(k, v))
            sp.valueChanged.connect(lambda v, k=i: self._spin(k, v))
            f, r = value_label("—", 56), value_label("—", 56)
            grid.addWidget(name, i + 1, 0)
            grid.addWidget(sl, i + 1, 1)
            grid.addWidget(sp, i + 1, 2)
            grid.addWidget(f, i + 1, 3)
            grid.addWidget(r, i + 1, 4)
            self.sliders.append(sl)
            self.spins.append(sp)
            self.fb.append(f)
            self.ref.append(r)
        grid.setColumnStretch(1, 1)
        lay.addWidget(box)

        self.live = QCheckBox(tr("jp.live"))
        ctl = QGroupBox("MoveJ")
        h = QHBoxLayout(ctl)
        self.duration = spin(0, 60, 0, 0.5, 1, " s")
        self.duration.setToolTip("0 = as fast as the limits allow")
        self.speed = spin(0.05, 1.0, 0.5, 0.05, 2)
        self.btn_movej = QPushButton(tr("jp.movej"))
        self.btn_movej.setObjectName("primary")
        self.btn_movej.clicked.connect(lambda: self.movej_requested.emit(self.target(), self.duration.value(),
                                                                         self.speed.value()))
        self.btn_cancel = QPushButton(tr("jp.cancel"))
        self.btn_cancel.clicked.connect(lambda: self.cancel_requested.emit())
        h.addWidget(QLabel(tr("jp.duration")))
        h.addWidget(self.duration)
        h.addWidget(QLabel(tr("jp.speed")))
        h.addWidget(self.speed)
        h.addStretch()
        h.addWidget(self.btn_movej)
        h.addWidget(self.btn_cancel)
        lay.addWidget(ctl)
        row0 = QHBoxLayout()
        row0.addWidget(self.live)
        row0.addStretch()
        lay.addLayout(row0)

        row = QHBoxLayout()
        b_sync = QPushButton(tr("jp.sync"))
        b_sync.clicked.connect(self.sync_from_feedback)
        b_rest = QPushButton(tr("jp.rest"))
        b_rest.clicked.connect(lambda: self.set_target(self.rest_q, emit=True))
        b_fold = QPushButton(tr("jp.fold"))
        b_fold.clicked.connect(lambda: self.set_target(np.clip(np.zeros(self.n), self.lower, self.upper), emit=True))
        for b in (b_sync, b_rest, b_fold):
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        lay.addStretch()

    # ------------------------------------------------------------------
    def target(self) -> np.ndarray:
        return np.radians([s.value() for s in self.spins])

    def set_target(self, q, emit=False):
        self._block = True
        for i, v in enumerate(np.degrees(np.asarray(q))):
            self.spins[i].setValue(float(v))
            self.sliders[i].setValue(int(round(v * SCALE)))
        self._block = False
        if emit:
            self._changed()

    def sync_from_feedback(self):
        self.set_target(self._q, emit=True)

    def _slider(self, i, v):
        if self._block:
            return
        self._block = True
        self.spins[i].setValue(v / SCALE)
        self._block = False
        self._changed()

    def _spin(self, i, v):
        if self._block:
            return
        self._block = True
        self.sliders[i].setValue(int(round(v * SCALE)))
        self._block = False
        self._changed()

    def _changed(self):
        self.target_edited.emit(self.target())
        self._dirty = True

    def _flush_stream(self):
        if self._dirty and self.live.isChecked():
            self.stream_requested.emit(self.target())
        self._dirty = False

    def update_snapshot(self, s):
        self._q = np.asarray(s["q"])
        for i in range(self.n):
            self.fb[i].setText(f"{math.degrees(s['q'][i]):7.2f}")
            self.ref[i].setText(f"{math.degrees(s['q_ref'][i]):7.2f}")
