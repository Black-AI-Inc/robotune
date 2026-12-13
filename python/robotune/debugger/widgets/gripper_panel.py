# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Gripper panel: width / effort / speed, open, close, grasp detection, payload."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QGridLayout, QGroupBox, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSlider,
                             QVBoxLayout, QWidget)

from ..i18n import tr
from ..theme import palette
from .common import spin, sub_label, value_label


class GripperPanel(QWidget):
    move_requested = Signal(float, float, float)   # width m, effort, speed
    open_requested = Signal()
    close_requested = Signal(float)                # effort
    grasp_requested = Signal(float)                # effort
    payload_requested = Signal(float)

    def __init__(self, open_width: float, default_effort: float, max_effort: float, speed: float,
                 backend: str = "none", parent=None):
        super().__init__(parent)
        self.open_width = open_width
        lay = QVBoxLayout(self)

        st = QGroupBox(tr("gp.status"))
        g = QGridLayout(st)
        self.status = QLabel("OFFLINE")
        self.status.setObjectName("badge")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bar = QProgressBar()
        self.bar.setRange(0, int(open_width * 10000))
        self.bar.setFormat("%v")
        self.width_lab = value_label("—")
        self.width_lab.setWordWrap(True)
        self.tau_lab = value_label("—")
        self.obj_lab = value_label("—")
        g.addWidget(self.status, 0, 0, 1, 2)
        g.addWidget(sub_label(tr("gp.width")), 1, 0)
        g.addWidget(self.bar, 1, 1)
        g.addWidget(sub_label("width / q"), 2, 0)
        g.addWidget(self.width_lab, 2, 1)
        g.addWidget(sub_label("τ"), 3, 0)
        g.addWidget(self.tau_lab, 3, 1)
        g.addWidget(sub_label("object"), 4, 0)
        g.addWidget(self.obj_lab, 4, 1)
        msg_key = {"none": "gp.none", "dex1_dds": "gp.offline_dex1"}.get(backend, "gp.offline")
        self.offline = sub_label(tr(msg_key))
        self.offline.setWordWrap(True)
        g.addWidget(self.offline, 5, 0, 1, 2)
        lay.addWidget(st)

        ctl = QGroupBox(tr("gp.move"))
        g = QGridLayout(ctl)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, int(open_width * 1000))
        self.target = spin(0, open_width * 1000, open_width * 1000, 1, 1, " mm")
        self.slider.valueChanged.connect(lambda v: self.target.setValue(v))
        self.target.valueChanged.connect(lambda v: self.slider.setValue(int(v)))
        self.slider.setValue(int(open_width * 1000))
        self.effort = spin(0.05, max_effort, default_effort, 0.05, 2)
        self.speed = spin(0.1, 10, speed, 0.1, 2)
        g.addWidget(QLabel(tr("gp.target")), 0, 0)
        g.addWidget(self.slider, 0, 1)
        g.addWidget(self.target, 0, 2)
        g.addWidget(QLabel(tr("gp.effort")), 1, 0)
        g.addWidget(self.effort, 1, 2)
        g.addWidget(QLabel(tr("gp.speed")), 2, 0)
        g.addWidget(self.speed, 2, 2)
        row = QHBoxLayout()
        for key, fn in (("gp.move", lambda: self.move_requested.emit(self.target.value() / 1000, self.effort.value(),
                                                                     self.speed.value())),
                        ("gp.open", lambda: self.open_requested.emit()),
                        ("gp.close", lambda: self.close_requested.emit(self.effort.value())),
                        ("gp.grasp", lambda: self.grasp_requested.emit(self.effort.value()))):
            b = QPushButton(tr(key))
            b.clicked.connect(fn)
            b.setMinimumHeight(36)
            row.addWidget(b)
        g.addLayout(row, 3, 0, 1, 3)
        self.result = value_label("")
        self.result.setWordWrap(True)
        g.addWidget(self.result, 4, 0, 1, 3)
        lay.addWidget(ctl)

        pl = QGroupBox(tr("pp.payload"))
        h = QHBoxLayout(pl)
        self.mass = spin(0, 2, 0, 0.01, 3, " kg")
        b = QPushButton(tr("gp.set_payload"))
        b.clicked.connect(lambda: self.payload_requested.emit(self.mass.value()))
        h.addWidget(QLabel(tr("gp.payload")))
        h.addWidget(self.mass)
        h.addWidget(b)
        h.addStretch()
        lay.addWidget(pl)
        lay.addStretch()

    def set_result(self, text: str):
        self.result.setText(text)

    def update_snapshot(self, s):
        g = s["gripper"]
        p = palette()
        col = {"GRASPED": p["ok"], "REACHED": p["accent"], "MOVING": p["warn"], "MISSED": p["err"],
               "IDLE": p["subtext"], "OFFLINE": p["subtext"]}.get(g["status"], p["subtext"])
        self.status.setText(g["status"])
        self.status.setStyleSheet(f"background: {col};")
        self.offline.setVisible(not g["online"])
        self.bar.setValue(int(max(0.0, g["width"]) * 10000))
        self.bar.setFormat(f"{g['width'] * 1000:.1f} mm")
        self.width_lab.setText(f"{g['width'] * 1000:6.2f} mm   q {g['q']:+.3f} rad   dq {g['dq']:+.2f}")
        self.tau_lab.setText(f"{g['tau']:+.3f} N·m   (limit {g['effort']:.2f})")
        self.obj_lab.setText(f"{g['object_width'] * 1000:.1f} mm" if g["object_width"] >= 0 else "—")
