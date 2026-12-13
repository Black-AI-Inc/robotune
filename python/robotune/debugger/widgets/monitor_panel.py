# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Live plots (pyqtgraph) fed by the 100 Hz sampler ring buffer."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..i18n import tr
from ..theme import JOINT_COLORS, ThemeManager, palette
from .common import spin

SIGNALS = ["sig.pos", "sig.err", "sig.vel", "sig.tau", "sig.tff", "sig.tcp", "sig.grip"]


class MonitorPanel(QWidget):
    def __init__(self, buffer, parent=None):
        super().__init__(parent)
        self.buffer = buffer
        self.paused = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.sig = QComboBox()
        for k in SIGNALS:
            self.sig.addItem(tr(k), k)
        self.sig.currentIndexChanged.connect(self._rebuild)
        row.addWidget(QLabel(tr("mon.signal")))
        row.addWidget(self.sig)
        row2 = QHBoxLayout()
        self.cbs = []
        for i in range(buffer.joints):
            cb = QCheckBox(f"J{i + 1}")
            cb.setChecked(True)
            cb.setStyleSheet(f"color: {JOINT_COLORS[i]};")
            cb.toggled.connect(self._rebuild)
            row2.addWidget(cb)
            self.cbs.append(cb)
        row2.addStretch()
        row.addStretch()
        self.win = spin(1, 60, 10, 1, 0, " s")
        row.addWidget(QLabel(tr("mon.window")))
        row.addWidget(self.win)
        self.b_pause = QPushButton(tr("mon.pause"))
        self.b_pause.clicked.connect(self._toggle)
        b_clear = QPushButton(tr("mon.clear"))
        b_clear.clicked.connect(self.buffer.clear)
        b_exp = QPushButton(tr("mon.export"))
        b_exp.clicked.connect(self._export)
        for b in (self.b_pause, b_clear, b_exp):
            row.addWidget(b)
        lay.addLayout(row)
        lay.addLayout(row2)
        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.addLegend(offset=(10, 5), colCount=self.buffer.joints)
        self.plot.setClipToView(True)
        self.plot.setDownsampling(auto=True, mode="peak")  # keeps repaints cheap with 10+ curves
        lay.addWidget(self.plot, 1)
        self.curves = []
        self._rebuild()
        self.apply_theme()
        ThemeManager.instance().theme_changed.connect(lambda _: self.apply_theme())
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(50)

    def apply_theme(self):
        p = palette()
        self.plot.setBackground(p["plot_bg"])
        for ax in ("left", "bottom"):
            self.plot.getAxis(ax).setPen(p["plot_fg"])
            self.plot.getAxis(ax).setTextPen(p["plot_fg"])

    def _rebuild(self):
        self.plot.clear()
        self.curves = []
        key = self.sig.currentData()
        self.plot.setLabel("bottom", "t", "s")
        if key == "sig.tcp":
            for i, (n, c) in enumerate((("x", "#f05252"), ("y", "#3ecf8e"), ("z", "#4f8cff"))):
                self.curves.append((i, self.plot.plot(pen=pg.mkPen(c, width=2), name=n), None))
            return
        if key == "sig.grip":
            self.curves.append((0, self.plot.plot(pen=pg.mkPen("#f5a524", width=2), name="width mm"), None))
            self.curves.append((1, self.plot.plot(pen=pg.mkPen("#b07cff", width=2), name="τ ×100"), None))
            return
        for i in range(self.buffer.joints):
            if not self.cbs[i].isChecked():
                continue
            main = self.plot.plot(pen=pg.mkPen(JOINT_COLORS[i], width=2), name=f"J{i + 1}")
            ref = None
            if key == "sig.pos":
                ref = self.plot.plot(pen=pg.mkPen(JOINT_COLORS[i], width=1, style=pg.QtCore.Qt.PenStyle.DashLine))
            if key == "sig.tau":
                ref = self.plot.plot(pen=pg.mkPen(JOINT_COLORS[i], width=1, style=pg.QtCore.Qt.PenStyle.DotLine))
            self.curves.append((i, main, ref))

    def _toggle(self):
        self.paused = not self.paused
        self.b_pause.setText(tr("mon.resume") if self.paused else tr("mon.pause"))

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, tr("mon.export"), "robotune_monitor.csv", "CSV (*.csv)")
        if path:
            self.buffer.export_csv(path)

    def refresh(self):
        if self.paused or not self.isVisible():
            return
        d = self.buffer.window(self.win.value())
        if d is None or len(d["t"]) < 2:
            return
        t = d["t"]
        key = self.sig.currentData()
        for i, main, ref in self.curves:
            if key == "sig.pos":
                main.setData(t, np.degrees(d["q"][:, i]))
                ref.setData(t, np.degrees(d["q_ref"][:, i]))
            elif key == "sig.err":
                main.setData(t, 1000 * (d["q_ref"][:, i] - d["q"][:, i]))
            elif key == "sig.vel":
                main.setData(t, np.degrees(d["dq"][:, i]))
            elif key == "sig.tau":
                main.setData(t, d["tau"][:, i])
                ref.setData(t, d["tau_ff"][:, i])
            elif key == "sig.tff":
                main.setData(t, d["tau_ff"][:, i])
            elif key == "sig.tcp":
                main.setData(t, 1000 * d["tcp"][:, i])
            elif key == "sig.grip":
                main.setData(t, d["grip"][:, 0] * 1000 if i == 0 else d["grip"][:, 1] * 100)
