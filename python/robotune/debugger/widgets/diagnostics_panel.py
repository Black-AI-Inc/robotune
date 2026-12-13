# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Diagnostics: per-motor feedback table, control loop and bus statistics, fault bits."""
from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractScrollArea, QFormLayout, QGridLayout, QGroupBox, QHeaderView, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from ..i18n import tr
from ..theme import palette
from .common import sub_label, value_label

COLS = ["q°", "dq°/s", "τ", "τff", "g(q)", "err", "mode", "T°C", "V", "age", "status"]


class DiagnosticsPanel(QWidget):
    def __init__(self, n: int = 7, parent=None):
        self.n = n
        super().__init__(parent)
        lay = QVBoxLayout(self)
        box = QGroupBox(tr("dg.motors"))
        v = QVBoxLayout(box)
        self.table = QTableWidget(n, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setVerticalHeaderLabels([f"J{i + 1}" for i in range(n)])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        # The table always shows all joint rows and every column: it grows to its contents and the page scrolls.
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self.table.setToolTip("τ / τff / g(q): N·m   err: q_ref − q in mrad   T: driver/winding °C   age: ms")
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for r in range(n):
            for c in range(len(COLS)):
                self.table.setItem(r, c, QTableWidgetItem("—"))
        v.addWidget(self.table)
        lay.addWidget(box)

        grid = QGridLayout()
        self.loop = {}
        def form(title, keys, store):
            box = QGroupBox(title)
            f = QFormLayout(box)
            f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            f.setVerticalSpacing(4)
            for k in keys:
                store[k] = value_label()
                store[k].setWordWrap(True)
                f.addRow(sub_label(k), store[k])
            return box

        loop_box = form(tr("dg.loop"), ("rate_hz", "period_max", "compute_mean", "compute_max", "overruns", "realtime",
                                        "feedback_age_max", "ticks"), self.loop)
        self.bus = {}
        bus_box = form(tr("dg.bus"), ("sends", "frames_ok", "frames_bad", "write_errors", "frames_per_joint"), self.bus)
        self.fault = {}
        fault_box = form(tr("dg.faults"), ("state", "motion", "faults_str", "fault_msg", "stiffness_ramp", "finished_msg"),
                         self.fault)
        grid.addWidget(loop_box, 0, 0)
        grid.addWidget(bus_box, 0, 1)
        grid.addWidget(fault_box, 1, 0, 1, 2)
        lay.addLayout(grid)
        lay.addStretch()

    def _cell(self, r, c, text, color=None):
        it = self.table.item(r, c)
        it.setText(text)
        if color is not None:
            it.setForeground(QColor(color))

    def update_snapshot(self, s):
        p = palette()
        now = s["stamp"]
        for i, m in enumerate(s["motors"]):
            err = (s["q_ref"][i] - s["q"][i]) * 1000
            self._cell(i, 0, f"{math.degrees(m['q']):.2f}")
            self._cell(i, 1, f"{math.degrees(m['dq']):.1f}")
            self._cell(i, 2, f"{m['tau']:+.2f}")
            self._cell(i, 3, f"{s['tau_ff'][i]:+.2f}")
            self._cell(i, 4, f"{s['gravity'][i]:+.2f}")
            self._cell(i, 5, f"{err:+.1f}", p["warn"] if abs(err) > 20 else p["text"])
            self._cell(i, 6, "FOC" if m["mode"] == 1 else "STOP", p["text"] if m["mode"] == 1 else p["subtext"])
            hot = max(m["temp_driver"], m["temp_winding"])
            self._cell(i, 7, f"{m['temp_driver']}/{m['temp_winding']}",
                       p["err"] if hot >= 80 else (p["warn"] if hot >= 60 else p["text"]))
            self._cell(i, 8, f"{m['voltage']:.0f}")
            age = (now - m["stamp"]) * 1000 if m["valid"] else float("inf")
            self._cell(i, 9, f"{age:.1f}" if m["valid"] else "—", p["warn"] if age > 20 else p["text"])
            self._cell(i, 10, m["error_str"] if m["valid"] else "no fb",
                       p["ok"] if m["valid"] and m["error"] == 0 else p["err"])
        lp = s["loop"]
        self.loop["rate_hz"].setText(f"{lp['rate_hz']:.2f}")
        self.loop["period_max"].setText(f"{lp['period_max'] * 1000:.2f} ms")
        self.loop["compute_mean"].setText(f"{lp['compute_mean'] * 1e6:.0f} µs")
        self.loop["compute_max"].setText(f"{lp['compute_max'] * 1e6:.0f} µs")
        self.loop["overruns"].setText(str(lp["overruns"]))
        self.loop["realtime"].setText("SCHED_FIFO" if lp["realtime"] else "no (rtprio)")
        self.loop["feedback_age_max"].setText(f"{lp['feedback_age_max'] * 1000:.2f} ms")
        self.loop["ticks"].setText(str(lp["ticks"]))
        b = s["bus"]
        for k in ("sends", "frames_ok", "frames_bad", "write_errors"):
            self.bus[k].setText(str(b[k]))
        self.bus["frames_bad"].setStyleSheet(f"color: {p['err'] if b['frames_bad'] else p['text']};")
        fpj = b["frames_per_joint"]
        self.bus["frames_per_joint"].setText(" ".join(str(x) for x in fpj[:4]) + "\n" + " ".join(str(x) for x in fpj[4:]))
        for k in ("state", "motion", "faults_str", "fault_msg", "finished_msg"):
            self.fault[k].setText(str(s[k]) or "—")
        self.fault["stiffness_ramp"].setText(f"{s['stiffness_ramp']:.2f}" + ("  (recovering)" if s["recovering"] else ""))
        self.table.resizeColumnsToContents()
        self.table.setMinimumSize(self.table.sizeHint())
