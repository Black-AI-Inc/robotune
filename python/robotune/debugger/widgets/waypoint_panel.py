# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Waypoint table: capture poses, reorder, run (MoveJ / MoveL per row) with loops, save/load JSON."""
from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
                               QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..i18n import tr
from .common import spin



class WaypointPanel(QWidget):
    run_requested = Signal(object, int)   # [(type, q(dof), duration)], loops
    goto_requested = Signal(object)     # q
    stop_requested = Signal()

    def __init__(self, n: int = 7, parent=None):
        self.n = n
        self.dur_col = 2 + n
        super().__init__(parent)
        self._q = np.zeros(n)
        lay = QVBoxLayout(self)
        self.table = QTableWidget(0, n + 3)
        self.table.setHorizontalHeaderLabels(["#", tr("wp.type")] + [f"J{j + 1}" for j in range(n)] + [tr("wp.dur")])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(180)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        lay.addWidget(self.table, 1)
        for keys in ((("wp.add_j", lambda: self.add(self._q, "MoveJ")), ("wp.add_l", lambda: self.add(self._q, "MoveL"))),
                     (("wp.del", self._delete), ("wp.up", lambda: self._move(-1)), ("wp.down", lambda: self._move(1)),
                      ("wp.clear", lambda: self.table.setRowCount(0)))):
            r1 = QHBoxLayout()
            for key, fn in keys:
                b = QPushButton(tr(key))
                b.clicked.connect(fn)
                r1.addWidget(b)
            r1.addStretch()
            lay.addLayout(r1)
        r2 = QHBoxLayout()
        self.loops = QSpinBox()
        self.loops.setRange(1, 1000)
        b_run = QPushButton(tr("wp.run"))
        b_run.setObjectName("primary")
        b_run.clicked.connect(lambda: self.run_requested.emit(self.waypoints(), self.loops.value()))
        b_stop = QPushButton(tr("wp.stop"))
        b_stop.clicked.connect(lambda: self.stop_requested.emit())
        b_goto = QPushButton(tr("wp.goto"))
        b_goto.clicked.connect(self._goto)
        b_save = QPushButton(tr("wp.save"))
        b_save.clicked.connect(self._save)
        b_load = QPushButton(tr("wp.load"))
        b_load.clicked.connect(self._load)
        r2.addWidget(QLabel(tr("wp.loops")))
        r2.addWidget(self.loops)
        r2.addWidget(b_run)
        r2.addWidget(b_stop)
        r2.addWidget(b_goto)
        r2.addStretch()
        lay.addLayout(r2)
        r3 = QHBoxLayout()
        r3.addWidget(b_save)
        r3.addWidget(b_load)
        r3.addStretch()
        lay.addLayout(r3)

    def add(self, q, kind="MoveJ", duration=0.0):
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(str(r + 1)))
        combo = QComboBox()
        combo.addItems(["MoveJ", "MoveL"])
        combo.setCurrentText(kind)
        self.table.setCellWidget(r, 1, combo)
        for j, v in enumerate(np.degrees(np.asarray(q))):
            self.table.setItem(r, 2 + j, QTableWidgetItem(f"{v:.2f}"))
        d = spin(0, 60, duration, 0.5, 1)
        self.table.setCellWidget(r, self.dur_col, d)
        self._renumber()

    def waypoints(self):
        out = []
        for r in range(self.table.rowCount()):
            q = np.radians([float(self.table.item(r, 2 + j).text()) for j in range(self.n)])
            out.append((self.table.cellWidget(r, 1).currentText(), q, self.table.cellWidget(r, self.dur_col).value()))
        return out

    def _renumber(self):
        for r in range(self.table.rowCount()):
            self.table.setItem(r, 0, QTableWidgetItem(str(r + 1)))

    def _delete(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)
        self._renumber()

    def _move(self, d):
        r = self.table.currentRow()
        if r < 0 or not 0 <= r + d < self.table.rowCount():
            return
        wps = self.waypoints()
        wps[r], wps[r + d] = wps[r + d], wps[r]
        self.table.setRowCount(0)
        for k, q, dur in wps:
            self.add(q, k, dur)
        self.table.selectRow(r + d)

    def _goto(self):
        r = self.table.currentRow()
        if r >= 0:
            self.goto_requested.emit(self.waypoints()[r][1])

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, tr("wp.save"), "waypoints.json", "JSON (*.json)")
        if path:
            data = [{"type": k, "q": list(map(float, q)), "duration": d} for k, q, d in self.waypoints()]
            with open(path, "w") as f:
                json.dump({"format": "robotune.waypoints/1", "waypoints": data}, f, indent=1)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("wp.load"), "", "JSON (*.json)")
        if path:
            with open(path) as f:
                data = json.load(f)
            if any(len(w["q"]) != self.n for w in data["waypoints"]):
                QMessageBox.warning(self, tr("wp.load"), f"the file is for a different arm (not {self.n} joints)")
                return
            self.table.setRowCount(0)
            for w in data["waypoints"]:
                self.add(w["q"], w.get("type", "MoveJ"), w.get("duration", 0.0))

    def update_snapshot(self, s):
        self._q = np.asarray(s["q_ref"])

