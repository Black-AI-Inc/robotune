# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Teach panel: zero-torque mode, recording list, playback, TCP pivot calibration."""
from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QListWidget, QPushButton,
                             QVBoxLayout, QWidget)

from ...calibration import pivot_calibration
from ...types import TeachRecording
from ..i18n import tr
from .common import spin, sub_label, value_label


class TeachPanel(QWidget):
    teach_toggled = Signal(bool)
    record_toggled = Signal(bool)
    play_requested = Signal(object, float, bool)   # recording, speed, with gripper
    stop_requested = Signal()
    path_changed = Signal(object)                  # TCP points (N x 3) or None
    tcp_apply_requested = Signal(object)           # xyz in the flange frame

    def __init__(self, model_getter, parent=None):
        super().__init__(parent)
        self._model = model_getter
        self._recs = []
        self._snap = None
        self._samples = []
        lay = QVBoxLayout(self)

        box = QGroupBox(tr("tp.mode"))
        h = QHBoxLayout(box)
        self.btn_teach = QPushButton(tr("tp.enter"))
        self.btn_teach.setCheckable(True)
        self.btn_teach.setMinimumHeight(40)
        self.btn_teach.toggled.connect(self._teach)
        self.btn_rec = QPushButton(tr("tp.rec"))
        self.btn_rec.setCheckable(True)
        self.btn_rec.setMinimumHeight(40)
        self.btn_rec.toggled.connect(self._rec)
        self.rec_info = value_label("—", 110)
        h.addWidget(self.btn_teach)
        h.addWidget(self.btn_rec)
        h.addWidget(self.rec_info)
        lay.addWidget(box)

        box = QGroupBox(tr("tp.recordings"))
        v = QVBoxLayout(box)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._selected)
        v.addWidget(self.list, 1)
        h = QHBoxLayout()
        self.speed = spin(0.1, 2.0, 1.0, 0.1, 2, "×")
        self.with_gripper = QCheckBox(tr("tp.with_gripper"))
        self.with_gripper.setChecked(True)
        b_play = QPushButton(tr("tp.play"))
        b_play.setObjectName("primary")
        b_play.clicked.connect(self._play)
        b_stop = QPushButton(tr("wp.stop"))
        b_stop.clicked.connect(lambda: self.stop_requested.emit())
        b_save = QPushButton(tr("wp.save"))
        b_save.clicked.connect(self._save)
        b_load = QPushButton(tr("wp.load"))
        b_load.clicked.connect(self._load)
        b_del = QPushButton(tr("wp.del"))
        b_del.clicked.connect(self._delete)
        h.addWidget(QLabel(tr("tp.speed")))
        h.addWidget(self.speed)
        h.addWidget(self.with_gripper)
        h.addWidget(b_play)
        h.addWidget(b_stop)
        h.addStretch()
        v.addLayout(h)
        h = QHBoxLayout()
        for b in (b_save, b_load, b_del):
            h.addWidget(b)
        h.addStretch()
        v.addLayout(h)
        lay.addWidget(box, 1)

        box = QGroupBox(tr("tp.tcp_calib"))
        v = QVBoxLayout(box)
        hint = sub_label(tr("tp.calib_hint"))
        hint.setWordWrap(True)
        v.addWidget(hint)
        h = QHBoxLayout()
        b_cap = QPushButton(tr("tp.capture"))
        b_cap.clicked.connect(self._capture)
        b_clr = QPushButton(tr("wp.clear"))
        b_clr.clicked.connect(self._clear_samples)
        b_cmp = QPushButton(tr("tp.compute"))
        b_cmp.clicked.connect(self._compute)
        self.b_apply = QPushButton(tr("tp.apply"))
        self.b_apply.setEnabled(False)
        self.b_apply.clicked.connect(lambda: self.tcp_apply_requested.emit(self._tcp_result))
        self.n_samples = value_label("0")
        for w in (b_cap, b_clr, self.n_samples):
            h.addWidget(w)
        h.addStretch()
        v.addLayout(h)
        h = QHBoxLayout()
        for w in (b_cmp, self.b_apply):
            h.addWidget(w)
        h.addStretch()
        v.addLayout(h)
        self.calib_result = value_label("")
        self.calib_result.setWordWrap(True)
        v.addWidget(self.calib_result)
        lay.addWidget(box)
        self._tcp_result = None

    # ------------------------------------------------------------------ teach / record
    def _teach(self, on):
        self.btn_teach.setText(tr("tp.exit") if on else tr("tp.enter"))
        self.teach_toggled.emit(on)

    def _rec(self, on):
        self.btn_rec.setText(tr("tp.stop_rec") if on else tr("tp.rec"))
        self.record_toggled.emit(on)

    def add_recording(self, rec: TeachRecording, name: str = ""):
        name = name or time.strftime("rec-%H%M%S")
        self._recs.append((name, rec))
        self.list.addItem(f"{name}   {len(rec)} samples   {rec.duration:.1f} s")
        self.list.setCurrentRow(self.list.count() - 1)

    def _current(self):
        r = self.list.currentRow()
        return self._recs[r][1] if 0 <= r < len(self._recs) else None

    def _selected(self, _row):
        rec = self._current()
        if rec is None:
            self.path_changed.emit(None)
            return
        m = self._model()
        if m is not None and len(rec):
            pts = np.array([np.asarray(m.fk(q))[:3, 3] for q in rec.q[::2]])
            self.path_changed.emit(pts)

    def _play(self):
        rec = self._current()
        if rec is not None:
            self.play_requested.emit(rec, self.speed.value(), self.with_gripper.isChecked())

    def _save(self):
        rec = self._current()
        if rec is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("wp.save"), self._recs[self.list.currentRow()][0] + ".json",
                                              "JSON (*.json)")
        if path:
            rec.save(path)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("wp.load"), "", "JSON (*.json)")
        if path:
            self.add_recording(TeachRecording.load(path), path.rsplit("/", 1)[-1].removesuffix(".json"))

    def _delete(self):
        r = self.list.currentRow()
        if 0 <= r < len(self._recs):
            self._recs.pop(r)
            self.list.takeItem(r)

    # ------------------------------------------------------------------ TCP calibration
    def _capture(self):
        m = self._model()
        if self._snap is None or m is None:
            return
        self._samples.append(np.asarray(m.flange_pose(np.asarray(self._snap["q"]))))
        self.n_samples.setText(str(len(self._samples)))

    def _clear_samples(self):
        self._samples.clear()
        self.n_samples.setText("0")
        self.calib_result.setText("")
        self.b_apply.setEnabled(False)

    def _compute(self):
        try:
            tcp, point, rms = pivot_calibration(self._samples)
        except ValueError as e:
            self.calib_result.setText(str(e))
            return
        self._tcp_result = tcp
        self.b_apply.setEnabled(True)
        self.calib_result.setText(f"TCP (flange) = [{tcp[0]:+.5f}, {tcp[1]:+.5f}, {tcp[2]:+.5f}] m   "
                                  f"point = {np.round(point, 4).tolist()}   rms = {rms * 1000:.2f} mm\n"
                                  f"config:  tcp: {{xyz: [{tcp[0]:.5f}, {tcp[1]:.5f}, {tcp[2]:.5f}], rpy: [0, 0, 0]}}")

    # ------------------------------------------------------------------
    def update_snapshot(self, s):
        self._snap = s
        teach = s["state"] == "TEACH"
        if self.btn_teach.isChecked() != teach and s["state"] not in ("ENABLED", "MOVING"):
            self.btn_teach.blockSignals(True)
            self.btn_teach.setChecked(teach)
            self.btn_teach.setText(tr("tp.exit") if teach else tr("tp.enter"))
            self.btn_teach.blockSignals(False)
        if s["recording"]:
            self.rec_info.setText(f"● {s['recorded']} samples")
        elif not self.btn_rec.isChecked():
            self.rec_info.setText("—")
