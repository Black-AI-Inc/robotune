# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Parameters: joint gains, feed-forward ratios, speed-limit scale, TCP, payload, CSV logging, and the parameter
history shared with robotune-mcp / robotune.tuning (save a revision, roll back)."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QListWidget,
                               QListWidgetItem, QPushButton, QVBoxLayout, QWidget)
from PySide6.QtCore import Qt

from ..i18n import tr
from .common import spin, sub_label


class ParamsPanel(QWidget):
    gains_requested = Signal(object, object)          # kp(dof), kd(dof)
    ff_requested = Signal(float, float, float)
    limits_requested = Signal(float)                  # scale of the configured limits
    tcp_requested = Signal(object, object)            # xyz, rpy (rad)
    payload_requested = Signal(float, object)         # mass, com
    log_start_requested = Signal(str)
    log_stop_requested = Signal()
    save_revision_requested = Signal(str)             # note
    rollback_requested = Signal(int)                  # revision id
    history_refresh_requested = Signal()

    def __init__(self, cfg: dict, n: int = 7, parent=None):
        self.n = n
        super().__init__(parent)
        self.cfg = cfg
        c = cfg["control"]
        lay = QVBoxLayout(self)

        box = QGroupBox(tr("pp.gains"))
        g = QGridLayout(box)
        self.kp, self.kd = [], []
        for col, head in enumerate(("", "kp N·m/rad", "kd N·m·s/rad")):
            if head:
                g.addWidget(sub_label(head), 0, col)
        for i in range(self.n):
            g.addWidget(sub_label(f"J{i + 1}"), i + 1, 0)
            kp = spin(0, 400, float(np.broadcast_to(c["kp"], (self.n,))[i]), 10, 0)
            kd = spin(0, 10, float(np.broadcast_to(c["kd"], (self.n,))[i]), 0.1, 2)
            g.addWidget(kp, i + 1, 1)
            g.addWidget(kd, i + 1, 2)
            self.kp.append(kp)
            self.kd.append(kd)
        g.setColumnStretch(3, 1)
        row = QHBoxLayout()
        b = QPushButton(tr("pp.apply"))
        b.setObjectName("primary")
        b.clicked.connect(lambda: self.gains_requested.emit(np.array([s.value() for s in self.kp]),
                                                            np.array([s.value() for s in self.kd])))
        d = QPushButton(tr("pp.defaults"))
        d.clicked.connect(self._defaults)
        row.addStretch()
        row.addWidget(d)
        row.addWidget(b)
        g.addLayout(row, self.n + 1, 0, 1, 4)
        lay.addWidget(box)

        box = QGroupBox(tr("pp.ff"))
        h = QHBoxLayout(box)
        self.ff_g = spin(0, 1.5, float(c["gravity_ratio"]), 0.05, 2)
        self.ff_i = spin(0, 1.5, float(c["inertia_ff_ratio"]), 0.05, 2)
        self.ff_f = spin(0, 1.5, float(c["friction_ff_ratio"]), 0.05, 2)
        for k, w in (("pp.gravity", self.ff_g), ("pp.inertia", self.ff_i), ("pp.friction", self.ff_f)):
            h.addWidget(QLabel(tr(k)))
            h.addWidget(w)
        b = QPushButton(tr("pp.apply"))
        b.clicked.connect(lambda: self.ff_requested.emit(self.ff_g.value(), self.ff_i.value(), self.ff_f.value()))
        h.addStretch()
        h.addWidget(b)
        lay.addWidget(box)

        box = QGroupBox(tr("pp.limits"))
        vv = QVBoxLayout(box)
        lv = cfg["limits"]["joint_vel"]
        info = sub_label(f"joint_vel {lv} rad/s, cart {cfg['limits']['cart_lin_vel']} m/s")
        info.setWordWrap(True)
        vv.addWidget(info)
        h = QHBoxLayout()
        self.lim = spin(0.05, 1.5, 1.0, 0.05, 2, " ×")
        h.addWidget(self.lim)
        b = QPushButton(tr("pp.apply"))
        b.clicked.connect(lambda: self.limits_requested.emit(self.lim.value()))
        h.addWidget(b)
        h.addStretch()
        vv.addLayout(h)
        lay.addWidget(box)

        box = QGroupBox(tr("pp.tcp"))
        h = QGridLayout(box)
        t = cfg["tcp"]
        self.tcp = [spin(-500, 500, float(v) * 1000, 1, 2, " mm") for v in t["xyz"]] + \
                   [spin(-180, 180, float(np.degrees(v)), 1, 2, "°") for v in t["rpy"]]
        for i, (lab, w) in enumerate(zip(("x", "y", "z", "roll", "pitch", "yaw"), self.tcp)):
            h.addWidget(sub_label(lab), (i // 3) * 2, i % 3)
            h.addWidget(w, (i // 3) * 2 + 1, i % 3)
        b = QPushButton(tr("pp.apply"))
        b.clicked.connect(lambda: self.tcp_requested.emit(np.array([s.value() for s in self.tcp[:3]]) / 1000,
                                                          np.radians([s.value() for s in self.tcp[3:]])))
        h.addWidget(b, 4, 2)
        lay.addWidget(box)

        box = QGroupBox(tr("pp.payload"))
        h = QGridLayout(box)
        self.mass = spin(0, 2, float(cfg["payload"]["mass"]), 0.01, 3, " kg")
        self.com = [spin(-300, 300, float(v) * 1000, 1, 1, " mm") for v in cfg["payload"]["com_tcp"]]
        h.addWidget(sub_label("mass"), 0, 0)
        h.addWidget(self.mass, 1, 0)
        for i, (lab, w) in enumerate(zip(("com x", "com y", "com z"), self.com)):
            h.addWidget(sub_label(lab), 2, i)
            h.addWidget(w, 3, i)
        b = QPushButton(tr("pp.apply"))
        b.clicked.connect(lambda: self.payload_requested.emit(self.mass.value(),
                                                              np.array([s.value() for s in self.com]) / 1000))
        h.addWidget(b, 4, 2)
        lay.addWidget(box)

        box = QGroupBox(tr("pp.history"))
        hv = QVBoxLayout(box)
        self.history = QListWidget()
        self.history.setMinimumHeight(140)
        self.history.addItem(tr("pp.no_history"))
        hv.addWidget(self.history)
        h = QHBoxLayout()
        b = QPushButton(tr("pp.save_rev"))
        b.clicked.connect(self._save_revision)
        h.addWidget(b)
        b = QPushButton(tr("pp.rollback"))
        b.clicked.connect(self._rollback)
        h.addWidget(b)
        h.addStretch()
        b = QPushButton(tr("pp.refresh"))
        b.clicked.connect(lambda: self.history_refresh_requested.emit())
        h.addWidget(b)
        hv.addLayout(h)
        lay.addWidget(box)

        box = QGroupBox(tr("pp.logging"))
        h = QHBoxLayout(box)
        self.log_path = sub_label("")
        self.log_path.setWordWrap(True)
        b1 = QPushButton(tr("pp.log_start"))
        b1.clicked.connect(self._log_start)
        b2 = QPushButton(tr("pp.log_stop"))
        b2.clicked.connect(lambda: self.log_stop_requested.emit())
        h.addWidget(b1)
        h.addWidget(b2)
        h.addWidget(self.log_path, 1)
        lay.addWidget(box)
        lay.addStretch()

    def set_tcp_xyz(self, xyz):
        for s, v in zip(self.tcp[:3], xyz):
            s.setValue(float(v) * 1000)

    def _defaults(self):
        c = self.cfg["control"]
        for i in range(self.n):
            self.kp[i].setValue(float(np.broadcast_to(c["kp"], (self.n,))[i]))
            self.kd[i].setValue(float(np.broadcast_to(c["kd"], (self.n,))[i]))

    def set_history(self, revisions):
        """revisions: Tuner.history() entries, newest first."""
        self.history.clear()
        for r in revisions:
            ch = ", ".join(f"{c['key']}={c['new']:g}" for c in r.get("changes", [])[:3])
            more = len(r.get("changes", [])) - 3
            tags = f" [{', '.join(r['tags'])}]" if r.get("tags") else ""
            text = f"#{r['id']}  {r['time'][5:16].replace('T', ' ')}  {r['source']}{tags}"
            if r.get("note"):
                text += f"  - {r['note']}"
            if ch:
                text += f"\n      {ch}{f' (+{more})' if more > 0 else ''}"
            it = QListWidgetItem(("⚠ " if r.get("faulted") else "") + text)
            it.setData(Qt.UserRole, r["id"])
            self.history.addItem(it)

    def set_values(self, t: dict):
        """Show the parameters the arm runs (Arm.GetTuning())."""
        for i in range(self.n):
            self.kp[i].setValue(float(t["control.kp"][i]))
            self.kd[i].setValue(float(t["control.kd"][i]))
        self.ff_g.setValue(float(t["control.gravity_ratio"]))
        self.ff_i.setValue(float(t["control.inertia_ff_ratio"]))
        self.ff_f.setValue(float(t["control.friction_ff_ratio"]))

    def _save_revision(self):
        note, ok = QInputDialog.getText(self, tr("pp.save_rev"), tr("pp.note_prompt"))
        if ok:
            self.save_revision_requested.emit(note)

    def _rollback(self):
        it = self.history.currentItem()
        rev = it.data(Qt.UserRole) if it is not None else None
        if rev is not None:
            self.rollback_requested.emit(int(rev))

    def _log_start(self):
        path, _ = QFileDialog.getSaveFileName(self, tr("pp.log_start"), "robotune_log.csv", "CSV (*.csv)")
        if path:
            self.log_path.setText(path)
            self.log_start_requested.emit(path)
