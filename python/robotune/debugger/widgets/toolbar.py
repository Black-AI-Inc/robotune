# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Top bar: connection, enable/disable, recover, E-stop, live status badges."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QApplication, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QWidget

from ..i18n import tr
from ..theme import STATE_COLORS, palette


def _sep():
    f = QFrame()
    f.setFrameShape(QFrame.Shape.VLine)
    f.setFixedWidth(10)
    return f


class Toolbar(QWidget):
    connect_requested = Signal(bool, str)   # sim, port
    disconnect_requested = Signal()
    enable_requested = Signal()
    disable_requested = Signal()
    recover_requested = Signal()
    reset_requested = Signal()
    estop_requested = Signal(bool)          # release
    theme_toggled = Signal()
    lang_toggled = Signal()

    def __init__(self, default_port: str, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)
        self.mode = QComboBox()
        self.mode.addItem(tr("tb.sim"), True)
        self.mode.addItem(tr("tb.hw"), False)
        self.port = QLineEdit(default_port)
        self.port.setMinimumWidth(self.port.fontMetrics().horizontalAdvance("/dev/ttyUSB00") + 16)
        self.port.setToolTip(tr("tb.port"))
        self.btn_connect = QPushButton(tr("tb.connect"))
        self.btn_connect.setObjectName("primary")
        self.btn_connect.clicked.connect(self._on_connect)
        for w in (self.mode, self.port, self.btn_connect):
            lay.addWidget(w)
        lay.addWidget(_sep())
        self.btn_enable = QPushButton(tr("tb.enable"))
        self.btn_disable = QPushButton(tr("tb.disable"))
        self.btn_recover = QPushButton(tr("tb.recover"))
        self.btn_reset = QPushButton(tr("tb.reset"))
        self.btn_enable.clicked.connect(lambda: self.enable_requested.emit())
        self.btn_disable.clicked.connect(lambda: self.disable_requested.emit())
        self.btn_recover.clicked.connect(lambda: self.recover_requested.emit())
        self.btn_reset.clicked.connect(lambda: self.reset_requested.emit())
        for w in (self.btn_enable, self.btn_disable, self.btn_recover, self.btn_reset):
            lay.addWidget(w)
        lay.addWidget(_sep())
        self.badge = QLabel("DISCONNECTED")
        self.badge.setObjectName("badge")
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge.setMinimumWidth(self.badge.fontMetrics().horizontalAdvance("DISCONNECTED") + 28)
        lay.addWidget(self.badge)
        lay.addStretch(1)
        self.fault_text = ""  # shown full-width by the main window
        self.grip_badge = QLabel(tr("tb.gripper"))
        self.grip_badge.setObjectName("badge")
        lay.addWidget(self.grip_badge)
        self.rate = QLabel("— Hz")
        self.rate.setObjectName("value")
        lay.addWidget(self.rate)
        self.btn_theme = QPushButton(tr("tb.theme"))
        self.btn_theme.clicked.connect(lambda: self.theme_toggled.emit())
        self.btn_lang = QPushButton(tr("tb.lang"))
        self.btn_lang.clicked.connect(lambda: self.lang_toggled.emit())
        lay.addWidget(self.btn_theme)
        lay.addWidget(self.btn_lang)
        lay.addWidget(_sep())
        self.btn_estop = QPushButton(tr("tb.estop"))
        self.btn_estop.setObjectName("estop")
        self.btn_estop.setToolTip(tr("tb.estop_tip"))
        self.btn_estop.clicked.connect(self._on_estop)
        lay.addWidget(self.btn_estop)
        self.connected = False
        self.set_state(None)

    def _on_connect(self):
        if self.connected:
            self.disconnect_requested.emit()
        else:
            self.connect_requested.emit(bool(self.mode.currentData()), self.port.text().strip())

    def _on_estop(self):
        release = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.estop_requested.emit(release)

    def set_connected(self, on: bool):
        self.connected = on
        self.btn_connect.setText(tr("tb.disconnect") if on else tr("tb.connect"))
        self.mode.setEnabled(not on)
        self.port.setEnabled(not on)
        if not on:
            self.set_state(None)

    def set_state(self, s):
        p = palette()
        state = s["state"] if s else "DISCONNECTED"
        self.badge.setText(state)
        self.badge.setStyleSheet(f"background: {p[STATE_COLORS.get(state, 'subtext')]};")
        en = s is not None
        self.btn_enable.setEnabled(en and state == "IDLE")
        self.btn_disable.setEnabled(en and state not in ("IDLE", "DISCONNECTED"))
        self.btn_recover.setEnabled(en and state == "DAMPING")
        self.btn_reset.setEnabled(en and state in ("ERROR", "IDLE"))
        self.btn_estop.setEnabled(en)
        if s is None:
            self.fault_text = ""
            self.rate.setText("— Hz")
            self.grip_badge.setStyleSheet(f"background: {p['subtext']};")
            return
        msg = s["fault_msg"] if state in ("DAMPING", "ERROR") else ""
        if s["recovering"]:
            msg = "recovering into the joint limits…"
        self.fault_text = msg
        loop = s["loop"]
        self.rate.setText(f"{loop['rate_hz']:.0f} Hz · bad {s['bus']['frames_bad']}")
        self.rate.setToolTip(f"control loop {loop['rate_hz']:.2f} Hz, {'SCHED_FIFO' if loop['realtime'] else 'non-RT'}, "
                             f"bad frames {s['bus']['frames_bad']}")
        g = s["gripper"]
        color = p["ok"] if g["online"] else p["subtext"]
        self.grip_badge.setText(f"{tr('tb.gripper')} {g['status']}")
        self.grip_badge.setStyleSheet(f"background: {color};")
