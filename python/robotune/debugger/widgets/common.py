# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Small shared widgets."""
from __future__ import annotations

from PySide6.QtWidgets import QDoubleSpinBox, QLabel


def spin(lo: float, hi: float, val: float = 0.0, step: float = 1.0, dec: int = 2, suffix: str = "",
         width: int = 0) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    # Never narrower than the widest value + suffix: nothing is clipped when the pane gets tight.
    s.setMinimumWidth(max(width, s.sizeHint().width()))
    return s


def value_label(text: str = "—", width: int = 0) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("value")
    if width:
        lab.setMinimumWidth(width)
    return lab


def sub_label(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("sub")
    return lab
