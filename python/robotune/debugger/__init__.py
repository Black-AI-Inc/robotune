# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""robotune debugger GUI (PySide6 + pyqtgraph + PyVista). Run: robotune-debugger  or  python -m robotune.debugger"""
import os

# Make pyqtgraph and pyvistaqt (through qtpy) use PySide6 even when another Qt binding is installed.
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
os.environ.setdefault("QT_API", "pyside6")
