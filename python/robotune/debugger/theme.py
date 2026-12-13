# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Dark / light themes: Qt style sheet, plot and 3D scene colours."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

PALETTES = {
    "dark": {
        "bg": "#181a26", "panel": "#212433", "panel2": "#2a2e40", "border": "#343954", "text": "#d9dcea",
        "subtext": "#8a90aa", "accent": "#4f8cff", "ok": "#3ecf8e", "warn": "#f5a524", "err": "#f05252",
        "teach": "#b07cff", "scene_top": "#2b3045", "scene_bottom": "#12131c", "grid": "#3c425e",
        "link": "#c8ccd8", "link_base": "#9aa3c4", "gripper": "#7d8594", "ghost": "#4f8cff", "hover": "#ffffff",
        "plot_bg": "#151722", "plot_fg": "#a8aec6",
    },
    "light": {
        "bg": "#f3f4f8", "panel": "#ffffff", "panel2": "#eceef4", "border": "#d3d7e2", "text": "#1e2233",
        "subtext": "#6a7088", "accent": "#2f6fe4", "ok": "#1f9d63", "warn": "#c77c00", "err": "#d23b3b",
        "teach": "#7b4fd6", "scene_top": "#fdfdff", "scene_bottom": "#dfe3ee", "grid": "#b9c0d3",
        "link": "#b8bdc9", "link_base": "#8f9abd", "gripper": "#5d6470", "ghost": "#2f6fe4", "hover": "#ffcf4d",
        "plot_bg": "#ffffff", "plot_fg": "#3a3f55",
    },
}

JOINT_COLORS = ["#4f8cff", "#3ecf8e", "#f5a524", "#f05252", "#b07cff", "#2ec4d6", "#e86fb0", "#c9a227"]

STATE_COLORS = {
    "DISCONNECTED": "subtext", "IDLE": "subtext", "ENABLED": "ok", "MOVING": "accent",
    "TEACH": "teach", "DAMPING": "warn", "ERROR": "err",
}


def stylesheet(name: str) -> str:
    p = PALETTES[name]
    return f"""
QMainWindow, QWidget {{ background: {p['bg']}; color: {p['text']};
    font-family: "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "Segoe UI", sans-serif; font-size: 12px; }}
QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {p['panel']}; padding: 4px 8px; color: {p['subtext']}; }}
QGroupBox {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 6px; margin-top: 12px;
    padding: 8px 6px 6px 6px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {p['subtext']}; }}
QTabWidget::pane {{ border: 1px solid {p['border']}; border-radius: 8px; background: {p['bg']}; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {p['subtext']}; padding: 5px 10px; border: none;
    border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {p['text']}; border-bottom: 2px solid {p['accent']}; }}
QTabBar::tab:hover {{ color: {p['text']}; }}
QPushButton {{ background: {p['panel2']}; border: 1px solid {p['border']}; border-radius: 5px; padding: 3px 8px; }}
QPushButton:hover {{ border-color: {p['accent']}; }}
QPushButton:pressed {{ background: {p['border']}; }}
QPushButton:checked {{ background: {p['accent']}; color: white; border-color: {p['accent']}; }}
QPushButton:disabled {{ color: {p['subtext']}; background: {p['panel']}; }}
QPushButton#estop {{ background: {p['err']}; color: white; font-weight: 700; border: none; padding: 4px 12px; }}
QPushButton#estop:hover {{ background: #ff6b6b; }}
QPushButton#primary {{ background: {p['accent']}; color: white; border: none; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {p['panel2']}; border: 1px solid {p['border']};
    border-radius: 4px; padding: 2px 4px; selection-background-color: {p['accent']}; }}
QComboBox QAbstractItemView {{ background: {p['panel']}; border: 1px solid {p['border']}; }}
QTableWidget, QListWidget, QTextEdit {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 6px;
    gridline-color: {p['border']}; }}
QHeaderView::section {{ background: {p['panel2']}; color: {p['subtext']}; border: none; padding: 3px; font-size: 11px; }}
QTableWidget {{ font-size: 11px; }}
QSlider::groove:horizontal {{ height: 4px; background: {p['border']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {p['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {p['text']}; width: 14px; margin: -6px 0; border-radius: 7px; }}
QProgressBar {{ background: {p['panel2']}; border: 1px solid {p['border']}; border-radius: 5px; text-align: center; }}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 4px; }}
QStatusBar {{ background: {p['panel']}; color: {p['subtext']}; }}
QLabel#badge {{ border-radius: 9px; padding: 2px 10px; font-weight: 700; color: white; }}
QLabel#value {{ font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 11px; }}
QLabel#banner {{ border-radius: 4px; padding: 3px 8px; color: white; font-weight: 600; }}
QLabel#sub {{ color: {p['subtext']}; }}
QScrollArea {{ border: none; }}
QCheckBox::indicator {{ width: 15px; height: 15px; }}
"""


class ThemeManager(QObject):
    theme_changed = Signal(str)
    _inst = None

    def __init__(self):
        super().__init__()
        self.name = "dark"

    @classmethod
    def instance(cls) -> "ThemeManager":
        if cls._inst is None:
            cls._inst = ThemeManager()
        return cls._inst

    @property
    def p(self) -> dict:
        return PALETTES[self.name]

    def set_theme(self, name: str, app=None):
        self.name = name if name in PALETTES else "dark"
        if app is not None:
            app.setStyleSheet(stylesheet(self.name))
        self.theme_changed.emit(self.name)


def palette() -> dict:
    return ThemeManager.instance().p
