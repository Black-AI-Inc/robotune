# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Entry point: robotune-debugger [--robot NAME] [--hardware] [--config my.yaml] [--lang en|ja|zh] [--theme dark|light]."""
from __future__ import annotations

import argparse
import logging
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="robotune-debugger", description="robotune debugger GUI")
    ap.add_argument("--robot", help="robot profile (default: unitree_r1_7a or `robot:` in your config)")
    ap.add_argument("--hardware", action="store_true", help="preselect the real arm (default: simulator)")
    ap.add_argument("--config", help="YAML config (default: bundled robotune.yaml or $ROBOTUNE_CONFIG)")
    ap.add_argument("--lang", choices=["en", "ja", "zh"], help="UI language (default: saved choice, else the system's)")
    ap.add_argument("--theme", choices=["dark", "light"])
    ap.add_argument("--connect", action="store_true", help="connect on start-up (simulator only)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from PySide6.QtCore import QSettings, QTimer
    from PySide6.QtWidgets import QApplication

    from .i18n import set_language, system_language

    app = QApplication(sys.argv[:1])
    app.setApplicationName("robotune-debugger")
    app.setOrganizationName("Black AI Inc.")
    st = QSettings("robotune", "debugger")
    set_language(args.lang or st.value("lang", "") or system_language())

    from .main_window import MainWindow
    from .theme import ThemeManager

    ThemeManager.instance().set_theme(args.theme or st.value("theme", "dark"), app)
    win = MainWindow(args.config, hardware_default=args.hardware, robot=args.robot)
    win.show()
    if args.connect and not args.hardware:
        QTimer.singleShot(300, lambda: win.backend.connect_arm(True, ""))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
