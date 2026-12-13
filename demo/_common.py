# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Shared argument handling for the demos: simulator by default, --hardware for the real arm."""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))  # in-tree use without installing

from robotune import Arm  # noqa: E402


def make_arm(description: str) -> Arm:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--hardware", action="store_true", help="drive the real arm (default: simulator)")
    ap.add_argument("--config", help="YAML config override")
    ap.add_argument("--robot", help="robot profile (default: unitree_r1_7a)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.hardware and input("HARDWARE: workspace clear, power switch in reach? type 'yes': ").strip() != "yes":
        sys.exit("aborted")
    arm = Arm(args.config, robot=args.robot, sim=not args.hardware)
    if not arm.ConnectPort() or not arm.EnableArm():
        sys.exit(arm.last_error)
    return arm
