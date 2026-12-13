# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Calibration helpers that need the user at the arm (run them later from the CLI)."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def pivot_calibration(flange_poses: Sequence[np.ndarray]):
    """
    TCP pivot calibration. Touch one fixed point with the tool tip from >= 4 clearly different orientations
    and record the flange (last link) pose each time. Solves R_i t + p_i = p_fixed in the least-squares sense.

    Returns (tcp_xyz in the flange frame, fixed point in the base frame, rms residual in m).
    """
    poses = [np.asarray(p, float) for p in flange_poses]
    if len(poses) < 4:
        raise ValueError("need at least 4 poses")
    a = np.zeros((3 * len(poses), 6))
    b = np.zeros(3 * len(poses))
    for i, t in enumerate(poses):
        a[3 * i:3 * i + 3, :3] = t[:3, :3]
        a[3 * i:3 * i + 3, 3:] = -np.eye(3)
        b[3 * i:3 * i + 3] = -t[:3, 3]
    if np.linalg.matrix_rank(a) < 6:
        raise ValueError("orientations are too similar: tilt the tool more between samples")
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    res = a @ x - b
    return x[:3], x[3:], float(np.sqrt(np.mean(res.reshape(-1, 3) ** 2) * 3))
