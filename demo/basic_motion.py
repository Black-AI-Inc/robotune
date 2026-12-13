# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Joint-space motion: MoveJ, waypoints, streaming JointCtrl."""
import math
import time

import numpy as np

from _common import make_arm

arm = make_arm(__doc__)
P = arm.rest_pose
print("joints:", np.round(arm.GetArmJointMsgs().to_list(), 4))

q = P.copy()
q[0] += 0.3
arm.MoveJ(q, duration=2.0)                      # blocking, jerk-limited, synchronised
arm.MoveWaypoints([P, q, P], speed=0.6)         # stop at each point

# Streaming: send targets at any rate, the loop smooths them (velocity/acceleration limited).
t0 = time.monotonic()
while time.monotonic() - t0 < 3.0:
    q = P.copy()
    q[0] += 0.2 * math.sin(2 * math.pi * 0.3 * (time.monotonic() - t0))
    arm.JointCtrl(q)
    time.sleep(0.01)
arm.MoveJ(P)
print("error at P (rad):", np.abs(arm.GetArmJointMsgs().to_numpy() - P).max())
print("loop:", {k: v for k, v in arm.GetLoopStats().items() if k in ("rate_hz", "period_max", "overruns", "realtime")})
arm.DisconnectPort()
