# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# In-tree cmake build: use the sources next to the compiled extension. Otherwise test the installed package.
if list((ROOT / "python" / "robotune").glob("_core*.so")):
    sys.path.insert(0, str(ROOT / "python"))

os.environ["ROBOTUNE_CONFIG"] = "none"  # hermetic: ignore ~/.config/robotune/robotune.yaml
os.environ["XDG_DATA_HOME"] = tempfile.mkdtemp(prefix="robotune-test-")  # poses, recordings, tuning history
logging.basicConfig(level=logging.WARNING)


@pytest.fixture
def arm():
    from robotune import Arm

    a = Arm(sim=True)
    assert a.ConnectPort(), a.last_error
    assert a.EnableArm(), a.last_error
    time.sleep(0.8)  # let the hold settle (stiction band, integrator)
    yield a
    a.DisconnectPort()
