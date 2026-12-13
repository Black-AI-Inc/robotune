# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Cross-check the C++ kinematics/dynamics against Pinocchio built from the same URDF + tool payload,
for every bundled robot profile."""
from pathlib import Path

import numpy as np
import pytest
import yaml

pin = pytest.importorskip("pinocchio")

from robotune import RobotModel, list_robots, load_config  # noqa: E402


@pytest.fixture(scope="module", params=list_robots())
def models(request):
    cfg, d = load_config(robot=request.param)
    ours = RobotModel.from_file(cfg.model_file)
    tcp = np.asarray(cfg.tcp)
    ours.set_tcp(tcp)
    spec = yaml.safe_load(Path(cfg.model_file).read_text())
    urdf = Path(d["profile_dir"]) / d["gen_model"]["urdf"]
    pm = pin.buildModelFromUrdf(str(urdf))
    # Same payload as the generated model: bodies rigidly on the last link (its joint frame in Pinocchio).
    last = spec["joints"][-1]
    jid = pm.getJointId(last["name"])
    for p in spec.get("tool_payloads", []):
        ixx, ixy, ixz, iyy, iyz, izz = p["inertia"]
        inertia = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        pm.inertias[jid] = pm.inertias[jid] + pin.Inertia(p["mass"], np.array(p["com"]), inertia)
    pm.addFrame(pin.Frame("tcp", jid, pm.getFrameId(last["child"]), pin.SE3(tcp[:3, :3], tcp[:3, 3]),
                          pin.FrameType.OP_FRAME))
    return ours, pm, pm.createData()


def random_qs(ours, n, seed):
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(ours.lower), np.asarray(ours.upper)
    return [lo + rng.random(len(lo)) * (hi - lo) for _ in range(n)]


def test_fk_and_jacobian(models):
    ours, pm, pd = models
    fid = pm.getFrameId("tcp")
    for q in random_qs(ours, 30, 1):
        pin.forwardKinematics(pm, pd, q)
        pin.updateFramePlacements(pm, pd)
        ref = pd.oMf[fid]
        t = np.asarray(ours.fk(q))
        assert np.allclose(t[:3, 3], ref.translation, atol=1e-9)
        assert np.allclose(t[:3, :3], ref.rotation, atol=1e-9)
        j = pin.computeFrameJacobian(pm, pd, q, fid, pin.LOCAL_WORLD_ALIGNED)
        assert np.allclose(np.asarray(ours.jacobian(q)), j, atol=1e-9)


def test_dynamics(models):
    ours, pm, pd = models
    rng = np.random.default_rng(2)
    for q in random_qs(ours, 30, 3):
        v, a = rng.normal(size=ours.dof), rng.normal(size=ours.dof)
        assert np.allclose(ours.gravity_torque(q), pin.computeGeneralizedGravity(pm, pd, q), atol=1e-9)
        assert np.allclose(ours.rnea(q, v, a), pin.rnea(pm, pd, q, v, a), atol=1e-9)
        m = pin.crba(pm, pd, q)
        m = np.triu(m) + np.triu(m, 1).T
        assert np.allclose(ours.mass_matrix(q), m, atol=1e-9)
        assert np.allclose(ours.coriolis(q, v), pin.rnea(pm, pd, q, v, np.zeros(ours.dof)) - pin.computeGeneralizedGravity(pm, pd, q),
                           atol=1e-9)
