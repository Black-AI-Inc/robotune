# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Agent skill layer (ArmService) against the simulator."""
import time

import numpy as np
import pytest

from robotune.agent import AgentError, ArmService

GRIPPER_SIM = {"gripper": {"backend": "sim"}}


@pytest.fixture
def svc(tmp_path):
    s = ArmService.open(sim=True, overrides=GRIPPER_SIM, data_dir=tmp_path)
    yield s
    s.close()


# ---------------------------------------------------------------------------- service / limits
def test_sim_service_starts_enabled_and_reports_units(svc):
    st = svc.state()
    assert st["state"] == "ENABLED" and st["ready"] and len(st["joints_deg"]) == 7
    info = svc.info()
    assert info["units"]["angle"] == "deg" and info["mode"] == "simulation"
    assert info["profile"] == "unitree_r1_7a"
    assert "safety_policy" not in info


def test_invalid_targets_are_refused_before_moving(svc):
    q0 = svc.state()["joints_deg"]
    rpy = svc.state()["tcp"]["rpy_deg"]
    with pytest.raises(AgentError, match="not reachable"):
        svc.plan_pose([2.5, 0.0, 0.5], rpy)              # outside kinematic reach
    with pytest.raises(AgentError, match="limits"):
        svc.plan_joints([0, 0, 0, 0, 0, 0, 170])          # J7 outside its range
    with pytest.raises(AgentError, match="7 joint"):
        svc.plan_joints([0, 0, 0])
    assert np.allclose(svc.state()["joints_deg"], q0, atol=0.5)


def test_relative_move_full_speed_no_rate_limit_or_audit(svc, tmp_path):
    svc.hardware = True  # even when marked as hardware, agent speed is not capped and nothing is audited
    plan = svc.plan_relative(dz_m=-0.03, speed=1.0)
    assert plan.speed == 1.0 and not plan.warnings
    z0 = svc.state()["tcp"]["xyz_m"][2]
    seen = []
    res = svc.execute(plan, on_progress=lambda p, m: seen.append(p))
    assert res["ok"], res
    assert abs(res["state"]["tcp"]["xyz_m"][2] - (z0 - 0.03)) < 2e-3
    assert seen and all(0 <= p < 1 for p in seen)
    assert svc.execute(svc.plan_relative(dz_m=0.015))["ok"]
    assert svc.execute(svc.plan_relative(dz_m=0.015))["ok"]
    assert not (tmp_path / "agent_audit.jsonl").exists()


def test_replanning_required_after_the_arm_moved(svc):
    stale = svc.plan_relative(dz_m=-0.02)
    assert svc.execute(svc.plan_relative(dx_m=0.04))["ok"]
    with pytest.raises(AgentError, match="plan it again"):
        svc.start(stale)


def test_disable_and_enable_without_restriction(svc):
    svc.hardware = True
    assert svc.disable()["state"] == "IDLE"
    assert svc.enable()["state"] == "ENABLED"


def test_connect_switches_robot_and_resets_tuner(svc):
    _ = svc.tuner
    sw = svc.connect(robot="example_6dof", sim_realistic=True)
    assert sw["ok"] and sw["robot"] == "example_6dof" and sw["sim_realistic"]
    assert svc.info()["dof"] == 6
    assert svc.tuner.dof == 6
    back = svc.connect(robot="unitree_r1_7a", gripper="sim")
    assert back["ok"] and back["robot"] == "unitree_r1_7a" and not back["sim_realistic"]
    assert svc.info()["dof"] == 7


def test_stop_recover_and_busy(svc):
    plan = svc.plan_named("rest")
    far = svc.plan_joints(np.array(plan.q_target) * 0 + np.degrees(svc.arm.rest_pose) + [25, 10, 0, 10, 0, 0, 20])
    mid = svc.start(far)
    with pytest.raises(AgentError, match="another motion"):
        svc.start(svc.plan_relative(dz_m=-0.01))
    time.sleep(0.3)
    assert svc.stop()["state"] == "DAMPING"
    res = svc.finish(far, mid)
    assert not res["ok"]
    with pytest.raises(AgentError, match="DAMPING"):
        svc.plan_relative(dz_m=-0.01) and svc.start(svc.plan_relative(dz_m=-0.01))
    assert svc.recover()["state"] == "ENABLED"


def test_named_poses_teach_and_playback(svc):
    assert svc.execute(svc.plan_relative(dx_m=0.05, dz_m=-0.03))["ok"]
    saved = svc.save_pose("work")
    with pytest.raises(AgentError, match="exists"):
        svc.save_pose("work")
    with pytest.raises(AgentError, match="names"):
        svc.save_pose("../etc")
    assert svc.execute(svc.plan_named("rest"))["ok"]
    assert svc.execute(svc.plan_named("work"))["ok"]
    assert np.allclose(svc.state()["joints_deg"], saved["joints_deg"], atol=0.5)
    assert set(svc.list_poses()) == {"rest", "work"}

    svc.teach_start(record=True)
    svc.arm.sim.push_tcp(force_xyz=(4, 0, 0), duration=0.4)
    time.sleep(0.8)
    out = svc.teach_stop(save_as="demo")
    assert out["state"] == "ENABLED" and out["samples"] > 20
    assert [r["name"] for r in svc.list_recordings()] == ["demo"]
    assert svc.execute(svc.plan_playback("demo"))["ok"]
    with pytest.raises(AgentError, match="unknown recording"):
        svc.plan_playback("nope")


def test_gripper_and_grasp(svc):
    svc.arm.sim.set_object_width(0.03)
    assert svc.gripper(60)["width_mm"] == pytest.approx(60, abs=2)
    g = svc.grasp(effort_nm=0.8)
    assert g["grasped"] and g["width_mm"] == pytest.approx(30, abs=2)
    svc.arm.sim.set_object_width(-1)
    svc.gripper(None)
    assert not svc.grasp()["grasped"]
    with pytest.raises(AgentError, match="width_mm"):
        svc.gripper(500)


