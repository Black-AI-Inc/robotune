# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Robot profiles, runtime joint count and the MIT-mode CAN driver (emulated bus), end to end."""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from robotune import Arm, TeachRecording, list_robots, load_config, transport_drivers
from robotune.config import ROBOTS_DIR, find_robot_profile


def test_bundled_profiles_and_drivers():
    assert {"unitree_r1_7a", "example_6dof", "agilex_piper", "openarm_v1", "i2rt_yam"} <= set(list_robots())
    assert {"unitree_serial", "mit_can", "piper_can"} <= set(transport_drivers())


def test_default_robot_is_unchanged():
    core, cfg = load_config()
    assert cfg["robot"] == "unitree_r1_7a" and core.dof == 7 and core.driver == "unitree_serial"
    assert cfg["control"]["kp"] == [100, 200, 100, 200, 100, 100, 100]
    assert cfg["gripper"]["backend"] == "dex1_dds" and cfg["arm"]["port"] == "/dev/ttyUSB3"


def test_layering(tmp_path, monkeypatch):
    # site file: global keys + a per-robot section that only applies to that robot
    site = tmp_path / "robotune"
    site.mkdir()
    (site / "robotune.yaml").write_text(yaml.safe_dump({
        "control": {"rate_hz": 150},
        "robots": {"example_6dof": {"arm": {"port": "can7"}, "calibration_file": "ex_calib.txt"}}}))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("ROBOTUNE_CONFIG", raising=False)
    core, cfg = load_config(robot="example_6dof")
    assert core.dof == 6 and cfg["control"]["rate_hz"] == 150 and cfg["arm"]["port"] == "can7"
    assert cfg["calibration_file"] == str(site / "ex_calib.txt")
    core, cfg = load_config()                       # the R1 does not see the example's section
    assert cfg["arm"]["port"] == "/dev/ttyUSB3" and cfg["control"]["rate_hz"] == 150
    core, cfg = load_config({"robot": "example_6dof"}, {"control": {"kp": 5}})
    assert cfg["control"]["kp"] == 5 and core.dof == 6
    with pytest.raises(FileNotFoundError, match="available"):
        load_config(robot="no_such_robot")


def test_user_profile_directory(tmp_path, monkeypatch):
    """A copied profile under ~/.config/robotune/robots/<name>/ is found by name."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    dst = tmp_path / "robotune" / "robots" / "my_arm"
    shutil.copytree(ROBOTS_DIR / "example_6dof", dst)
    prof = yaml.safe_load((dst / "robot.yaml").read_text())
    prof["name"] = "My arm"
    (dst / "robot.yaml").write_text(yaml.safe_dump(prof))
    assert "my_arm" in list_robots() and find_robot_profile("my_arm") == dst / "robot.yaml"
    core, cfg = load_config(robot="my_arm")
    assert cfg["name"] == "My arm" and core.dof == 6 and core.model_file == str(dst / "model.yaml")
    core, cfg = load_config(robot=str(dst))        # or by path
    assert core.dof == 6


@pytest.fixture
def arm6():
    a = Arm(robot="example_6dof", sim=True)
    assert a.ConnectPort(), a.last_error
    assert a.EnableArm(), a.last_error
    yield a
    a.DisconnectPort()


def test_6dof_motion_teach_and_playback(arm6, tmp_path):
    assert arm6.dof == 6 and arm6.robot_info["driver"] == "mit_can"
    assert len(arm6.GetArmJointMsgs().to_list()) == 6 and arm6.GetArmJointMsgs().joint_6 is not None
    with pytest.raises(AttributeError):
        arm6.GetArmJointMsgs().joint_7
    q = arm6.rest_pose + [0.3, 0.1, -0.2, 0.4, 0.2, -0.5]
    assert arm6.MoveJ(q), arm6.last_error
    assert np.abs(arm6.GetArmJointMsgs().to_numpy() - q).max() < 5e-3
    z0 = arm6.GetArmEndPoseMsgs().z
    assert arm6.MoveLRelative(dz=-0.04), arm6.last_error
    time.sleep(0.3)
    assert abs(arm6.GetArmEndPoseMsgs().z - (z0 - 0.04)) < 2e-3
    with pytest.raises(ValueError, match="6 joint values"):
        arm6.MoveJ(np.zeros(7))
    assert arm6.ZeroTorqueMode(True)
    assert arm6.StartTeachRecording()
    arm6.sim.push_tcp(force_xyz=(5, 0, 0), duration=0.3)
    time.sleep(0.8)
    rec = arm6.StopTeachRecording()
    assert arm6.ZeroTorqueMode(False)
    assert rec.q.shape[1] == 6 and len(rec) > 30
    rec.save(tmp_path / "r.json")
    rec2 = TeachRecording.load(tmp_path / "r.json")
    assert rec2.q.shape == rec.q.shape and json.loads((tmp_path / "r.json").read_text())["dof"] == 6
    time.sleep(0.6)
    assert arm6.PlayTrajectory(rec2), arm6.last_error
    seven = TeachRecording(rec.t, np.zeros((len(rec), 7)), rec.gripper_width)
    assert not arm6.PlayTrajectory(seven) and "7 joints" in arm6.last_error


def test_6dof_dynamics_and_ik(arm6):
    q = arm6.rest_pose + 0.2
    assert arm6.GetJacobian(q).shape == (6, 6)
    assert arm6.GetMassMatrix(q).shape == (6, 6)
    pose = arm6.ForwardKinematics(q)
    sol = arm6.InverseKinematics(pose, seed=arm6.rest_pose)
    assert sol is not None and np.linalg.norm(arm6.ForwardKinematics(sol).xyz - pose.xyz) < 1e-3


def test_6dof_on_emulated_mit_can_bus():
    """The hardware path (driver mit_can, real codec, reader thread) against the built-in motor emulator."""
    a = Arm(robot="example_6dof", port="emulated", overrides={"control": {"gravity_ratio": 0.0}})
    try:
        assert a.ConnectPort(), a.last_error
        assert a.robot_info["transport"] == "mit_can:emulated"
        assert a.EnableArm(), a.last_error
        q = np.array([0.3, -0.2, 0.6, 0.5, -0.3, 0.4])
        assert a.MoveJ(q, timeout=15), a.last_error
        time.sleep(0.5)
        assert np.abs(a.GetArmJointMsgs().to_numpy() - q).max() < 0.02
        st = a.GetMotorStates()
        assert len(st) == 6 and all(m.valid and m.mode == 1 for m in st)
        a.EmergencyStop()
        time.sleep(0.2)
        assert a.arm_state.value == "DAMPING" and a.Recover()
    finally:
        a.DisconnectPort()


def test_agent_layer_on_6dof(tmp_path):
    from robotune.agent import AgentError, ArmService
    svc = ArmService.open(sim=True, robot="example_6dof", data_dir=tmp_path)
    try:
        info = svc.info()
        assert info["dof"] == 6 and len(info["joints"]) == 6 and info["robot"].startswith("Example")
        with pytest.raises(AgentError, match="6 joint angles"):
            svc.plan_joints([0] * 7)
        assert svc.execute(svc.plan_relative(dx_m=0.03))["ok"]
        r = svc.execute(svc.plan_joints(list(np.degrees(svc.arm.rest_pose) + 5)))
        assert r["ok"] and len(r["state"]["joints_deg"]) == 6
    finally:
        svc.close()


def test_mcp_schema_follows_dof(tmp_path):
    pytest.importorskip("mcp_types")
    import anyio
    from mcp import Client

    from robotune.agent import ArmService
    from robotune.agent.mcp_server import build_server
    svc = ArmService.open(sim=True, robot="example_6dof", data_dir=tmp_path)

    async def main():
        async with Client(build_server(svc, toolsets="all")) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            js = tools["move_joints"].input_schema["properties"]["joints_deg"]
            assert js["minItems"] == 1 and js["maxItems"] == 8
            r = await c.call_tool("move_joints", {"joints_deg": [0.0] * 7})
            assert r.is_error and "need 6 joint angles" in r.content[0].text
            r = await c.call_tool("grasp", {})
            assert r.is_error and "no gripper" in r.content[0].text  # this arm has no gripper
            r = await c.call_tool("move_joints", {"joints_deg": list(np.degrees(svc.arm.rest_pose) + 3)})
            assert not r.is_error and r.structured_content["ok"]
            urdf = (await c.read_resource("robotune://robot/urdf")).contents[0].text
            assert "example_6dof" in urdf
    try:
        anyio.run(main)
    finally:
        svc.close()


def test_user_config_path_follows_xdg(tmp_path, monkeypatch):
    from robotune.config import user_config_path

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert user_config_path() == tmp_path / "robotune" / "robotune.yaml"


def test_added_robots_sim_and_emulated():
    for robot, dof in (("agilex_piper", 6), ("openarm_v1", 7), ("i2rt_yam", 6)):
        core, cfg = load_config(robot=robot)
        assert core.dof == dof
        assert cfg["gripper"]["backend"] != "none"
        with Arm(robot=robot, sim=True) as arm:
            assert arm.dof == dof
            assert arm.EnableArm(), arm.last_error
            q = arm.rest_pose.copy()
            q[0] += 0.12
            assert arm.MoveJ(q, duration=0.5), arm.last_error
            assert np.allclose(arm.GetArmJointMsgs().to_numpy(), q, atol=0.02)
            assert arm.GripperCtrl(0.03, block=True), arm.last_error
            assert abs(arm.GetGripperState().width - 0.03) < 0.005
    # Emulated CAN backends (piper_can & mit_can with and without can_fd)
    for robot in ("agilex_piper", "openarm_v1", "i2rt_yam"):
        ov = {"control": {"gravity_ratio": 0.0}, "friction": {"coulomb": 0.0}}
        with Arm(robot=robot, port="emulated", overrides=ov) as arm:
            assert arm.EnableArm(), arm.last_error
            lo, hi = arm.joint_limits
            q = np.clip(arm.GetArmJointMsgs().to_numpy(), lo + 1e-4, hi - 1e-4)
            q[0] += 0.1
            assert arm.MoveJ(q, duration=0.5), arm.last_error
            assert np.allclose(arm.GetArmJointMsgs().to_numpy(), q, atol=0.02)
