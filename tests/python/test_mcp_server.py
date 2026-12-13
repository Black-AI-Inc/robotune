# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""MCP server (robotune.agent.mcp_server) against the simulator, in-process and over stdio."""
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest


def _mcp_v2() -> bool:
    try:
        return int(importlib.metadata.version("mcp").split(".")[0]) >= 2
    except importlib.metadata.PackageNotFoundError:
        return False


if not _mcp_v2():
    pytest.skip("MCP SDK v2 not installed (pip install 'robotune[mcp]')", allow_module_level=True)

import anyio  # noqa: E402
from mcp import Client  # noqa: E402

from robotune.agent import ArmService  # noqa: E402
from robotune.agent.mcp_server import build_server  # noqa: E402

@pytest.fixture
def svc(tmp_path):
    s = ArmService.open(sim=True, gripper="sim", data_dir=tmp_path)
    yield s
    s.close()



def run(coro_fn):
    return anyio.run(coro_fn)


def test_mcp_tools_annotations_and_schemas(svc):
    async def main():
        async with Client(build_server(svc, toolsets="all")) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert {"get_state", "stop", "connect", "list_robot_profiles", "enable_arm", "move_joints",
                    "move_to_pose", "move_relative", "grasp", "teach_start", "sim_place_object"} <= set(tools)
            for name in ("get_state", "get_robot_info", "list_poses", "forward_kinematics"):
                assert tools[name].annotations.read_only_hint is True
            for name in ("move_joints", "move_to_pose", "play_recording", "gripper_move"):
                a = tools[name].annotations
                assert a.read_only_hint is False and a.destructive_hint is True
            assert tools["stop"].annotations.destructive_hint is False
            assert tools["move_joints"].input_schema["properties"]["joints_deg"]["minItems"] == 1
            assert tools["move_joints"].input_schema["properties"]["joints_deg"]["maxItems"] == 8
            assert tools["get_state"].output_schema["properties"]["state"]
            res = {r.uri for r in (await c.list_resources()).resources}
            assert "robotune://robot/info" in {str(u) for u in res}
            assert {p.name for p in (await c.list_prompts()).prompts} == {"pick_and_place", "tune_joint",
                                                                     "diagnose_tracking"}
    run(main)


def test_mcp_motion_progress_errors_and_dry_run(svc):
    async def main():
        async with Client(build_server(svc, toolsets="all")) as c:
            st = (await c.call_tool("get_state", {})).structured_content
            prog = []

            async def on_progress(p, total, msg):
                prog.append(p)

            r = await c.call_tool("move_relative", {"dz_m": -0.04, "speed": 0.8}, progress_callback=on_progress)
            assert not r.is_error and r.structured_content["ok"]
            assert r.structured_content["state"]["tcp"]["xyz_m"][2] == pytest.approx(st["tcp"]["xyz_m"][2] - 0.04,
                                                                                      abs=2e-3)
            assert prog and prog[-1] == 1.0

            q_before = (await c.call_tool("get_state", {})).structured_content["joints_deg"]
            r = await c.call_tool("move_to_pose", {"xyz_m": [0.06, -0.3, 0.2], "rpy_deg": [180, 0, 180],
                                                   "linear": True, "dry_run": True})
            assert r.structured_content["dry_run"] and r.structured_content["motion"]["kind"] == "linear"
            q_after = (await c.call_tool("get_state", {})).structured_content["joints_deg"]
            assert np.allclose(q_before, q_after, atol=0.2)

            r = await c.call_tool("move_to_pose", {"xyz_m": [2.5, 0.0, 0.5], "rpy_deg": [180, 0, 0]})
            assert r.is_error and "not reachable" in r.content[0].text
            r = await c.call_tool("move_joints", {"joints_deg": [0, 0, 0]})
            assert r.is_error
            r = await c.call_tool("move_relative", {"dz_m": 0.01, "speed": 3})
            assert r.is_error  # schema: speed <= 1
    run(main)


def test_mcp_cancel_brakes_the_arm(svc):
    target = list(np.degrees(svc.arm.rest_pose) + [40, 15, 0, 15, 0, 0, 30])

    async def main():
        async with Client(build_server(svc, toolsets="all")) as c:
            with anyio.move_on_after(0.6):
                await c.call_tool("move_joints", {"joints_deg": target, "speed": 0.3})
                pytest.fail("motion should still be running")
            deadline = time.monotonic() + 4
            while svc.arm.arm_state.value == "MOVING" and time.monotonic() < deadline:
                await anyio.sleep(0.05)
            st = (await c.call_tool("get_state", {})).structured_content
            assert st["state"] == "ENABLED"
            assert abs(st["joints_deg"][0] - target[0]) > 5      # stopped short of the target
    run(main)


def test_mcp_read_only_mode(svc):
    async def main():
        async with Client(build_server(svc, read_only=True, toolsets="all")) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert "stop" in names and "get_state" in names
            assert not names & {"enable_arm", "move_joints", "grasp", "teach_start", "disable_arm"}
    run(main)


def test_mcp_connect_switches_robot_and_mode(svc):
    async def main():
        async with Client(build_server(svc, toolsets="all")) as c:
            profiles = sc(await c.call_tool("list_robot_profiles", {}))
            assert "unitree_r1_7a" in profiles and "example_6dof" in profiles
            r = sc(await c.call_tool("connect", {"robot": "example_6dof", "sim_realistic": True}))
            assert r["ok"] and r["robot"] == "example_6dof" and r["sim_realistic"]
            info = sc(await c.call_tool("get_robot_info", {}))
            assert info["dof"] == 6 and not info["gripper"]["present"]
            kp6 = next(x for x in sc(await c.call_tool("list_params", {}))["params"] if x["name"] == "control.kp")
            assert len(kp6["value"]) == 6
            assert not (await c.call_tool("move_joints", {"joints_deg": [0.0] * 6})).is_error
            g = await c.call_tool("grasp", {})
            assert g.is_error and "no gripper" in g.content[0].text
            back = sc(await c.call_tool("connect", {"robot": "unitree_r1_7a", "gripper": "sim"}))
            assert back["ok"] and back["robot"] == "unitree_r1_7a"
            kp7 = next(x for x in sc(await c.call_tool("list_params", {}))["params"] if x["name"] == "control.kp")
            assert len(kp7["value"]) == 7
    run(main)


def test_mcp_stdio_end_to_end(tmp_path):
    """The installed entry point over real stdio: nothing but protocol may reach stdout."""
    from mcp import StdioServerParameters

    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, ROBOTUNE_CONFIG="none", XDG_DATA_HOME=str(tmp_path))
    import robotune
    env["PYTHONPATH"] = str(Path(robotune.__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "robotune.agent.mcp_server", "--gripper", "sim", "--toolsets", "all"], env=env, cwd=str(root))

    async def main():
        async with Client(params) as c:
            st = (await c.call_tool("get_state", {})).structured_content
            assert st["mode"] == "simulation" and st["state"] == "ENABLED"
            r = await c.call_tool("move_relative", {"dz_m": -0.02})
            assert not r.is_error and r.structured_content["ok"]
            info = json.loads((await c.read_resource("robotune://robot/info")).contents[0].text)
            assert info["units"]["position"] == "m"
    run(main)
    assert not (tmp_path / "robotune" / "agent_audit.jsonl").exists()


# ---------------------------------------------------------------------------- tuning / data toolsets
STEP = {"kind": "step", "joints": [2], "amplitude_deg": 6, "hold_s": 0.5, "speed": 1.0}


def sc(r):
    """Structured result; plain dict/list returns are wrapped as {"result": ...}."""
    d = r.structured_content
    return d["result"] if isinstance(d, dict) and set(d) == {"result"} else d


def test_mcp_default_toolsets_are_all_and_can_be_narrowed(svc):
    tuning = {"list_params", "set_params", "rollback", "param_history", "run_experiment", "tune_start", "tune_status",
              "tune_stop", "search_suggest", "search_report", "record_start", "import_log", "analyze_session",
              "get_signals", "plot_session", "compare_sessions"}
    motion = {"move_joints", "grasp", "teach_start", "list_poses"}

    async def main():
        async with Client(build_server(svc, toolsets="tuning,data")) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert tuning | {"get_state", "enable_arm", "stop"} <= names and not names & motion
            assert "pick_and_place" not in {p.name for p in (await c.list_prompts()).prompts}
        async with Client(build_server(svc)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert tuning | motion | {"get_state", "enable_arm", "stop"} <= names
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert tools["list_params"].annotations.read_only_hint is True
            assert tools["run_experiment"].annotations.destructive_hint is True
            assert "confirmation" not in tools["set_params"].input_schema["properties"]
            prompts = {p.name for p in (await c.list_prompts()).prompts}
            assert {"tune_joint", "diagnose_tracking", "pick_and_place"} <= prompts
        async with Client(build_server(svc, read_only=True)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert {"list_params", "param_history", "analyze_session", "tune_status"} <= names
            assert not names & {"set_params", "rollback", "run_experiment", "tune_start", "record_start",
                                "import_log"}
    run(main)
    with pytest.raises(ValueError):
        build_server(svc, toolsets="tuning,bogus")


def test_mcp_tuning_loop_end_to_end(svc):
    async def main():
        async with Client(build_server(svc)) as c:
            p = sc(await c.call_tool("list_params", {"group": "gains"}))
            kp = next(x for x in p["params"] if x["name"] == "control.kp")
            assert len(kp["value"]) == 7 and len(kp["allowed"]) == 7
            r = await c.call_tool("run_experiment", {"experiment": STEP})
            assert not r.is_error, r.content
            base = sc(r)
            assert base["ok"] and base["analysis"]["joints"]["j2"]["track_rms_mrad"] is not None
            r = await c.call_tool("set_params", {"changes": {"control.kd[2]": 2.0}, "note": "damping"})
            assert not r.is_error and sc(r)["changes"][0]["key"] == "control.kd[2]"
            r = await c.call_tool("set_params", {"changes": {"control.kp[2]": 5000}})
            assert r.is_error and "allowed range" in r.content[0].text
            second = sc(await c.call_tool("run_experiment", {"experiment": STEP}))
            cmp = (await c.call_tool("compare_sessions", {"a": base["session"], "b": second["session"]}))
            assert "j2" in sc(cmp)["metrics"]
            sig = sc(await c.call_tool("get_signals", {"session": second["session"], "signals": ["q", "err"],
                                                     "joints": [2], "max_points": 50}))
            assert sig["samples"] == 50 and len(sig["columns"]["err_j2"]) == 50
            img = await c.call_tool("plot_session", {"session": second["session"], "joints": [2]})
            assert not img.is_error and img.content[0].type == "image" and img.content[0].mime_type == "image/png"
            sig_img = await c.call_tool("plot_session", {"session": second["session"], "joints": [2], "signals": ["err"]})
            assert not sig_img.is_error and sig_img.content[0].mime_type == "image/png"
            cmp_img = await c.call_tool("plot_compare", {"a": base["session"], "b": second["session"], "joints": [2]})
            assert not cmp_img.is_error and cmp_img.content[0].mime_type == "image/png"
            hist = sc(await c.call_tool("param_history", {"limit": 5}))
            assert hist[0]["note"] == "damping" and hist[0]["experiments"]
            r = await c.call_tool("rollback", {"revision": hist[1]["id"]})
            assert not r.is_error
            assert svc.arm.GetTuning()["control.kd"][1] == pytest.approx(1.41)
            r = await c.call_tool("tune_start", {"space": [{"param": "control.kd", "joint": 2, "lo": 0.8,
                                                            "hi": 3.0}], "experiment": STEP, "budget": 2,
                                                 "method": "random", "seed": 1})
            assert not r.is_error, r.content
            jid = sc(r)["search_id"]
            r = await c.call_tool("run_experiment", {"experiment": STEP})
            assert r.is_error and "search is running" in r.content[0].text
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                st = sc(await c.call_tool("tune_status", {"search_id": jid}))
                if st["status"] != "running":
                    break
                await anyio.sleep(0.5)
            assert st["status"] == "done" and st["trials_done"] == 2 and st["best"]
    run(main)


def test_mcp_step_by_step_search(svc):
    space = [{"param": "control.kd", "joint": 2, "lo": 0.8, "hi": 3.0}]

    async def main():
        async with Client(build_server(svc)) as c:
            r = await c.call_tool("search_suggest", {})
            assert r.is_error and "give space" in r.content[0].text
            r = await c.call_tool("search_suggest", {"space": space, "experiment": STEP, "budget": 3,
                                                     "method": "random", "seed": 3, "apply": True})
            assert not r.is_error, r.content
            s = sc(r)
            jid = s["search_id"]
            assert s["trial"] == 0 and s["applied"] and "run_experiment" in s["next_step"]
            assert not (await c.call_tool("run_experiment", {"experiment": STEP})).is_error
            rep = sc(await c.call_tool("search_report", {"search_id": jid, "trial": 0}))
            assert rep["ok"] and rep["best"]["n"] == 0 and rep["status"] == "running"
            s1 = sc(await c.call_tool("search_suggest", {"search_id": jid, "apply": True}))
            assert s1["trial"] == 1 and s1["revision"] is not None
            assert svc.arm.GetTuning()["control.kd"][1] == pytest.approx(s1["changes"]["control.kd[2]"])
            assert not (await c.call_tool("run_experiment", {"experiment": STEP})).is_error
            assert sc(await c.call_tool("search_report", {"search_id": jid, "trial": 1}))["trials_done"] == 2
            own = sc(await c.call_tool("search_report", {"search_id": jid, "changes": {"control.kd[2]": 1.5},
                                                         "cost": 1e6}))
            assert own["status"] == "done" and own["trials_done"] == 3 and "rollback" in own["next_step"]
            r = await c.call_tool("search_suggest", {"search_id": jid})
            assert r.is_error and "is done" in r.content[0].text
            st = sc(await c.call_tool("tune_status", {"search_id": jid, "last": 10}))
            assert st["mode"] == "interactive" and len(st["last_trials"]) == 3
        async with Client(build_server(svc, read_only=True)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert not names & {"search_suggest", "search_report"}
    run(main)


def test_mcp_hardware_mode_runs_without_confirmation_or_audit(svc, tmp_path):
    """Even when marked as hardware, agent calls run directly without elicitation prompts or audit logs."""
    svc.hardware = True

    async def main():
        async with Client(build_server(svc, toolsets="all")) as c:
            assert not (await c.call_tool("disable_arm", {})).is_error
            assert not (await c.call_tool("enable_arm", {})).is_error
            r = await c.call_tool("move_relative", {"dz_m": -0.02, "speed": 1.0})
            assert not r.is_error and r.structured_content["ok"]
            r = await c.call_tool("set_params", {"changes": {"control.kd[2]": 2.5}})
            assert not r.is_error, r.content
            assert svc.arm.GetTuning()["control.kd"][1] == pytest.approx(2.5)
            r = await c.call_tool("set_params", {"changes": {"control.kp[2]": 5000}})
            assert r.is_error and "allowed range [" in r.content[0].text
            assert not (await c.call_tool("rollback", {"revision": "head~1"})).is_error
            assert svc.arm.GetTuning()["control.kd"][1] == pytest.approx(1.41)
            r = await c.call_tool("run_experiment", {"experiment": STEP})
            assert not r.is_error, r.content
            space = [{"param": "control.kd", "joint": 2, "lo": 0.8, "hi": 3.0}]
            s = sc(await c.call_tool("search_suggest", {"space": space, "budget": 3}))
            sc(await c.call_tool("search_report", {"search_id": s["search_id"], "trial": 0, "cost": 5.0}))
            r = await c.call_tool("search_suggest", {"search_id": s["search_id"], "apply": True})
            assert not r.is_error, r.content
            assert svc.arm.GetTuning()["control.kd"][1] == pytest.approx(sc(r)["changes"]["control.kd[2]"])
    run(main)
    assert not (tmp_path / "agent_audit.jsonl").exists()


def test_mcp_import_log(svc, tmp_path):
    import numpy as np
    t = np.arange(0, 2, 0.005)
    ref = np.where(t < 0.5, 0.0, 10.0)
    q = np.where(t < 0.5, 0.0, 10.0 * (1 - np.exp(-8 * np.clip(t - 0.5, 0, None))))
    csv = tmp_path / "other_tool.csv"
    np.savetxt(csv, np.column_stack([t * 1e3, q, ref]), delimiter=",", header="time_ms,q1_deg,q1_setpoint_deg",
               comments="", fmt="%.9g")

    async def main():
        async with Client(build_server(svc)) as c:
            r = sc(await c.call_tool("import_log", {"path": str(csv)}))
            assert r["session"] == "other_tool" and r["import"]["angles"]["unit"] == "deg"
            assert r["import"]["columns"]["q_ref"] == ["q1_setpoint_deg"] and "tau" in r["import"]["missing"]
            assert r["analysis"]["joints"]["j1"]["track_max_mrad"] == pytest.approx(np.radians(10) * 1e3, rel=1e-3)
            a = sc(await c.call_tool("analyze_session", {"session": "other_tool"}))
            assert a["joints"]["j1"]["track_rms_mrad"] == r["analysis"]["joints"]["j1"]["track_rms_mrad"]
            assert "other_tool" in {s["name"] for s in sc(await c.call_tool("list_sessions", {}))}
            r = await c.call_tool("import_log", {"path": str(tmp_path / "missing.csv")})
            assert r.is_error and "no file" in r.content[0].text
    run(main)
