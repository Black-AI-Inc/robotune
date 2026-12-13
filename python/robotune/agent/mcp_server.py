# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""MCP (Model Context Protocol) server for tuning and operating a robot arm described by a robot profile
(default: Unitree R1-7A + DEX1-1).

Toolsets (--toolsets, default all three; the core lifecycle / state / stop tools are always present):
    tuning   tunable parameters, versioned changes + rollback, experiments, built-in parameter search
    data     control-loop recordings: features, downsampled signals, comparisons, plots
    motion   joint / Cartesian motion, gripper, named poses, teach mode and playback

    robotune-mcp                       # simulator by default; stdio (Claude Code / Cursor / Codex / ...)
    robotune-mcp --hardware            # connect directly to real hardware at startup
    robotune-mcp --robot agilex_piper  # another robot profile
    robotune-mcp --transport streamable-http --http-port 8765

Agents can switch between simulation and hardware (or switch robot profile / port) at runtime via `connect`.
Built on the official MCP Python SDK v2 (MCPServer).
"""
import argparse
import ipaddress
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional

import anyio
from pydantic import BaseModel, Field

try:
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ImportError as e:  # pragma: no cover
    raise ImportError("robotune.agent.mcp_server needs the MCP SDK v2 (Python >= 3.10): "
                      "pip install 'robotune[mcp]'") from e

from . import mcp_tuning
from .mcp_tuning import TUNING_INSTRUCTIONS
from ..config import list_robots
from ..tuning.experiments import REALISTIC_PAYLOAD, REALISTIC_SIM
from .service import AgentError, ArmService, MotionPlan

log = logging.getLogger("robotune.mcp")

INSTRUCTIONS = """\
Tunes and operates a robot arm (currently {dof}-DOF {robot}{gripper}), in simulation or on real hardware
(call get_robot_info or get_state to see the active mode, or call connect to switch between simulation and
hardware, port, or robot profile). Units: degrees for joint angles, meters for positions, millimeters for
gripper width.

Basics:
1. Call get_robot_info and get_state to see the current arm and mode. Call enable_arm when state is IDLE
   (experiments and motions require state ENABLED).
2. If anything is unexpected, call stop (soft hold). Call recover to resume after a stop or soft fault;
   reset_faults then recover after a hard fault (state ERROR)."""

MOTION_INSTRUCTIONS = """

Motion (toolset "motion"): poses are TCP (gripper grasp center) poses in the robot base frame, z up,
rpy = roll/pitch/yaw in degrees. dry_run=true validates IK reachability and travel without moving."""

TOOLSETS = ("tuning", "data", "motion")
DEFAULT_TOOLSETS = TOOLSETS  # narrow with e.g. --toolsets tuning,data


def parse_toolsets(value) -> tuple:
    """'tuning,data' | 'all' | iterable -> validated tuple."""
    if value is None:
        return DEFAULT_TOOLSETS
    items = value.split(",") if isinstance(value, str) else list(value)
    items = [i.strip() for i in items if i.strip()]
    if "all" in items:
        return TOOLSETS
    bad = [i for i in items if i not in TOOLSETS]
    if bad:
        raise ValueError(f"unknown toolset(s) {bad}; choose from {TOOLSETS} or 'all'")
    return tuple(i for i in TOOLSETS if i in items)


# ---------------------------------------------------------------------------- output models
class Pose(BaseModel):
    xyz_m: List[float] = Field(description="TCP position x, y, z in meters (base frame)")
    rpy_deg: List[float] = Field(description="TCP roll, pitch, yaw in degrees")


class GripperInfo(BaseModel):
    online: bool
    status: str = Field(description="OFFLINE | IDLE | MOVING | REACHED | GRASPED | MISSED")
    width_mm: float
    object_width_mm: Optional[float] = None


class LastMotion(BaseModel):
    id: int
    ok: bool
    message: str


class RobotState(BaseModel):
    mode: str = Field(description="simulation | hardware")
    state: str = Field(description="DISCONNECTED | IDLE | ENABLED | MOVING | TEACH | DAMPING | ERROR")
    hint: str = Field(description="what to do next in this state")
    ready: bool = Field(description="true when motion commands are accepted")
    moving: bool
    joints_deg: List[float]
    tcp: Pose
    gripper: GripperInfo
    faults: str
    fault_message: str
    last_motion: LastMotion
    recording: bool
    loop_rate_hz: float


class ActionResult(BaseModel):
    ok: bool
    message: str
    state: str


class MotionResult(BaseModel):
    ok: bool = Field(description="true when the motion completed (or, for dry_run, would be accepted)")
    dry_run: bool = False
    motion: Dict[str, Any] = Field(description="the checked plan: kind, targets, travel, speed, warnings")
    error: Optional[str] = None
    state: Optional[RobotState] = None


class GripperResult(BaseModel):
    ok: bool
    status: str
    width_mm: float
    grasped: Optional[bool] = None
    hint: Optional[str] = None


# NOTE: no `from __future__ import annotations` here - the SDK evaluates tool signatures at runtime.
Speed = Annotated[Optional[float], Field(gt=0, le=1, description="fraction of the speed limits (0-1]")]
Timeout = Annotated[Optional[float], Field(gt=0, description="cancel the motion if not done in this time (s)")]
DryRun = Annotated[bool, Field(description="true: check IK and return the plan without moving")]
Effort = Annotated[Optional[float], Field(gt=0, description="gripper motor torque limit (N*m)")]
JointsDeg = Annotated[List[float], Field(min_length=1, max_length=8,
                                         description="J1..Jn in degrees (must match active arm DOF)")]


def _state_model(d: dict) -> RobotState:
    return RobotState(**d)


# ---------------------------------------------------------------------------- server
def build_server(service: ArmService, read_only: bool = False, own_service: bool = False,
                 toolsets=None) -> MCPServer:
    """Create the MCP server around an ArmService. own_service: close() it when the server stops.
    toolsets: subset of TOOLSETS (or "all"); default DEFAULT_TOOLSETS."""
    toolsets = parse_toolsets(toolsets)
    motion = "motion" in toolsets

    @asynccontextmanager
    async def lifespan(_server):
        try:
            yield {"service": service}
        finally:
            if own_service:
                await anyio.to_thread.run_sync(service.close)

    n = service.arm.dof
    robot_name = service.arm.config.get("name", service.arm.robot)
    mcp = MCPServer(
        name="robotune",
        title=robot_name,
        description="Robot arm control and control-parameter tuning via MCP",
        instructions=INSTRUCTIONS.format(dof=n, robot=robot_name,
                                         gripper=" with a gripper" if service.arm.has_gripper else "")
        + (TUNING_INSTRUCTIONS if "tuning" in toolsets else "") + (MOTION_INSTRUCTIONS if motion else ""),
        version=service.arm.GetCurrentSDKVersion(),
        lifespan=lifespan,
    )

    RO = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    ACT = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
    MOVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)
    DATA = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)

    def call(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except (AgentError, ValueError) as e:
            raise ToolError(str(e)) from None

    # ------------------------------------------------------------------ motion runner
    async def run_motion(ctx: Context, plan: MotionPlan, timeout_s: Optional[float]) -> MotionResult:
        mid = await anyio.to_thread.run_sync(lambda: call(service.start, plan))
        t0 = time.monotonic()
        try:
            while True:
                p = service.motion_progress(plan, mid, t0)
                if p is None:
                    break
                if timeout_s is not None and time.monotonic() - t0 > timeout_s:
                    await anyio.to_thread.run_sync(service.cancel)
                    raise ToolError(f"motion did not finish within {timeout_s} s and was cancelled (arm holding)")
                await ctx.report_progress(round(p, 3), 1.0, plan.description)
                await anyio.sleep(0.1)
        except anyio.get_cancelled_exc_class():
            # The client cancelled the request: brake the arm. Shielded so the brake is sent.
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(service.cancel)
            raise
        res = await anyio.to_thread.run_sync(service.finish, plan, mid)
        await ctx.report_progress(1.0, 1.0, "done" if res["ok"] else "failed")
        return MotionResult(ok=res["ok"], motion=res["motion"], error=res.get("error"),
                            state=_state_model(res["state"]))

    async def motion_tool(ctx, make_plan, dry_run: bool, timeout_s: Optional[float]) -> MotionResult:
        plan = await anyio.to_thread.run_sync(lambda: call(make_plan))
        if dry_run:
            return MotionResult(ok=True, dry_run=True, motion=plan.summary())
        return await run_motion(ctx, plan, timeout_s)

    # ------------------------------------------------------------------ observation tools
    @mcp.tool(title="Robot info", annotations=RO)
    def get_robot_info() -> Dict[str, Any]:
        """Static description: active robot profile, driver, port, units, frames, joint limits, rest pose,
        gripper range, named poses, and recordings. Read before planning motions."""
        return service.info()

    @mcp.tool(title="Robot state", annotations=RO)
    def get_state() -> RobotState:
        """Current state: arm state + hint for the next step, joint angles, TCP pose, gripper, faults, last motion."""
        return _state_model(service.state())

    @mcp.tool(title="Motor diagnostics", annotations=RO)
    def get_motor_diagnostics() -> List[Dict[str, Any]]:
        """Per-motor position, velocity, torque, error flags, temperatures, bus voltage, feedback age."""
        return service.motors()

    @mcp.tool(title="List robots", annotations=RO)
    def list_robot_profiles() -> List[str]:
        """Available bundled and user robot profiles (can be passed to `connect`)."""
        return list_robots()

    if motion:
        @mcp.tool(title="Forward kinematics", annotations=RO)
        def forward_kinematics(joints_deg: JointsDeg) -> Dict[str, Any]:
            """TCP pose for one angle per joint (deg). Does not move."""
            return call(service.forward_kinematics, joints_deg)

        @mcp.tool(title="Named poses", annotations=RO)
        def list_poses() -> Dict[str, Any]:
            """Named poses (joint angles + TCP pose). 'rest' is built in."""
            return service.list_poses()

        @mcp.tool(title="Recordings", annotations=RO)
        def list_recordings() -> List[Dict[str, Any]]:
            """Teach recordings that play_recording can replay."""
            return service.list_recordings()

    @mcp.tool(title="Recent events", annotations=RO)
    def get_events() -> List[str]:
        """Controller events since the last call (state changes, faults, finished motions)."""
        return service.recent_events()

    # ------------------------------------------------------------------ safety stop tools (always available)
    @mcp.tool(title="STOP", annotations=ACT)
    def stop() -> ActionResult:
        """Stop immediately: brake and hold the arm softly with gravity compensation (state DAMPING).
        Use recover to continue."""
        return ActionResult(**service.stop())

    @mcp.tool(title="Cancel motion", annotations=ACT)
    def cancel_motion() -> ActionResult:
        """Brake the running motion smoothly and keep holding (stays ENABLED, no fault)."""
        return ActionResult(**service.cancel())

    if not read_only:
        # -------------------------------------------------------------- lifecycle
        @mcp.tool(title="Connect / switch mode", annotations=ACT)
        def connect(
            hardware: Annotated[bool, Field(description="true: real hardware (or emulated CAN); false: simulator")] = False,
            port: Annotated[Optional[str], Field(description="serial device, CAN interface (e.g. can0), or 'emulated'")] = None,
            robot: Annotated[Optional[str], Field(description="robot profile name (see list_robot_profiles)")] = None,
            gripper: Annotated[Optional[str], Field(description="dex1_dds | piper_can | mit_can | sim | none")] = None,
            sim_realistic: Annotated[bool, Field(description="simulator only: add 4 ms delay, 1.6x friction, 0.4 kg payload")] = False,
            enable: Annotated[Optional[bool], Field(description="true to enable immediately; default enables simulator only")] = None,
        ) -> Dict[str, Any]:
            """Connect or switch between simulator and real hardware, port, gripper, or robot profile."""
            return call(service.connect, hardware=hardware, port=port, robot=robot, gripper=gripper,
                        sim_realistic=sim_realistic, enable=enable)

        @mcp.tool(title="Enable arm", annotations=ACT)
        def enable_arm() -> ActionResult:
            """Power the joints and hold the current pose (state IDLE -> ENABLED). Needed before any motion."""
            return ActionResult(**call(service.enable))

        @mcp.tool(title="Recover", annotations=ACT)
        def recover() -> ActionResult:
            """Resume after stop or a soft fault (DAMPING -> ENABLED), holding where the arm is now."""
            return ActionResult(**call(service.recover))

        @mcp.tool(title="Reset faults", annotations=ACT)
        def reset_faults() -> ActionResult:
            """Clear latched motor faults (ERROR -> DAMPING). Call recover afterwards."""
            return ActionResult(**call(service.reset_faults))

        @mcp.tool(title="Disable arm (release torque)", annotations=MOVE)
        def disable_arm() -> ActionResult:
            """Release all joint torque (state -> IDLE). Prefer stop if the arm is unsupported."""
            return ActionResult(**call(service.disable))

        # -------------------------------------------------------------- motion toolset
        if motion:
            @mcp.tool(title="Move joints", annotations=MOVE)
            async def move_joints(
                joints_deg: JointsDeg,
                ctx: Context,
                speed: Speed = None,
                duration_s: Annotated[Optional[float], Field(gt=0, description="slow down to this duration")] = None,
                dry_run: DryRun = False, timeout_s: Timeout = None) -> MotionResult:
                """Synchronized joint-space move to one angle per joint (deg)."""
                return await motion_tool(ctx, lambda: service.plan_joints(joints_deg, speed, duration_s), dry_run, timeout_s)

            @mcp.tool(title="Move to pose", annotations=MOVE)
            async def move_to_pose(
                xyz_m: Annotated[List[float], Field(min_length=3, max_length=3, description="x, y, z in meters")],
                rpy_deg: Annotated[List[float], Field(min_length=3, max_length=3, description="roll, pitch, yaw in deg")],
                ctx: Context,
                linear: Annotated[bool, Field(description="true: straight TCP line; false: joint move")] = False,
                speed: Speed = None,
                duration_s: Annotated[Optional[float], Field(gt=0)] = None,
                dry_run: DryRun = False, timeout_s: Timeout = None) -> MotionResult:
                """Move the TCP to a pose in the base frame. linear=true for straight-line approach/retreat."""
                return await motion_tool(ctx, lambda: service.plan_pose(xyz_m, rpy_deg, linear, speed, duration_s),
                                         dry_run, timeout_s)

            @mcp.tool(title="Move relative", annotations=MOVE)
            async def move_relative(
                ctx: Context,
                dx_m: float = 0.0, dy_m: float = 0.0, dz_m: float = 0.0,
                droll_deg: float = 0.0, dpitch_deg: float = 0.0, dyaw_deg: float = 0.0,
                frame: Annotated[str, Field(pattern="^(base|tool)$",
                                            description="'base': offsets along base axes; 'tool': along the gripper axes")] = "base",
                speed: Speed = None, dry_run: DryRun = False, timeout_s: Timeout = None) -> MotionResult:
                """Straight-line TCP offset from the current pose (e.g. dz_m=-0.05 lowers the gripper 5 cm)."""
                return await motion_tool(ctx, lambda: service.plan_relative(dx_m, dy_m, dz_m, droll_deg, dpitch_deg,
                                                                            dyaw_deg, frame, speed), dry_run, timeout_s)

            @mcp.tool(title="Move to named pose", annotations=MOVE)
            async def move_to_named_pose(
                name: str, ctx: Context,
                speed: Speed = None, dry_run: DryRun = False, timeout_s: Timeout = None) -> MotionResult:
                """Joint move to a saved pose (see list_poses; 'rest' always exists)."""
                return await motion_tool(ctx, lambda: service.plan_named(name, speed), dry_run, timeout_s)

            @mcp.tool(title="Play recording", annotations=MOVE)
            async def play_recording(
                name: str, ctx: Context,
                speed: Speed = None, dry_run: DryRun = False, timeout_s: Timeout = None) -> MotionResult:
                """Replay a teach recording (moves to its first point first; gripper actions are replayed too)."""
                return await motion_tool(ctx, lambda: service.plan_playback(name, speed), dry_run, timeout_s)

            # -------------------------------------------------------------- gripper
            @mcp.tool(title="Gripper width", annotations=MOVE)
            def gripper_move(
                width_mm: Annotated[float, Field(ge=0, description="finger opening in mm (0 = closed)")],
                effort_nm: Effort = None) -> GripperResult:
                """Move the fingers to an opening width and wait."""
                return GripperResult(**call(service.gripper, width_mm, effort_nm))

            @mcp.tool(title="Open gripper", annotations=MOVE)
            def gripper_open() -> GripperResult:
                """Open the fingers fully."""
                return GripperResult(**call(service.gripper, None, None))

            @mcp.tool(title="Grasp", annotations=MOVE)
            def grasp(effort_nm: Effort = None,
                      min_width_mm: Annotated[float, Field(ge=0)] = 0.0) -> GripperResult:
                """Close with a torque limit and report whether an object was caught (grasped=true) or missed."""
                return GripperResult(**call(service.grasp, effort_nm, min_width_mm))

            # -------------------------------------------------------------- poses + teach
            @mcp.tool(title="Save pose", annotations=DATA)
            def save_pose(name: str, overwrite: bool = False) -> Dict[str, Any]:
                """Store the current arm pose under a name for move_to_named_pose."""
                return call(service.save_pose, name, overwrite)

            @mcp.tool(title="Delete pose", annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True,
                                                                        idempotent_hint=True, open_world_hint=False))
            def delete_pose(name: str) -> Dict[str, Any]:
                """Delete a saved pose."""
                return call(service.delete_pose, name)

            @mcp.tool(title="Start teach mode", annotations=ACT)
            def teach_start(record: bool = True) -> Dict[str, Any]:
                """Make the arm hand-guidable (gravity compensated) so a person can demonstrate a motion,
                optionally recording it. Call teach_stop when done."""
                return call(service.teach_start, record)

            @mcp.tool(title="Stop teach mode", annotations=ACT)
            def teach_stop(save_as: Annotated[Optional[str], Field(description="recording name")] = None
                           ) -> Dict[str, Any]:
                """Leave teach mode (arm holds where it is) and optionally save the recording."""
                return call(service.teach_stop, save_as)

            @mcp.tool(title="Simulator: place object", annotations=DATA)
            def sim_place_object(width_mm: Annotated[float, Field(description="object width; < 0 removes it")]) -> Dict[str, Any]:
                """Simulation only: put an object of this width between the fingers so grasp can succeed."""
                if service.hardware or service.arm.sim is None:
                    raise ToolError("sim_place_object only applies in simulator mode")
                if not service.arm.has_gripper:
                    raise ToolError("no gripper configured")
                service.arm.sim.set_object_width(width_mm / 1000.0)
                return {"ok": True, "object_width_mm": width_mm if width_mm >= 0 else None}

    # ------------------------------------------------------------------ tuning + data toolsets
    if "tuning" in toolsets or "data" in toolsets:
        mcp_tuning.register(mcp, service, toolsets=toolsets, read_only=read_only,
                            RO=RO, ACT=ACT, MOVE=MOVE, DATA=DATA)

    # ------------------------------------------------------------------ resources
    def _json(d) -> str:
        return json.dumps(d, indent=1, ensure_ascii=False, default=str)

    @mcp.resource("robotune://robot/info", name="robot-info", title="Robot description", mime_type="application/json")
    def res_info() -> str:
        return _json(service.info())

    @mcp.resource("robotune://robot/state", name="robot-state", title="Live robot state", mime_type="application/json")
    def res_state() -> str:
        return _json(service.state())

    urdf = (service.arm.config.get("visual") or {}).get("urdf")
    if urdf:
        @mcp.resource("robotune://robot/urdf", name="urdf", title="Arm URDF", mime_type="application/xml")
        def res_urdf() -> str:
            cur_urdf = (service.arm.config.get("visual") or {}).get("urdf")
            if not cur_urdf:
                return ""
            return (Path(service.arm.config.get("profile_dir", ".")) / cur_urdf).read_text()

    # ------------------------------------------------------------------ prompts
    if motion:
        @mcp.resource("robotune://poses", name="poses", title="Named poses", mime_type="application/json")
        def res_poses() -> str:
            return _json(service.list_poses())

        @mcp.prompt(title="Pick and place")
        def pick_and_place(object_description: str, place_description: str) -> str:
            """Step-by-step plan for picking an object and placing it elsewhere."""
            return (f"Pick up {object_description} and place it {place_description} with the robot arm.\n"
                    "Steps: get_robot_info, get_state, enable_arm if IDLE. gripper_open. Move above the object "
                    "(move_to_pose, gripper pointing down: rpy_deg about [180, 0, yaw]) about 10 cm higher than the grasp "
                    "height; check with dry_run first if unsure. Descend with move_relative (straight line). grasp; if "
                    "grasped is false, open, rise, re-check the position. Rise 10 cm, move above the place location, "
                    "descend, gripper_open, rise. Report each step's result.")

    return mcp


# ---------------------------------------------------------------------------- CLI
def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(prog="robotune-mcp", description="MCP server for tuning and operating a robot arm (robotune robot profiles)")
    ap.add_argument("--robot", help="robot profile (default: unitree_r1_7a or `robot:` in your config)")
    ap.add_argument("--hardware", action="store_true", help="connect to the real arm at startup (can also switch at runtime via connect)")
    ap.add_argument("--config", help="YAML config (default: bundled + ~/.config/robotune/robotune.yaml)")
    ap.add_argument("--port", help="serial device or CAN interface override")
    ap.add_argument("--gripper", choices=["dex1_dds", "piper_can", "mit_can", "sim", "none"],
                    help="gripper backend override")
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1", help="streamable-http bind address")
    ap.add_argument("--http-port", type=int, default=8765, help="streamable-http port")
    ap.add_argument("--allow-remote", action="store_true",
                    help="allow binding a non-loopback address (there is no authentication: use a trusted network)")
    ap.add_argument("--read-only", action="store_true",
                    help="observation, data analysis and stop only: no motion, no parameter changes")
    ap.add_argument("--toolsets", default=",".join(DEFAULT_TOOLSETS),
                    help=f"comma-separated subset of {','.join(TOOLSETS)}, or 'all' (default: %(default)s)")
    ap.add_argument("--sim-realistic", action="store_true",
                    help="simulator with typical real-arm imperfections (4 ms latency, 1.6x friction, 0.4 kg payload)")
    ap.add_argument("--data-dir", help="named poses and recordings directory (default ~/.local/share/robotune)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    # stdout belongs to the protocol on stdio: log to stderr only.
    logging.basicConfig(stream=sys.stderr, level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if args.transport == "streamable-http" and not _is_loopback(args.host) and not args.allow_remote:
        sys.exit(f"error: refusing to serve robot control on {args.host} without --allow-remote "
                 "(the server has no authentication)")

    try:
        toolsets = parse_toolsets(args.toolsets)
    except ValueError as e:
        sys.exit(f"error: {e}")
    ov: Dict[str, Any] = {}
    if args.sim_realistic and not args.hardware:
        ov["sim"] = dict(REALISTIC_SIM)
    try:
        service = ArmService.open(sim=not args.hardware, config=args.config, port=args.port, gripper=args.gripper,
                                  robot=args.robot,
                                  overrides=ov or None, data_dir=Path(args.data_dir) if args.data_dir else None)
    except (AgentError, RuntimeError, ValueError) as e:
        sys.exit(f"error: {e}")
    if args.sim_realistic and not args.hardware and service.arm.sim is not None:
        service.arm.sim.set_true_payload(*REALISTIC_PAYLOAD)
    log.info("robotune MCP server: %s, robot %s, transport %s", "HARDWARE" if args.hardware else "simulation",
             service.arm.robot, args.transport)
    server = build_server(service, read_only=args.read_only, own_service=True, toolsets=toolsets)
    try:
        if args.transport == "stdio":
            server.run("stdio")
        else:
            server.run("streamable-http", host=args.host, port=args.http_port)
    finally:
        if service.arm.get_connect_status():
            service.close()


if __name__ == "__main__":  # pragma: no cover
    main()
