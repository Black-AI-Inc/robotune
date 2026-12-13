# robotune: control-parameter tuning for robot arms, built for AI agents

English | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

<p align="center">
  <a href="docs/img/robotune-promo.mp4">
    <img src="docs/img/robotune-promo.gif" width="320" alt="RoboTune demo: AI agent tuning a real robot arm to 73% lower tracking error" />
  </a>
  <br />
  <sub>AI agent tuning a real arm: figure-8 tracking error reduced from 7.08 mm to 1.92 mm (−73%) · <a href="docs/img/robotune-promo.mp4">Watch full-resolution MP4</a></sub>
</p>

![robotune — AI-agent control-parameter tuning for robot arms](docs/img/overview.png)

robotune lets AI agents (Claude, Cursor, or any MCP host), scripts, or engineers **tune a robot arm's control parameters**—joint gains, feed-forward terms, friction compensation, hold integrators, and teach-mode damping.

- **Agent-readable telemetry.** Every experiment records the control loop at full rate, then summarizes it into physical metrics instead of raw CSV dumps: tracking error, overshoot, settling time, oscillation, steady-state error, chatter, and model mismatch. Each metric carries a plain-English hint pointing to the parameter to adjust. External logs (CSV / TSV) can be imported and analyzed the same way.
- **Versioned parameters.** Every change creates a revision with a note and its measured cost. Rolling back takes one call, and any fault during an experiment automatically restores the last working parameters.
- **Built-in optimization.** Run Bayesian optimization, Nelder–Mead, coordinate search, random search, or optional Optuna in the background—or step through candidates one by one with the agent evaluating each trial.

Use robotune via its MCP server (`robotune-mcp`), the `robotune` CLI, or the Python API. The MCP server also exposes motion, gripper, and drag-teaching tools.

![Bayesian search on J2: step response and tracking error before and after, and the best-cost curve](docs/img/tuning_search.png)

<sub>16 trials of Bayesian search over J2's kp, kd, and hold integrator on real hardware.</sub>

Underneath the tuning layer is a configurable C++ real-time control loop (20–1000 Hz depending on your robot and bus) built for **joint-module arms**—motors that accept an impedance command every tick (`τ = kp·(q* − q) + kd·(q̇* − q̇) + τff`, often called "MIT mode"). It ships with RNEA dynamics, jerk-limited trajectories, IK, drag teaching, a physics simulator, and a 3D debugger GUI. The default profile targets the **Unitree R1-7A 7-DOF arm with the DEX1-1 gripper**, and new arms can be added via YAML profiles without writing C++.

| Live 3D control & real-time telemetry | Parameter tuning & revision history (light theme) |
|---|---|
| ![](docs/img/debugger_01_joints_movej.jpg) | ![](docs/img/debugger_06_params_light.jpg) |

<sub>Bundled Qt 3D debugger GUI ([more screenshots & usage](#debugger-gui)).</sub>

---

## Contents

- [Quick start](#quick-start)
- [How tuning works](#how-tuning-works)
- [MCP server](#mcp-server)
- [Python and the command line](#python-and-the-command-line)
- [Tunable parameters](#tunable-parameters)
- [Supported robots](#supported-robots)
- [Installation](#installation)
- [Using the R1-7A + DEX1-1](#using-the-r1-7a--dex1-1)
- [Adding a robot](#adding-a-robot)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Safety](#safety)
- [Debugger GUI](#debugger-gui)
- [Contributing](#contributing)
- [License](#license)

---

## Quick start

Get the MCP server running with your coding agent in three steps—everything runs on the built-in physics simulator first, with no hardware required.

### 1. Install `robotune` with MCP support

```bash
sudo apt install -y build-essential cmake libeigen3-dev libyaml-cpp-dev
git clone https://github.com/Black-AI-Inc/robotune.git
cd robotune
pip install ".[mcp]"          # compiles the C++ core + installs robotune-mcp (Python >= 3.10)
which robotune-mcp            # copy this full path if you installed inside a virtualenv / conda env
```

### 2. Add `robotune-mcp` to your coding agent

- **Claude Code:**
  ```bash
  claude mcp add robotune -- "$(which robotune-mcp)" --sim-realistic
  ```
- **Codex CLI:**
  ```bash
  codex mcp add robotune -- "$(which robotune-mcp)" --sim-realistic
  ```
- **Cursor, Windsurf, VS Code, Claude Desktop, or Antigravity** (add to `mcpServers` JSON—replace `command` with the full `which robotune-mcp` path if inside a venv):
  ```json
  {
    "mcpServers": {
      "robotune": {
        "command": "robotune-mcp",
        "args": ["--sim-realistic"]
      }
    }
  }
  ```

`--sim-realistic` intentionally adds unmodeled real-world imperfections—4 ms latency, 1.6× modeled friction, and an unknown 0.4 kg payload—so the agent has genuine tracking error to tune away.

### 3. Ask your coding agent to tune

Once connected, prompt your agent naturally in chat:

> *Check the arm state, run a 15° step test on joint 2 to measure the baseline, diagnose any overshoot or chatter, optimize kp, kd, and the hold integrator, and plot the before/after comparison.*

Under the hood, the agent calls MCP tools directly:

1. `get_state` and `list_params`: reads joint angles, current gains, units, and allowed parameter ranges.
2. `run_experiment {"kind": "step", "joints": [2], "amplitude_deg": 15}`: captures full-rate telemetry and returns physical metrics plus diagnostics.
3. `set_params` / `tune_start` / `tune_status`: iterates over `control.kp[2]`, `control.kd[2]`, and `control.ki`, auto-rolling back if a fault occurs.
4. `compare_sessions` and `plot_session`: summarizes numerical gains and renders an inline PNG curve in your chat.

**Switching to real hardware** needs no config edit—either start `robotune-mcp` with `--hardware` or tell your agent in chat: *"Connect to my real OpenArm on `can0` (`openarm_v1`), enable the arm, and run a baseline step on joint 2."* It calls `connect(hardware=True, robot="openarm_v1", port="can0")` and `enable_arm` automatically.

Or run the exact same Bayesian search from the CLI without an agent:

```bash
robotune tune --sim-realistic --joints 2 --amplitude 15 --speed 1 \
              --param control.kp:2:100:400 --param control.kd:2:0.3:4 --param control.ki:0:6 --budget 16
robotune history --limit 5           # revisions, notes, costs, tags
robotune export <revision>           # export parameters as a YAML config
```

---

## How tuning works

**Experiments** are repeatable motion primitives. Because identical settings always execute the same trajectory, results are directly comparable across parameter revisions.

| Kind | Motion | What it tests |
|---|---|---|
| `step` | listed joints move by `amplitude_deg` and return | gains: overshoot, settling time, stiffness |
| `sine` | sinusoidal sweep on listed joints | bandwidth: gain and phase lag at `freq_hz` |
| `hold` | holds still for `hold_s` | steady-state error, chatter, static model mismatch |
| `path` | traverses user waypoints and returns | task-like multi-axis trajectories |

**Features** computed per joint: tracking error, rise time, overshoot / undershoot, settling time, oscillations and ringing frequency, estimated damping ratio, steady-state error, chatter, feedback torque beyond the feed-forward model, total torque effort, direction asymmetry, and gain / phase lag for sine runs—plus a structured semantic `diagnosis` summary (`regime`, boolean flags) and actionable hints such as `J2: overshoot 12.4% of the move, zeta~0.55: underdamped - raise control.kd[2] or lower control.kp[2]`. Errors are reported in mrad (1 mrad ≈ 0.057°), durations in ms, and torques in N·m.

**Objectives** collapse these metrics into a scalar cost to minimize: `tracking` (default), `settling` (point-to-point speed), `smooth` (low chatter and effort), or custom weights like `{"settle_ms": 0.02, "overshoot_pct": 1}`.

**Search methods:**

| Method | Best for |
|---|---|
| `bayes` (default) | 1–6 parameters when trials are expensive (e.g., on hardware) |
| `nelder_mead` | local refinement around the current parameters |
| `coordinate` | one parameter at a time—small, easy-to-interpret steps |
| `random` | quick initial exploration across the full range |
| `optuna` | Optuna's TPE sampler (`pip install optuna`) |

Every search starts by measuring the current baseline, so it never finishes worse than where it began. Once done, the best candidate is applied (unless configured to restore the starting parameters).

**Step-by-step mode.** When you want an agent driving every iteration directly:

1. `search_suggest` initializes a search space and returns the first candidate.
2. `search_suggest(search_id, apply=true)` applies each subsequent candidate.
3. The agent runs `run_experiment`, evaluates the outcome, and logs it with `search_report(search_id, trial)`.

The agent can inject its own custom candidates via `search_report(changes=...)`, and open searches persist across server restarts.

**Revision history.** Revisions are stored per robot—separating simulation from hardware—under `~/.local/share/robotune/tuning/<robot>/<sim|hardware>/`. Each entry snapshots the note, full parameter dictionary, and all experiment results run on it. Reference revisions by ID, tag, `head`, `head~N`, or `best:<experiment>`. Rollbacks append a new revision rather than rewriting history, and `export` saves a standalone YAML usable with `--config`.

**Guardrails & fault handling.** Enforced across agents, scripts, automated searches, and the GUI:

- **Parameter bounds:** Every parameter has hard controller bounds, and `tuning.gain_range` sets the search window (by default `0.5–2×` the profile `kp` / `kd` on hardware, `0.1–4×` in simulation). Out-of-bounds edits return the allowed interval so the agent adjusts immediately.
- **Joint limits:** Every planned experiment checks joint limits across the trajectory before motion starts (`max_amplitude_deg: 45`, `max_speed: 1.0` defaults—no artificial speed caps or workspace box throttling).
- **Automatic rollback on fault:** Any fault during an experiment flags that revision as faulted, transitions into a damped gravity-compensated hold, and restores the last working parameters (`auto_rollback: true`). Operator stops (`stop` / `cancel_motion`) never penalize a revision.

---

## MCP server

`robotune-mcp` starts in simulation by default so coding agents can explore safely out of the box, and exposes a runtime `connect` tool to switch between simulation, `--sim-realistic`, any robot profile, and real hardware without restarting the host.

**Startup options:**

```bash
robotune-mcp                                                # simulator, all toolsets, stdio
robotune-mcp --sim-realistic                                # simulator with latency, extra friction, unmodeled payload
robotune-mcp --robot openarm_v1 --hardware --port can0      # connect directly to real hardware on startup
robotune-mcp --toolsets tuning,data                         # tuning & data tools only (omit motion tools)
robotune-mcp --read-only                                    # inspection, analysis, history, and stop only
robotune-mcp --transport streamable-http --http-port 8765   # local HTTP on 127.0.0.1
```

**Installing inside a virtualenv?** Desktop/IDE hosts (Cursor, Windsurf, VS Code, Claude Desktop, Antigravity) often run without activating your shell environment. Either point `"command"` to the full path printed by `which robotune-mcp`, or invoke your venv's Python directly:

```json
{
  "mcpServers": {
    "robotune": {
      "command": "/path/to/venv/bin/python",
      "args": ["-m", "robotune.agent.mcp_server", "--sim-realistic"]
    }
  }
}
```

For remote/Docker setups or shared sessions, launch `robotune-mcp --transport streamable-http --http-port 8765` and connect your MCP client to `http://127.0.0.1:8765/mcp` (pass `--allow-remote` only on a trusted LAN, as HTTP transport has no authentication).

**Toolsets.** All three optional toolsets are enabled by default; filter with `--toolsets`. Core tools are always loaded.

| Toolset | Tools |
|---|---|
| core | `get_robot_info`, `get_state`, `get_motor_diagnostics`, `list_robot_profiles`, `get_events`, `connect`, `stop`, `cancel_motion`, `enable_arm`, `recover`, `reset_faults`, `disable_arm` |
| `tuning` | `list_params`, `get_params`, `set_params`, `rollback`, `param_history`, `param_diff`, `tag_revision`, `export_params`, `run_experiment`, `tune_start`, `tune_status`, `tune_stop`, `list_searches`, `search_suggest`, `search_report` |
| `data` | `record_start`, `record_stop`, `import_log`, `list_sessions`, `analyze_session`, `get_signals`, `compare_sessions`, `plot_session` (diagnostic PNG), `plot_compare` (before/after PNG) |
| `motion` | `move_joints`, `move_to_pose`, `move_relative`, `move_to_named_pose`, `play_recording`, `forward_kinematics`, `gripper_move` / `gripper_open` / `grasp`, `save_pose` / `delete_pose` / `list_poses`, `teach_start` / `teach_stop`, `list_recordings`, `sim_place_object` |

The server also exposes live resources (`robotune://robot/info`, `.../state`, `.../urdf`, `robotune://poses`, `robotune://tuning/params`, `.../history`) and built-in prompts (`tune_joint`, `diagnose_tracking`, `pick_and_place`). Long-running motions and experiments stream progress notifications, and cancelling a request immediately halts or brakes the arm.

By design, `robotune-mcp` avoids intrusive agent rate limits, artificial speed throttling, workspace bounding-box rejections, confirmation popups, and audit-log files so coding agents can execute smooth motions and multi-trial tuning loops uninterrupted. Real C++ controller limits and fault-triggered damped baseline-gravity hold stay active on every tick; keep an attentive operator and physical power switch within reach when running hardware.

---

## Python and the command line

```python
from robotune import Arm
from robotune.tuning import Tuner

arm = Arm(sim=True)
arm.ConnectPort(); arm.EnableArm()
tuner = Tuner(arm)

step = {"kind": "step", "joints": [2], "amplitude_deg": 10}
base = tuner.experiment(step)                            # metrics, diagnostics, cost
print(base["cost"], base["analysis"]["observations"])

tuner.set({"control.kd[2]": 1.8, "control.ki": 2.0}, note="less overshoot")
print(tuner.experiment(step)["cost"])
tuner.rollback("head~1")                                 # revision ID or tag also accepted

job = tuner.start_search([{"param": "control.kp", "joint": 2, "lo": 100, "hi": 400},
                          {"param": "control.kd", "joint": 2, "lo": 0.5, "hi": 3.0}],
                         experiment=step, objective="tracking", budget=20, method="bayes")
print(tuner.wait_search(job)["best"])
tuner.export("head", "j2-tuned")                         # ~/.local/share/robotune/tuning/<robot>/sim/exports/j2-tuned.yaml
```

CLI commands (omit `--hardware` to run on the built-in simulator):

```
robotune robots                              # list bundled profiles and drivers
robotune [--robot NAME] info                 # dump config, kinematics model, and joint limits
robotune [--hardware] status                 # read-only: zero torque, prints angles, temps, errors
robotune [--hardware] demo                   # run a short motion demo
robotune [--hardware] teach --out t.json     # record a hand-guided drag-teach trajectory
robotune [--hardware] play t.json --speed 0.5
robotune --hardware calib-tcp                # interactive pivot calibration for TCP
robotune [--hardware] gravity-check          # compare model gravity torques against measured effort
robotune [--hardware] experiment --experiment step --joints 2 --amplitude 10
robotune [--hardware] tune --param control.kp:2:100:400 --param control.ki:0:5 --budget 20
robotune [--hardware] history | export       # inspect revision history or export a YAML config
robotune analyze log.csv                     # inspect logs from robotune or external controllers
robotune plot log.csv [--compare b.csv]      # interactive HTML report (or --out fig.png)
```

**Analyzing external logs.** `robotune analyze`, the `import_log` MCP tool, and `robotune.tuning.read_csv` accept any CSV / TSV containing timestamps plus measured and target joint positions—such as PlotJuggler exports, rosbag CSVs, or logs from your existing controller.

- Common column conventions are auto-detected (`q1`, `q_ref1`, `joint2_pos`, `j3_target`, `/joint_states/joint_2/position`, etc.), or you can map them explicitly: `--map t=time --map q=a1,a2 --map q_ref=c1,c2`.
- Time units and degrees vs. radians are inferred automatically, or overridden with `--time-unit` / `--angles`.
- Missing signals stay empty; metrics that rely on them are omitted and noted in the report.

---

## Tunable parameters

Every parameter below updates live on the next control cycle. Per-joint fields accept either a list (one value per joint) or `name[j]` (1-indexed) to target a single joint.

| Name | Per joint | Unit | Description |
|---|---|---|---|
| `control.kp` | yes | N·m/rad | position stiffness |
| `control.kd` | yes | N·m·s/rad | velocity damping |
| `control.gravity_ratio` | | – | scale factor on gravity compensation |
| `control.inertia_ff_ratio` | | – | scale factor on inertia feed-forward |
| `control.friction_ff_ratio` | | – | scale factor on friction feed-forward |
| `control.tau_ff_max` | yes | N·m | clamp on total feed-forward torque |
| `control.lead_limit` | | rad | max allowed tracking lead between `q_ref` and `q` |
| `control.ki`, `control.integral_limit_nm`, `control.integral_settle_s` | | 1/s, N·m, s | hold integrator: gain, torque clamp, settle delay before integrating |
| `friction.coulomb`, `friction.viscous` | yes | N·m, N·m·s/rad | Coulomb + viscous friction model |
| `friction.v_eps` | | rad/s | tanh smoothing width around zero velocity |
| `teach.kd_min`, `teach.kd_max` | yes | N·m·s/rad | drag-teaching damping at high speed / at rest |
| `teach.v_ref`, `teach.kd_alpha`, `teach.friction_comp_ratio` | | rad/s, –, – | drag-teaching damping transition, EMA smoothing, friction compensation |
| `limits.joint_vel`, `limits.joint_acc`, `limits.joint_jerk` | yes | rad/s, rad/s², rad/s³ | trajectory limits (can only be lowered at runtime) |

Operator guardrails live under `tuning:` in your config:

```yaml
tuning:
  gain_range: {sim: [0.1, 4.0], hardware: [0.5, 2.0]}   # allowed kp / kd multiplier vs. robot profile
  max_rel_change: null                                 # optional max step per change, e.g. 0.3 (default: none)
  experiment:
    max_amplitude_deg: 45
    max_speed: 1.0
  max_trials: 300
  auto_rollback: true
  auto_recover: {sim: true, hardware: false}
  on_start: profile                                    # or "head" to restore the latest revision on startup
```

---

## Supported robots

| Profile | Arm | Driver | Gripper | Hardware status |
|---|---|---|---|---|
| `unitree_r1_7a` (default) | Unitree R1-7A, 7 DOF | `unitree_serial` (RS485) | DEX1-1 over DDS | Tested on hardware |
| `openarm_v1` | OpenArm v1.0, 7 DOF | `mit_can` (SocketCAN CAN-FD 1/5 Mbps) | `parallel_link` (`mit_can`, DM4310) | Tested on hardware |
| `agilex_piper` | AgileX PiPER, 6 DOF | `piper_can` (SocketCAN 1 Mbps) | Parallel gripper (`piper_can`) | Protocol & simulator only |
| `i2rt_yam` | I2RT YAM v1, 6 DOF | `mit_can` (SocketCAN 1 Mbps) | `linear_4310` (`mit_can`, DM4310) | Protocol & simulator only |
| `example_6dof` | template for your own 6-DOF arm | `mit_can` (SocketCAN) | none | Template |

> **Hardware verification & compatibility note:** While `robotune` ships profiles and drivers for several arms out of the box, **only the Unitree R1-7A and OpenArm v1.0 have actually been run on physical hardware so far**. `agilex_piper` and `i2rt_yam` were written from vendor protocol specifications and verified only in simulation and against the built-in bus emulators. Depending on your SDK version, motor firmware, or control interface, you may need a thin compatibility wrapper or adapter (or tweaks to the profile and `ArmTransport` driver) to connect `robotune` to your setup—see [Adding a robot](#adding-a-robot). If you test a profile on hardware or add a new integration, pull requests and issues are very welcome.

`mit_can` supports Mini Cheetah and Damiao MIT-mode actuators over classic CAN and CAN-FD (`can_fd: true`), along with MIT-mode CAN grippers (`gripper.backend: mit_can`). `piper_can` implements the AgileX PiPER CAN V2 MIT protocol (`0x15A`–`0x15F`) and parallel gripper (`0x159`/`0x2A8`). Setting `port: emulated` runs the built-in protocol emulators for both drivers, so you can test profiles before touching hardware.

robotune requires joint actuators that accept position, velocity, `kp`, `kd`, and torque feed-forward commands every control cycle. Closed-controller arms that only accept position or velocity setpoints (typical of most industrial manipulators) are not supported, as gravity compensation, drag teaching, and torque feed-forward cannot run over those interfaces.

---

## Installation

Requires Linux, CMake ≥ 3.16, GCC ≥ 9, Eigen3, `yaml-cpp`, and Python ≥ 3.9 with `numpy` and `pyyaml`.

```bash
sudo apt install -y build-essential cmake libeigen3-dev libyaml-cpp-dev
git clone https://github.com/Black-AI-Inc/robotune.git
cd robotune
pip install .                # or: uv pip install .
pip install ".[mcp]"         # MCP server for AI agents (Python >= 3.10)
pip install ".[debugger]"    # Qt 3D debugger GUI
pip install ".[optuna]"      # optional: Optuna TPE search backend
```

- **DEX1-1 gripper:** requires [`unitree_sdk2`](https://github.com/unitreerobotics/unitree_sdk2) in `/usr/local`. Without it, everything builds and runs normally with the simulated gripper.
- **Permissions:** Serial buses require `dialout` group membership. For real-time scheduling, grant `rtprio 90` to your user in `/etc/security/limits.conf`.

Quick verification:

```bash
robotune robots                      # list profiles and drivers
robotune demo                        # run a short simulator demo
robotune --robot example_6dof demo   # run on the 6-DOF template arm
```

```python
from robotune import Arm

with Arm(sim=True) as arm:                # connects at zero torque
    arm.EnableArm()                       # ramps into position hold
    q = arm.rest_pose.copy(); q[0] += 0.3
    arm.MoveJ(q, duration=2.0)            # joint-space move
    arm.MoveLRelative(dz=0.03)            # move TCP 3 cm straight up
    print(arm.GetArmJointMsgs())          # joint angles + gripper width
    print(arm.GetArmEndPoseMsgs())        # x y z rx ry rz
```

A C++ API is included as well—see `examples/cpp/example.cpp`.

---

## Using the R1-7A + DEX1-1

Every R1-7A unit has unique joint zero offsets, so **you must supply your own calibration file before running on hardware**. The SDK refuses to drive a physical arm with the bundled example calibration.

```bash
# 1) Calibration: generate joint_calib.txt using bin/calibrate_joints from Unitree's r1-7a_sdk
mkdir -p ~/.config/robotune && cp joint_calib.txt ~/.config/robotune/
cat > ~/.config/robotune/robotune.yaml <<'EOF'
robots:
  unitree_r1_7a:
    calibration_file: joint_calib.txt     # relative to this file
EOF
# 2) Gripper service (Unitree dex1_1_service; requires sudo; run a single instance)
sudo ./dex1_1_gripper_server --network lo
# 3) Read-only sanity check: zero torque, nothing moves
robotune --hardware status
```

```python
from robotune import Arm

arm = Arm()                           # /dev/ttyUSB3, your calibration, DEX1 over DDS
arm.ConnectPort()
arm.EnableArm()
arm.MoveJ(arm.rest_pose, speed=0.3)
arm.GripperGrasp(effort=0.5)          # -> GraspResult(grasped=True, width=0.024, ...)
arm.DisconnectPort()                  # cuts motor torque—park/support the arm first
```

**First-time hardware checklist** (keep someone ready by the arm at each step):

1. `robotune info`: confirm the serial port (default `/dev/ttyUSB3`), your calibration file path, and the gripper backend.
2. `robotune --hardware status`: verify joint angles match Unitree's SDK and check motor temperatures, bus voltage, and error flags. Nothing moves.
3. At rest, J2, J4, and J6 may sit at or just past their soft limits. That is normal—`EnableArm()` eases them smoothly back inside limits first.
4. Support the arm and run `robotune --hardware gravity-check`: static hold error should be under 5 mrad.
5. Lower `limits.joint_vel` to `0.3` in your config and run `robotune --hardware demo`.
6. Run `robotune --hardware teach` and guide the arm gently by hand. If it drifts on its own, reduce `teach.friction_comp_ratio`.
7. Measure your tool offset with `robotune --hardware calib-tcp` and save it under `tcp.xyz`.
8. Test the gripper gently with `GripperGrasp(effort=0.3)`.

**Default R1-7A profile notes:** Gains are `200 / 1.41` on J2/J4 and `100 / 1` on the remaining joints. Friction values outside J2/J4/J6, gripper inertia, and TCP offset are estimates for a right-hand R1-7A with a flange-mounted DEX1-1; adjust them if your setup differs.

---

## Adding a robot

Any serial manipulator with revolute joints driven by MIT-mode actuators can be configured in YAML without touching C++. Start from the bundled template:

```bash
mkdir -p ~/.config/robotune/robots
cp -r $(python -c "import robotune, pathlib; print(pathlib.Path(robotune.__file__).parent / 'resources/robots/example_6dof')") \
      ~/.config/robotune/robots/my_arm
```

1. **Kinematics & dynamics model:** Place your URDF under `my_arm/urdf/` (every link must define `<inertial>`) and generate `model.yaml` from the repository root. Include any flange gripper or end-effector using `--payload` so gravity compensation accounts for its mass.

   ```bash
   python tools/gen_model.py --urdf ~/.config/robotune/robots/my_arm/urdf/my_arm.urdf \
          --out ~/.config/robotune/robots/my_arm/model.yaml --name "My arm" [--payload tool.yaml]
   ```

2. **Motor & bus settings:** In `robot.yaml`, list `motor_ids` in joint order and fill in the `mit:` scaling limits **directly from your motor datasheet** (wrong limits mis-scale every command). Add a calibration file if motor zero angles or directions differ from the URDF.
3. **Initial tuning & limits:** Start with conservative `control.kp` / `kd`, `limits`, `friction.coulomb`, a safe parking pose (`ik.rest_q`, `sim.initial_q`), and `tcp`.
4. **Verify in sim and bus emulation before powering hardware:**

   ```bash
   robotune --robot my_arm info                          # model, limits, gravity torques at rest
   robotune --robot my_arm demo                          # physics simulator
   robotune --robot my_arm --port emulated demo          # real C++ driver against motor emulator
   robotune-debugger --robot my_arm                      # 3D viewer, sliders, drag teach
   sudo ip link set can0 up type can bitrate 1000000
   robotune --robot my_arm --hardware status             # zero torque, read-only check
   ```

   From there, walk through the same careful bring-up steps as the R1-7A.

To support another fieldbus or vendor SDK in C++, subclass `robotune::ArmTransport` (see `src/mit_can.cpp` and `src/piper_can.cpp`). Current scope: revolute joints only, single serial chain, up to 8 DOF.

---

## Configuration

Config layers merge in order, with later layers overriding earlier ones:

1. `python/robotune/resources/robotune.yaml`: global defaults for any arm
2. Robot profile (`robot:`): bundled, `~/.config/robotune/robots/<name>/`, or a filesystem path
3. `~/.config/robotune/robotune.yaml`: auto-loaded site file; `robots: {<name>: {...}}` blocks apply only to that robot
4. Explicit config passed via `--config` / `Arm("my.yaml")`, or `$ROBOTUNE_CONFIG` (including configs exported by `robotune export`)
5. Runtime `Arm(overrides={...})` or CLI flags such as `--robot`

Per-joint keys accept either a single scalar or a per-joint list.

| Section | Contents |
|---|---|
| `robot`, `model`, `calibration_file` | profile selection, kinematics/dynamics YAML, joint zero calibration |
| `arm` | driver, port/interface, motor IDs, bus parameters |
| `control` | loop rate (`rate_hz`, 20–1000 Hz), PD gains, feed-forward ratios, fault thresholds, hold integrator |
| `friction`, `limits`, `teach`, `ik` | friction model, motion limits, drag teaching, IK solver and rest pose |
| `tcp`, `payload`, `gripper` | tool frame, grasped payload, gripper backend |
| `sim` | simulator physics and realism parameters |
| `agent` | agent service settings such as `data_dir` for poses and recordings |
| `tuning` | tuning policy bounds (see [Tunable parameters](#tunable-parameters)) |

---

## API reference

Motion calls return `True` / `False` with details in `arm.last_error`, or raise `ArmError` if initialized with `Arm(raise_on_error=True)`. Units are radians and meters; joint indices are 1-based.

| Area | Methods |
|---|---|
| Lifecycle | `Arm(config=None, robot=None, sim=False, port=None, ...)`, `ConnectPort()` (zero torque), `EnableArm()`, `DisableArm()` (cuts torque), `EmergencyStop(release=False)`, `Recover()`, `ResetFaults()`, `DisconnectPort()`, `GetArmStatus()` |
| Joint space | `MoveJ(q, duration=None, speed=1.0, block=True)`, `MoveWaypoints([q...])`, `JointCtrl(*q)` (streaming), `wait_for_motion()`, `cancel_motion()` |
| Cartesian | `MovePose(pose)` (IK + joint move), `MoveL(pose)` (linear path), `MoveLRelative(dx, dy, dz, ..., frame="base"/"tool")`, `CartesianVelocityCtrl(...)` (teleoperation), `ForwardKinematics(q)`, `InverseKinematics(pose, seed)` |
| Gripper | `GripperCtrl(width, effort)`, `GripperOpen()`, `GripperClose(effort)`, `GripperGrasp(effort)` → `GraspResult(grasped, width, status)`, `GetGripperState()` |
| Teaching | `ZeroTorqueMode(True/False)`, `StartTeachRecording()` / `StopTeachRecording()`, `PlayTrajectory(rec_or_path, speed=1.0)` |
| State | `GetArmJointMsgs()`, `GetArmJointVelocities()`, `GetArmJointEfforts()`, `GetArmEndPoseMsgs()`, `GetMotorStates()` (temperature, voltage, errors), `GetLoopStats()` |
| Dynamics | `ComputeGravityTorques(q)`, `GetJacobian(q)`, `GetMassMatrix(q)`, `InverseDynamics(q, v, a)`, `ForwardDynamics(q, v, tau)` |
| Parameters | `GetTuning()` / `SetTuning({...})` (see [Tunable parameters](#tunable-parameters); versioned updates use `robotune.tuning.Tuner`), `SetJointPD`, `SetFeedforward`, `SetSpeedLimits`, `SetTCP`, `SetPayload`, `StartLogging(csv)` / `StopLogging()` |

---

## Safety

- **Soft & hard limits:** Every target pose and planned trajectory is validated sample-by-sample against joint limits before execution.
- **Fault holding:** Tracking errors, overspeeds, limit violations, over-temperature, stale feedback, or motor errors halt motion and transition into a **soft damped hold with baseline gravity compensation**, keeping the arm from dropping. Because the hold uses the un-tuned profile gravity model, aggressive tuning changes cannot cause the arm to collapse. Clear faults with `Recover()` or `ResetFaults()`.
- **Torque release:** Only `DisableArm()`, `EmergencyStop(release=True)`, and `DisconnectPort()` release motor torque completely.
- **Watchdog / lost link:** On the Unitree R1-7A, motors automatically stop if host packets cease. Behavior on `mit_can` and `piper_can` hardware depends on motor/arm firmware—verify in your datasheet.
- **Not a hardware E-stop:** There is no environment collision checking. Keep the arm supported during first bring-up and keep a hand on the physical power switch.

---

## Debugger GUI

```bash
pip install ".[debugger]"
sudo apt install -y libxcb-cursor0     # required by Qt on Ubuntu
robotune-debugger                      # simulator; --robot NAME, --hardware, --lang en|ja|zh, --theme light
```

A Qt desktop application for inspecting and driving the arm in English, Japanese, or Chinese, using the same UI for both simulation and hardware:

- **Toolbar:** connection toggle, enable/recover controls, live state & loop rate, and an **E-stop** button (`Esc`)
- **3D view:** live arm pose, target ghost, and TCP trace; click-and-drag links directly to jog joints
- **Live plots:** position vs. reference, tracking error, velocity, and torque with CSV export
- **Panels:** joint sliders, Cartesian jogging/moves, waypoints, drag teach & playback, gripper controls, motor diagnostics, and live parameter tuning backed by the shared **revision history**

Connecting, enabling, and disabling hardware always prompt for confirmation.

| | |
|---|---|
| ![](docs/img/debugger_02_cartesian_movel.jpg) | ![](docs/img/debugger_04_teach.jpg) |
| ![](docs/img/debugger_03_gripper_grasp.jpg) | ![](docs/img/debugger_05_diagnostics_drag.jpg) |

---

## Contributing

Contributions are welcome! Feel free to open an [issue](https://github.com/Black-AI-Inc/robotune/issues) or submit a pull request to help expand and improve `robotune`—whether that means adding robot profiles, reporting hardware test results, sharing compatibility adapters for vendor SDKs, or improving the tuning loop and drivers.

---

## License

Copyright (c) 2026 Black AI Inc. Released under the [MIT License](LICENSE).

Some bundled assets belong to their respective owners and remain under their original licenses (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)): the R1-7A, DEX1-1, AgileX PiPER, OpenArm v1.0, and I2RT YAM URDFs and meshes, the Unitree protocol test vectors, and third-party libraries such as `unitree_sdk2`.
