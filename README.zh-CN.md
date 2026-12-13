# robotune：面向 AI 智能体的机械臂控制参数调优

[English](README.md) | [日本語](README.ja.md) | 简体中文

<p align="center">
  <a href="docs/img/robotune-promo.mp4">
    <img src="docs/img/robotune-promo.gif" width="320" alt="RoboTune 真机演示：AI 智能体自动调优将跟踪误差降低 73%" />
  </a>
  <br />
  <sub>真机演示：8 字形轨迹跟踪误差从 7.08 mm 降至 1.92 mm（降低 73%）· <a href="docs/img/robotune-promo.mp4">查看高清 MP4 视频</a></sub>
</p>

![robotune — 面向 AI 智能体的机械臂控制参数调优](docs/img/overview.png)

robotune 让 AI 智能体（Claude、Cursor 或任何 MCP 客户端）、脚本或工程师来**调优机械臂的控制参数**：关节增益、前馈、摩擦模型、积分器、示教模式阻尼。

- **模型读得懂的数据**。每次实验都以控制环的全速率记录数据。智能体拿到的不是几百行 CSV，而是提取出的特征：跟踪误差、超调、调节时间、振荡、稳态误差、抖动、模型偏差。每项特征都附带一句文字观察，指出应该检查哪个参数。其他工具记录的日志（CSV / TSV）也可以导入并以同样方式分析。
- **参数版本管理**。每次修改都是一个版本，带有备注和实测代价。一次调用即可回滚；实验中出现故障时，会自动恢复上一组正常参数。
- **内置参数搜索**。贝叶斯优化、Nelder–Mead、坐标搜索和随机搜索，另可选用 Optuna。搜索可以在后台运行，也可以逐步进行，由智能体逐个测量候选值。

可以通过 MCP 服务（`robotune-mcp`）、`robotune` 命令行或 Python API 使用。MCP 服务还提供运动、夹爪和示教工具。

![J2 参数搜索结果：阶跃响应和跟踪误差的调优前后对比，以及最优代价曲线](docs/img/tuning_search.png)

<sub>在真机上对 J2 的 kp、kd 和保持积分器进行的 16 次贝叶斯搜索试验。</sub>

调优层之下是一个可配置频率的 C++ 实时控制环（20–1000 Hz，依机械臂与总线而定），面向由**关节模组**组成的机械臂。关节模组指接受阻抗指令（`τ = kp·(q* − q) + kd·(q̇* − q̇) + τff`，常称"MIT 模式"）的电机。它包括动力学、加加速度受限轨迹、逆解、拖动示教、仿真器和调试上位机。默认机器人是 **Unitree R1-7A 七轴机械臂 + DEX1-1 夹爪**。其他机械臂只需添加一个配置档，不用写代码。

| 3D 实时视图与曲线监视 | 参数调节与版本历史（浅色主题） |
|---|---|
| ![](docs/img/debugger_01_joints_movej.jpg) | ![](docs/img/debugger_06_params_light.jpg) |

<sub>内置 Qt 3D 调试上位机（[更多截图与用法](#调试上位机)）。</sub>

---

## 目录

- [快速开始](#快速开始)
- [调优原理](#调优原理)
- [MCP 服务](#mcp-服务)
- [Python 与命令行](#python-与命令行)
- [可调参数](#可调参数)
- [支持的机器人](#支持的机器人)
- [安装](#安装)
- [使用 R1-7A + DEX1-1](#使用-r1-7a--dex1-1)
- [添加机器人](#添加机器人)
- [配置](#配置)
- [API 参考](#api-参考)
- [安全](#安全)
- [调试上位机](#调试上位机)
- [参与贡献](#参与贡献)
- [许可证](#许可证)

---

## 快速开始

下面三步直接带你把 MCP 服务接入你的 coding agent。整个流程默认在内置物理仿真器中运行，不需要先接真机。

### 1. 安装 `robotune` 与 MCP 服务

```bash
sudo apt install -y build-essential cmake libeigen3-dev libyaml-cpp-dev
git clone https://github.com/Black-AI-Inc/robotune.git
cd robotune
pip install ".[mcp]"          # 编译 C++ 核心并安装 robotune-mcp（需要 Python >= 3.10）
which robotune-mcp            # 如果装在虚拟环境（venv / conda）里，记下这个完整路径
```

### 2. 在你的 coding agent 中配置 MCP

- **Claude Code：**
  ```bash
  claude mcp add robotune -- "$(which robotune-mcp)" --sim-realistic
  ```
- **Codex CLI：**
  ```bash
  codex mcp add robotune -- "$(which robotune-mcp)" --sim-realistic
  ```
- **Cursor / Windsurf / VS Code / Claude Desktop / Antigravity**（写入客户端的 `mcpServers` JSON 配置；如果装在虚拟环境里，请把 `command` 写成 `which robotune-mcp` 的完整路径）：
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

`--sim-realistic` 故意加入了真机上常见、但控制器模型不知道的偏差（4 ms 通信延迟、1.6 倍建模摩擦、未建模的 0.4 kg 负载），让智能体一上来就能发现真实的跟踪误差并把它调掉。

### 3. 直接在对话里让 agent 开始工作

配好之后，在 coding agent 对话框里直接提需求即可：

> *先检查机械臂状态，给关节 2 跑一次 15° 阶跃实验测基线，分析有没有超调或抖动，再优化 kp、kd 和保持积分器，最后把调优前后的曲线画出来对比。*

智能体会自动串联调用对应的 MCP 工具：

1. `get_state` 与 `list_params`：确认当前状态、单位（deg / m）、参数值和允许范围。
2. `run_experiment {"kind": "step", "joints": [2], "amplitude_deg": 15}`：采满全周期控制日志，提取物理特征与诊断建议。
3. `set_params` / `tune_start` / `tune_status`：调整并搜索 `control.kp[2]`、`control.kd[2]` 与 `control.ki`，一旦出现故障自动回滚到上一组正常参数。
4. `compare_sessions` 与 `plot_session`：汇总量化改进，并把前后对比图（PNG）直接发回聊天窗口。

**切到真机也不用改配置文件**：可以在启动时给 `robotune-mcp` 加上 `--hardware`，也可以直接告诉 agent *“连接到 `can0` 上的 OpenArm 真机（`openarm_v1`），使能机械臂并测试关节 2 的跟踪性能”*——它会自动调用 `connect(hardware=True, robot="openarm_v1", port="can0")` 和 `enable_arm` 完成切换。

不用智能体，也可以直接在终端运行同样的贝叶斯搜索：

```bash
robotune tune --sim-realistic --joints 2 --amplitude 15 --speed 1 \
              --param control.kp:2:100:400 --param control.kd:2:0.3:4 --param control.ki:0:6 --budget 16
robotune history --limit 5           # 版本、备注、代价、标签
robotune export <revision>           # 把参数导出为配置文件
```

---

## 调优原理

**实验**是可重复的动作。同样的设置总是同一个实验，因此可以在参数修改前后比较结果。

| 类型 | 动作 | 用途 |
|---|---|---|
| `step` | 每个指定关节移动 `amplitude_deg` 再返回 | 增益：超调、调节、刚度 |
| `sine` | 在指定关节上做正弦运动 | 带宽：`freq_hz` 处的增益和相位滞后 |
| `hold` | 静止 `hold_s` 秒 | 稳态误差、抖动、静止时的模型偏差 |
| `path` | 经过你给的路点再返回 | 接近实际任务的动作 |

**特征**（每个关节）：跟踪误差、上升时间、超调 / 欠冲、调节时间、振荡次数与振铃频率、估计阻尼比、稳态误差、抖动、反馈环在模型之外额外施加的力矩、力矩用量、正反方向非对称性，以及正弦实验的增益 / 相位。同时输出结构化的 `diagnosis` 语义判定（响应类型与状态标志）及文字诊断，例如 `J2: overshoot 12.4% of the move, zeta~0.55: underdamped - raise control.kd[2] or lower control.kp[2]`。误差单位为 mrad（1 mrad = 0.057°），时间为 ms，力矩为 N·m。

**目标函数**把特征合成一个要最小化的代价：`tracking`（默认）、`settling`（点到点）、`smooth`（抖动和力矩小），或自定义权重，如 `{"settle_ms": 0.02, "overshoot_pct": 1}`。

**搜索方法：**

| 方法 | 适用场景 |
|---|---|
| `bayes`（默认） | 1–6 个参数、单次试验代价高（真机） |
| `nelder_mead` | 从当前参数出发做局部优化 |
| `coordinate` | 一次只改一个参数：每次试验都是小而好解释的改动 |
| `random` | 先在整个范围内粗看一遍 |
| `optuna` | Optuna 的 TPE 采样器（`pip install optuna`） |

搜索总是先测量当前参数，所以结果不会比起点更差。结束时应用最优结果（也可以指定恢复起始参数）。

**逐步搜索**。为了让智能体全程参与，搜索也可以一次只走一步：

1. `search_suggest` 带上搜索空间，打开一次搜索并返回第一个候选值。
2. `search_suggest(search_id, apply=true)` 应用下一个候选值。
3. 智能体运行 `run_experiment`，查看结果，再调用 `search_report(search_id, trial)`。

智能体可以用 `search_report(changes=...)` 加入自己的候选点。未结束的搜索在服务重启后可以继续。

**历史**。版本按机器人保存，仿真和真机分开，位于 `~/.local/share/robotune/tuning/<robot>/<sim|hardware>/`。每个版本都保存备注、完整参数，以及在它上面跑过的所有实验结果。版本可以用 id、标签、`head`、`head~N` 或 `best:<实验>` 指定。回滚会新增一个版本，不改写历史。`export` 输出的 YAML 文件可以用 `--config` 加载。

**保护机制与故障回滚。** 以下规则对智能体、脚本、搜索和上位机统一生效：

- **参数范围**：每个参数都有底层控制器硬限制，同时可通过 `tuning.gain_range` 设定搜索窗口（默认真机上 `kp` / `kd` 为配置档值的 0.5–2 倍，仿真为 0.1–4 倍）。越界修改会直接返回允许区间，方便智能体立刻修正。
- **关节限位**：在任何实验或运动开始前，都会检查规划轨迹是否全部在关节限位内（实验默认上限 `max_amplitude_deg: 45`、`max_speed: 1.0`，不额外设置人为速度折扣或工作空间盒子限制）。
- **故障回滚**：实验中一旦出现故障，当前版本会被标记为故障版本，控制环切入基准重力补偿软保持，并自动回滚到上一组正常参数（`auto_rollback: true`）。操作者主动停止（`stop` / `cancel_motion`）不会算作参数故障。

---

## MCP 服务

`robotune-mcp` 默认启动在仿真模式，方便 coding agent 开箱即用；同时提供运行时 `connect` 工具，可以在同一个会话里随时切换仿真、`--sim-realistic`、不同机器人配置档或真实硬件，不需要反复改配置重启客户端。

**常用启动选项：**

```bash
robotune-mcp                                                # 仿真模式，全部工具集，stdio
robotune-mcp --sim-realistic                                # 带延迟、额外摩擦和未建模负载的仿真
robotune-mcp --robot openarm_v1 --hardware --port can0      # 启动时直接连接真实机械臂
robotune-mcp --toolsets tuning,data                         # 只开放调参和数据分析工具（不含运动控制）
robotune-mcp --read-only                                    # 只读状态、分析、历史和停止
robotune-mcp --transport streamable-http --http-port 8765   # 在 127.0.0.1 提供 HTTP 服务
```

**如果你把 `robotune` 安装在虚拟环境（venv / conda）里**：IDE 或桌面版客户端（Cursor、Windsurf、VS Code、Claude Desktop、Antigravity 等）通常不会自动激活你的 shell 环境。请把 JSON 里的 `command` 写成 `which robotune-mcp` 的完整路径，或者直接调用虚拟环境里的 `python`：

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

需要远程连接或多人/容器共享时，可用 `--transport streamable-http --http-port 8765` 启动，客户端连接 `http://127.0.0.1:8765/mcp`（HTTP 模式没有鉴权，仅在可信局域网下才加 `--allow-remote`）。

**工具集**：默认三个可选工具集全部开启，可用 `--toolsets` 按需裁剪；核心工具始终加载。

| 工具集 | 工具 |
|---|---|
| core | `get_robot_info`、`get_state`、`get_motor_diagnostics`、`list_robot_profiles`、`get_events`、`connect`、`stop`、`cancel_motion`、`enable_arm`、`recover`、`reset_faults`、`disable_arm` |
| `tuning` | `list_params`、`get_params`、`set_params`、`rollback`、`param_history`、`param_diff`、`tag_revision`、`export_params`、`run_experiment`、`tune_start`、`tune_status`、`tune_stop`、`list_searches`、`search_suggest`、`search_report` |
| `data` | `record_start`、`record_stop`、`import_log`、`list_sessions`、`analyze_session`、`get_signals`、`compare_sessions`、`plot_session`（多面板诊断 PNG）、`plot_compare`（前后对比 PNG） |
| `motion` | `move_joints`、`move_to_pose`、`move_relative`、`move_to_named_pose`、`play_recording`、`forward_kinematics`、`gripper_move` / `gripper_open` / `grasp`、`save_pose` / `delete_pose` / `list_poses`、`teach_start` / `teach_stop`、`list_recordings`、`sim_place_object` |

服务还提供实时资源（`robotune://robot/info`、`.../state`、`.../urdf`、`robotune://poses`、`robotune://tuning/params`、`.../history`）和内置提示词（`tune_joint`、`diagnose_tracking`、`pick_and_place`）。长耗时运动与实验会持续推送进度，取消请求会立即制停机械臂。

为保证运动连贯与调参响应体验，MCP 智能体层去掉了工作空间盒子拦截、速度折减、每分钟频率限制、弹窗确认和审计日志等繁琐约束；底层的 C++ 关节限位保护和故障软重力保持始终生效。真机运行时请保持人手在电源开关或急停附近。

---

## Python 与命令行

```python
from robotune import Arm
from robotune.tuning import Tuner

arm = Arm(sim=True)
arm.ConnectPort(); arm.EnableArm()
tuner = Tuner(arm)

step = {"kind": "step", "joints": [2], "amplitude_deg": 10}
base = tuner.experiment(step)                            # 特征、观察、代价
print(base["cost"], base["analysis"]["observations"])

tuner.set({"control.kd[2]": 1.8, "control.ki": 2.0}, note="less overshoot")
print(tuner.experiment(step)["cost"])
tuner.rollback("head~1")                                 # 也可以用版本 id 或标签

job = tuner.start_search([{"param": "control.kp", "joint": 2, "lo": 100, "hi": 400},
                          {"param": "control.kd", "joint": 2, "lo": 0.5, "hi": 3.0}],
                         experiment=step, objective="tracking", budget=20, method="bayes")
print(tuner.wait_search(job)["best"])
tuner.export("head", "j2-tuned")                         # ~/.local/share/robotune/tuning/<robot>/sim/exports/j2-tuned.yaml
```

命令行（不加 `--hardware` 时全部在仿真器上运行）：

```
robotune robots                              # 机器人配置档和驱动
robotune [--robot NAME] info                 # 配置、模型、限位
robotune [--hardware] status                 # 只读：零力矩，打印反馈、温度、错误
robotune [--hardware] demo                   # 小型运动演示
robotune [--hardware] teach --out t.json     # 录制拖动示教
robotune [--hardware] play t.json --speed 0.5
robotune --hardware calib-tcp                # TCP 标定（交互式）
robotune [--hardware] gravity-check          # 对比模型重力和实测力矩
robotune [--hardware] experiment --experiment step --joints 2 --amplitude 10
robotune [--hardware] tune --param control.kp:2:100:400 --param control.ki:0:5 --budget 20
robotune [--hardware] history | export       # 参数版本；导出为配置文件
robotune analyze log.csv                     # 日志的特征（robotune 或其他工具的日志）
robotune plot log.csv [--compare b.csv]      # 生成交互式 HTML 报告（或 --out fig.png 导出 PNG）
```

**其他工具的日志**。`robotune analyze`、MCP 工具 `import_log` 和 `robotune.tuning.read_csv` 可以读取任意 CSV / TSV，只要包含时间列，以及每个关节的实测位置和目标位置，例如 PlotJuggler 或 rosbag 的导出，或之前所用控制器的日志。

- 按列名识别（`q1`、`q_ref1`、`joint2_pos`、`j3_target`、`/joint_states/joint_2/position` 等）。识别失败时给出映射：`--map t=time --map q=a1,a2 --map q_ref=c1,c2`。
- 时间单位和角度 / 弧度会自动判断，也可以用 `--time-unit` / `--angles` 指定。
- 文件里没有的信号保持为空，依赖它们的指标不计算，报告里会说明。

---

## 可调参数

以下参数都可以在机械臂运行时修改，下一个控制周期生效。按关节的值可以给列表、给所有关节共用的一个数，或用 `name[j]` 只改一个关节（从 1 开始）。

| 名称 | 按关节 | 单位 | 含义 |
|---|---|---|---|
| `control.kp` | 是 | N·m/rad | 位置刚度 |
| `control.kd` | 是 | N·m·s/rad | 速度阻尼 |
| `control.gravity_ratio` | | – | 重力补偿的倍率 |
| `control.inertia_ff_ratio` | | – | 惯性前馈的倍率 |
| `control.friction_ff_ratio` | | – | 摩擦前馈的倍率 |
| `control.tau_ff_max` | 是 | N·m | 前馈总和的上限 |
| `control.lead_limit` | | rad | 指令位置与实测位置的最大距离 |
| `control.ki`、`control.integral_limit_nm`、`control.integral_settle_s` | | 1/s、N·m、s | 保持积分器：增益、力矩上限、静止多久后开始积分 |
| `friction.coulomb`、`friction.viscous` | 是 | N·m、N·m·s/rad | 摩擦模型 |
| `friction.v_eps` | | rad/s | 摩擦模型在零速附近的平滑 |
| `teach.kd_min`、`teach.kd_max` | 是 | N·m·s/rad | 拖动示教时的阻尼（高速 / 静止） |
| `teach.v_ref`、`teach.kd_alpha`、`teach.friction_comp_ratio` | | rad/s、–、– | 拖动示教的阻尼曲线、平滑、摩擦补偿 |
| `limits.joint_vel`、`limits.joint_acc`、`limits.joint_jerk` | 是 | rad/s、rad/s²、rad/s³ | 运动限制（只能调低） |

配置中的 `tuning:` 段设定操作者的限制：

```yaml
tuning:
  gain_range: {sim: [0.1, 4.0], hardware: [0.5, 2.0]}   # kp / kd 相对配置档值的倍数
  max_rel_change: null                                 # 可选：单次修改的上限，如 0.3（默认不限）
  experiment:
    max_amplitude_deg: 45
    max_speed: 1.0
  max_trials: 300
  auto_rollback: true
  auto_recover: {sim: true, hardware: false}
  on_start: profile                                    # 或 head：启动时重新应用最新版本
```

---

## 支持的机器人

| 配置档 | 机械臂 | 驱动 | 夹爪 | 真机验证 |
|---|---|---|---|---|
| `unitree_r1_7a`（默认） | Unitree R1-7A，7 自由度 | `unitree_serial`（RS485） | DEX1-1（DDS） | 已在真机实测 |
| `openarm_v1` | OpenArm v1.0，7 自由度 | `mit_can`（SocketCAN CAN-FD 1/5 Mbps） | `parallel_link`（`mit_can`，DM4310） | 已在真机实测 |
| `agilex_piper` | AgileX PiPER，6 自由度 | `piper_can`（SocketCAN 1 Mbps） | 平行夹爪（`piper_can`） | 仅协议与仿真器验证 |
| `i2rt_yam` | I2RT YAM v1，6 自由度 | `mit_can`（SocketCAN 1 Mbps） | `linear_4310`（`mit_can`，DM4310） | 仅协议与仿真器验证 |
| `example_6dof` | 自定义 6 自由度机械臂模板 | `mit_can`（SocketCAN） | 无 | 模板 |

> **真机验证与兼容性说明：** `robotune` 默认内置了多款机械臂的配置档与驱动，但其中**目前仅在 Unitree R1-7A 和 OpenArm v1.0 上完成过真机实测**；`agilex_piper` 与 `i2rt_yam` 根据公开的 SDK / 协议规范实现，目前仅在仿真器与内置总线仿真器中验证通过。根据您当前使用的实际 SDK、固件版本或控制方式，可能需要额外编写一层兼容/适配代码（或调整配置档与 `ArmTransport` 驱动）来使用 `robotune`。欢迎提交 Pull Request 或 Issue，一起拓展更多机型支持并持续改进本项目！

`mit_can` 支持兼容 Mini Cheetah / Damiao 协议的 MIT 模式经典 CAN 与 CAN-FD（`can_fd: true`）关节模组，以及 CAN 夹爪（`gripper.backend: mit_can`）；`piper_can` 支持 AgileX PiPER CAN V2 MIT 协议与夹爪控制。二者均支持设置 `port: emulated` 运行内置电机仿真器，无真机也可先测试。

robotune 要求电机在每个控制周期都接受位置、速度、kp、kd 和力矩指令。只能通过封闭控制器接受位置或速度指令的机械臂（大多数工业机械臂）不在支持范围内：通过这类接口无法实现重力补偿、拖动示教和力矩前馈。

---

## 安装

环境要求：Linux、CMake ≥ 3.16、GCC ≥ 9、Eigen3、yaml-cpp，以及带 numpy 和 pyyaml 的 Python ≥ 3.9。

```bash
sudo apt install -y build-essential cmake libeigen3-dev libyaml-cpp-dev
git clone https://github.com/Black-AI-Inc/robotune.git
cd robotune
pip install .                # 或：uv pip install .
pip install ".[mcp]"         # 面向 AI 智能体的 MCP 服务（Python >= 3.10）
pip install ".[debugger]"    # 调试上位机
pip install ".[optuna]"      # 可选：把 Optuna 作为搜索方法
```

- **DEX1-1 夹爪**：需要把 [`unitree_sdk2`](https://github.com/unitreerobotics/unitree_sdk2) 安装到 `/usr/local`。没有它也能正常使用，夹爪会改用仿真。
- **权限**：串口需要 `dialout` 组。实时调度需要在 `/etc/security/limits.conf` 中为你的用户加上 `rtprio 90`。

第一步：

```bash
robotune robots                      # 机器人配置档和驱动
robotune demo                        # 在仿真器上运行小型运动演示
robotune --robot example_6dof demo   # 在 6 自由度示例机械臂上运行同样的演示
```

```python
from robotune import Arm

with Arm(sim=True) as arm:                # 以零力矩连接
    arm.EnableArm()                       # 保持当前位姿
    q = arm.rest_pose.copy(); q[0] += 0.3
    arm.MoveJ(q, duration=2.0)            # 关节运动
    arm.MoveLRelative(dz=0.03)            # 工具竖直向上 3 cm
    print(arm.GetArmJointMsgs())          # 关节值 + 夹爪开口
    print(arm.GetArmEndPoseMsgs())        # x y z rx ry rz
```

也有 C++ API，见 `examples/cpp/example.cpp`。

---

## 使用 R1-7A + DEX1-1

每台 R1-7A 的关节零位偏置都不同，所以**必须先准备你自己这台的标定文件**。SDK 不会用附带的示例文件驱动真机。

```bash
# 1) 标定：用 Unitree r1-7a_sdk 中的 bin/calibrate_joints 生成 joint_calib.txt
mkdir -p ~/.config/robotune && cp joint_calib.txt ~/.config/robotune/
cat > ~/.config/robotune/robotune.yaml <<'EOF'
robots:
  unitree_r1_7a:
    calibration_file: joint_calib.txt     # 相对于本文件的路径
EOF
# 2) 夹爪服务（Unitree dex1_1_service；需要 sudo；只运行一个实例）
sudo ./dex1_1_gripper_server --network lo
# 3) 只读状态检查：零力矩，机械臂不会动
robotune --hardware status
```

```python
from robotune import Arm

arm = Arm()                           # /dev/ttyUSB3、你的标定文件、DDS 上的 DEX1
arm.ConnectPort()
arm.EnableArm()
arm.MoveJ(arm.rest_pose, speed=0.3)
arm.GripperGrasp(effort=0.5)          # -> GraspResult(grasped=True, width=0.024, ...)
arm.DisconnectPort()                  # 会释放力矩：先把机械臂放到安全的位置
```

**第一次上真机**时，每一步都要有人守在机械臂旁：

1. `robotune info`：确认端口正确（默认 `/dev/ttyUSB3`）、标定文件是你自己的、找到了夹爪后端。
2. `robotune --hardware status`：把关节角度和 Unitree 官方 SDK 显示的对比，并检查温度、电压和错误码。机械臂不会动。
3. 静止时 J2、J4、J6 可能正好在限位上或略微超出，这是正常的：`EnableArm()` 会先慢慢把它们移回限位内。
4. 托住机械臂，运行 `robotune --hardware gravity-check`：保持误差应低于 5 mrad。
5. 在配置里把 `limits.joint_vel` 降到 0.3，再运行 `robotune --hardware demo`。
6. 运行 `robotune --hardware teach`，轻轻推动。如果机械臂自己漂移，就调低 `teach.friction_comp_ratio`。
7. 用 `robotune --hardware calib-tcp` 测量工具末端，把结果写进配置（`tcp.xyz`）。
8. 夹爪先从 `GripperGrasp(effort=0.3)` 开始。

**R1-7A 的默认值**：增益在 J2/J4 上为 200 / 1.41，其余关节为 100 / 1。J2/J4/J6 以外关节的摩擦、夹爪惯量和工具末端是估计值。默认值对应右臂 R1-7A、DEX1-1 装在法兰上的配置；其他配置需要自己设置。

---

## 添加机器人

只要是由 MIT 模式关节模组驱动的转动关节串联机械臂，都可以不写代码直接添加。从示例配置档开始：

```bash
mkdir -p ~/.config/robotune/robots
cp -r $(python -c "import robotune, pathlib; print(pathlib.Path(robotune.__file__).parent / 'resources/robots/example_6dof')") \
      ~/.config/robotune/robots/my_arm
```

1. **模型**：把 URDF 放到 `my_arm/urdf/`（每个连杆都需要 `<inertial>`），然后在仓库根目录生成模型。最后一个连杆上的夹爪或工具用 `--payload` 加进去，否则重力补偿会漏掉它的重量。

   ```bash
   python tools/gen_model.py --urdf ~/.config/robotune/robots/my_arm/urdf/my_arm.urdf \
          --out ~/.config/robotune/robots/my_arm/model.yaml --name "My arm" [--payload tool.yaml]
   ```

2. **电机**：在 `robot.yaml` 中按关节顺序设置 `motor_ids`，并**按电机手册**设置 `mit:` 量程（量程错了，所有指令都会被缩放）。电机零位或方向和 URDF 不一致时，添加标定文件。
3. **控制设置**：先用偏软的 `control.kp/kd`，再设置 `limits`、`friction.coulomb`、安全的待机位姿（`ik.rest_q`、`sim.initial_q`）和 `tcp`。
4. **先不接真机试，再接真机试：**

   ```bash
   robotune --robot my_arm info                          # 模型、限位、待机位姿下的重力
   robotune --robot my_arm demo                          # 仿真器
   robotune --robot my_arm --port emulated demo          # 用真实驱动连接电机模拟器
   robotune-debugger --robot my_arm                      # 3D 视图、滑块、示教
   sudo ip link set can0 up type can bitrate 1000000
   robotune --robot my_arm --hardware status             # 零力矩，只读
   ```

   之后按 R1-7A 的同样步骤做首次检查。

其他总线可以在 C++ 中实现 `robotune::ArmTransport` 来添加（参考 `src/mit_can.cpp` 和 `src/piper_can.cpp`）。当前限制：只支持转动关节、单条串联链、最多 8 个关节。

---

## 配置

配置分层叠加，后面的优先：

1. `python/robotune/resources/robotune.yaml`：适用于所有机械臂的默认值
2. 机器人配置档（`robot:`）：随包附带的、`~/.config/robotune/robots/<name>/` 中的，或一个路径
3. `~/.config/robotune/robotune.yaml`（自动加载）。其中的 `robots: {<name>: {...}}` 段只对该机器人生效。
4. 用 `--config` / `Arm("my.yaml")` 传入的文件，或 `$ROBOTUNE_CONFIG`。`robotune export` 导出的文件可以直接用在这里。
5. `Arm(overrides={...})`、`--robot`

按关节的设置可以给一个数，也可以给每个关节一个值的列表。

| 段 | 内容 |
|---|---|
| `robot`、`model`、`calibration_file` | 配置档、模型、关节标定 |
| `arm` | 驱动、端口、电机 ID、总线选项 |
| `control` | 周期（`rate_hz`，20–1000 Hz）、增益、前馈、故障阈值、保持积分器 |
| `friction`、`limits`、`teach`、`ik` | 摩擦模型、运动限制、拖动示教、逆解和待机位姿 |
| `tcp`、`payload`、`gripper` | 工具末端、抓取物、夹爪 |
| `sim` | 仿真器设置 |
| `agent` | 智能体服务配置（例如保存位姿与录制的 `data_dir`） |
| `tuning` | 调优的限制（见 [可调参数](#可调参数)） |

---

## API 参考

运动类调用返回 `True` / `False`，失败原因在 `arm.last_error` 中；用 `Arm(raise_on_error=True)` 则改为抛出 `ArmError`。角度单位为 rad，长度为 m。关节从 1 开始编号。

| 类别 | 方法 |
|---|---|
| 生命周期 | `Arm(config=None, robot=None, sim=False, port=None, ...)`、`ConnectPort()`（零力矩）、`EnableArm()`、`DisableArm()`（机械臂会掉落）、`EmergencyStop(release=False)`、`Recover()`、`ResetFaults()`、`DisconnectPort()`、`GetArmStatus()` |
| 关节空间 | `MoveJ(q, duration=None, speed=1.0, block=True)`、`MoveWaypoints([q...])`、`JointCtrl(*q)`（流式）、`wait_for_motion()`、`cancel_motion()` |
| 笛卡尔空间 | `MovePose(pose)`（逆解后关节运动）、`MoveL(pose)`（直线）、`MoveLRelative(dx, dy, dz, ..., frame="base"/"tool")`、`CartesianVelocityCtrl(...)`（遥操作）、`ForwardKinematics(q)`、`InverseKinematics(pose, seed)` |
| 夹爪 | `GripperCtrl(width, effort)`、`GripperOpen()`、`GripperClose(effort)`、`GripperGrasp(effort)` → `GraspResult(grasped, width, status)`、`GetGripperState()` |
| 示教 | `ZeroTorqueMode(True/False)`、`StartTeachRecording()` / `StopTeachRecording()`、`PlayTrajectory(rec_or_path, speed=1.0)` |
| 状态 | `GetArmJointMsgs()`、`GetArmJointVelocities()`、`GetArmJointEfforts()`、`GetArmEndPoseMsgs()`、`GetMotorStates()`（温度、电压、错误）、`GetLoopStats()` |
| 动力学 | `ComputeGravityTorques(q)`、`GetJacobian(q)`、`GetMassMatrix(q)`、`InverseDynamics(q, v, a)`、`ForwardDynamics(q, v, tau)` |
| 参数 | `GetTuning()` / `SetTuning({...})`（见 [可调参数](#可调参数)；需要版本管理的修改请通过 `robotune.tuning.Tuner`）、`SetJointPD`、`SetFeedforward`、`SetSpeedLimits`、`SetTCP`、`SetPayload`、`StartLogging(csv)` / `StopLogging()` |

---

## 安全

- **限位**：每个目标在运动开始前都会检查关节限位，规划出的路径会逐点检查。
- **故障**：跟踪误差、超速、超出限位、过热、反馈中断或电机报错都会停止运动。此时机械臂**不会掉下来，而是带着重力补偿在原地柔性保持**。保持使用配置中的重力补偿，调优后的数值无法削弱它。用 `Recover()` / `ResetFaults()` 继续。
- **卸力**：只有 `DisableArm()`、`EmergencyStop(release=True)` 和 `DisconnectPort()` 会释放力矩。
- **通信中断**：R1-7A 在程序停止发送后，电机会自行停止。`mit_can` 和 `piper_can` 模组是否如此取决于固件，请查看手册。
- **不是急停**：没有碰撞检测。首次运行时请托住机械臂，手放在电源开关旁。

---

## 调试上位机

```bash
pip install ".[debugger]"
sudo apt install -y libxcb-cursor0     # Ubuntu 上 Qt 需要
robotune-debugger                      # 仿真器；--robot NAME、--hardware、--lang en|ja|zh、--theme light
```

机械臂的桌面应用，支持英文、日文和中文。仿真器和真机上用法相同：

- **工具栏**：连接、使能、恢复、状态、控制环频率，以及**急停**（Esc）
- **3D 视图**：机械臂、目标位置、工具轨迹；拖动连杆即可转动对应关节
- **实时曲线**：位置与目标、跟踪误差、速度、力矩，可导出 CSV
- **功能页**：关节滑块、笛卡尔运动和点动、路点、拖动示教和回放、夹爪、电机诊断，以及参数页（与 MCP 服务和命令行共用同一份**版本历史**）

连接、使能和下使能真机时都会请求确认。

| | |
|---|---|
| ![](docs/img/debugger_02_cartesian_movel.jpg) | ![](docs/img/debugger_04_teach.jpg) |
| ![](docs/img/debugger_03_gripper_grasp.jpg) | ![](docs/img/debugger_05_diagnostics_drag.jpg) |

---

## 参与贡献

非常欢迎通过提交 Pull Request 或在 [Issues](https://github.com/Black-AI-Inc/robotune/issues) 反馈来帮助我们拓展与改进 `robotune`——无论是新增机械臂配置档、补充真机实测结果、分享适配其他 SDK 的兼容层，还是改进控制与调优功能，都非常欢迎。

---

## 许可证

Copyright (c) 2026 Black AI Inc.，以 [MIT 许可证](LICENSE)发布。

部分随附内容的权利归各自所有者，按其原始许可证使用（见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）：R1-7A、DEX1-1、AgileX PiPER、OpenArm v1.0 和 I2RT YAM 的 URDF 与网格、Unitree 协议测试向量，以及 unitree_sdk2 等第三方库。
