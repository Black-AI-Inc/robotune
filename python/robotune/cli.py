# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""robotune command line: robots, info, status, demo, teach, play, calib-tcp, gravity-check,
and the tuning commands tune, experiment, history, analyze.

Hardware commands need --hardware and an explicit "yes" before anything is enabled. Without --hardware
every command runs on the simulator.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import numpy as np

from . import _core
from .calibration import pivot_calibration
from .config import find_robot_profile, list_robots, load_robot_profile, user_config_path
from .interface import Arm
from .tuning.experiments import REALISTIC_PAYLOAD, REALISTIC_SIM
from .types import TeachRecording


def _confirm(args, what: str) -> bool:
    if not args.hardware or args.yes:
        return True
    print(f"\n*** HARDWARE: {what}\n    Clear the workspace, keep a hand on the power switch.")
    return input("    Type 'yes' to continue: ").strip().lower() == "yes"


def _arm(args, extra_overrides=None) -> Arm:
    ov = dict(extra_overrides or {})
    if args.rate:
        ov["control"] = {**ov.get("control", {}), "rate_hz": args.rate}
    try:
        arm = Arm(args.config, robot=args.robot, sim=not args.hardware, port=args.port, gripper=args.gripper,
                  overrides=ov)
    except RuntimeError as e:  # e.g. the example calibration on hardware, a missing file
        sys.exit(f"error: {e}")
    if not arm.ConnectPort():
        sys.exit(f"connect failed: {arm.last_error}")
    return arm


def cmd_robots(args):
    print(f"drivers: {', '.join(_core.transport_drivers())}")
    for name in list_robots():
        p = load_robot_profile(name)
        print(f"  {name:<18} {p.get('name', name)}  [{p.get('arm', {}).get('driver', '?')}]  {find_robot_profile(name).parent}")


def cmd_info(args):
    try:
        arm = Arm(args.config, robot=args.robot, sim=True, port=args.port, gripper=args.gripper)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    m = arm.model
    c = arm.config
    print(f"robotune {_core.__version__}  (DEX1 DDS backend: {'yes' if _core.WITH_DDS else 'no'})")
    print("Copyright (c) 2026 Black AI Inc. Released under the MIT License.")
    print(f"robot      {arm.robot}: {c.get('name', '')} ({arm.dof} joints), profile {c.get('profile_dir', '')}")
    print(f"model      {m.name}, payload {m.total_payload_mass:.3f} kg on the last link")
    a = c["arm"]
    bus = f"{a.get('baudrate', '')} baud" if a.get("driver") == "unitree_serial" else "SocketCAN"
    print(f"driver     {a.get('driver')} on {a.get('port')} ({bus}), rate {c['control']['rate_hz']} Hz")
    example = "example" in arm._cfg.calibration_file
    print(f"calib      {arm._cfg.calibration_file}" + ("   <-- EXAMPLE: hardware needs your own file" if example else ""))
    print(f"user cfg   {user_config_path()} ({'found' if user_config_path().is_file() else 'not found'})")
    print(f"gains kp   {c['control']['kp']}\n      kd   {c['control']['kd']}  ki {c['control']['ki']}")
    print(f"tcp        xyz {c['tcp']['xyz']} rpy {c['tcp']['rpy']}")
    g = c["gripper"]
    print(f"gripper    {g['backend']}" + (f" side={g.get('side')} net={g.get('network')}" if g["backend"] == "dex1_dds" else ""))
    lo, hi = arm.joint_limits
    for i, n in enumerate(m.joint_names):
        print(f"  {n}: [{lo[i]:+.3f}, {hi[i]:+.3f}] rad   g(rest) = {arm.ComputeGravityTorques(arm.rest_pose)[i]:+.3f} N*m")


def cmd_status(args):
    """Passive: connects at zero torque, prints feedback, never enables."""
    arm = _arm(args)
    time.sleep(0.3)
    s = arm.GetSnapshot()
    print(f"state {s['state']}  loop {s['loop']['rate_hz']:.1f} Hz  bus {s['bus']}")
    for mi in arm.GetMotorStates():
        print(f"  J{mi.joint}: q={mi.q:+.4f} rad dq={mi.dq:+.3f} tau={mi.tau:+.3f} mode={mi.mode} "
              f"T={mi.temp_driver}/{mi.temp_winding}C V={mi.voltage:.1f} err={mi.error_str} age={mi.age_s*1e3:.1f}ms")
    lo, hi = arm.joint_limits
    q = np.asarray(s["q"])
    out = [f"J{i+1}" for i in range(arm.dof) if not lo[i] <= q[i] <= hi[i]]
    if out:
        print("  outside soft limits:", ", ".join(out))
    p = arm.GetArmEndPoseMsgs()
    print(f"tcp xyz [{p.x:+.4f} {p.y:+.4f} {p.z:+.4f}] rpy [{p.rx:+.3f} {p.ry:+.3f} {p.rz:+.3f}]")
    print("gripper", arm.GetGripperState())
    arm.DisconnectPort()


def cmd_demo(args):
    arm = _arm(args)
    if not _confirm(args, "enable the arm, then small moves around the current pose"):
        return arm.DisconnectPort()
    try:
        if not arm.EnableArm():
            sys.exit(arm.last_error)
        q0 = arm.GetSnapshot()["q_ref"]
        x0 = arm.model.fk(q0)[:3, 3]
        print("MoveJ J1 +0.2 rad and back")
        q = np.array(q0)
        q[0] += 0.2
        arm.MoveJ(q, speed=0.5) and arm.MoveJ(q0, speed=0.5)
        print("MoveL square 3 cm in the base XZ plane")
        for d in ([0.03, 0, 0], [0, 0, 0.03], [-0.03, 0, 0], [0, 0, -0.03]):
            if not arm.MoveLRelative(*d, speed=0.5):
                break
        if arm.has_gripper and arm.GetGripperState().online:
            print("gripper open / close")
            arm.GripperOpen() and arm.GripperClose(effort=0.4)
        time.sleep(1.0)
        x = arm.GetArmEndPoseMsgs().xyz
        print(f"TCP back at start: error {np.linalg.norm(x - x0) * 1e3:.2f} mm")
    finally:
        arm.DisconnectPort()


def cmd_teach(args):
    arm = _arm(args)
    if not _confirm(args, "enable, then zero-torque teach mode (support the arm when it is released)"):
        return arm.DisconnectPort()
    if not arm.EnableArm() or not arm.ZeroTorqueMode(True):
        sys.exit(arm.last_error)
    arm.StartTeachRecording()
    if args.hardware:
        input("Teach mode: move the arm by hand. Press Enter to stop recording... ")
    else:
        print("sim: pushing the TCP up for 1 s")
        arm.sim.push_tcp((0, 0, 6.0), duration=1.0)
        time.sleep(2.0)
    rec = arm.StopTeachRecording()
    arm.ZeroTorqueMode(False)
    rec.save(args.out)
    print(f"saved {len(rec)} samples ({rec.duration:.1f} s) to {args.out}")
    arm.DisconnectPort()


def cmd_play(args):
    rec = TeachRecording.load(args.file)
    arm = _arm(args)
    if not _confirm(args, f"enable and replay {args.file} ({rec.duration:.1f} s, speed {args.speed})"):
        return arm.DisconnectPort()
    ok = arm.EnableArm() and arm.PlayTrajectory(rec, speed=args.speed)
    print("done" if ok else f"failed: {arm.last_error}")
    arm.DisconnectPort()


def cmd_calib_tcp(args):
    arm = _arm(args)
    if not _confirm(args, "enable and enter teach mode for TCP pivot calibration"):
        return arm.DisconnectPort()
    if not arm.EnableArm() or not arm.ZeroTorqueMode(True):
        sys.exit(arm.last_error)
    poses = []
    print("Touch ONE fixed point with the tool tip from different orientations (>= 4, tilt 20-40 deg).")
    while True:
        cmd = input(f"[{len(poses)} samples] Enter = capture, 'd' = done: ").strip().lower()
        if cmd == "d":
            break
        poses.append(np.asarray(arm.model.flange_pose(np.asarray(arm.GetSnapshot()["q"]))))
    arm.ZeroTorqueMode(False)
    arm.DisconnectPort()
    tcp, point, rms = pivot_calibration(poses)
    print(f"TCP in the flange frame: {np.round(tcp, 5).tolist()}  (fixed point {np.round(point, 4).tolist()}, rms {rms*1e3:.2f} mm)")
    print("Put it in your config as  tcp: {xyz: %s, rpy: [0, 0, 0]}" % json.dumps(np.round(tcp, 5).tolist()))


def cmd_gravity_check(args):
    """Hold the current pose a few seconds and compare the motor torque with the gravity model."""
    arm = _arm(args)
    if not _confirm(args, "enable and hold the current pose for 3 s"):
        return arm.DisconnectPort()
    if not arm.EnableArm():
        sys.exit(arm.last_error)
    taus, errs = [], []
    t_end = time.monotonic() + 3.0
    while time.monotonic() < t_end:
        s = arm.GetSnapshot()
        taus.append(s["tau"])
        errs.append(np.asarray(s["q_ref"]) - np.asarray(s["q"]))
        time.sleep(0.01)
    g = arm.ComputeGravityTorques()
    tau = np.mean(taus, axis=0)
    e = np.mean(errs, axis=0)
    print("joint   model g   measured tau   hold err (mrad)")
    for i in range(arm.dof):
        print(f"  J{i+1}  {g[i]:+8.3f}   {tau[i]:+8.3f}       {e[i]*1e3:+7.2f}")
    print("A consistent |measured - model| above the friction band (~0.3-0.5 N*m) means the payload/COM is off.")
    arm.DisconnectPort()


# ---------------------------------------------------------------------------- tuning


def _tuning_arm(args) -> Arm:
    realistic = getattr(args, "sim_realistic", False) and not args.hardware
    arm = _arm(args, {"sim": dict(REALISTIC_SIM)} if realistic else None)
    if realistic:
        arm.sim.set_true_payload(*REALISTIC_PAYLOAD)
    return arm


def _space_arg(text: str) -> dict:
    """param[:joint]:lo:hi  e.g. control.kp:2:100:400 or control.ki:0:5"""
    parts = text.split(":")
    try:
        if len(parts) == 4:
            return {"param": parts[0], "joint": int(parts[1]), "lo": float(parts[2]), "hi": float(parts[3])}
        if len(parts) == 3:
            return {"param": parts[0], "lo": float(parts[1]), "hi": float(parts[2])}
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"expected param[:joint]:lo:hi, got {text!r}")


def _experiment_arg(args) -> dict:
    return {"kind": args.experiment, "joints": [int(j) for j in args.joints.split(",")],
            "amplitude_deg": args.amplitude, "speed": args.speed, "hold_s": args.hold, "freq_hz": args.freq}


def _print_analysis(a: dict):
    for jk, m in a["joints"].items():
        diag = (m.get("diagnosis") or {}).get("regime")
        keys = ("track_rms_mrad", "track_max_mrad", "overshoot_pct", "undershoot_pct", "rise_ms", "settle_ms",
                "oscillations", "rest_err_mean_mrad", "rest_vel_noise_mrad_s", "rest_tau_pd_mean_nm")
        tag = f"[{diag}] " if diag else ""
        print(f"  {jk.upper():4s} {tag}" + "  ".join(f"{k}={m[k]}" for k in keys if m.get(k) is not None))
    for o in a["observations"]:
        print("  - " + o)


def cmd_tune(args):
    from .tuning import Tuner, TuningError
    if not args.param:
        sys.exit("give at least one --param param[:joint]:lo:hi")
    arm = _tuning_arm(args)
    if not _confirm(args, f"parameter search: {args.budget} experiments with changing gains") or not arm.EnableArm():
        sys.exit(arm.last_error or "cancelled")
    time.sleep(0.5)
    tuner = Tuner(arm)
    try:
        jid = tuner.start_search(args.param, _experiment_arg(args), args.objective, args.budget, args.method,
                                 args.seed, apply_best=not args.restore)
        print(f"search {jid}: {args.method}, {args.budget} trials, objective {args.objective}, data in {tuner.dir}")
        seen = 0
        while True:
            s = tuner.search_status(jid, last=100)
            for t in s["last_trials"][seen - s["trials_done"]:] if s["trials_done"] > seen else []:
                ch = ", ".join(f"{k}={v:g}" for k, v in t["changes"].items())
                print(f"  trial {t['n']:3d}  cost {t.get('cost') if t.get('cost') is not None else '-':>9}  {ch}"
                      + (f"  ({t['error']})" if t.get("error") else ""))
            seen = s["trials_done"]
            if s["status"] != "running":
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        s = tuner.stop_search()
    except TuningError as e:
        arm.DisconnectPort()
        sys.exit(f"error: {e}")
    print(f"{s['status']}: baseline cost {s.get('baseline_cost')}, best {s['best']}")
    print(f"current parameters: revision {s['final_revision']}. `robotune export {s['final_revision']}` writes them "
          "as a config file")
    arm.DisconnectPort()


def cmd_experiment(args):
    from .tuning import Tuner, TuningError
    arm = _tuning_arm(args)
    if not _confirm(args, f"{args.experiment} experiment on joint(s) {args.joints}") or not arm.EnableArm():
        sys.exit(arm.last_error or "cancelled")
    time.sleep(0.5)
    tuner = Tuner(arm)
    try:
        r = tuner.experiment(_experiment_arg(args), args.objective)
    except TuningError as e:
        arm.DisconnectPort()
        sys.exit(f"error: {e}")
    print(f"{r['key']}: {'ok' if r['ok'] else r['error']}, cost {r['cost']}, session {r['session']}, "
          f"revision {r['revision']}")
    _print_analysis(r["analysis"])
    arm.DisconnectPort()


def cmd_history(args):
    from .tuning import Tuner
    arm = Arm(args.config, robot=args.robot, sim=not args.hardware, port=args.port, gripper=args.gripper)
    tuner = Tuner(arm, record_startup=False)
    for r in tuner.history(args.limit):
        ch = ", ".join(f"{c['key']} {c['old']:g}->{c['new']:g}" for c in r.get("changes", [])[:6])
        more = len(r.get("changes", [])) - 6
        costs = ", ".join(f"{k}: {v.get('cost')}" for k, v in (r.get("experiments") or {}).items())
        print(f"{r['id']:4d} {r['time']} {r['source']:<28s} {('[' + ','.join(r['tags']) + '] ') if r['tags'] else ''}"
              f"{'FAULTED ' if r['faulted'] else ''}{r['note']}")
        if ch:
            print(f"       {ch}{f' (+{more} more)' if more > 0 else ''}")
        if costs:
            print(f"       cost {costs}")
    print(f"({tuner.dir})")


def cmd_export(args):
    from .tuning import Tuner, TuningError
    arm = Arm(args.config, robot=args.robot, sim=not args.hardware, port=args.port, gripper=args.gripper)
    try:
        r = Tuner(arm, record_startup=False).export(args.revision, args.name)
    except (TuningError, KeyError) as e:
        sys.exit(f"error: {e}")
    print(r["yaml"])
    print(f"written to {r['path']}\nuse it with --config {r['path']} (robotune, robotune-mcp, robotune-debugger), or "
          f"copy its robots: section into {user_config_path()} to make it the default")


def cmd_analyze(args):
    from .tuning import analyze
    log, rep = _read_log_args(args, args.file)
    if rep.get("format") != "robotune" and not args.json:
        print(f"imported: joints {', '.join(rep['joints'])}; time '{rep['time'].get('column')}' in "
              f"{rep['time'].get('unit', 's')}; angles in {rep['angles']['unit']} ({rep['angles']['how']})")
        for role, cols in rep["columns"].items():
            print(f"  {role:6s} <- {', '.join(c or '-' for c in cols)}")
        for k in ("derived", "missing", "ignored"):
            if rep[k]:
                print(f"  {k}: {', '.join(rep[k])}")
    joints = [int(j) for j in args.joints.split(",")] if args.joints else None
    a = analyze(log, joints)
    if args.json:
        print(json.dumps(a if rep.get("format") == "robotune" else {"import": rep, **a}, indent=1))
        return
    print(f"{args.file}: {a['duration_s']} s, {a['samples']} samples at {a['rate_hz']} Hz, faults: {a['faults'] or 'none'}")
    _print_analysis(a)


def _read_log_args(args, path):
    from .tuning import LogImportError, read_csv
    mapping = None
    if args.map:
        mapping = {}
        for item in args.map:
            role, _, cols = item.partition("=")
            if not cols:
                sys.exit(f"--map {item}: use role=col1,col2,... (role: t, q, q_ref, dq, dq_ref, tau, tau_ff, kp, err)")
            mapping[role.strip()] = cols.split(",") if role.strip() != "t" else cols
    try:
        return read_csv(path, mapping=mapping, angles=args.angles, time_unit=args.time_unit, rate_hz=args.rate_hz)
    except LogImportError as e:
        sys.exit(str(e))


def cmd_plot(args):
    from pathlib import Path
    from .tuning import plot_compare_png, plot_png, render_html
    log, _ = _read_log_args(args, args.file)
    cmp_log = _read_log_args(args, args.compare)[0] if args.compare else None
    joints = [int(j) for j in args.joints.split(",")] if args.joints else None
    out = Path(args.out) if args.out else Path(args.file).with_suffix(".html")
    if out.suffix.lower() == ".png":
        try:
            if cmp_log is not None:
                data = plot_compare_png(log, cmp_log, joints, Path(args.file).stem, Path(args.compare).stem,
                                        args.t0, args.t1)
            else:
                sigs = args.signals.split(",") if args.signals else None
                data = plot_png(log, sigs, joints, args.t0, args.t1)
        except ValueError as e:
            sys.exit(f"error: {e}")
        out.write_bytes(data)
    else:
        a = log.slice(args.t0, args.t1)
        b = cmp_log.slice(args.t0, args.t1) if cmp_log is not None else None
        html_str = render_html(a, joints=joints, compare_log=b,
                               label_a=Path(args.file).stem,
                               label_b=Path(args.compare).stem if args.compare else None)
        out.write_text(html_str, encoding="utf-8")
    print(f"wrote {out}")


def _add_experiment_args(p):
    p.add_argument("--experiment", choices=["step", "sine", "hold"], default="step")
    p.add_argument("--joints", default="2", help="comma-separated, from 1 (default 2)")
    p.add_argument("--amplitude", type=float, default=10.0, help="deg")
    p.add_argument("--speed", type=float, default=0.5, help="fraction of the joint speed limits")
    p.add_argument("--hold", type=float, default=1.0, help="dwell after each move (s)")
    p.add_argument("--freq", type=float, default=0.5, help="sine frequency (Hz)")
    p.add_argument("--objective", default="tracking", help="tracking | settling | smooth")
    p.add_argument("--sim-realistic", action="store_true",
                   help="simulator with latency, extra friction and an unmodelled payload")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="robotune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML config (default: bundled robotune.yaml or $ROBOTUNE_CONFIG)")
    ap.add_argument("--robot", help="robot profile (default: unitree_r1_7a); see `robotune robots`")
    ap.add_argument("--hardware", action="store_true", help="drive the real arm (default: simulator)")
    ap.add_argument("--port", help="bus override: serial device or CAN interface")
    ap.add_argument("--gripper", choices=["dex1_dds", "piper_can", "mit_can", "sim", "none"],
                    help="gripper backend override")
    ap.add_argument("--rate", type=float, help="control rate override (Hz)")
    ap.add_argument("--yes", action="store_true", help="skip the hardware confirmation prompt")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("robots", help="list robot profiles and drivers")
    sub.add_parser("info", help="config and model summary")
    sub.add_parser("status", help="passive feedback readout (zero torque, never enables)")
    sub.add_parser("demo", help="small motion demo")
    t = sub.add_parser("teach", help="record a teach-mode demonstration")
    t.add_argument("--out", default="teach.json")
    p = sub.add_parser("play", help="replay a recording")
    p.add_argument("file")
    p.add_argument("--speed", type=float, default=1.0)
    sub.add_parser("calib-tcp", help="TCP pivot calibration (hardware, interactive)")
    sub.add_parser("gravity-check", help="compare holding torque with the gravity model")
    tu = sub.add_parser("tune", help="search control parameters (e.g. --param control.kp:2:100:400)")
    tu.add_argument("--param", action="append", type=_space_arg, help="param[:joint]:lo:hi (repeat)")
    tu.add_argument("--budget", type=int, default=20)
    tu.add_argument("--method", default="bayes", help="bayes | nelder_mead | coordinate | random | optuna")
    tu.add_argument("--seed", type=int)
    tu.add_argument("--restore", action="store_true", help="restore the start parameters instead of applying the best")
    _add_experiment_args(tu)
    ex = sub.add_parser("experiment", help="run one tuning experiment and print its features")
    _add_experiment_args(ex)
    hi = sub.add_parser("history", help="parameter revisions of this robot (sim, or --hardware)")
    hi.add_argument("--limit", type=int, default=20)
    exp = sub.add_parser("export", help="write a parameter revision as a config overlay YAML")
    exp.add_argument("revision", nargs="?", default="head", help="id, tag, head, head~N (default head)")
    exp.add_argument("--name")
    an = sub.add_parser("analyze", help="features of a control-loop log (robotune's, or any CSV / TSV)")
    an.add_argument("file")
    an.add_argument("--map", action="append", metavar="ROLE=COLS",
                    help="column mapping when detection fails, e.g. --map t=time --map q=a1,a2 --map q_ref=c1,c2")
    an.add_argument("--angles", choices=["auto", "rad", "deg"], default="auto")
    an.add_argument("--time-unit", choices=["auto", "s", "ms", "us", "ns"], default="auto")
    an.add_argument("--rate-hz", type=float, help="sample rate, for a file without a time column")
    an.add_argument("--joints", help="comma-separated, from 1 (default: all)")
    an.add_argument("--json", action="store_true")
    pl = sub.add_parser("plot", help="visualize a control-loop log as an interactive HTML report or PNG")
    pl.add_argument("file")
    pl.add_argument("--compare", help="optional second CSV/TSV to overlay (e.g. after tuning)")
    pl.add_argument("--out", help="output path (.html by default, or .png)")
    pl.add_argument("--joints", help="comma-separated, from 1")
    pl.add_argument("--signals", help="PNG only: comma-separated signals (default: diagnostic panels)")
    pl.add_argument("--t0", type=float, help="start time (s)")
    pl.add_argument("--t1", type=float, help="end time (s)")
    pl.add_argument("--map", action="append", metavar="ROLE=COLS")
    pl.add_argument("--angles", choices=["auto", "rad", "deg"], default="auto")
    pl.add_argument("--time-unit", choices=["auto", "s", "ms", "us", "ns"], default="auto")
    pl.add_argument("--rate-hz", type=float)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    {"robots": cmd_robots, "info": cmd_info, "status": cmd_status, "demo": cmd_demo, "teach": cmd_teach, "play": cmd_play,
     "calib-tcp": cmd_calib_tcp, "gravity-check": cmd_gravity_check, "tune": cmd_tune, "experiment": cmd_experiment,
     "history": cmd_history, "export": cmd_export, "analyze": cmd_analyze, "plot": cmd_plot}[args.cmd](args)


if __name__ == "__main__":
    main()
