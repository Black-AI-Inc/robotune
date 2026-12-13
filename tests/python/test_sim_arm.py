# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""End-to-end tests of the controller against the physics simulator (real-time, ~1 min total)."""
import time

import numpy as np
import pytest

from robotune import ArmState, GripperStatus, Arm, TeachRecording


def tcp_true(arm):
    return np.asarray(arm.model.fk(arm.sim.true_q()))


def wait_until(pred, timeout=3.0, dt=0.01):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(dt)
    return False


# ---------------------------------------------------------------- lifecycle

def test_connect_is_limp_and_enable_holds():
    arm = Arm(sim=True)
    assert arm.ConnectPort()
    assert arm.arm_state == ArmState.IDLE
    assert all(m.valid for m in arm.GetMotorStates())
    snap = arm.GetSnapshot()
    assert np.all(np.asarray(snap["kp"]) == 0) and np.all(np.asarray(snap["tau_ff"]) == 0)
    q0 = arm.sim.true_q()
    assert arm.EnableArm()
    assert arm.arm_state == ArmState.ENABLED
    time.sleep(1.0)
    # Gravity compensation + PD: the arm barely moves while holding.
    assert np.abs(arm.sim.true_q() - q0).max() < 5e-3
    assert arm.GetLoopStats()["rate_hz"] == pytest.approx(200, rel=0.05)
    arm.DisconnectPort()
    assert arm.arm_state == ArmState.DISCONNECTED


def test_disable_releases_torque():
    with Arm(sim=True) as arm:
        assert arm.EnableArm()
        assert arm.DisableArm()
        assert arm.arm_state == ArmState.IDLE
        q0 = arm.sim.true_q()
        time.sleep(0.5)
        assert np.abs(arm.sim.true_q() - q0).max() > 0.01  # falls under gravity


# ---------------------------------------------------------------- joint space

def test_movej_reaches_target_within_limits(arm):
    q = arm.rest_pose.copy()
    q[0] += 0.4
    q[1] += 0.25
    q[4] -= 0.5
    t0 = time.monotonic()
    vmax = 0.0
    assert arm.MoveJ(q, block=False)
    while arm.is_moving() or time.monotonic() - t0 < 0.05:
        vmax = max(vmax, np.abs(arm.GetSnapshot()["dq_ref"]).max())
        time.sleep(0.005)
        if time.monotonic() - t0 > 10:
            break
    assert arm.wait_for_motion(5)
    assert vmax <= 1.0 + 1e-6
    time.sleep(1.0)  # integral settles the stiction band
    assert np.abs(arm.sim.true_q() - q).max() < 2e-3


def test_movej_duration_is_respected(arm):
    q = arm.rest_pose.copy()
    q[0] += 0.1
    t0 = time.monotonic()
    assert arm.MoveJ(q, duration=2.0)
    assert time.monotonic() - t0 == pytest.approx(2.0, abs=0.1)


def test_movej_rejects_target_outside_limits(arm):
    lo, hi = arm.joint_limits
    q = arm.rest_pose.copy()
    q[5] = hi[5] + 0.1
    assert not arm.MoveJ(q)
    assert "soft limit" in arm.last_error
    assert arm.arm_state == ArmState.ENABLED


def test_jointctrl_streaming_follows_target(arm):
    q = arm.rest_pose.copy()
    for k in range(100):  # 1 s of a slowly moving target at 100 Hz
        q[0] = arm.rest_pose[0] + 0.2 * k / 100
        assert arm.JointCtrl(q)
        time.sleep(0.01)
    assert wait_until(lambda: abs(arm.GetSnapshot()["q_ref"][0] - q[0]) < 1e-6, 2.0)
    time.sleep(0.8)
    assert abs(arm.sim.true_q()[0] - q[0]) < 3e-3


def test_cancel_stops_smoothly(arm):
    q = arm.rest_pose.copy()
    q[0] += 1.0
    assert arm.MoveJ(q, block=False)
    time.sleep(0.6)
    arm.cancel_motion()
    assert not arm.wait_for_motion(2)
    assert wait_until(lambda: arm.arm_state == ArmState.ENABLED, 2.0)
    stop = arm.GetSnapshot()["q_ref"][0]
    assert arm.rest_pose[0] < stop < q[0] - 0.2


# ---------------------------------------------------------------- Cartesian

def test_movel_is_straight_and_accurate(arm):
    m = arm.model
    start = m.fk(np.asarray(arm.GetSnapshot()["q_ref"]))
    target = start.copy()
    target[:3, 3] += [0.03, -0.02, 0.04]
    assert arm.MoveL(target, block=False)
    a, b = start[:3, 3], target[:3, 3]
    u = (b - a) / np.linalg.norm(b - a)
    dev = 0.0
    while arm.is_moving() or arm.GetSnapshot()["motion"] == "TRAJECTORY":
        x = tcp_true(arm)[:3, 3]
        dev = max(dev, np.linalg.norm((x - a) - np.dot(x - a, u) * u))
        time.sleep(0.005)
    assert arm.wait_for_motion(1)
    time.sleep(1.5)
    final = tcp_true(arm)
    assert dev < 2.5e-3                                   # tracking deviation from the line while moving
    assert np.linalg.norm(final[:3, 3] - b) < 8e-4        # settles below 0.8 mm (stiction + integrator)
    assert np.allclose(final[:3, :3], target[:3, :3], atol=5e-3)


def test_movel_relative_tool_frame_and_rotation(arm):
    start = arm.model.fk(np.asarray(arm.GetSnapshot()["q_ref"]))
    assert arm.MoveLRelative(dz=0.02, drz=0.2, frame="tool")
    ref = arm.model.fk(np.asarray(arm.GetSnapshot()["q_ref"]))
    expected = start @ np.array([[np.cos(0.2), -np.sin(0.2), 0, 0], [np.sin(0.2), np.cos(0.2), 0, 0],
                                 [0, 0, 1, 0.02], [0, 0, 0, 1]])
    assert np.allclose(ref, expected, atol=1e-4)


def test_movel_unreachable_does_not_move(arm):
    q0 = np.asarray(arm.GetSnapshot()["q_ref"]).copy()
    assert not arm.MoveL(([0.0, 0.0, 1.5], [0, 0, 0]))
    assert np.allclose(arm.GetSnapshot()["q_ref"], q0)
    assert arm.arm_state == ArmState.ENABLED


def test_endposectrl_reaches_pose(arm):
    cur = arm.GetArmEndPoseMsgs()
    assert arm.EndPoseCtrl(cur.x + 0.03, cur.y, cur.z - 0.02, cur.rx, cur.ry, cur.rz)
    time.sleep(1.0)
    x = tcp_true(arm)[:3, 3]
    assert np.linalg.norm(x - [cur.x + 0.03, cur.y, cur.z - 0.02]) < 1e-3


def test_cartesian_velocity_moves_and_times_out(arm):
    x0 = tcp_true(arm)[:3, 3]
    for _ in range(50):  # 0.5 s at 0.04 m/s along +z
        assert arm.CartesianVelocityCtrl(0, 0, 0.04)
        time.sleep(0.01)
    # stop sending: the watchdog decelerates to zero
    assert wait_until(lambda: arm.GetSnapshot()["motion"] == "HOLD", 3.0)
    time.sleep(0.5)
    d = tcp_true(arm)[:3, 3] - x0
    assert 0.012 < d[2] < 0.03
    assert abs(d[0]) < 2e-3 and abs(d[1]) < 2e-3


# ---------------------------------------------------------------- faults

def test_tracking_fault_latches_damping_then_recover(arm):
    # A large external push the PD cannot resist: tracking error -> DAMPING, not a torque release.
    arm.sim.push_joints([0, 0, 0, 24, 0, 0, 0], duration=0.3)  # > kp*lead_limit = 20 N*m
    assert wait_until(lambda: arm.arm_state == ArmState.DAMPING, 2.0)
    assert arm.GetArmStatus().faults_str in ("tracking", "velocity", "tracking|velocity")
    time.sleep(1.0)
    q = arm.sim.true_q()
    time.sleep(0.5)
    assert np.abs(arm.sim.true_q() - q).max() < 0.02  # damping hold keeps the arm up, no spring-back
    assert not arm.MoveJ(arm.rest_pose)               # motions refused while latched
    assert arm.Recover()
    assert arm.arm_state == ArmState.ENABLED
    assert arm.MoveJ(arm.rest_pose)


def test_motor_error_latches_error_then_reset(arm):
    arm.sim.inject_motor_error(3, 0x200)
    assert wait_until(lambda: arm.arm_state == ArmState.ERROR, 1.0)
    st = arm.GetArmStatus()
    assert "J3" in st.fault_msg and "winding overheat" in st.fault_msg
    assert not arm.Recover()
    assert arm.ResetFaults()
    assert wait_until(lambda: arm.arm_state == ArmState.DAMPING, 1.0)
    time.sleep(0.3)
    assert arm.arm_state == ArmState.DAMPING  # error really cleared, no re-trip
    assert arm.Recover()
    assert arm.arm_state == ArmState.ENABLED


def test_feedback_loss_is_a_hard_fault(arm):
    arm.sim.feedback_dropout(True)
    assert wait_until(lambda: arm.arm_state == ArmState.ERROR, 1.0)
    assert "feedback lost" in arm.GetArmStatus().fault_msg
    arm.sim.feedback_dropout(False)


def test_emergency_stop_variants(arm):
    arm.EmergencyStop()
    assert wait_until(lambda: arm.arm_state == ArmState.DAMPING, 0.5)
    assert arm.Recover()
    arm.EmergencyStop(release=True)
    assert wait_until(lambda: arm.arm_state == ArmState.IDLE, 0.5)


def test_enable_recovers_joint_slightly_outside_limit():
    arm = Arm(sim=True)
    q = arm.rest_pose.copy()
    _, hi = arm.joint_limits
    q[5] = hi[5] + 0.1  # like J6 resting past +-0.524 rad
    assert arm.ConnectPort()
    arm.sim._c.sim_set_state(q)
    assert arm.EnableArm()
    assert arm.GetSnapshot()["q_ref"][5] <= hi[5] + 1e-9
    arm.DisconnectPort()


# ---------------------------------------------------------------- payload

def test_payload_compensation():
    def sag(declare: bool) -> float:
        arm = Arm(sim=True, overrides={"control": {"ki": 0.0}})  # feed-forward only
        assert arm.ConnectPort() and arm.EnableArm()
        time.sleep(0.5)
        if declare:
            arm.SetPayload(0.5)
        arm.sim.set_true_payload(0.5)  # the arm really picks up 500 g at the TCP
        time.sleep(0.8)
        e = np.abs(arm.sim.true_q() - np.asarray(arm.GetSnapshot()["q_ref"])).max()
        arm.DisconnectPort()
        return e

    unknown, known = sag(False), sag(True)
    assert known < 0.35 * unknown, (known, unknown)


# ---------------------------------------------------------------- teach mode

def test_teach_mode_floats_and_follows_hand(arm, tmp_path):
    assert arm.ZeroTorqueMode(True)
    assert arm.arm_state == ArmState.TEACH
    q0 = arm.sim.true_q()
    time.sleep(0.8)
    assert np.abs(arm.sim.true_q() - q0).max() < 0.02    # gravity compensated: it does not fall
    assert arm.StartTeachRecording()
    arm.sim.push_tcp(force_xyz=(0, 0, 6.0), duration=0.8)  # "hand" lifts the tool
    time.sleep(1.6)
    q1 = arm.sim.true_q()
    assert np.abs(q1 - q0).max() > 0.05                   # it moved with the hand
    time.sleep(0.5)
    assert np.abs(arm.sim.true_q() - q1).max() < 0.02     # and stays where it was left
    rec = arm.StopTeachRecording()
    assert len(rec) > 150 and rec.q.shape[1] == 7
    p = tmp_path / "demo.json"
    rec.save(p)
    rec2 = TeachRecording.load(p)
    assert np.allclose(rec2.q, rec.q)
    assert arm.ZeroTorqueMode(False)
    assert arm.arm_state == ArmState.ENABLED
    # Replay: back to the start, then along the taught path.
    assert arm.PlayTrajectory(rec2, speed=1.0)
    time.sleep(0.8)
    assert np.abs(arm.sim.true_q() - rec.q[-1]).max() < 5e-3


def test_teach_requires_enabled():
    arm = Arm(sim=True)
    assert arm.ConnectPort()
    assert not arm.ZeroTorqueMode(True)
    arm.DisconnectPort()


# ---------------------------------------------------------------- gripper (joint 8)

def test_gripper_position_and_grasp(arm):
    assert arm.GripperCtrl(0.03, block=True, timeout=8)
    st = arm.GetGripperState()
    assert st.status == GripperStatus.REACHED and abs(st.width - 0.03) < 2e-3
    # same quantity through the joint-message API; read one cycle later, so allow the gripper's settling
    assert arm.GetArmJointMsgs().gripper == pytest.approx(st.width, abs=5e-4)
    arm.sim.set_object_width(0.02)
    r = arm.GripperGrasp(effort=0.5, timeout=8)
    assert r.grasped and abs(r.width - 0.02) < 2e-3
    # contact force bounded by the effort limit
    assert abs(arm.GetGripperState().tau) < 0.5 * 1.2
    arm.sim.set_object_width(-1)
    assert arm.GripperOpen()
    r = arm.GripperGrasp(timeout=10)
    assert not r.grasped and r.status == GripperStatus.MISSED


def test_logging_csv(arm, tmp_path):
    p = tmp_path / "log.csv"
    assert arm.StartLogging(str(p))
    time.sleep(0.3)
    arm.StopLogging()
    lines = p.read_text().splitlines()
    assert lines[0].startswith("t,state,motion,q1")
    assert len(lines) > 40


def test_hardware_refuses_example_calibration():
    # No port is opened: the factory rejects the bundled placeholder calibration first.
    with pytest.raises(RuntimeError, match="example calibration"):
        Arm(gripper="none")
