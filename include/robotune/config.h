// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "robotune/common.h"

#include <string>
#include <vector>

namespace YAML {
class Node;
}

namespace robotune {

/** MIT-mode CAN joint modules: per-joint full-scale ranges of the 16/12-bit command and feedback fields. */
struct MitCanConfig {
    VecN p_max, v_max, t_max, kp_max, kd_max;  // |position| rad, |velocity| rad/s, |torque| N*m, kp, kd full scale
    int feedback_id = -1;         // CAN id the motors reply on; -1 = any (the motor id is in data[0])
    bool id_in_low_nibble = false;  // data[0] = (status << 4) | id (Damiao-style) instead of the full id byte
    bool clear_error_frame = false;  // send FF..FB on clear_faults (Damiao)
    bool can_fd = false;          // enable CAN-FD sockets (e.g. OpenArm v1.0 at 1/5 Mbps)
    int ignore_motor_id = -1;     // non-arm motor id on the same bus (e.g. CAN gripper), not counted as bad frame
    int tx_gap_us = 0;            // pause after each command frame
};

/** AgileX PiPER CAN firmware settings. */
struct PiperCanConfig {
    int installation_pos = 1;  // 0x00 unchanged, 0x01 horizontal upright, 0x02 left, 0x03 right
};

/** Arm bus / driver. driver: unitree_serial | mit_can | piper_can | any registered driver. */
struct ArmPortConfig {
    std::string driver = "unitree_serial";
    std::string port = "/dev/ttyUSB3";  // serial device, or CAN interface (can0) for mit_can / piper_can
    int baudrate = 6000000;
    JointArray<int> motor_ids{0, 1, 2, 3, 4, 5, 6, 7};
    VecN gear_ratio;  // unitree_serial: output/rotor ratio per joint; empty = the IM6014 table by motor id
    int tx_gap_us = 200;
    bool exclusive = true;
    MitCanConfig mit;
    PiperCanConfig piper;
};

struct ControlConfig {
    double rate_hz = 200.0;
    int rt_priority = 80;
    VecN kp;
    VecN kd;
    double gravity_ratio = 1.0;
    double inertia_ff_ratio = 1.0;
    double friction_ff_ratio = 0.5;
    VecN tau_ff_max;
    double limit_margin = 0.02;
    double lead_limit = 0.1;
    double tracking_fault = 0.12;
    double tracking_fault_time = 0.1;
    double velocity_fault = 3.0;
    double enable_ramp_s = 0.5;
    double gravity_ramp_s = 0.1;
    double startup_recovery_margin = 0.2;
    double feedback_stale_s = 0.05;
    double feedback_fault_s = 0.25;
    double fault_kp = 20.0;
    double fault_kd = 1.0;
    double fault_lead = 0.03;  // rad: the damping hold point follows the arm when pushed further than this
    double temp_fault_c = 0.0;
    double ki = 1.5;                 // 1/s, integral on the hold error (0 = off)
    double integral_limit_nm = 3.0;  // |integral torque| per joint
    double integral_settle_s = 0.3;  // wait after a motion before integrating
};

struct FrictionConfig {
    VecN coulomb;
    VecN viscous;
    double v_eps = 0.05;

    /** Coulomb (tanh-smoothed) + viscous friction torque opposing motion at velocity v. */
    VecN torque(const VecN& v, double coulomb_scale = 1.0, double viscous_scale = 1.0) const {
        VecN t(v.size());
        for (int i = 0; i < v.size(); ++i)
            t[i] = coulomb_scale * coulomb[i] * std::tanh(v[i] / v_eps) + viscous_scale * viscous[i] * v[i];
        return t;
    }
};

struct LimitsConfig {
    VecN joint_vel;
    VecN joint_acc;
    VecN joint_jerk;
    double cart_lin_vel = 0.1, cart_ang_vel = 0.5;
    double cart_lin_acc = 0.5, cart_ang_acc = 2.0;
    double cart_lin_jerk = 5.0, cart_ang_jerk = 20.0;
    double cart_vel_timeout = 0.2;
};

struct TeachConfig {
    VecN kd_min;
    VecN kd_max;
    double v_ref = 0.5;
    double kd_alpha = 0.2;
    double v_safe = 2.0;
    double kd_safe = 1.5;
    double friction_comp_ratio = 0.6;
    double wall_margin = 0.08;
    double wall_kp = 30.0;
    double record_rate_hz = 100.0;
};

struct IKConfig {
    int max_iters = 150;
    double tol_pos = 1e-4;
    double tol_rot = 1e-3;
    double lambda = 0.02;
    double nullspace_gain = 0.2;
    VecN rest_q;
    int restarts = 8;
    double path_tol_pos = 5e-4;
    double path_tol_rot = 5e-3;
};

struct GripperConfig {
    std::string backend = "dex1_dds";  // dex1_dds | piper_can | mit_can | sim | none
    std::string network = "lo";
    std::string side = "right";
    int motor_id = 7;                  // CAN motor id when backend == mit_can
    int feedback_id = -1;              // CAN reply arbitration id (-1 = match data[0])
    bool id_in_low_nibble = true;      // Damiao-style data[0] = (status << 4) | id
    bool can_fd = false;               // CAN-FD frames (defaults to arm.mit.can_fd if omitted in YAML)
    double p_max = 12.5;
    double v_max = 30.0;
    double t_max = 10.0;
    double kp_max = 500.0;
    double kd_max = 5.0;
    double closed_rad = 0.0;
    double open_rad = 5.0;
    double open_width_m = 0.07;
    double kp = 2.0;
    double kd = 0.05;
    double speed_rad_s = 1.0;
    double default_effort_nm = 0.6;
    double max_effort_nm = 2.0;
    double stale_s = 0.3;
    double stall_vel = 0.05;
    double stall_time = 0.15;
    double reach_tol_rad = 0.08;

    double width_to_q(double w) const {
        return closed_rad + (open_rad - closed_rad) * clamp(w, 0.0, open_width_m) / open_width_m;
    }
    double q_to_width(double q) const { return (q - closed_rad) / (open_rad - closed_rad) * open_width_m; }
};

struct SimConfig {
    VecN initial_q;
    double physics_dt = 2e-4;
    VecN armature;
    double friction_scale = 1.0;
    double latency_s = 0.0;
    double gripper_object_width = -1.0;
    double stiction_vel = 0.001;  // rad/s, tanh regularisation of the simulated Coulomb friction
};

struct Config {
    Config() { init_joint_vectors(7); }
    int dof = 7;                   // number of arm joints, from the model file
    std::string robot;             // profile name (informational)
    std::string base_dir;          // directory relative paths resolve against
    std::string model_file;        // absolute after load
    std::string calibration_file;  // absolute after load
    ArmPortConfig arm;
    ControlConfig control;
    FrictionConfig friction;
    LimitsConfig limits;
    TeachConfig teach;
    IKConfig ik;
    Vec3 tcp_xyz = Vec3::Zero();
    Vec3 tcp_rpy = Vec3::Zero();
    double payload_mass = 0.0;
    Vec3 payload_com_tcp = Vec3::Zero();
    GripperConfig gripper;
    SimConfig sim;

    /** Set dof and every per-joint vector to its default (sized dof). */
    void init_joint_vectors(int n);

    /** Parse YAML text; relative file paths are resolved against base_dir. Throws on error. */
    static Config from_yaml(const std::string& yaml_text, const std::string& base_dir);
    static Config from_file(const std::string& path);

private:
    static Config from_node(const YAML::Node& root, const std::string& base_dir);
};

}  // namespace robotune
