// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Joint-side (URDF frame) transport interface and the driver registry.
//
// A transport moves one impedance command per joint (q, dq, tau_ff, kp, kd: the "MIT" law
// tau = kp (q* - q) + kd (dq* - dq) + tau_ff, evaluated in the motor driver) and returns per-joint feedback.
// Built-in drivers: unitree_serial (IM6014 RS485, R1-7A), mit_can (SocketCAN MIT-mode joint modules),
// and the simulator. More drivers can be added with register_transport().

#include "robotune/common.h"
#include "robotune/config.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace robotune {

class RobotModel;

/** urdf = dir * scale * motor + offset (same file format as the Unitree SDK). */
struct JointCalibration {
    double dir = 1.0, scale = 1.0, offset = 0.0;
    double gain() const { return dir * scale; }
};
using Calibration = JointArray<JointCalibration>;

/**
 * Reads "joint dir scale offset" (or legacy "joint dir offset") lines for joints 0..dof-1. Throws on a missing
 * joint, and, unless allow_example is set, on the bundled example file (it carries placeholder offsets).
 * An empty path gives the identity calibration.
 */
Calibration load_joint_calibration(const std::string& path, int dof, bool allow_example = false);

/** Marker comment of the bundled example file; real hardware must never run with it. */
constexpr const char* kExampleCalibrationMarker = "robotune-example-calibration";

struct JointCommand {
    uint8_t mode = 1;  // 0 stop (no torque), 1 active
    double q = 0, dq = 0, tau = 0, kp = 0, kd = 0;
};

struct JointFeedback {
    bool valid = false;
    double stamp = 0;  // now_s() when received
    uint64_t count = 0;
    double q = 0, dq = 0, tau = 0;
    uint8_t mode = 0, timeout = 0;  // mode 1 = the motor is executing commands
    uint32_t error = 0;             // driver-specific bits, see ArmTransport::error_string
    uint8_t warning = 0;
    int temp_driver = 0, temp_winding = 0;
    double voltage = 0;
};

using JointCommands = JointArray<JointCommand>;
using JointFeedbacks = JointArray<JointFeedback>;

struct TransportStats {
    uint64_t sends = 0, frames_ok = 0, frames_bad = 0, write_errors = 0;
    JointArray<uint64_t> frames_per_joint{};
};

class ArmTransport {
public:
    virtual ~ArmTransport() = default;
    virtual std::string name() const = 0;
    virtual bool open(std::string* err) = 0;
    virtual void close() = 0;
    virtual bool is_open() const = 0;
    /** One command per joint (the first dof entries). Feedback arrives asynchronously. */
    virtual void send(const JointCommands& cmds) = 0;
    /** Releases torque on every motor. */
    virtual void stop_all() = 0;
    virtual void clear_faults() = 0;
    virtual void reset_motors() = 0;
    virtual JointFeedbacks feedback() const = 0;
    virtual TransportStats stats() const = 0;
    /** Human-readable text for JointFeedback::error. */
    virtual std::string error_string(uint32_t error) const;
    virtual std::string warning_string(uint8_t warning) const;
};

// ---------------------------------------------------------------------------- driver registry
using TransportFactory = std::function<std::unique_ptr<ArmTransport>(const Config&, const RobotModel&)>;

/** Add or replace a driver; Config::arm.driver selects it. Thread-safe. */
void register_transport(const std::string& driver, TransportFactory factory);
/** Names of all registered drivers (built-ins included). */
std::vector<std::string> transport_drivers();
/** Build the transport named by cfg.arm.driver. Throws std::runtime_error for an unknown driver. */
std::unique_ptr<ArmTransport> make_transport(const Config& cfg, const RobotModel& model);

}  // namespace robotune
