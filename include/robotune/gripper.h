// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Gripper as the joint after the arm (DEX1-1 over DDS, CAN, or simulated): width <-> motor position mapping,
// position/effort-limited control, grasp detection. Backends: dex1_dds | piper_can | mit_can | sim | none.

#include "robotune/config.h"

#include <memory>
#include <mutex>
#include <string>

namespace robotune {

struct GripperRaw {
    bool valid = false;
    double stamp = 0, q = 0, dq = 0, tau = 0;
};

class GripperBackend {
public:
    virtual ~GripperBackend() = default;
    virtual std::string name() const = 0;
    virtual bool open(std::string* err) = 0;
    virtual void close() = 0;
    /** Output-side MIT command (rad, rad/s, N*m, N*m/rad, N*m*s/rad). */
    virtual void command(double q, double dq, double tau, double kp, double kd) = 0;
    /** Optional effort limit update (N*m or N) for backends with hardware force/torque limit registers. */
    virtual void set_effort_limit(double) {}
    virtual GripperRaw state() const = 0;
};

class ArmTransport;

/** nullptr with *err set when the SDK was built without unitree_sdk2. */
std::unique_ptr<GripperBackend> make_dex1_dds_backend(const GripperConfig& cfg, std::string* err);
/** CAN gripper backend on an MIT/Damiao bus (creates its own SocketCAN socket or EmulatedMitBus). */
std::unique_ptr<GripperBackend> make_mit_can_gripper_backend(const ArmPortConfig& arm, const GripperConfig& cfg,
                                                             std::string* err);
/** PiPER CAN gripper backend bridged through an open PiperCanTransport (0x159 / 0x2A8). */
std::unique_ptr<GripperBackend> make_piper_gripper_backend(ArmTransport* transport, const GripperConfig& cfg,
                                                           std::string* err);

/** First-order motor + optional rigid object between the fingers. Integrates on every command(). */
class SimGripperBackend : public GripperBackend {
public:
    explicit SimGripperBackend(const GripperConfig& cfg, double object_width = -1.0);
    std::string name() const override { return "sim"; }
    bool open(std::string*) override { return true; }
    void close() override {}
    void command(double q, double dq, double tau, double kp, double kd) override;
    GripperRaw state() const override;
    /** Put an object of this width between the fingers (< 0 removes it). */
    void set_object_width(double w);

private:
    void integrate(double until);
    GripperConfig cfg_;
    mutable std::mutex mtx_;
    double q_, dq_ = 0, tau_ = 0, t_ = 0;
    double cq_ = 0, cdq_ = 0, ctau_ = 0, ckp_ = 0, ckd_ = 0;
    bool commanded_ = false;
    double object_q_ = -1e9;  // object contact angle
};

enum class GripperStatus { OFFLINE = 0, IDLE, MOVING, REACHED, GRASPED, MISSED };
const char* to_string(GripperStatus s);

struct GripperState {
    GripperStatus status = GripperStatus::OFFLINE;
    bool online = false;
    double width = 0, q = 0, dq = 0, tau = 0;  // measured
    double target_width = 0, effort = 0;       // commanded
    double object_width = -1;                   // valid when GRASPED
    double stamp = 0;
};

class GripperController {
public:
    GripperController(GripperConfig cfg, std::unique_ptr<GripperBackend> backend);
    bool open(std::string* err);
    void close();
    bool available() const { return backend_ != nullptr; }
    std::string backend_name() const { return backend_ ? backend_->name() : "none"; }
    GripperBackend* backend() { return backend_.get(); }

    /**
     * Move to width (m) with an effort limit (N*m at the gripper motor) and speed (rad/s).
     * effort/speed <= 0 use the config defaults. grasp=true reports GRASPED/MISSED instead of REACHED.
     */
    void command(double width, double effort, double speed, bool grasp);
    /** Called by the control loop once per tick. */
    void step(double now, double dt);
    GripperState state() const;
    const GripperConfig& config() const { return cfg_; }

private:
    GripperConfig cfg_;
    std::unique_ptr<GripperBackend> backend_;
    mutable std::mutex mtx_;
    bool active_ = false;   // first command received: publish continuously from then on
    bool new_cmd_ = false;
    double target_q_ = 0, effort_ = 0, speed_ = 0;
    bool grasp_ = false;
    double ref_q_ = 0;
    bool ref_init_ = false;
    double stall_t_ = 0;
    GripperState st_;
};

}  // namespace robotune
