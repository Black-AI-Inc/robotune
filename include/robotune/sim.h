// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Physics simulation of the arm model behind the same ArmTransport interface as a real bus.
// Each motor runs the MIT impedance law tau = kp(q* - q) + kd(dq* - dq) + tau_ff (saturated at the URDF effort),
// the arm follows M(q) qdd + h(q, qd) = tau + tau_ext - friction (linearly-implicit Euler, 5 kHz).

#include "robotune/model.h"
#include "robotune/transport.h"

#include <atomic>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

namespace robotune {

class SimArmTransport : public ArmTransport {
public:
    SimArmTransport(const RobotModel& model, const SimConfig& sim, const FrictionConfig& friction);
    ~SimArmTransport() override;

    std::string name() const override { return "sim"; }
    bool open(std::string* err) override;
    void close() override;
    bool is_open() const override { return running_; }
    void send(const JointCommands& cmds) override;
    void stop_all() override;
    void clear_faults() override;
    void reset_motors() override { clear_faults(); }
    JointFeedbacks feedback() const override;
    TransportStats stats() const override;
    /** Name motor errors like the hardware driver being simulated would. */
    std::string error_string(uint32_t e) const override { return err_fmt_ ? err_fmt_(e) : ArmTransport::error_string(e); }
    void set_error_formatter(std::function<std::string(uint32_t)> f) { err_fmt_ = std::move(f); }

    // --- test hooks ---
    /** Joint-space disturbance torque, applied for duration_s (< 0: until cleared). */
    void set_external_torque(const VecN& tau, double duration_s);
    /** Wrench [force; moment] at the TCP in the base frame, applied for duration_s. */
    void set_external_wrench(const Vec6& wrench, double duration_s);
    void inject_motor_error(int joint, uint32_t code);
    void set_feedback_dropout(bool drop);
    void set_state(const VecN& q, const VecN& dq = VecN());
    VecN true_q() const;
    VecN true_dq() const;
    /** Joint-space payload mismatch: the simulated arm carries this extra object while the controller may not. */
    void set_true_payload(double mass, const Vec3& com_in_tcp);

private:
    void physics_loop();
    void integrate(double h);

    RobotModel model_;
    SimConfig sim_;
    FrictionConfig fric_;
    VecN effort_;
    VecN lo_, hi_;
    mutable std::mutex mtx_;
    int n_;
    VecN q_, dq_, tau_motor_;
    JointCommands cmd_{};
    std::deque<std::pair<double, JointCommands>> pending_;
    bool commanded_ = false;
    VecN ext_tau_;
    double ext_tau_until_ = 0;
    Vec6 ext_wrench_ = Vec6::Zero();
    double ext_wrench_until_ = 0;
    JointArray<uint32_t> errors_{};
    JointArray<uint8_t> mode_{};
    bool dropout_ = false;
    std::atomic<bool> running_{false};
    std::thread thread_;
    uint64_t sends_ = 0, frames_ = 0;
    double last_fb_stamp_ = 0;
    std::function<std::string(uint32_t)> err_fmt_;
};

}  // namespace robotune
