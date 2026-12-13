// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/sim.h"

#include <cmath>

namespace robotune {

SimArmTransport::SimArmTransport(const RobotModel& model, const SimConfig& sim, const FrictionConfig& friction)
    : model_(model), sim_(sim), fric_(friction), n_(model.dof()) {
    effort_ = model_.effort_limit();
    lo_ = model_.lower();
    hi_ = model_.upper();
    model_.check_size(sim_.initial_q, "sim.initial_q");
    model_.check_size(sim_.armature, "sim.armature");
    model_.check_size(fric_.coulomb, "friction.coulomb");
    model_.check_size(fric_.viscous, "friction.viscous");
    q_ = sim_.initial_q;
    dq_ = VecN::Zero(n_);
    tau_motor_ = VecN::Zero(n_);
    ext_tau_ = VecN::Zero(n_);
    mode_.fill(0);
}

SimArmTransport::~SimArmTransport() { close(); }

bool SimArmTransport::open(std::string*) {
    if (running_) return true;
    running_ = true;
    thread_ = std::thread([this] { physics_loop(); });
    return true;
}

void SimArmTransport::close() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
}

void SimArmTransport::send(const JointCommands& cmds) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (sim_.latency_s > 0) {
        pending_.emplace_back(now_s() + sim_.latency_s, cmds);
    } else {
        cmd_ = cmds;
        commanded_ = true;
    }
    ++sends_;
}

void SimArmTransport::stop_all() {
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto& c : cmd_) c = JointCommand{0};
    pending_.clear();
    commanded_ = true;
}

void SimArmTransport::clear_faults() {
    std::lock_guard<std::mutex> lk(mtx_);
    errors_.fill(0);
}

void SimArmTransport::set_external_torque(const VecN& tau, double duration_s) {
    model_.check_size(tau, "tau");
    std::lock_guard<std::mutex> lk(mtx_);
    ext_tau_ = tau;
    ext_tau_until_ = duration_s < 0 ? 1e300 : now_s() + duration_s;
}

void SimArmTransport::set_external_wrench(const Vec6& w, double duration_s) {
    std::lock_guard<std::mutex> lk(mtx_);
    ext_wrench_ = w;
    ext_wrench_until_ = duration_s < 0 ? 1e300 : now_s() + duration_s;
}

void SimArmTransport::inject_motor_error(int joint, uint32_t code) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (joint >= 0 && joint < n_) errors_[joint] = code;
}

void SimArmTransport::set_feedback_dropout(bool drop) {
    std::lock_guard<std::mutex> lk(mtx_);
    dropout_ = drop;
}

void SimArmTransport::set_state(const VecN& q, const VecN& dq) {
    model_.check_size(q, "q");
    std::lock_guard<std::mutex> lk(mtx_);
    q_ = q;
    dq_ = dq.size() == n_ ? dq : VecN::Zero(n_);
}

VecN SimArmTransport::true_q() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return q_;
}

VecN SimArmTransport::true_dq() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return dq_;
}

void SimArmTransport::set_true_payload(double mass, const Vec3& com) {
    std::lock_guard<std::mutex> lk(mtx_);
    model_.set_object_payload(mass, com);
}

void SimArmTransport::integrate(double h) {
    const double now = now_s();
    while (!pending_.empty() && pending_.front().first <= now) {
        cmd_ = pending_.front().second;
        commanded_ = true;
        pending_.pop_front();
    }
    VecN tau = VecN::Zero(n_), dtau_dv = VecN::Zero(n_);
    for (int i = 0; i < n_; ++i) {
        const JointCommand& c = cmd_[i];
        const bool foc = commanded_ && c.mode == 1 && errors_[i] == 0;
        mode_[i] = foc ? 1 : 0;
        if (!foc) continue;
        const double t = c.kp * (c.q - q_[i]) + c.kd * (c.dq - dq_[i]) + c.tau;
        tau[i] = clamp(t, -effort_[i], effort_[i]);
        if (std::abs(t) < effort_[i]) dtau_dv[i] = c.kd;
    }
    tau_motor_ = tau;
    VecN ext = VecN::Zero(n_);
    if (now < ext_tau_until_) ext += ext_tau_;
    if (now < ext_wrench_until_) ext += model_.jacobian(q_).transpose() * ext_wrench_;
    // Friction: stiff tanh Coulomb + viscous, treated implicitly together with the motor damping.
    const double vs = sim_.stiction_vel, fs = sim_.friction_scale;
    VecN fric(n_), dfric(n_);
    for (int i = 0; i < n_; ++i) {
        const double th = std::tanh(dq_[i] / vs);
        fric[i] = fs * (fric_.coulomb[i] * th + fric_.viscous[i] * dq_[i]);
        dfric[i] = fs * (fric_.coulomb[i] / vs * (1 - th * th) + fric_.viscous[i]);
    }
    MatN m = model_.mass_matrix(q_);
    m.diagonal() += sim_.armature + h * (dfric + dtau_dv);
    const VecN rhs = tau + ext - fric - model_.nonlinear(q_, dq_);
    dq_ += m.ldlt().solve(h * rhs);
    q_ += h * dq_;
    // Mechanical end stops slightly beyond the URDF limits.
    for (int i = 0; i < n_; ++i) {
        const double lo = lo_[i] - 0.15, hi = hi_[i] + 0.15;
        if (q_[i] < lo) { q_[i] = lo; dq_[i] = std::max(dq_[i], 0.0); }
        if (q_[i] > hi) { q_[i] = hi; dq_[i] = std::min(dq_[i], 0.0); }
    }
}

void SimArmTransport::physics_loop() {
    const double h = sim_.physics_dt;
    double t = now_s();
    while (running_) {
        std::this_thread::sleep_for(std::chrono::microseconds(1000));
        const double now = now_s();
        if (now - t > 0.05) t = now - 0.05;  // do not try to catch up after a long stall
        std::lock_guard<std::mutex> lk(mtx_);
        while (t + h <= now) {
            integrate(h);
            t += h;
        }
        ++frames_;
        if (!dropout_) last_fb_stamp_ = now;
    }
}

JointFeedbacks SimArmTransport::feedback() const {
    std::lock_guard<std::mutex> lk(mtx_);
    JointFeedbacks out;
    if (sends_ == 0) return out;  // like the real motors: no reply before the first command
    for (int i = 0; i < n_; ++i) {
        JointFeedback& f = out[i];
        f.valid = true;
        f.stamp = last_fb_stamp_;
        f.count = frames_;
        f.q = q_[i];
        f.dq = dq_[i];
        f.tau = tau_motor_[i];
        f.mode = mode_[i];
        f.error = errors_[i];
        f.temp_driver = 35;
        f.temp_winding = 40;
        f.voltage = 48.0;
    }
    return out;
}

TransportStats SimArmTransport::stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    TransportStats s;
    s.sends = sends_;
    s.frames_ok = frames_ * static_cast<uint64_t>(n_);
    s.frames_per_joint.fill(frames_);
    return s;
}

}  // namespace robotune
