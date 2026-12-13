// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/gripper.h"
#include "robotune/mit_can.h"
#include "robotune/piper_can.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>

namespace robotune {

const char* to_string(GripperStatus s) {
    switch (s) {
        case GripperStatus::OFFLINE: return "OFFLINE";
        case GripperStatus::IDLE: return "IDLE";
        case GripperStatus::MOVING: return "MOVING";
        case GripperStatus::REACHED: return "REACHED";
        case GripperStatus::GRASPED: return "GRASPED";
        case GripperStatus::MISSED: return "MISSED";
    }
    return "?";
}

// ---------------------------------------------------------------- simulation backend

SimGripperBackend::SimGripperBackend(const GripperConfig& cfg, double object_width) : cfg_(cfg) {
    q_ = cfg_.open_rad;
    t_ = now_s();
    set_object_width(object_width);
}

void SimGripperBackend::set_object_width(double w) {
    std::lock_guard<std::mutex> lk(mtx_);
    object_q_ = w < 0 ? -1e9 : cfg_.width_to_q(w);
}

void SimGripperBackend::integrate(double until) {
    constexpr double h = 2.5e-4, J = 2e-3, b = 0.02, tau_max = 3.0, k_contact = 200.0, c_contact = 2.0;
    const double lo = std::min(cfg_.closed_rad, cfg_.open_rad), hi = std::max(cfg_.closed_rad, cfg_.open_rad);
    const double dir = cfg_.open_rad > cfg_.closed_rad ? 1.0 : -1.0;  // +1: larger q is more open
    while (t_ + h <= until) {
        double tau = commanded_ ? ckp_ * (cq_ - q_) + ckd_ * (cdq_ - dq_) + ctau_ : 0.0;
        if (!commanded_) tau = -10 * dq_;  // brake
        tau = clamp(tau, -tau_max, tau_max);
        double ext = -b * dq_;
        const double pen = (object_q_ - q_) * dir;  // > 0: fingers pressed into the object
        if (object_q_ > -1e8 && pen > 0) ext += dir * (k_contact * pen - c_contact * dq_ * dir);
        tau_ = tau;
        dq_ += h * (tau + ext) / J;
        q_ += h * dq_;
        if (q_ < lo) { q_ = lo; dq_ = std::max(dq_, 0.0); }
        if (q_ > hi) { q_ = hi; dq_ = std::min(dq_, 0.0); }
        t_ += h;
    }
}

void SimGripperBackend::command(double q, double dq, double tau, double kp, double kd) {
    std::lock_guard<std::mutex> lk(mtx_);
    integrate(now_s());
    cq_ = q;
    cdq_ = dq;
    ctau_ = tau;
    ckp_ = kp;
    ckd_ = kd;
    commanded_ = true;
}

GripperRaw SimGripperBackend::state() const {
    std::lock_guard<std::mutex> lk(mtx_);
    const_cast<SimGripperBackend*>(this)->integrate(now_s());
    return {true, now_s(), q_, dq_, tau_};
}

#ifndef ROBOTUNE_WITH_DDS
std::unique_ptr<GripperBackend> make_dex1_dds_backend(const GripperConfig&, std::string* err) {
    if (err) *err = "robotune was built without unitree_sdk2: DEX1 DDS backend unavailable";
    return nullptr;
}
#endif

// ---------------------------------------------------------------- MIT-mode CAN gripper backend

namespace {

class MitCanGripperBackend : public GripperBackend {
public:
    MitCanGripperBackend(const ArmPortConfig& arm, const GripperConfig& cfg)
        : cfg_(cfg),
          ranges_{cfg.p_max, cfg.v_max, cfg.t_max, cfg.kp_max, cfg.kd_max} {
        if (arm.port == "emulated") {
            bus_ = std::make_unique<EmulatedMitBus>(
                std::vector<int>{cfg.motor_id}, std::vector<mit::Ranges>{ranges_}, cfg.id_in_low_nibble,
                cfg.feedback_id);
        } else {
            bus_ = std::make_unique<SocketCanBus>(arm.port, cfg.can_fd);
        }
    }

    ~MitCanGripperBackend() override { close(); }

    std::string name() const override { return "mit_can"; }

    bool open(std::string* err) override {
        if (running_) return true;
        if (!bus_->open(err)) return false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            raw_ = {};
            last_tx_ = now_s();
        }
        running_ = true;
        rx_thread_ = std::thread([this] { rx_loop(); });
        write_frame(mit::special_frame(mit::kEnter));
        write_frame(mit::encode_command(0.0, 0.0, 0.0, 0.0, 0.0, ranges_));
        return true;
    }

    void close() override {
        if (!running_) return;
        write_frame(mit::encode_command(0.0, 0.0, 0.0, 0.0, 0.0, ranges_));
        write_frame(mit::special_frame(mit::kExit));
        running_ = false;
        if (rx_thread_.joinable()) rx_thread_.join();
        bus_->close();
    }

    void command(double q, double dq, double tau, double kp, double kd) override {
        if (!running_) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            last_tx_ = now_s();
        }
        write_frame(mit::encode_command(q, dq, kp, kd, tau, ranges_));
    }

    GripperRaw state() const override {
        double last_tx = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            last_tx = last_tx_;
        }
        // Keep feedback alive on Damiao motors while IDLE before the first gripper command.
        if (running_ && now_s() - last_tx > 0.05) {
            const_cast<MitCanGripperBackend*>(this)->command(0.0, 0.0, 0.0, 0.0, 0.0);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        return raw_;
    }

private:
    void write_frame(const std::array<uint8_t, 8>& data) {
        std::lock_guard<std::mutex> lk(tx_mtx_);
        if (bus_) bus_->write(CanFrame{static_cast<uint32_t>(cfg_.motor_id), 8, data});
    }

    void rx_loop() {
        while (running_) {
            CanFrame f;
            if (!bus_->read(&f, 10)) continue;
            if (cfg_.feedback_id >= 0 && f.id != static_cast<uint32_t>(cfg_.feedback_id)) continue;
            if (mit::reply_id(f, cfg_.id_in_low_nibble) != cfg_.motor_id) continue;
            mit::Reply rep;
            if (!mit::decode_reply(f, ranges_, cfg_.id_in_low_nibble, &rep)) continue;
            std::lock_guard<std::mutex> lk(mtx_);
            raw_ = {true, now_s(), rep.q, rep.dq, rep.tau};
        }
    }

    GripperConfig cfg_;
    mit::Ranges ranges_;
    std::unique_ptr<CanBus> bus_;
    std::mutex tx_mtx_;
    mutable std::mutex mtx_;
    GripperRaw raw_{};
    double last_tx_ = 0;
    std::atomic<bool> running_{false};
    std::thread rx_thread_;
};

class PiperGripperBackend : public GripperBackend {
public:
    PiperGripperBackend(std::shared_ptr<PiperGripperBridge> bridge, const GripperConfig& cfg)
        : bridge_(std::move(bridge)), cfg_(cfg) {}

    ~PiperGripperBackend() override { close(); }

    std::string name() const override { return "piper_can"; }

    bool open(std::string* err) override {
        std::lock_guard<std::mutex> lk(bridge_->mtx);
        if (!bridge_->open || !bridge_->bus) {
            if (err) *err = "piper_can transport must be open before opening piper gripper";
            return false;
        }
        bridge_->effort_limit_nm = cfg_.default_effort_nm;
        bridge_->clear_pending = true;
        return true;
    }

    void close() override {
        if (!bridge_) return;
        std::lock_guard<std::mutex> lk(bridge_->mtx);
        if (bridge_->open && bridge_->bus) {
            bridge_->bus->write(
                CanFrame{piper::kIdGripperCtrl, 8, piper::encode_gripper_ctrl(0.0, 0.0, 0x00, 0x00)});
        }
    }

    void set_effort_limit(double effort_nm) override {
        std::lock_guard<std::mutex> lk(bridge_->mtx);
        bridge_->effort_limit_nm = clamp(effort_nm, 0.0, cfg_.max_effort_nm);
    }

    void command(double q, double, double, double, double) override {
        std::lock_guard<std::mutex> lk(bridge_->mtx);
        if (!bridge_->open || !bridge_->bus) return;
        const double width_m = clamp(cfg_.q_to_width(q), 0.0, cfg_.open_width_m);
        const uint8_t status = bridge_->clear_pending ? 0x03 : 0x01;
        bridge_->clear_pending = false;
        bridge_->bus->write(
            CanFrame{piper::kIdGripperCtrl, 8, piper::encode_gripper_ctrl(width_m, bridge_->effort_limit_nm, status)});
    }

    GripperRaw state() const override {
        std::lock_guard<std::mutex> lk(bridge_->mtx);
        return bridge_->raw;
    }

private:
    std::shared_ptr<PiperGripperBridge> bridge_;
    GripperConfig cfg_;
};

}  // namespace

std::unique_ptr<GripperBackend> make_mit_can_gripper_backend(const ArmPortConfig& arm, const GripperConfig& cfg,
                                                             std::string* err) {
    if (cfg.motor_id < 0 || cfg.motor_id > (cfg.id_in_low_nibble ? 15 : 255)) {
        if (err) *err = "gripper.motor_id out of range";
        return nullptr;
    }
    return std::make_unique<MitCanGripperBackend>(arm, cfg);
}

std::unique_ptr<GripperBackend> make_piper_gripper_backend(ArmTransport* transport, const GripperConfig& cfg,
                                                           std::string* err) {
    auto* pt = dynamic_cast<PiperCanTransport*>(transport);
    if (!pt) {
        if (err) *err = "gripper.backend 'piper_can' requires arm.driver 'piper_can'";
        return nullptr;
    }
    return std::make_unique<PiperGripperBackend>(pt->gripper_bridge(), cfg);
}

// ---------------------------------------------------------------- controller

GripperController::GripperController(GripperConfig cfg, std::unique_ptr<GripperBackend> backend)
    : cfg_(std::move(cfg)), backend_(std::move(backend)) {}

bool GripperController::open(std::string* err) { return backend_ ? backend_->open(err) : true; }

void GripperController::close() {
    if (backend_) backend_->close();
}

void GripperController::command(double width, double effort, double speed, bool grasp) {
    std::lock_guard<std::mutex> lk(mtx_);
    target_q_ = cfg_.width_to_q(width);
    effort_ = effort > 0 ? std::min(effort, cfg_.max_effort_nm) : cfg_.default_effort_nm;
    speed_ = speed > 0 ? speed : cfg_.speed_rad_s;
    grasp_ = grasp;
    new_cmd_ = true;
    active_ = true;
    if (backend_) backend_->set_effort_limit(effort_);
    st_.target_width = clamp(width, 0.0, cfg_.open_width_m);
    st_.effort = effort_;
    st_.object_width = -1;
    stall_t_ = 0;
}

void GripperController::step(double now, double dt) {
    if (!backend_) return;
    const GripperRaw raw = backend_->state();
    std::lock_guard<std::mutex> lk(mtx_);
    st_.online = raw.valid && (now - raw.stamp) < cfg_.stale_s;
    st_.q = raw.q;
    st_.dq = raw.dq;
    st_.tau = raw.tau;
    st_.width = clamp(cfg_.q_to_width(raw.q), 0.0, cfg_.open_width_m);
    st_.stamp = raw.stamp;
    if (!st_.online) {
        st_.status = GripperStatus::OFFLINE;
        ref_init_ = false;
        return;  // never command blind; the DEX service brakes on its own after 1 s
    }
    if (!active_) {
        st_.status = GripperStatus::IDLE;
        return;
    }
    if (!ref_init_ || new_cmd_) {
        if (!ref_init_) ref_q_ = raw.q;
        ref_init_ = true;
        new_cmd_ = false;
        if (st_.status != GripperStatus::GRASPED || !grasp_) st_.status = GripperStatus::MOVING;
    }
    // Rate-limited reference towards the target.
    const double e = target_q_ - ref_q_;
    ref_q_ += clamp(e, -speed_ * dt, speed_ * dt);
    // Effort limit: the reference may lead the measured position by at most effort/kp.
    const double lead = effort_ / std::max(cfg_.kp, 1e-6);
    const double ref_unclamped = ref_q_;
    ref_q_ = clamp(ref_q_, raw.q - lead, raw.q + lead);
    const bool pushing = std::abs(ref_unclamped - ref_q_) > 1e-6 || std::abs(raw.q - ref_q_) > 0.8 * lead;
    backend_->command(ref_q_, 0.0, 0.0, cfg_.kp, cfg_.kd);

    const bool at_target = std::abs(raw.q - target_q_) <= cfg_.reach_tol_rad;
    const bool stalled = std::abs(raw.dq) < cfg_.stall_vel;
    if (at_target && std::abs(ref_q_ - target_q_) < 1e-6) {
        st_.status = grasp_ ? GripperStatus::MISSED : GripperStatus::REACHED;
        stall_t_ = 0;
        st_.object_width = -1;
    } else if (pushing && stalled && !at_target) {
        stall_t_ += dt;
        if (stall_t_ >= cfg_.stall_time) {
            st_.status = GripperStatus::GRASPED;
            if (st_.object_width < 0) st_.object_width = st_.width;
        }
    } else {
        stall_t_ = 0;
        if (st_.status != GripperStatus::GRASPED) st_.status = GripperStatus::MOVING;
    }
}

GripperState GripperController::state() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return st_;
}

}  // namespace robotune
