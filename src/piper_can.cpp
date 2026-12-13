// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/piper_can.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace robotune {
namespace piper {
namespace {

constexpr double kDegToRadMilli = 3.14159265358979323846 / 180000.0;
constexpr double kRadToDegMilli = 180000.0 / 3.14159265358979323846;

int16_t i16_be(const uint8_t* p) {
    return static_cast<int16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}
uint16_t u16_be(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}
int32_t i32_be(const uint8_t* p) {
    return static_cast<int32_t>((static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
                                (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]));
}
void put_i16_be(uint8_t* p, int16_t v) {
    const uint16_t u = static_cast<uint16_t>(v);
    p[0] = static_cast<uint8_t>((u >> 8) & 0xFF);
    p[1] = static_cast<uint8_t>(u & 0xFF);
}
void put_u16_be(uint8_t* p, uint16_t u) {
    p[0] = static_cast<uint8_t>((u >> 8) & 0xFF);
    p[1] = static_cast<uint8_t>(u & 0xFF);
}
void put_i32_be(uint8_t* p, int32_t v) {
    const uint32_t u = static_cast<uint32_t>(v);
    p[0] = static_cast<uint8_t>((u >> 24) & 0xFF);
    p[1] = static_cast<uint8_t>((u >> 16) & 0xFF);
    p[2] = static_cast<uint8_t>((u >> 8) & 0xFF);
    p[3] = static_cast<uint8_t>(u & 0xFF);
}

std::string arm_status_string(uint8_t code) {
    switch (code) {
        case 0x01: return "emergency stop";
        case 0x02: return "no IK solution";
        case 0x03: return "singularity";
        case 0x04: return "target exceeds limit";
        case 0x05: return "joint comm error";
        case 0x06: return "brake not released";
        case 0x07: return "collision protection";
        case 0x08: return "teach overspeed";
        case 0x09: return "joint status error";
        case 0x0A: return "controller fault";
        case 0x0E: return "controller NTC overheat";
        case 0x0F: return "resistor NTC overheat";
        default: return "arm status 0x" + std::to_string(code);
    }
}

}  // namespace

uint32_t double_to_uint(double x, double lo, double hi, int bits) {
    const double maxv = static_cast<double>((1u << bits) - 1);
    x = clamp(x, lo, hi);
    return static_cast<uint32_t>(std::lround((x - lo) * maxv / (hi - lo)));
}

double uint_to_double(uint32_t x, double lo, double hi, int bits) {
    const double maxv = static_cast<double>((1u << bits) - 1);
    return static_cast<double>(x) * (hi - lo) / maxv + lo;
}

std::array<uint8_t, 8> encode_mit_command(double q, double dq, double kp, double kd, double tau) {
    const uint32_t p = double_to_uint(q, kPMin, kPMax, 16);
    const uint32_t v = double_to_uint(dq, kVMin, kVMax, 12);
    const uint32_t a = double_to_uint(kp, kKpMin, kKpMax, 12);
    const uint32_t d = double_to_uint(kd, kKdMin, kKdMax, 12);
    const uint32_t t = double_to_uint(tau, kTMin, kTMax, 8);
    std::array<uint8_t, 8> out{};
    out[0] = static_cast<uint8_t>((p >> 8) & 0xFF);
    out[1] = static_cast<uint8_t>(p & 0xFF);
    out[2] = static_cast<uint8_t>((v >> 4) & 0xFF);
    out[3] = static_cast<uint8_t>(((v & 0xF) << 4) | ((a >> 8) & 0xF));
    out[4] = static_cast<uint8_t>(a & 0xFF);
    out[5] = static_cast<uint8_t>((d >> 4) & 0xFF);
    out[6] = static_cast<uint8_t>(((d & 0xF) << 4) | ((t >> 4) & 0xF));
    const uint8_t crc = static_cast<uint8_t>((out[0] ^ out[1] ^ out[2] ^ out[3] ^ out[4] ^ out[5] ^ out[6]) & 0x0F);
    out[7] = static_cast<uint8_t>(((t & 0xF) << 4) | crc);
    return out;
}

bool decode_mit_command(const std::array<uint8_t, 8>& d, double* q, double* dq, double* kp, double* kd, double* tau) {
    const uint8_t crc = static_cast<uint8_t>((d[0] ^ d[1] ^ d[2] ^ d[3] ^ d[4] ^ d[5] ^ d[6]) & 0x0F);
    if ((d[7] & 0x0F) != crc) return false;
    const uint32_t p = (static_cast<uint32_t>(d[0]) << 8) | d[1];
    const uint32_t v = (static_cast<uint32_t>(d[2]) << 4) | (d[3] >> 4);
    const uint32_t a = (static_cast<uint32_t>(d[3] & 0xF) << 8) | d[4];
    const uint32_t k = (static_cast<uint32_t>(d[5]) << 4) | (d[6] >> 4);
    const uint32_t t = (static_cast<uint32_t>(d[6] & 0xF) << 4) | (d[7] >> 4);
    *q = uint_to_double(p, kPMin, kPMax, 16);
    *dq = uint_to_double(v, kVMin, kVMax, 12);
    *kp = uint_to_double(a, kKpMin, kKpMax, 12);
    *kd = uint_to_double(k, kKdMin, kKdMax, 12);
    *tau = uint_to_double(t, kTMin, kTMax, 8);
    return true;
}

std::array<uint8_t, 8> encode_enable(uint8_t motor_num, bool enable) {
    return {motor_num, static_cast<uint8_t>(enable ? 0x02 : 0x01), 0, 0, 0, 0, 0, 0};
}

std::array<uint8_t, 8> encode_motion_ctrl_1(uint8_t estop, uint8_t track_ctrl, uint8_t teach_ctrl) {
    return {estop, track_ctrl, teach_ctrl, 0, 0, 0, 0, 0};
}

std::array<uint8_t, 8> encode_motion_ctrl_2(uint8_t ctrl_mode, uint8_t move_mode, uint8_t spd_rate,
                                            uint8_t mit_mode, uint8_t install_pos) {
    return {ctrl_mode, move_mode, spd_rate, mit_mode, 0, install_pos, 0, 0};
}

std::array<uint8_t, 8> encode_gripper_ctrl(double width_m, double effort_nm, uint8_t status_code, uint8_t set_zero) {
    std::array<uint8_t, 8> out{};
    const int32_t stroke_001mm = static_cast<int32_t>(std::llround(clamp(width_m, 0.0, 0.15) * 1e6));
    const uint16_t eff_001nm = static_cast<uint16_t>(std::llround(clamp(effort_nm, 0.0, 5.0) * 1e3));
    put_i32_be(out.data(), stroke_001mm);
    put_u16_be(out.data() + 4, eff_001nm);
    out[6] = status_code;
    out[7] = set_zero;
    return out;
}

bool decode_high_spd(const CanFrame& f, int joint_idx, HighSpdFeedback* out) {
    if (f.len < 8 || joint_idx < 0 || joint_idx >= kArmJoints) return false;
    out->dq = i16_be(f.data.data()) * 1e-3;
    const double coeff = joint_idx < 3 ? kEffortCoeff13 : kEffortCoeff46;
    out->tau = i16_be(f.data.data() + 2) * 1e-3 * coeff;
    out->q = i32_be(f.data.data() + 4) * 1e-3;
    return true;
}

bool decode_low_spd(const CanFrame& f, LowSpdFeedback* out) {
    if (f.len < 6) return false;
    out->voltage = u16_be(f.data.data()) * 0.1;
    out->foc_temp = i16_be(f.data.data() + 2);
    out->motor_temp = static_cast<int8_t>(f.data[4]);
    out->foc_status = f.data[5];
    return true;
}

bool decode_arm_status(const CanFrame& f, ArmStatus* out) {
    if (f.len < 8) return false;
    out->ctrl_mode = f.data[0];
    out->arm_status = f.data[1];
    out->mode_feed = f.data[2];
    out->err_code = u16_be(f.data.data() + 6);
    return true;
}

bool decode_joint_pair(const CanFrame& f, double* j_a_rad, double* j_b_rad) {
    if (f.len < 8) return false;
    *j_a_rad = i32_be(f.data.data()) * kDegToRadMilli;
    *j_b_rad = i32_be(f.data.data() + 4) * kDegToRadMilli;
    return true;
}

bool decode_gripper(const CanFrame& f, GripperFeedback* out) {
    if (f.len < 7) return false;
    out->width_m = i32_be(f.data.data()) * 1e-6;
    out->effort_nm = i16_be(f.data.data() + 4) * 1e-3;
    out->status = f.data[6];
    return true;
}

std::array<uint8_t, 8> encode_high_spd(int joint_idx, double dq, double tau, double q) {
    std::array<uint8_t, 8> out{};
    const double coeff = joint_idx < 3 ? kEffortCoeff13 : kEffortCoeff46;
    const int16_t sp = static_cast<int16_t>(clamp(std::llround(dq * 1e3), -32768LL, 32767LL));
    const int16_t cur = static_cast<int16_t>(clamp(std::llround((tau / coeff) * 1e3), -32768LL, 32767LL));
    const int32_t pos = static_cast<int32_t>(std::llround(q * 1e3));
    put_i16_be(out.data(), sp);
    put_i16_be(out.data() + 2, cur);
    put_i32_be(out.data() + 4, pos);
    return out;
}

std::array<uint8_t, 8> encode_low_spd(double voltage, int foc_temp, int motor_temp, uint8_t foc_status) {
    std::array<uint8_t, 8> out{};
    put_u16_be(out.data(), static_cast<uint16_t>(clamp(std::llround(voltage * 10.0), 0LL, 65535LL)));
    put_i16_be(out.data() + 2, static_cast<int16_t>(clamp<long>(foc_temp, -32768, 32767)));
    out[4] = static_cast<uint8_t>(static_cast<int8_t>(clamp(motor_temp, -128, 127)));
    out[5] = foc_status;
    return out;
}

std::array<uint8_t, 8> encode_arm_status(uint8_t ctrl_mode, uint8_t arm_status, uint8_t mode_feed, uint16_t err) {
    std::array<uint8_t, 8> out{};
    out[0] = ctrl_mode;
    out[1] = arm_status;
    out[2] = mode_feed;
    put_u16_be(out.data() + 6, err);
    return out;
}

std::array<uint8_t, 8> encode_joint_pair(double j_a_rad, double j_b_rad) {
    std::array<uint8_t, 8> out{};
    put_i32_be(out.data(), static_cast<int32_t>(std::llround(j_a_rad * kRadToDegMilli)));
    put_i32_be(out.data() + 4, static_cast<int32_t>(std::llround(j_b_rad * kRadToDegMilli)));
    return out;
}

std::array<uint8_t, 8> encode_gripper_fb(double width_m, double effort_nm, uint8_t status) {
    std::array<uint8_t, 8> out{};
    put_i32_be(out.data(), static_cast<int32_t>(std::llround(width_m * 1e6)));
    put_i16_be(out.data() + 4, static_cast<int16_t>(clamp(std::llround(effort_nm * 1e3), -32768LL, 32767LL)));
    out[6] = status;
    return out;
}

std::string foc_status_string(uint32_t code) {
    if (code == 0) return "ok";
    const uint8_t foc = static_cast<uint8_t>(code & 0xBFu);
    const uint8_t arm_st = static_cast<uint8_t>((code >> 8) & 0xFFu);
    std::string s;
    auto add = [&](const char* msg) { s += s.empty() ? msg : (std::string(", ") + msg); };
    if (foc & (1u << 0)) add("under-voltage");
    if (foc & (1u << 1)) add("motor over-temperature");
    if (foc & (1u << 2)) add("driver over-current");
    if (foc & (1u << 3)) add("driver over-temperature");
    if (foc & (1u << 4)) add("collision protection");
    if (foc & (1u << 5)) add("driver error");
    if (foc & (1u << 7)) add("stall protection");
    if (arm_st != 0) add(arm_status_string(arm_st).c_str());
    return s.empty() ? "fault" : s;
}

}  // namespace piper

// ============================================================================ EmulatedPiperBus

EmulatedPiperBus::EmulatedPiperBus(double open_width_m)
    : open_width_m_(open_width_m), g_width_(open_width_m), g_target_(open_width_m) {}

bool EmulatedPiperBus::open(std::string*) {
    std::lock_guard<std::mutex> lk(mtx_);
    open_ = true;
    last_step_ = now_s();
    rx_.clear();
    queue_telemetry();
    return true;
}

void EmulatedPiperBus::close() {
    std::lock_guard<std::mutex> lk(mtx_);
    open_ = false;
    rx_.clear();
}

void EmulatedPiperBus::step_to(double now) {
    const double dt = last_step_ > 0 ? clamp(now - last_step_, 0.0, 0.02) : 0.0;
    last_step_ = now;
    if (dt <= 0) return;

    constexpr double J = 0.04, b = 0.1;
    for (int i = 0; i < piper::kArmJoints; ++i) {
        auto& j = joints_[i];
        if (j.enabled && j.fault == 0 && mit_mode_) {
            const double t = clamp(j.ckp * (j.cq - j.q) + j.ckd * (j.cdq - j.dq) + j.ctau, piper::kTMin, piper::kTMax);
            j.dq = (j.dq + dt / J * (j.ckp * (j.cq - j.q) + j.ckd * j.cdq + j.ctau)) / (1.0 + dt / J * (j.ckd + b));
            j.tau = t;
        } else {
            j.dq = j.dq / (1.0 + dt / J * b);
            j.tau = 0.0;
        }
        j.q += dt * j.dq;
    }

    if (g_enabled_) {
        const double max_step = 0.25 * dt;
        double next_w = g_width_ + clamp(g_target_ - g_width_, -max_step, max_step);
        if (g_object_w_ >= 0.0 && next_w < g_object_w_) {
            next_w = g_object_w_;
            g_effort_ = std::min(1.5, g_effort_ + 20.0 * dt);
        } else {
            g_effort_ = 0.0;
        }
        g_width_ = clamp(next_w, 0.0, open_width_m_);
    } else {
        g_effort_ = 0.0;
    }
}

void EmulatedPiperBus::queue_telemetry() {
    auto push = [&](uint32_t id, const std::array<uint8_t, 8>& data) {
        rx_.push_back(CanFrame{id, 8, data});
    };
    for (int i = 0; i < piper::kArmJoints; ++i) {
        const auto& j = joints_[i];
        push(piper::kIdHighSpdBase + static_cast<uint32_t>(i), piper::encode_high_spd(i, j.dq, j.tau, j.q));
        const uint8_t foc = static_cast<uint8_t>((j.enabled && j.fault == 0 ? (1u << 6) : 0u) | (j.fault & 0xBFu));
        push(piper::kIdLowSpdBase + static_cast<uint32_t>(i), piper::encode_low_spd(24.0, 35, 38, foc));
    }
    push(piper::kIdJoint12, piper::encode_joint_pair(joints_[0].q, joints_[1].q));
    push(piper::kIdJoint34, piper::encode_joint_pair(joints_[2].q, joints_[3].q));
    push(piper::kIdJoint56, piper::encode_joint_pair(joints_[4].q, joints_[5].q));
    push(piper::kIdArmStatus, piper::encode_arm_status(ctrl_mode_, 0x00, move_mode_, 0));
    push(piper::kIdGripperFb,
         piper::encode_gripper_fb(g_width_, g_effort_, static_cast<uint8_t>(g_enabled_ ? 0xC0 : 0x80)));
    while (rx_.size() > 512) rx_.pop_front();
}

bool EmulatedPiperBus::write(const CanFrame& f) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!open_ || f.len < 8) return false;
    const double now = now_s();
    if (f.id == piper::kIdEnable) {
        const uint8_t num = f.data[0];
        const bool en = f.data[1] == 0x02;
        if (num == 7 || num == 0xFF) {
            for (auto& j : joints_) j.enabled = en && j.fault == 0;
            if (num == 0xFF) g_enabled_ = en;
        } else if (num >= 1 && num <= piper::kArmJoints) {
            joints_[num - 1].enabled = en && joints_[num - 1].fault == 0;
        }
        queue_telemetry();
        return true;
    }
    if (f.id == piper::kIdMotionCtrl2) {
        ctrl_mode_ = f.data[0];
        move_mode_ = f.data[1];
        mit_mode_ = (f.data[0] == 0x01 && f.data[1] == 0x04 && f.data[3] == 0xAD);
        queue_telemetry();
        return true;
    }
    if (f.id == piper::kIdMotionCtrl1) {
        if (f.data[0] == 0x01) {
            for (auto& j : joints_) j.enabled = false;
        } else if (f.data[0] == 0x02) {
            for (auto& j : joints_) j.fault = 0;
        }
        queue_telemetry();
        return true;
    }
    if (f.id == piper::kIdGripperCtrl) {
        const int32_t raw_mm = piper::i32_be(f.data.data());
        g_target_ = clamp(raw_mm * 1e-6, 0.0, open_width_m_);
        g_enabled_ = (f.data[6] == 0x01 || f.data[6] == 0x03);
        step_to(now);
        rx_.push_back(CanFrame{piper::kIdGripperFb, 8,
                                piper::encode_gripper_fb(g_width_, g_effort_, static_cast<uint8_t>(g_enabled_ ? 0xC0 : 0x80))});
        return true;
    }
    if (f.id >= piper::kIdMitCmdBase && f.id < piper::kIdMitCmdBase + piper::kArmJoints) {
        const int idx = static_cast<int>(f.id - piper::kIdMitCmdBase);
        double q, dq, kp, kd, tau;
        if (!piper::decode_mit_command(f.data, &q, &dq, &kp, &kd, &tau)) return false;
        auto& j = joints_[idx];
        j.cq = q;
        j.cdq = dq;
        j.ckp = kp;
        j.ckd = kd;
        j.ctau = tau;
        if (idx == piper::kArmJoints - 1) {
            step_to(now);
            queue_telemetry();
        }
        return true;
    }
    return true;
}

bool EmulatedPiperBus::read(CanFrame* f, int timeout_ms) {
    const double deadline = now_s() + timeout_ms * 1e-3;
    while (true) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!open_) return false;
            if (!rx_.empty()) {
                *f = rx_.front();
                rx_.pop_front();
                return true;
            }
            if ((++telemetry_tick_ % 5) == 0) {
                step_to(now_s());
                queue_telemetry();
                *f = rx_.front();
                rx_.pop_front();
                return true;
            }
        }
        if (now_s() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
}

void EmulatedPiperBus::set_position(int joint, double q) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (joint >= 0 && joint < piper::kArmJoints) {
        joints_[joint].q = q;
        joints_[joint].cq = q;
    }
}

void EmulatedPiperBus::set_fault(int joint, uint8_t foc_fault_bits) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (joint >= 0 && joint < piper::kArmJoints) {
        joints_[joint].fault = foc_fault_bits;
        if (foc_fault_bits) joints_[joint].enabled = false;
    }
}

void EmulatedPiperBus::set_object_width(double w) {
    std::lock_guard<std::mutex> lk(mtx_);
    g_object_w_ = w;
}

bool EmulatedPiperBus::enabled(int joint) const {
    std::lock_guard<std::mutex> lk(mtx_);
    return joint >= 0 && joint < piper::kArmJoints && joints_[joint].enabled;
}

bool EmulatedPiperBus::mit_mode() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return mit_mode_;
}

double EmulatedPiperBus::gripper_width() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return g_width_;
}

// ============================================================================ PiperCanTransport

PiperCanTransport::PiperCanTransport(ArmPortConfig cfg, Calibration cal, int dof, std::unique_ptr<CanBus> bus)
    : cfg_(std::move(cfg)),
      cal_(cal),
      dof_(dof),
      bus_(std::move(bus)),
      bridge_(std::make_shared<PiperGripperBridge>()) {
    if (dof_ != piper::kArmJoints)
        throw std::runtime_error("piper_can requires a 6-DOF arm model, got " + std::to_string(dof_));
}

bool PiperCanTransport::open(std::string* err) {
    if (open_) return true;
    if (!bus_->open(err)) return false;
    {
        std::lock_guard<std::mutex> lk(fb_mtx_);
        fb_ = {};
        has_joint_pos_.fill(false);
        foc_status_.fill(0);
        has_low_spd_.fill(false);
        ctrl_mode_ = 0;
        move_mode_ = 0;
        arm_status_ = 0;
        stats_ = {};
    }
    mode_check_tick_ = 0;
    {
        std::lock_guard<std::mutex> lk(bridge_->mtx);
        bridge_->bus = bus_.get();
        bridge_->open = true;
        bridge_->raw = {};
        bridge_->has_prev = false;
    }
    open_ = true;
    rx_thread_ = std::thread([this] { rx_loop(); });

    const uint8_t ipos = static_cast<uint8_t>(clamp(cfg_.piper.installation_pos, 0, 3));
    std::lock_guard<std::mutex> lk(tx_mtx_);
    if (!bus_->write(CanFrame{piper::kIdEnable, 8, piper::encode_enable(7, true)})) ++stats_.write_errors;
    if (!bus_->write(CanFrame{piper::kIdMotionCtrl2, 8, piper::encode_motion_ctrl_2(0x01, 0x04, 0, 0xAD, ipos)}))
        ++stats_.write_errors;
    return true;
}

void PiperCanTransport::close() {
    if (!open_) return;
    stop_all();
    {
        std::lock_guard<std::mutex> lk(bridge_->mtx);
        if (bridge_->bus) {
            bridge_->bus->write(
                CanFrame{piper::kIdGripperCtrl, 8, piper::encode_gripper_ctrl(0.0, 0.0, 0x00, 0x00)});
        }
        bridge_->open = false;
        bridge_->bus = nullptr;
    }
    open_ = false;
    if (rx_thread_.joinable()) rx_thread_.join();
    bus_->close();
}

void PiperCanTransport::send(const JointCommands& cmds) {
    if (!open_) return;
    const uint8_t ipos = static_cast<uint8_t>(clamp(cfg_.piper.installation_pos, 0, 3));
    bool need_mode_cmd = false;
    {
        std::lock_guard<std::mutex> lk(fb_mtx_);
        if ((ctrl_mode_ != 0x01 || move_mode_ != 0x04) && (mode_check_tick_++ % 50) == 0) need_mode_cmd = true;
    }

    std::lock_guard<std::mutex> lk(tx_mtx_);
    if (need_mode_cmd) {
        if (!bus_->write(CanFrame{piper::kIdMotionCtrl2, 8, piper::encode_motion_ctrl_2(0x01, 0x04, 0, 0xAD, ipos)}))
            ++stats_.write_errors;
    }
    for (int i = 0; i < piper::kArmJoints; ++i) {
        const JointCommand& c = cmds[i];
        const JointCalibration& cal = cal_[i];
        const double g = cal.gain();
        const double qm = c.mode ? (c.q - cal.offset) / g : 0.0;
        const double dqm = c.mode ? c.dq / g : 0.0;
        const double kpm = c.mode ? c.kp * g * g : 0.0;
        const double kdm = c.mode ? c.kd * g * g : 0.0;
        const double taum = c.mode ? c.tau * g : 0.0;
        const CanFrame frame{piper::kIdMitCmdBase + static_cast<uint32_t>(i), 8,
                             piper::encode_mit_command(qm, dqm, kpm, kdm, taum)};
        if (!bus_->write(frame)) ++stats_.write_errors;
        if (cfg_.tx_gap_us > 0 && i + 1 < piper::kArmJoints)
            std::this_thread::sleep_for(std::chrono::microseconds(cfg_.tx_gap_us));
    }
    ++stats_.sends;
}

void PiperCanTransport::stop_all() {
    if (!open_) return;
    std::lock_guard<std::mutex> lk(tx_mtx_);
    for (int i = 0; i < piper::kArmJoints; ++i) {
        if (!bus_->write(CanFrame{piper::kIdMitCmdBase + static_cast<uint32_t>(i), 8,
                                  piper::encode_mit_command(0.0, 0.0, 0.0, 0.0, 0.0)}))
            ++stats_.write_errors;
    }
    if (!bus_->write(CanFrame{piper::kIdEnable, 8, piper::encode_enable(7, false)})) ++stats_.write_errors;
}

void PiperCanTransport::clear_faults() {
    if (!open_) return;
    const uint8_t ipos = static_cast<uint8_t>(clamp(cfg_.piper.installation_pos, 0, 3));
    std::lock_guard<std::mutex> lk(tx_mtx_);
    if (!bus_->write(CanFrame{piper::kIdMotionCtrl1, 8, piper::encode_motion_ctrl_1(0x02, 0x00, 0x00)}))
        ++stats_.write_errors;
    if (!bus_->write(CanFrame{piper::kIdEnable, 8, piper::encode_enable(7, true)})) ++stats_.write_errors;
    if (!bus_->write(CanFrame{piper::kIdMotionCtrl2, 8, piper::encode_motion_ctrl_2(0x01, 0x04, 0, 0xAD, ipos)}))
        ++stats_.write_errors;
}

void PiperCanTransport::reset_motors() { clear_faults(); }

void PiperCanTransport::rx_loop() {
    auto apply_arm_error = [&](int j) {
        const uint8_t foc = static_cast<uint8_t>(foc_status_[j] & 0xBFu);
        const bool bad_arm = arm_status_ != 0 && arm_status_ != 0x04 && arm_status_ != 0x0B && arm_status_ != 0x0C &&
                             arm_status_ != 0x0D;
        uint32_t err = foc;
        if (j == 0 && bad_arm) err |= static_cast<uint32_t>(arm_status_) << 8;
        fb_[j].error = err;
        fb_[j].mode = has_low_spd_[j] ? ((foc_status_[j] & 0x40u) && err == 0 ? 1 : 0) : (err == 0 ? 1 : 0);
    };

    while (open_) {
        CanFrame f;
        if (!bus_->read(&f, 10)) continue;
        const double now = now_s();

        if (f.id >= piper::kIdHighSpdBase && f.id < piper::kIdHighSpdBase + piper::kArmJoints) {
            const int j = static_cast<int>(f.id - piper::kIdHighSpdBase);
            piper::HighSpdFeedback hs;
            if (!piper::decode_high_spd(f, j, &hs)) {
                std::lock_guard<std::mutex> lk(fb_mtx_);
                ++stats_.frames_bad;
                continue;
            }
            const double g = cal_[j].gain();
            std::lock_guard<std::mutex> lk(fb_mtx_);
            fb_[j].valid = true;
            fb_[j].stamp = now;
            ++fb_[j].count;
            if (!has_joint_pos_[j]) fb_[j].q = g * hs.q + cal_[j].offset;
            fb_[j].dq = g * hs.dq;
            fb_[j].tau = hs.tau / g;
            apply_arm_error(j);
            ++stats_.frames_ok;
            ++stats_.frames_per_joint[j];
        } else if (f.id >= piper::kIdLowSpdBase && f.id < piper::kIdLowSpdBase + piper::kArmJoints) {
            const int j = static_cast<int>(f.id - piper::kIdLowSpdBase);
            piper::LowSpdFeedback ls;
            if (!piper::decode_low_spd(f, &ls)) {
                std::lock_guard<std::mutex> lk(fb_mtx_);
                ++stats_.frames_bad;
                continue;
            }
            std::lock_guard<std::mutex> lk(fb_mtx_);
            has_low_spd_[j] = true;
            foc_status_[j] = ls.foc_status;
            fb_[j].voltage = ls.voltage;
            fb_[j].temp_driver = ls.foc_temp;
            fb_[j].temp_winding = ls.motor_temp;
            apply_arm_error(j);
            ++stats_.frames_ok;
        } else if (f.id == piper::kIdJoint12 || f.id == piper::kIdJoint34 || f.id == piper::kIdJoint56) {
            double ja = 0, jb = 0;
            if (!piper::decode_joint_pair(f, &ja, &jb)) {
                std::lock_guard<std::mutex> lk(fb_mtx_);
                ++stats_.frames_bad;
                continue;
            }
            const int base = (f.id - piper::kIdJoint12) * 2;
            std::lock_guard<std::mutex> lk(fb_mtx_);
            has_joint_pos_[base] = true;
            has_joint_pos_[base + 1] = true;
            fb_[base].valid = true;
            fb_[base].stamp = now;
            fb_[base].q = cal_[base].gain() * ja + cal_[base].offset;
            fb_[base + 1].valid = true;
            fb_[base + 1].stamp = now;
            fb_[base + 1].q = cal_[base + 1].gain() * jb + cal_[base + 1].offset;
            apply_arm_error(base);
            apply_arm_error(base + 1);
            ++stats_.frames_ok;
        } else if (f.id == piper::kIdArmStatus) {
            piper::ArmStatus st;
            if (!piper::decode_arm_status(f, &st)) {
                std::lock_guard<std::mutex> lk(fb_mtx_);
                ++stats_.frames_bad;
                continue;
            }
            std::lock_guard<std::mutex> lk(fb_mtx_);
            ctrl_mode_ = st.ctrl_mode;
            move_mode_ = st.mode_feed;
            arm_status_ = st.arm_status;
            apply_arm_error(0);
            ++stats_.frames_ok;
        } else if (f.id == piper::kIdGripperFb) {
            piper::GripperFeedback gf;
            if (!piper::decode_gripper(f, &gf)) {
                std::lock_guard<std::mutex> lk(fb_mtx_);
                ++stats_.frames_bad;
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(fb_mtx_);
                ++stats_.frames_ok;
            }
            std::lock_guard<std::mutex> blk(bridge_->mtx);
            double dq = 0;
            if (bridge_->has_prev && now - bridge_->prev_stamp >= 1e-4)
                dq = (gf.width_m - bridge_->prev_width_m) / (now - bridge_->prev_stamp);
            bridge_->prev_width_m = gf.width_m;
            bridge_->prev_stamp = now;
            bridge_->has_prev = true;
            bridge_->raw = {true, now, gf.width_m, dq, gf.effort_nm};
        }
    }
}

JointFeedbacks PiperCanTransport::feedback() const {
    std::lock_guard<std::mutex> lk(fb_mtx_);
    return fb_;
}

TransportStats PiperCanTransport::stats() const {
    std::lock_guard<std::mutex> lk(fb_mtx_);
    return stats_;
}

std::string PiperCanTransport::error_string(uint32_t error) const { return piper::foc_status_string(error); }

}  // namespace robotune
