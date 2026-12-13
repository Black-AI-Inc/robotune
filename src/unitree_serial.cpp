// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/unitree_serial.h"

#include <stdexcept>
#include <thread>
#include <time.h>

namespace robotune {
namespace {

void sleep_until_ns(const timespec& t) {
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, nullptr) == EINTR) {
    }
}

timespec add_us(timespec t, long us) {
    t.tv_nsec += us * 1000;
    while (t.tv_nsec >= 1000000000L) {
        t.tv_nsec -= 1000000000L;
        ++t.tv_sec;
    }
    return t;
}

}  // namespace

UnitreeSerialTransport::UnitreeSerialTransport(ArmPortConfig cfg, Calibration calib, int dof)
    : cfg_(std::move(cfg)), calib_(calib), n_(dof) {
    joint_of_id_.fill(-1);
    if (cfg_.gear_ratio.size() != 0 && cfg_.gear_ratio.size() != n_)
        throw std::runtime_error("arm.gear_ratio needs one value per joint");
    for (int i = 0; i < n_; ++i) {
        const int id = cfg_.motor_ids[i];
        if (id < 0 || id > 15) throw std::runtime_error("unitree_serial: motor id out of range 0..15");
        if (joint_of_id_[id] >= 0) throw std::runtime_error("unitree_serial: duplicate motor id");
        joint_of_id_[id] = i;
        ratio_of_id_[id] = cfg_.gear_ratio.size() ? cfg_.gear_ratio[i] : protocol::gear_ratio(static_cast<uint8_t>(id));
    }
}

UnitreeSerialTransport::~UnitreeSerialTransport() { close(); }

bool UnitreeSerialTransport::open(std::string* err) {
    if (!port_.open(cfg_.port, cfg_.baudrate, cfg_.exclusive, err)) return false;
    {
        std::lock_guard<std::mutex> lk(fb_mtx_);
        fb_ = {};
    }
    port_.start_reader([this](const MotorFeedback& fb) { on_frame(fb); }, &ratio_of_id_);
    return true;
}

void UnitreeSerialTransport::close() {
    if (port_.is_open()) {
        for (int k = 0; k < 3; ++k) stop_all();
    }
    port_.close();
}

MotorCommand UnitreeSerialTransport::to_motor(const JointCommand& c, const JointCalibration& cal) {
    // q_u = g*q_m + offset  =>  q_m = (q_u - offset)/g, dq_m = dq_u/g, tau_m = g*tau_u, kp_m = g^2*kp_u.
    const double g = cal.gain();
    MotorCommand m;
    m.mode = c.mode ? 1 : 0;
    m.watchdog = true;
    m.q = (c.q - cal.offset) / g;
    m.dq = c.dq / g;
    m.tau = c.tau * g;
    m.kp = c.kp * g * g;
    m.kd = c.kd * g * g;
    return m;
}

JointFeedback UnitreeSerialTransport::to_joint(const MotorFeedback& f, const JointCalibration& cal) {
    const double g = cal.gain();
    JointFeedback j;
    j.valid = true;
    j.q = g * f.q + cal.offset;
    j.dq = g * f.dq;
    j.tau = f.tau / g;
    j.mode = f.mode;
    j.timeout = f.timeout;
    j.error = f.error;
    j.warning = f.warning;
    j.temp_driver = f.temp_driver;
    j.temp_winding = f.temp_winding;
    j.voltage = f.voltage;
    return j;
}

void UnitreeSerialTransport::on_frame(const MotorFeedback& fb) {
    const int j = joint_of_id_[fb.id & 0x0F];
    if (j < 0) return;
    JointFeedback jf = to_joint(fb, calib_[j]);
    jf.stamp = now_s();
    std::lock_guard<std::mutex> lk(fb_mtx_);
    jf.count = fb_[j].count + 1;
    fb_[j] = jf;
}

void UnitreeSerialTransport::write_packet(const protocol::Packet& p) { port_.write(p.data(), p.size()); }

void UnitreeSerialTransport::send(const JointCommands& cmds) {
    if (!port_.is_open()) return;
    for (int i = 0; i < n_; ++i) {
        const auto id = static_cast<uint8_t>(cfg_.motor_ids[i]);
        write_packet(protocol::encode_control(id, to_motor(cmds[i], calib_[i]), ratio_of_id_[id]));
        // Half-duplex bus: leave room for the reply before the next command goes out (vendor timing).
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        sleep_until_ns(add_us(t, cfg_.tx_gap_us));
    }
    ++sends_;
}

void UnitreeSerialTransport::stop_all() {
    if (!port_.is_open()) return;
    for (int i = 0; i < n_; ++i) {
        MotorCommand m;
        m.mode = 0;
        m.watchdog = false;
        const auto id = static_cast<uint8_t>(cfg_.motor_ids[i]);
        write_packet(protocol::encode_control(id, m, ratio_of_id_[id]));
        std::this_thread::sleep_for(std::chrono::microseconds(cfg_.tx_gap_us));
    }
}

void UnitreeSerialTransport::clear_faults() {
    if (!port_.is_open()) return;
    for (int i = 0; i < n_; ++i) {
        write_packet(protocol::encode_clear(static_cast<uint8_t>(cfg_.motor_ids[i])));
        std::this_thread::sleep_for(std::chrono::microseconds(cfg_.tx_gap_us));
    }
}

void UnitreeSerialTransport::reset_motors() {
    if (!port_.is_open()) return;
    for (int i = 0; i < n_; ++i) {
        write_packet(protocol::encode_reset(static_cast<uint8_t>(cfg_.motor_ids[i])));
        std::this_thread::sleep_for(std::chrono::microseconds(cfg_.tx_gap_us));
    }
}

JointFeedbacks UnitreeSerialTransport::feedback() const {
    std::lock_guard<std::mutex> lk(fb_mtx_);
    return fb_;
}

TransportStats UnitreeSerialTransport::stats() const {
    TransportStats s;
    s.sends = sends_;
    s.frames_ok = port_.frames_ok();
    s.frames_bad = port_.frames_bad();
    s.write_errors = port_.write_errors();
    std::lock_guard<std::mutex> lk(fb_mtx_);
    for (int i = 0; i < n_; ++i) s.frames_per_joint[i] = fb_[i].count;
    return s;
}

}  // namespace robotune
