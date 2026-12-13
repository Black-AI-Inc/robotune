// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Driver "mit_can": joint modules speaking the MIT-mode CAN protocol (the open Mini Cheetah motor protocol that
// most joint-module vendors implement as their "MIT mode").
//
// Command (8 bytes, CAN id = motor id): p 16 bit | v 12 | kp 12 | kd 12 | tau 12, each mapped linearly onto the
//   motor's full-scale range [-p_max, p_max], [-v_max, v_max], [0, kp_max], [0, kd_max], [-t_max, t_max].
// Reply (6 or 8 bytes): data[0] = motor id (or status << 4 | id), p 16 | v 12 | tau 12, optional temperatures.
// Special frames: FF*7 FC enter motor mode, FD exit, FE set zero, FB clear error (some vendors).
// Values are on the module's output shaft; JointCalibration (direction, offset) maps them to the URDF frame.

#include "robotune/transport.h"

#include <array>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

namespace robotune {

struct CanFrame {
    uint32_t id = 0;
    uint8_t len = 0;
    std::array<uint8_t, 8> data{};
};

/** Raw CAN access. SocketCanBus for Linux, EmulatedMitBus for tests and dry runs. */
class CanBus {
public:
    virtual ~CanBus() = default;
    virtual bool open(std::string* err) = 0;
    virtual void close() = 0;
    virtual bool write(const CanFrame& f) = 0;
    /** Waits up to timeout_ms for a frame. */
    virtual bool read(CanFrame* f, int timeout_ms) = 0;
};

/** Linux SocketCAN (bring the interface up first: ip link set can0 up type can bitrate 1000000). */
class SocketCanBus : public CanBus {
public:
    explicit SocketCanBus(std::string iface, bool can_fd = false) : iface_(std::move(iface)), can_fd_(can_fd) {}
    ~SocketCanBus() override { close(); }
    bool open(std::string* err) override;
    void close() override;
    bool write(const CanFrame& f) override;
    bool read(CanFrame* f, int timeout_ms) override;

private:
    std::string iface_;
    bool can_fd_ = false;
    int fd_ = -1;
};

namespace mit {

struct Ranges {
    double p_max = 12.5, v_max = 45.0, t_max = 18.0, kp_max = 500.0, kd_max = 5.0;
};

struct Reply {
    int id = 0;
    int status = 0;  // high nibble of data[0] when the id is in the low nibble, else 0
    double q = 0, dq = 0, tau = 0;
    bool has_temps = false;
    int temp_mos = 0, temp_rotor = 0;
};

uint32_t float_to_uint(double x, double lo, double hi, int bits);
double uint_to_float(uint32_t x, double lo, double hi, int bits);

std::array<uint8_t, 8> encode_command(double q, double dq, double kp, double kd, double tau, const Ranges& r);
std::array<uint8_t, 8> special_frame(uint8_t last);  // FF FF FF FF FF FF FF <last>
constexpr uint8_t kEnter = 0xFC, kExit = 0xFD, kSetZero = 0xFE, kClearError = 0xFB;

/** Motor id of a reply (before the ranges are known). */
int reply_id(const CanFrame& f, bool id_in_low_nibble);
bool decode_reply(const CanFrame& f, const Ranges& r, bool id_in_low_nibble, Reply* out);
/** Inverse of encode_command (used by the emulator and the tests). */
void decode_command(const std::array<uint8_t, 8>& d, const Ranges& r, double* q, double* dq, double* kp, double* kd,
                    double* tau);
std::array<uint8_t, 8> encode_reply(int id, int status, double q, double dq, double tau, const Ranges& r,
                                    bool id_in_low_nibble, int temp_mos = 35, int temp_rotor = 40);

/** Status nibble (Damiao-style): 0 disabled, 1 enabled, 8.. faults. */
std::string status_string(int status);

}  // namespace mit

/**
 * Motors that answer MIT-mode commands on a CAN bus, without physics beyond a rigid rotor per joint
 * (no gravity, no coupling). Lets the whole stack run against the real codec on a laptop or in CI.
 */
class EmulatedMitBus : public CanBus {
public:
    EmulatedMitBus(std::vector<int> motor_ids, std::vector<mit::Ranges> ranges, bool id_in_low_nibble, int feedback_id);
    bool open(std::string*) override { return true; }
    void close() override {}
    bool write(const CanFrame& f) override;
    bool read(CanFrame* f, int timeout_ms) override;
    /** Test hooks. */
    void set_position(int motor_id, double q);
    void set_fault(int motor_id, int status);
    bool enabled(int motor_id) const;

private:
    struct Motor {
        int id;
        mit::Ranges r;
        double q = 0, dq = 0, tau = 0, t_last = 0;
        bool enabled = false;
        int fault = 0;
    };
    Motor* find(int id);
    const Motor* find(int id) const;
    std::vector<Motor> motors_;
    bool low_nibble_;
    int feedback_id_;
    mutable std::mutex mtx_;
    std::deque<CanFrame> replies_;
};

class MitCanTransport : public ArmTransport {
public:
    MitCanTransport(ArmPortConfig cfg, Calibration calib, int dof, std::unique_ptr<CanBus> bus);
    ~MitCanTransport() override;

    std::string name() const override { return "mit_can:" + cfg_.port; }
    bool open(std::string* err) override;
    void close() override;
    bool is_open() const override { return running_; }
    void send(const JointCommands& cmds) override;
    void stop_all() override;
    void clear_faults() override;
    void reset_motors() override { clear_faults(); }
    JointFeedbacks feedback() const override;
    TransportStats stats() const override;
    std::string error_string(uint32_t error) const override;
    CanBus* bus() { return bus_.get(); }

private:
    void reader();
    void write(uint32_t id, const std::array<uint8_t, 8>& d);
    mit::Ranges ranges(int joint) const;

    ArmPortConfig cfg_;
    Calibration calib_;
    int n_;
    std::unique_ptr<CanBus> bus_;
    std::array<int, 256> joint_of_id_;
    std::array<std::atomic<bool>, kMaxJoints> entered_{};  // written by send(), read by the reader thread
    std::atomic<bool> running_{false};
    std::thread thread_;
    mutable std::mutex fb_mtx_;
    JointFeedbacks fb_{};
    std::atomic<uint64_t> sends_{0}, frames_ok_{0}, frames_bad_{0}, write_errors_{0};
};

}  // namespace robotune
