// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Driver "piper_can": AgileX PiPER 6-DOF arm and parallel gripper over classic SocketCAN (1 Mbps).
//
// Firmware CAN protocol (V2):
//   TX 0x471       motor enable/disable (byte0: 1..6 or 7=all/gripper, 0xFF=all; byte1: 0x02 enable / 0x01 disable)
//   TX 0x150       motion ctrl 1 (byte0: 0x01 estop, 0x02 reset/resume)
//   TX 0x151       motion ctrl 2 (0x01 CAN ctrl, 0x04 MOVE_M, spd=0, 0xAD MIT mode, residence=0, install_pos)
//   TX 0x15A..15F  joint 1..6 MIT control: p[-12.5,12.5], v[-45,45], kp[0,500], kd[-5,5], tau[-8,8] + 4-bit XOR CRC
//   TX 0x159       gripper control (stroke 0.001 mm i32 BE, effort 0.001 Nm u16 BE [0..5000], status, set_zero)
//   RX 0x251..256  high-speed motor feedback (speed 0.001 rad/s, current 0.001 A, pos 0.001 rad)
//   RX 0x261..266  low-speed driver feedback (voltage 0.1 V, foc_temp, motor_temp, foc_status bits, bus current)
//   RX 0x2A1       controller status (ctrl_mode, arm_status, mode_feed, ...)
//   RX 0x2A5..2A7  joint angle pairs 1-2, 3-4, 5-6 in 0.001 deg (int32 BE)
//   RX 0x2A8       gripper feedback (stroke 0.001 mm i32 BE, effort 0.001 Nm i16 BE, status)

#include "robotune/gripper.h"
#include "robotune/mit_can.h"
#include "robotune/transport.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace robotune {
namespace piper {

constexpr int kArmJoints = 6;

constexpr double kPMin = -12.5, kPMax = 12.5;
constexpr double kVMin = -45.0, kVMax = 45.0;
constexpr double kKpMin = 0.0, kKpMax = 500.0;
constexpr double kKdMin = -5.0, kKdMax = 5.0;
constexpr double kTMin = -8.0, kTMax = 8.0;

// Current (A) -> joint torque (N*m) constants from piper_sdk ArmMsgFeedbackHighSpd.
constexpr double kEffortCoeff13 = 1.18125;  // joints 1..3
constexpr double kEffortCoeff46 = 0.95844;  // joints 4..6

constexpr uint32_t kIdMotionCtrl1 = 0x150;
constexpr uint32_t kIdMotionCtrl2 = 0x151;
constexpr uint32_t kIdGripperCtrl = 0x159;
constexpr uint32_t kIdMitCmdBase = 0x15A;
constexpr uint32_t kIdHighSpdBase = 0x251;
constexpr uint32_t kIdLowSpdBase = 0x261;
constexpr uint32_t kIdArmStatus = 0x2A1;
constexpr uint32_t kIdJoint12 = 0x2A5;
constexpr uint32_t kIdJoint34 = 0x2A6;
constexpr uint32_t kIdJoint56 = 0x2A7;
constexpr uint32_t kIdGripperFb = 0x2A8;
constexpr uint32_t kIdEnable = 0x471;

struct HighSpdFeedback {
    double dq = 0;   // rad/s
    double tau = 0;  // N*m
    double q = 0;    // rad
};

struct LowSpdFeedback {
    double voltage = 0;
    int foc_temp = 0;
    int motor_temp = 0;
    uint8_t foc_status = 0;  // bit 6 = enabled; bits 0..5, 7 = fault flags
};

struct ArmStatus {
    uint8_t ctrl_mode = 0;
    uint8_t arm_status = 0;
    uint8_t mode_feed = 0;
    uint16_t err_code = 0;
};

struct GripperFeedback {
    double width_m = 0;
    double effort_nm = 0;
    uint8_t status = 0;
};

uint32_t double_to_uint(double x, double lo, double hi, int bits);
double uint_to_double(uint32_t x, double lo, double hi, int bits);

std::array<uint8_t, 8> encode_mit_command(double q, double dq, double kp, double kd, double tau);
bool decode_mit_command(const std::array<uint8_t, 8>& d, double* q, double* dq, double* kp, double* kd, double* tau);
std::array<uint8_t, 8> encode_enable(uint8_t motor_num, bool enable);
std::array<uint8_t, 8> encode_motion_ctrl_1(uint8_t estop, uint8_t track_ctrl, uint8_t teach_ctrl);
std::array<uint8_t, 8> encode_motion_ctrl_2(uint8_t ctrl_mode, uint8_t move_mode, uint8_t spd_rate,
                                            uint8_t mit_mode, uint8_t install_pos);
std::array<uint8_t, 8> encode_gripper_ctrl(double width_m, double effort_nm, uint8_t status_code,
                                           uint8_t set_zero = 0);

bool decode_high_spd(const CanFrame& f, int joint_idx, HighSpdFeedback* out);
bool decode_low_spd(const CanFrame& f, LowSpdFeedback* out);
bool decode_arm_status(const CanFrame& f, ArmStatus* out);
bool decode_joint_pair(const CanFrame& f, double* j_a_rad, double* j_b_rad);
bool decode_gripper(const CanFrame& f, GripperFeedback* out);

std::array<uint8_t, 8> encode_high_spd(int joint_idx, double dq, double tau, double q);
std::array<uint8_t, 8> encode_low_spd(double voltage, int foc_temp, int motor_temp, uint8_t foc_status);
std::array<uint8_t, 8> encode_arm_status(uint8_t ctrl_mode, uint8_t arm_status, uint8_t mode_feed, uint16_t err = 0);
std::array<uint8_t, 8> encode_joint_pair(double j_a_rad, double j_b_rad);
std::array<uint8_t, 8> encode_gripper_fb(double width_m, double effort_nm, uint8_t status);

std::string foc_status_string(uint32_t foc_error_bits);

}  // namespace piper

/** Shared bridge allowing PiperGripperBackend (0x159/0x2A8) to share the transport's CAN bus safely. */
struct PiperGripperBridge {
    std::mutex mtx;
    CanBus* bus = nullptr;
    bool open = false;
    double effort_limit_nm = 1.0;
    bool clear_pending = false;
    GripperRaw raw;
    double prev_width_m = 0;
    double prev_stamp = 0;
    bool has_prev = false;
};

/** In-process emulator of the AgileX PiPER firmware & CAN protocol (for tests and dry runs). */
class EmulatedPiperBus : public CanBus {
public:
    explicit EmulatedPiperBus(double open_width_m = 0.07);
    bool open(std::string* err) override;
    void close() override;
    bool write(const CanFrame& f) override;
    bool read(CanFrame* f, int timeout_ms) override;

    void set_position(int joint, double q);
    void set_fault(int joint, uint8_t foc_fault_bits);
    void set_object_width(double w);
    bool enabled(int joint) const;
    bool mit_mode() const;
    double gripper_width() const;

private:
    void step_to(double now);
    void queue_telemetry();

    struct Joint {
        double q = 0, dq = 0, tau = 0;
        double cq = 0, cdq = 0, ckp = 0, ckd = 0, ctau = 0;
        bool enabled = false;
        uint8_t fault = 0;
        double last_t = 0;
    };

    mutable std::mutex mtx_;
    bool open_ = false;
    bool mit_mode_ = false;
    uint8_t ctrl_mode_ = 0x00;
    uint8_t move_mode_ = 0x01;
    std::array<Joint, piper::kArmJoints> joints_{};
    double open_width_m_ = 0.07;
    double g_width_ = 0.07;
    double g_target_ = 0.07;
    double g_effort_ = 0.0;
    double g_object_w_ = -1.0;
    bool g_enabled_ = false;
    double last_step_ = 0;
    uint64_t telemetry_tick_ = 0;
    std::deque<CanFrame> rx_;
};

/** Driver "piper_can": AgileX PiPER 6-DOF MIT CAN transport (plus shared gripper 0x159/0x2A8 bridge). */
class PiperCanTransport : public ArmTransport {
public:
    PiperCanTransport(ArmPortConfig cfg, Calibration cal, int dof, std::unique_ptr<CanBus> bus);
    ~PiperCanTransport() override { close(); }

    std::string name() const override { return "piper_can"; }
    bool open(std::string* err) override;
    void close() override;
    bool is_open() const override { return open_; }
    void send(const JointCommands& cmds) override;
    void stop_all() override;
    void clear_faults() override;
    void reset_motors() override;
    JointFeedbacks feedback() const override;
    TransportStats stats() const override;
    std::string error_string(uint32_t error) const override;

    std::shared_ptr<PiperGripperBridge> gripper_bridge() const { return bridge_; }

private:
    void rx_loop();

    ArmPortConfig cfg_;
    Calibration cal_;
    int dof_;
    std::unique_ptr<CanBus> bus_;
    std::shared_ptr<PiperGripperBridge> bridge_;

    mutable std::mutex fb_mtx_;
    JointFeedbacks fb_{};
    std::array<bool, piper::kArmJoints> has_joint_pos_{};
    std::array<uint8_t, piper::kArmJoints> foc_status_{};
    std::array<bool, piper::kArmJoints> has_low_spd_{};
    uint8_t ctrl_mode_ = 0;
    uint8_t move_mode_ = 0;
    uint8_t arm_status_ = 0;
    TransportStats stats_{};

    std::mutex tx_mtx_;
    uint64_t mode_check_tick_ = 0;
    std::atomic<bool> open_{false};
    std::thread rx_thread_;
};

}  // namespace robotune
