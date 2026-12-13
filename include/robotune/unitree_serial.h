// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Driver "unitree_serial": Unitree IM6014 joint motors on a 6 Mbps half-duplex RS485 bus (R1-7A).

#include "robotune/protocol.h"
#include "robotune/serial_port.h"
#include "robotune/transport.h"

#include <atomic>
#include <mutex>

namespace robotune {

class UnitreeSerialTransport : public ArmTransport {
public:
    /** gear_ratio: per joint, empty = the IM6014 table by motor id. */
    UnitreeSerialTransport(ArmPortConfig cfg, Calibration calib, int dof);
    ~UnitreeSerialTransport() override;

    std::string name() const override { return "unitree_serial:" + cfg_.port; }
    bool open(std::string* err) override;
    void close() override;
    bool is_open() const override { return port_.is_open(); }
    void send(const JointCommands& cmds) override;
    void stop_all() override;
    void clear_faults() override;
    void reset_motors() override;
    JointFeedbacks feedback() const override;
    TransportStats stats() const override;
    std::string error_string(uint32_t error) const override { return protocol::error_string(error); }
    std::string warning_string(uint8_t warning) const override { return protocol::warning_string(warning); }

    static MotorCommand to_motor(const JointCommand& c, const JointCalibration& cal);
    static JointFeedback to_joint(const MotorFeedback& f, const JointCalibration& cal);

private:
    void write_packet(const protocol::Packet& p);
    void on_frame(const MotorFeedback& fb);

    ArmPortConfig cfg_;
    Calibration calib_;
    int n_;
    std::array<double, 16> ratio_of_id_{};
    SerialPort port_;
    std::array<int, 16> joint_of_id_;
    mutable std::mutex fb_mtx_;
    JointFeedbacks fb_{};
    std::atomic<uint64_t> sends_{0};
};

}  // namespace robotune
