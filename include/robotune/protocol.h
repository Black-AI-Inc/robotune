// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// IM6014 serial-bus motor protocol (R1-7A joints).
//
// Command (20 bytes): FE EE | id:4 mode:3 watchdog:1 | 00 | tau i16 | dq i16 | q i32 | kp i16 | kd i16 | crc32
// Feedback (26 bytes): FC EE | id/mode/timeout | temp_drv i8 | temp_wind u8 | V*2 u8 | tau i16 | dq i16 | q i32 |
//                      error u32 | flags u16 (warning = bits 13..15) | u16 | crc32 over bytes 2..21
// All physical values are on the output shaft; the codec applies the per-ID gear ratio.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace robotune {

struct MotorCommand {
    uint8_t mode = 0;       // 0 stop, 1 FOC
    bool watchdog = true;   // motor stops on its own if commands stop arriving
    double tau = 0, dq = 0, q = 0, kp = 0, kd = 0;
};

struct MotorFeedback {
    uint8_t id = 0, mode = 0, timeout = 0;
    int temp_driver = 0, temp_winding = 0;
    double voltage = 0, tau = 0, dq = 0, q = 0;
    uint32_t error = 0;
    uint8_t warning = 0;
};

namespace protocol {

constexpr size_t kCommandSize = 20;
constexpr size_t kFeedbackSize = 26;
using Packet = std::array<uint8_t, kCommandSize>;

/** Output/rotor ratio per motor ID: 0-1 -> 32, 2-4 -> 38/3, 5-6 -> 16. */
double gear_ratio(uint8_t motor_id);

/** CRC-32 (poly 0x04C11DB7, MSB first) over little-endian 32-bit words; len is truncated to a multiple of 4. */
uint32_t crc32(const uint8_t* data, size_t len);

/** ratio <= 0: gear_ratio(motor_id). */
Packet encode_control(uint8_t motor_id, const MotorCommand& cmd, double ratio = 0.0);
Packet encode_clear(uint8_t motor_id);
Packet encode_reset(uint8_t motor_id);

/** Validates header and CRC. Returns false on a bad packet. ratio_of_id: per motor id, nullptr = gear_ratio(). */
bool decode_feedback(const uint8_t* data, MotorFeedback* out, const std::array<double, 16>* ratio_of_id = nullptr);

std::string error_string(uint32_t error);
std::string warning_string(uint8_t warning);

}  // namespace protocol
}  // namespace robotune
