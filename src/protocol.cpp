// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/protocol.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace robotune::protocol {
namespace {

struct CrcTable {
    uint32_t v[256];
    constexpr CrcTable() : v() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i << 24;
            for (int b = 0; b < 8; ++b) c = (c & 0x80000000u) ? (c << 1) ^ 0x04C11DB7u : (c << 1);
            v[i] = c;
        }
    }
};
constexpr CrcTable kCrc;

template <class T>
T sat(double v) {
    const double lo = static_cast<double>(std::numeric_limits<T>::min());
    const double hi = static_cast<double>(std::numeric_limits<T>::max());
    return static_cast<T>(std::clamp(std::round(v), lo, hi));
}

uint8_t mode_byte(uint8_t id, uint8_t mode, bool watchdog) {
    return static_cast<uint8_t>((id & 0x0F) | ((mode & 0x07) << 4) | ((watchdog ? 1 : 0) << 7));
}

Packet finish(uint8_t mb, int16_t tau, int16_t dq, int32_t q, int16_t kp, int16_t kd) {
    Packet p{};
    p[0] = 0xFE;
    p[1] = 0xEE;
    p[2] = mb;
    p[3] = 0;
    std::memcpy(&p[4], &tau, 2);
    std::memcpy(&p[6], &dq, 2);
    std::memcpy(&p[8], &q, 4);
    std::memcpy(&p[12], &kp, 2);
    std::memcpy(&p[14], &kd, 2);
    const uint32_t crc = crc32(p.data(), 16);
    std::memcpy(&p[16], &crc, 4);
    return p;
}

}  // namespace

double gear_ratio(uint8_t id) {
    if (id <= 1) return 32.0;
    if (id <= 4) return 38.0 / 3.0;
    if (id <= 6) return 16.0;
    return 38.0 / 3.0;
}

uint32_t crc32(const uint8_t* d, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i + 3 < len; i += 4) {
        for (int k = 3; k >= 0; --k) crc = kCrc.v[(crc >> 24) ^ d[i + k]] ^ (crc << 8);
    }
    return crc;
}

Packet encode_control(uint8_t id, const MotorCommand& c, double ratio) {
    id = std::min<uint8_t>(id, 15);
    const uint8_t mode = std::min<uint8_t>(c.mode, 1);
    const double r = ratio > 0 ? ratio : gear_ratio(id);
    // Same physical clamps as the vendor codec (protocol full scale).
    const double kp = std::clamp(c.kp, 0.0, 410.725243);
    const double kd = std::clamp(c.kd, 0.0, 102.681311);
    const double tau = std::clamp(c.tau, -162.133333, 162.128385);
    const double dq = std::clamp(c.dq, -253.972964, 253.965213);
    const double q = std::clamp(c.q, -32508.539391, 32508.539376);
    // Vendor arithmetic is float -> double; keep the inputs at float precision so packets match bit for bit.
    const double kpf = static_cast<float>(kp), kdf = static_cast<float>(kd), tauf = static_cast<float>(tau),
                 dqf = static_cast<float>(dq), qf = static_cast<float>(q);
    return finish(mode_byte(id, mode, mode == 1 && c.watchdog), sat<int16_t>(tauf / r * 2560.0),
                  sat<int16_t>(dqf * r * 64.0 / M_PI / 2.0), sat<int32_t>(qf * r * 32768.0 / M_PI / 2.0),
                  sat<int16_t>(kpf / (r * r) * 12800.0), sat<int16_t>(kdf / (r * r) * 51200.0));
}

Packet encode_clear(uint8_t id) { return finish(mode_byte(std::min<uint8_t>(id, 15), 6, false), -256, 0, 0, 0, 0); }

Packet encode_reset(uint8_t id) { return finish(mode_byte(std::min<uint8_t>(id, 15), 7, false), 0, 0, 0, 0, 0); }

bool decode_feedback(const uint8_t* d, MotorFeedback* out, const std::array<double, 16>* ratio_of_id) {
    if (d[0] != 0xFC || d[1] != 0xEE) return false;
    uint32_t rx;
    std::memcpy(&rx, d + 22, 4);
    if (rx != crc32(d + 2, 20)) return false;
    MotorFeedback f;
    f.id = d[2] & 0x0F;
    f.mode = (d[2] >> 4) & 0x07;
    f.timeout = (d[2] >> 7) & 0x01;
    const double r = (ratio_of_id && (*ratio_of_id)[f.id] > 0) ? (*ratio_of_id)[f.id] : gear_ratio(f.id);
    f.temp_driver = static_cast<int8_t>(d[3]);
    f.temp_winding = d[4];
    f.voltage = d[5] / 2.0;
    int16_t tau, dq;
    int32_t q;
    std::memcpy(&tau, d + 6, 2);
    std::memcpy(&dq, d + 8, 2);
    std::memcpy(&q, d + 10, 4);
    f.tau = tau / 2560.0 * r;
    f.dq = dq / 64.0 * 2.0 * M_PI / r;
    f.q = 2.0 * M_PI * q / 32768.0 / r;
    std::memcpy(&f.error, d + 14, 4);
    uint16_t flags;
    std::memcpy(&flags, d + 18, 2);
    f.warning = static_cast<uint8_t>((flags >> 13) & 0x07);
    *out = f;
    return true;
}

std::string error_string(uint32_t e) {
    if (e == 0) return "ok";
    static const std::pair<uint32_t, const char*> kBits[] = {
        {1u << 0, "overcurrent"},          {1u << 1, "transient overvoltage"}, {1u << 2, "persistent overvoltage"},
        {1u << 3, "transient undervoltage"}, {1u << 4, "chip overheat"},         {1u << 5, "MOS over/under temperature"},
        {1u << 6, "MOS temperature abnormal"}, {1u << 8, "housing temperature abnormal"},
        {1u << 9, "winding overheat"},       {1u << 10, "rotor encoder error"},  {1u << 12, "output encoder error"},
        {1u << 13, "storage data error"},    {1u << 14, "abnormal reset"},       {1u << 16, "chip verification error"},
        {1u << 17, "calibration mode"},      {1u << 19, "driver version too low"}, {1u << 20, "firmware model error"},
        {1u << 22, "hardware overcurrent"}};
    std::string s;
    uint32_t known = 0;
    for (const auto& [bit, name] : kBits) {
        known |= bit;
        if (e & bit) s += (s.empty() ? "" : ", ") + std::string(name);
    }
    if (e & ~known) s += (s.empty() ? "" : ", ") + std::string("unknown bits");
    return s;
}

std::string warning_string(uint8_t w) {
    if (w == 0) return "ok";
    return (w & 1) ? "low-voltage supply abnormal" : "unknown warning";
}

}  // namespace robotune::protocol
