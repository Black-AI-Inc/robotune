// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Linux serial port for the 6 Mbps half-duplex motor bus: raw mode, arbitrary baud via termios2,
// FTDI low-latency flag, optional TIOCEXCL, and a reader thread that frames 26-byte feedback packets.

#include "robotune/protocol.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace robotune {

class SerialPort {
public:
    using FrameCallback = std::function<void(const MotorFeedback&)>;  // called for every CRC-valid frame

    SerialPort() = default;
    ~SerialPort();
    SerialPort(const SerialPort&) = delete;
    SerialPort& operator=(const SerialPort&) = delete;

    bool open(const std::string& port, int baudrate, bool exclusive, std::string* err);
    void close();
    bool is_open() const { return fd_ >= 0; }

    /** Blocking write of the whole buffer. */
    bool write(const uint8_t* data, size_t n);

    /** ratio_of_id: gear ratio per motor id for decoding (must outlive the reader), nullptr = IM6014 table. */
    void start_reader(FrameCallback cb, const std::array<double, 16>* ratio_of_id = nullptr);

    uint64_t frames_ok() const { return frames_ok_; }
    uint64_t frames_bad() const { return frames_bad_; }
    uint64_t write_errors() const { return write_errors_; }

private:
    void reader_loop();

    int fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread reader_;
    FrameCallback cb_;
    const std::array<double, 16>* ratios_ = nullptr;
    std::atomic<uint64_t> frames_ok_{0}, frames_bad_{0}, write_errors_{0};
};

}  // namespace robotune
