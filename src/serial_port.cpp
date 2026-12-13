// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/serial_port.h"

#include "robotune/protocol.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <linux/serial.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

namespace robotune {
namespace detail {
int set_custom_baud(int fd, int baud);
}

SerialPort::~SerialPort() { close(); }

bool SerialPort::open(const std::string& port, int baudrate, bool exclusive, std::string* err) {
    close();
    auto fail = [&](const std::string& what) {
        if (err) *err = port + ": " + what + (errno ? std::string(" (") + std::strerror(errno) + ")" : "");
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        return false;
    };
    errno = 0;
    fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) return fail("open failed");
    if (exclusive && ::ioctl(fd_, TIOCEXCL) != 0) return fail("TIOCEXCL failed");

    termios tty{};
    if (tcgetattr(fd_, &tty) != 0) return fail("tcgetattr failed");
    cfmakeraw(&tty);
    tty.c_cflag &= ~(PARENB | CSTOPB | CRTSCTS | HUPCL | CSIZE);
    tty.c_cflag |= CS8 | CLOCAL | CREAD;
    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 0;
    cfsetispeed(&tty, B38400);
    cfsetospeed(&tty, B38400);
    if (tcsetattr(fd_, TCSANOW, &tty) != 0) return fail("tcsetattr failed");
    errno = 0;
    if (detail::set_custom_baud(fd_, baudrate) != 0) return fail("cannot set baud " + std::to_string(baudrate));

    // FTDI: drop the 16 ms latency timer to 1 ms. Not fatal if the driver refuses.
    serial_struct ss{};
    if (::ioctl(fd_, TIOCGSERIAL, &ss) == 0) {
        ss.flags |= ASYNC_LOW_LATENCY;
        ::ioctl(fd_, TIOCSSERIAL, &ss);
    }
    tcflush(fd_, TCIOFLUSH);
    // Keep O_NONBLOCK: the reader uses poll(), writes retry on EAGAIN.
    return true;
}

void SerialPort::close() {
    running_ = false;
    if (reader_.joinable()) reader_.join();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool SerialPort::write(const uint8_t* data, size_t n) {
    if (fd_ < 0) return false;
    size_t done = 0;
    int spins = 0;
    while (done < n) {
        const ssize_t w = ::write(fd_, data + done, n - done);
        if (w > 0) {
            done += static_cast<size_t>(w);
            continue;
        }
        if (w < 0 && (errno == EINTR)) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && ++spins < 1000) {
            pollfd p{fd_, POLLOUT, 0};
            ::poll(&p, 1, 1);
            continue;
        }
        ++write_errors_;
        return false;
    }
    return true;
}

void SerialPort::start_reader(FrameCallback cb, const std::array<double, 16>* ratio_of_id) {
    cb_ = std::move(cb);
    ratios_ = ratio_of_id;
    running_ = true;
    reader_ = std::thread([this] { reader_loop(); });
}

void SerialPort::reader_loop() {
    constexpr size_t N = protocol::kFeedbackSize;
    std::vector<uint8_t> buf;
    buf.reserve(4096);
    uint8_t chunk[1024];
    while (running_) {
        pollfd p{fd_, POLLIN, 0};
        const int pr = ::poll(&p, 1, 20);
        if (pr <= 0) continue;
        const ssize_t r = ::read(fd_, chunk, sizeof(chunk));
        if (r <= 0) continue;
        buf.insert(buf.end(), chunk, chunk + r);
        size_t i = 0;
        while (buf.size() - i >= N) {
            if (buf[i] != 0xFC || buf[i + 1] != 0xEE) {
                ++i;
                continue;
            }
            MotorFeedback fb;
            if (protocol::decode_feedback(buf.data() + i, &fb, ratios_)) {
                ++frames_ok_;
                if (cb_) cb_(fb);
                i += N;
            } else {
                ++frames_bad_;
                ++i;
            }
        }
        buf.erase(buf.begin(), buf.begin() + static_cast<long>(i));
        if (buf.size() > 8192) buf.clear();
    }
}

}  // namespace robotune
