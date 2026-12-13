// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/mit_can.h"

#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace robotune {

// ============================================================================ SocketCAN
bool SocketCanBus::open(std::string* err) {
    close();
    fd_ = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
    if (fd_ < 0) {
        if (err) *err = std::string("socket(PF_CAN): ") + std::strerror(errno);
        return false;
    }
    ifreq ifr{};
    std::strncpy(ifr.ifr_name, iface_.c_str(), IFNAMSIZ - 1);
    if (::ioctl(fd_, SIOCGIFINDEX, &ifr) < 0) {
        if (err) *err = "CAN interface " + iface_ + ": " + std::strerror(errno) + " (ip link set " + iface_ + " up ...?)";
        close();
        return false;
    }
    if (can_fd_) {
        int enable_fd = 1;
        if (::setsockopt(fd_, SOL_CAN_RAW, CAN_RAW_FD_FRAMES, &enable_fd, sizeof(enable_fd)) < 0) {
            if (err) *err = "CAN_RAW_FD_FRAMES " + iface_ + ": " + std::strerror(errno);
            close();
            return false;
        }
    }
    sockaddr_can addr{};
    addr.can_family = AF_CAN;
    addr.can_ifindex = ifr.ifr_ifindex;
    if (::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        if (err) *err = "bind " + iface_ + ": " + std::strerror(errno);
        close();
        return false;
    }
    return true;
}

void SocketCanBus::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

bool SocketCanBus::write(const CanFrame& f) {
    if (fd_ < 0) return false;
    if (can_fd_) {
        canfd_frame cf{};
        cf.can_id = f.id;
        cf.len = std::min<uint8_t>(f.len, 8);
        cf.flags = CANFD_BRS;
        std::memcpy(cf.data, f.data.data(), cf.len);
        return ::write(fd_, &cf, sizeof(cf)) == static_cast<ssize_t>(sizeof(cf));
    }
    can_frame cf{};
    cf.can_id = f.id;
    cf.can_dlc = std::min<uint8_t>(f.len, 8);
    std::memcpy(cf.data, f.data.data(), cf.can_dlc);
    return ::write(fd_, &cf, sizeof(cf)) == static_cast<ssize_t>(sizeof(cf));
}

bool SocketCanBus::read(CanFrame* f, int timeout_ms) {
    if (fd_ < 0) return false;
    pollfd p{fd_, POLLIN, 0};
    if (::poll(&p, 1, timeout_ms) <= 0) return false;
    if (can_fd_) {
        canfd_frame cf{};
        const ssize_t n = ::read(fd_, &cf, sizeof(cf));
        if (n != static_cast<ssize_t>(sizeof(canfd_frame)) && n != static_cast<ssize_t>(sizeof(can_frame)))
            return false;
        if (cf.can_id & (CAN_ERR_FLAG | CAN_RTR_FLAG)) return false;
        f->id = cf.can_id & CAN_EFF_MASK;
        f->len = std::min<uint8_t>(cf.len, 8);
        std::memcpy(f->data.data(), cf.data, f->len);
        return true;
    }
    can_frame cf{};
    if (::read(fd_, &cf, sizeof(cf)) != static_cast<ssize_t>(sizeof(cf))) return false;
    if (cf.can_id & (CAN_ERR_FLAG | CAN_RTR_FLAG)) return false;
    f->id = cf.can_id & CAN_EFF_MASK;
    f->len = std::min<uint8_t>(cf.can_dlc, 8);
    std::memcpy(f->data.data(), cf.data, f->len);
    return true;
}

// ============================================================================ codec
namespace mit {

uint32_t float_to_uint(double x, double lo, double hi, int bits) {
    const double span = hi - lo;
    const double maxv = static_cast<double>((1u << bits) - 1);
    x = clamp(x, lo, hi);
    return static_cast<uint32_t>(std::lround((x - lo) * maxv / span));
}

double uint_to_float(uint32_t x, double lo, double hi, int bits) {
    const double maxv = static_cast<double>((1u << bits) - 1);
    return static_cast<double>(x) * (hi - lo) / maxv + lo;
}

std::array<uint8_t, 8> encode_command(double q, double dq, double kp, double kd, double tau, const Ranges& r) {
    const uint32_t p = float_to_uint(q, -r.p_max, r.p_max, 16);
    const uint32_t v = float_to_uint(dq, -r.v_max, r.v_max, 12);
    const uint32_t a = float_to_uint(kp, 0.0, r.kp_max, 12);
    const uint32_t d = float_to_uint(kd, 0.0, r.kd_max, 12);
    const uint32_t t = float_to_uint(tau, -r.t_max, r.t_max, 12);
    return {static_cast<uint8_t>(p >> 8),
            static_cast<uint8_t>(p & 0xFF),
            static_cast<uint8_t>(v >> 4),
            static_cast<uint8_t>(((v & 0xF) << 4) | (a >> 8)),
            static_cast<uint8_t>(a & 0xFF),
            static_cast<uint8_t>(d >> 4),
            static_cast<uint8_t>(((d & 0xF) << 4) | (t >> 8)),
            static_cast<uint8_t>(t & 0xFF)};
}

void decode_command(const std::array<uint8_t, 8>& d, const Ranges& r, double* q, double* dq, double* kp, double* kd,
                    double* tau) {
    const uint32_t p = (d[0] << 8) | d[1];
    const uint32_t v = (d[2] << 4) | (d[3] >> 4);
    const uint32_t a = ((d[3] & 0xF) << 8) | d[4];
    const uint32_t k = (d[5] << 4) | (d[6] >> 4);
    const uint32_t t = ((d[6] & 0xF) << 8) | d[7];
    *q = uint_to_float(p, -r.p_max, r.p_max, 16);
    *dq = uint_to_float(v, -r.v_max, r.v_max, 12);
    *kp = uint_to_float(a, 0.0, r.kp_max, 12);
    *kd = uint_to_float(k, 0.0, r.kd_max, 12);
    *tau = uint_to_float(t, -r.t_max, r.t_max, 12);
}

std::array<uint8_t, 8> special_frame(uint8_t last) { return {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, last}; }

int reply_id(const CanFrame& f, bool low_nibble) {
    if (f.len < 6) return -1;
    return low_nibble ? (f.data[0] & 0x0F) : f.data[0];
}

bool decode_reply(const CanFrame& f, const Ranges& r, bool low_nibble, Reply* out) {
    if (f.len < 6) return false;
    Reply rep;
    rep.id = reply_id(f, low_nibble);
    rep.status = low_nibble ? (f.data[0] >> 4) : 0;
    const uint32_t p = (f.data[1] << 8) | f.data[2];
    const uint32_t v = (f.data[3] << 4) | (f.data[4] >> 4);
    const uint32_t t = ((f.data[4] & 0xF) << 8) | f.data[5];
    rep.q = uint_to_float(p, -r.p_max, r.p_max, 16);
    rep.dq = uint_to_float(v, -r.v_max, r.v_max, 12);
    rep.tau = uint_to_float(t, -r.t_max, r.t_max, 12);
    if (f.len >= 8) {
        rep.has_temps = true;
        rep.temp_mos = f.data[6];
        rep.temp_rotor = f.data[7];
    }
    *out = rep;
    return true;
}

std::array<uint8_t, 8> encode_reply(int id, int status, double q, double dq, double tau, const Ranges& r,
                                    bool low_nibble, int temp_mos, int temp_rotor) {
    const uint32_t p = float_to_uint(q, -r.p_max, r.p_max, 16);
    const uint32_t v = float_to_uint(dq, -r.v_max, r.v_max, 12);
    const uint32_t t = float_to_uint(tau, -r.t_max, r.t_max, 12);
    const uint8_t b0 = low_nibble ? static_cast<uint8_t>(((status & 0xF) << 4) | (id & 0xF)) : static_cast<uint8_t>(id);
    return {b0,
            static_cast<uint8_t>(p >> 8),
            static_cast<uint8_t>(p & 0xFF),
            static_cast<uint8_t>(v >> 4),
            static_cast<uint8_t>(((v & 0xF) << 4) | (t >> 8)),
            static_cast<uint8_t>(t & 0xFF),
            static_cast<uint8_t>(temp_mos),
            static_cast<uint8_t>(temp_rotor)};
}

std::string status_string(int s) {
    switch (s) {
        case 0: return "disabled";
        case 1: return "enabled";
        case 8: return "over-voltage";
        case 9: return "under-voltage";
        case 0xA: return "over-current";
        case 0xB: return "MOS over-temperature";
        case 0xC: return "rotor over-temperature";
        case 0xD: return "communication lost";
        case 0xE: return "overload";
        default: return "status " + std::to_string(s);
    }
}

}  // namespace mit

// ============================================================================ emulator
EmulatedMitBus::EmulatedMitBus(std::vector<int> ids, std::vector<mit::Ranges> ranges, bool low_nibble, int feedback_id)
    : low_nibble_(low_nibble), feedback_id_(feedback_id) {
    for (size_t i = 0; i < ids.size(); ++i) motors_.push_back(Motor{ids[i], ranges.at(i)});
}

EmulatedMitBus::Motor* EmulatedMitBus::find(int id) {
    for (auto& m : motors_)
        if (m.id == id) return &m;
    return nullptr;
}

const EmulatedMitBus::Motor* EmulatedMitBus::find(int id) const {
    for (const auto& m : motors_)
        if (m.id == id) return &m;
    return nullptr;
}

bool EmulatedMitBus::write(const CanFrame& f) {
    std::lock_guard<std::mutex> lk(mtx_);
    Motor* m = find(static_cast<int>(f.id));
    if (!m || f.len != 8) return true;  // nobody listening
    const bool special = std::all_of(f.data.begin(), f.data.begin() + 7, [](uint8_t b) { return b == 0xFF; });
    const double now = now_s();
    if (special) {
        switch (f.data[7]) {
            case mit::kEnter: m->enabled = m->fault == 0; break;
            case mit::kExit: m->enabled = false; break;
            case mit::kSetZero: m->q = 0; break;
            case mit::kClearError: m->fault = 0; break;
            default: break;
        }
    } else {
        double q, dq, kp, kd, tau;
        mit::decode_command(f.data, m->r, &q, &dq, &kp, &kd, &tau);
        const double dt = m->t_last > 0 ? clamp(now - m->t_last, 0.0, 0.02) : 0.0;
        // Rigid rotor J with viscous loss b; impedance law evaluated in the "driver", integrated implicitly.
        constexpr double J = 0.05, b = 0.1;
        double t = 0.0;
        if (m->enabled && m->fault == 0) {
            t = clamp(kp * (q - m->q) + kd * (dq - m->dq) + tau, -m->r.t_max, m->r.t_max);
            m->dq = (m->dq + dt / J * (kp * (q - m->q) + kd * dq + tau)) / (1.0 + dt / J * (kd + b));
        } else {
            m->dq = m->dq / (1.0 + dt / J * b);
        }
        m->q += dt * m->dq;
        m->tau = t;
    }
    m->t_last = now;
    const int status = m->fault ? m->fault : (m->enabled ? 1 : 0);
    CanFrame r;
    r.id = feedback_id_ >= 0 ? static_cast<uint32_t>(feedback_id_) : 0u;
    r.len = 8;
    r.data = mit::encode_reply(m->id, status, m->q, m->dq, m->tau, m->r, low_nibble_);
    replies_.push_back(r);
    while (replies_.size() > 256) replies_.pop_front();
    return true;
}

bool EmulatedMitBus::read(CanFrame* f, int timeout_ms) {
    const double deadline = now_s() + timeout_ms * 1e-3;
    while (true) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!replies_.empty()) {
                *f = replies_.front();
                replies_.pop_front();
                return true;
            }
        }
        if (now_s() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

void EmulatedMitBus::set_position(int id, double q) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (Motor* m = find(id)) m->q = q;
}

void EmulatedMitBus::set_fault(int id, int status) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (Motor* m = find(id)) {
        m->fault = status;
        if (status) m->enabled = false;
    }
}

bool EmulatedMitBus::enabled(int id) const {
    std::lock_guard<std::mutex> lk(mtx_);
    const Motor* m = find(id);
    return m && m->enabled;
}

// ============================================================================ transport
MitCanTransport::MitCanTransport(ArmPortConfig cfg, Calibration calib, int dof, std::unique_ptr<CanBus> bus)
    : cfg_(std::move(cfg)), calib_(calib), n_(dof), bus_(std::move(bus)) {
    joint_of_id_.fill(-1);
    const auto& k = cfg_.mit;
    for (const VecN* v : {&k.p_max, &k.v_max, &k.t_max, &k.kp_max, &k.kd_max})
        if (v->size() != n_) throw std::runtime_error("arm.mit ranges need one value per joint");
    for (int i = 0; i < n_; ++i) {
        const int id = cfg_.motor_ids[i];
        const int max_id = k.id_in_low_nibble ? 15 : 255;
        if (id < 0 || id > max_id) throw std::runtime_error("mit_can: motor id out of range");
        if (joint_of_id_[id] >= 0) throw std::runtime_error("mit_can: duplicate motor id");
        joint_of_id_[id] = i;
    }
}

MitCanTransport::~MitCanTransport() { close(); }

mit::Ranges MitCanTransport::ranges(int i) const {
    const auto& k = cfg_.mit;
    return {k.p_max[i], k.v_max[i], k.t_max[i], k.kp_max[i], k.kd_max[i]};
}

bool MitCanTransport::open(std::string* err) {
    if (running_) return true;
    if (!bus_->open(err)) return false;
    {
        std::lock_guard<std::mutex> lk(fb_mtx_);
        fb_ = {};
    }
    for (auto& e : entered_) e = false;
    running_ = true;
    thread_ = std::thread([this] { reader(); });
    return true;
}

void MitCanTransport::close() {
    if (!running_) return;
    for (int k = 0; k < 2; ++k) stop_all();
    running_ = false;
    if (thread_.joinable()) thread_.join();
    bus_->close();
}

void MitCanTransport::write(uint32_t id, const std::array<uint8_t, 8>& d) {
    CanFrame f;
    f.id = id;
    f.len = 8;
    f.data = d;
    if (!bus_->write(f)) ++write_errors_;
    if (cfg_.mit.tx_gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(cfg_.mit.tx_gap_us));
}

void MitCanTransport::send(const JointCommands& cmds) {
    if (!running_) return;
    for (int i = 0; i < n_; ++i) {
        const uint32_t id = static_cast<uint32_t>(cfg_.motor_ids[i]);
        const JointCommand& c = cmds[i];
        if (c.mode == 0) {
            if (entered_[i]) {
                entered_[i] = false;
                write(id, mit::special_frame(mit::kExit));
            }
            continue;
        }
        if (!entered_[i]) {
            entered_[i] = true;
            write(id, mit::special_frame(mit::kEnter));
        }
        // urdf = g * motor + offset  =>  motor = (urdf - offset) / g, tau_m = g * tau, k_m = g^2 * k
        const JointCalibration& cal = calib_[i];
        const double g = cal.gain();
        write(id, mit::encode_command((c.q - cal.offset) / g, c.dq / g, c.kp * g * g, c.kd * g * g, c.tau * g,
                                      ranges(i)));
    }
    ++sends_;
}

void MitCanTransport::stop_all() {
    for (int i = 0; i < n_; ++i) {
        entered_[i] = false;
        write(static_cast<uint32_t>(cfg_.motor_ids[i]), mit::special_frame(mit::kExit));
    }
}

void MitCanTransport::clear_faults() {
    if (!cfg_.mit.clear_error_frame) return;
    for (int i = 0; i < n_; ++i) {
        entered_[i] = false;  // re-enter on the next command
        write(static_cast<uint32_t>(cfg_.motor_ids[i]), mit::special_frame(mit::kClearError));
    }
}

void MitCanTransport::reader() {
    const bool nib = cfg_.mit.id_in_low_nibble;
    while (running_) {
        CanFrame f;
        if (!bus_->read(&f, 10)) continue;
        if (cfg_.mit.feedback_id >= 0 && f.id != static_cast<uint32_t>(cfg_.mit.feedback_id)) continue;
        const int id = mit::reply_id(f, nib);
        if (cfg_.mit.ignore_motor_id >= 0 && id == cfg_.mit.ignore_motor_id) continue;
        const int j = (id >= 0 && id < 256) ? joint_of_id_[id] : -1;
        if (j < 0) {
            ++frames_bad_;
            continue;
        }
        mit::Reply r;
        if (!mit::decode_reply(f, ranges(j), nib, &r)) {
            ++frames_bad_;
            continue;
        }
        ++frames_ok_;
        const JointCalibration& cal = calib_[j];
        const double g = cal.gain();
        JointFeedback jf;
        jf.valid = true;
        jf.stamp = now_s();
        jf.q = g * r.q + cal.offset;
        jf.dq = g * r.dq;
        jf.tau = r.tau / g;
        // With a status nibble the motor reports enabled/fault itself; otherwise we only know what we sent.
        jf.mode = nib ? (r.status == 1 ? 1 : 0) : (entered_[j] ? 1 : 0);
        jf.error = (nib && r.status >= 8) ? (1u << (r.status - 8)) : 0u;
        jf.temp_driver = r.temp_mos;
        jf.temp_winding = r.temp_rotor;
        std::lock_guard<std::mutex> lk(fb_mtx_);
        jf.count = fb_[j].count + 1;
        fb_[j] = jf;
    }
}

JointFeedbacks MitCanTransport::feedback() const {
    std::lock_guard<std::mutex> lk(fb_mtx_);
    return fb_;
}

TransportStats MitCanTransport::stats() const {
    TransportStats s;
    s.sends = sends_;
    s.frames_ok = frames_ok_;
    s.frames_bad = frames_bad_;
    s.write_errors = write_errors_;
    std::lock_guard<std::mutex> lk(fb_mtx_);
    for (int i = 0; i < n_; ++i) s.frames_per_joint[i] = fb_[i].count;
    return s;
}

std::string MitCanTransport::error_string(uint32_t e) const {
    if (e == 0) return "ok";
    std::string s;
    for (int b = 0; b < 8; ++b)
        if (e & (1u << b)) s += (s.empty() ? "" : ", ") + mit::status_string(8 + b);
    return s;
}

}  // namespace robotune
