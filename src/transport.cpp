// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/transport.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace robotune {

Calibration load_joint_calibration(const std::string& path, int dof, bool allow_example) {
    Calibration cal;
    if (path.empty()) return cal;  // identity
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open joint calibration " + path);
    JointArray<bool> seen{};
    std::string line;
    while (std::getline(f, line)) {
        if (!allow_example && line.find(kExampleCalibrationMarker) != std::string::npos)
            throw std::runtime_error(
                path + " is the bundled example calibration. Calibrate your arm (for the R1-7A: r1-7a_sdk "
                       "calibrate_joints) and set calibration_file in ~/.config/robotune/robotune.yaml or in your own config");
        const auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream ss(line);
        int j;
        double dir, a, b;
        if (!(ss >> j)) continue;
        if (!(ss >> dir >> a)) throw std::runtime_error("bad calibration line: " + line);
        JointCalibration c;
        if (ss >> b) {
            c = {dir, std::abs(a), b};
        } else {
            c = {dir, 1.0, a};
        }
        if (j < 0 || j >= dof) throw std::runtime_error("calibration joint index out of range: " + line);
        if (std::abs(c.dir) < 1e-6 || c.scale < 1e-6) throw std::runtime_error("calibration dir/scale is zero: " + line);
        c.dir = c.dir > 0 ? 1.0 : -1.0;
        cal[j] = c;
        seen[j] = true;
    }
    for (int i = 0; i < dof; ++i)
        if (!seen[i]) throw std::runtime_error("calibration missing joint " + std::to_string(i) + " in " + path);
    return cal;
}

std::string ArmTransport::error_string(uint32_t e) const {
    if (e == 0) return "ok";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "error 0x%08X", e);
    return buf;
}

std::string ArmTransport::warning_string(uint8_t w) const { return w ? "warning " + std::to_string(w) : "ok"; }

// ---------------------------------------------------------------------------- registry
namespace detail {
void register_builtin_transports();  // factory.cpp
}

namespace {
std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}
std::map<std::string, TransportFactory>& registry() {
    static std::map<std::string, TransportFactory> r;
    return r;
}
void ensure_builtins() {
    static std::once_flag once;
    std::call_once(once, [] { detail::register_builtin_transports(); });
}
}  // namespace

void register_transport(const std::string& driver, TransportFactory factory) {
    ensure_builtins();
    std::lock_guard<std::mutex> lk(registry_mutex());
    registry()[driver] = std::move(factory);
}

namespace detail {
void register_transport_unlocked(const std::string& driver, TransportFactory factory) {
    std::lock_guard<std::mutex> lk(registry_mutex());
    registry()[driver] = std::move(factory);
}
}  // namespace detail

std::vector<std::string> transport_drivers() {
    ensure_builtins();
    std::lock_guard<std::mutex> lk(registry_mutex());
    std::vector<std::string> out;
    for (const auto& kv : registry()) out.push_back(kv.first);
    return out;
}

std::unique_ptr<ArmTransport> make_transport(const Config& cfg, const RobotModel& model) {
    ensure_builtins();
    TransportFactory f;
    {
        std::lock_guard<std::mutex> lk(registry_mutex());
        const auto it = registry().find(cfg.arm.driver);
        if (it != registry().end()) f = it->second;
    }
    if (!f) {
        std::string known;
        for (const auto& d : transport_drivers()) known += (known.empty() ? "" : ", ") + d;
        throw std::runtime_error("unknown arm.driver '" + cfg.arm.driver + "' (known: " + known + ")");
    }
    return f(cfg, model);
}

}  // namespace robotune
