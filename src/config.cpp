// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/config.h"

#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace robotune {
namespace {

namespace fs = std::filesystem;

std::string resolve(const std::string& base, const std::string& p) {
    if (p.empty()) return p;
    fs::path path(p);
    if (path.is_absolute() || base.empty()) return path.lexically_normal().string();
    return (fs::path(base) / path).lexically_normal().string();
}

template <class T>
void get(const YAML::Node& n, const char* key, T& out) {
    if (n && n[key]) out = n[key].as<T>();
}

/** Per-joint vector: a scalar (broadcast) or exactly dof values. */
void get_vecn(const YAML::Node& n, const char* key, VecN& out, int dof) {
    if (!n || !n[key]) return;
    const auto& v = n[key];
    if (v.IsScalar()) {
        out = VecN::Constant(dof, v.as<double>());
        return;
    }
    if (!v.IsSequence() || static_cast<int>(v.size()) != dof)
        throw std::runtime_error(std::string("config: '") + key + "' needs " + std::to_string(dof) +
                                 " values (one per joint) or a single number");
    out.resize(dof);
    for (int i = 0; i < dof; ++i) out[i] = v[i].as<double>();
}

/** Joint count of a model file, or -1 when it cannot be read. */
int model_dof(const std::string& path) {
    try {
        const YAML::Node m = YAML::LoadFile(path);
        if (m["joints"] && m["joints"].IsSequence()) return static_cast<int>(m["joints"].size());
    } catch (const std::exception&) {
    }
    return -1;
}

void get_vec3(const YAML::Node& n, const char* key, Vec3& out) {
    if (!n || !n[key]) return;
    const auto& v = n[key];
    if (!v.IsSequence() || v.size() != 3) throw std::runtime_error(std::string("config: '") + key + "' needs 3 values");
    for (int i = 0; i < 3; ++i) out[i] = v[i].as<double>();
}

/** over wins; maps merge recursively. */
YAML::Node merge(const YAML::Node& base, const YAML::Node& over) {
    if (!base.IsMap() || !over.IsMap()) return YAML::Clone(over);
    YAML::Node out = YAML::Clone(base);
    for (const auto& kv : over) {
        const std::string k = kv.first.as<std::string>();
        out[k] = out[k].IsDefined() && !out[k].IsNull() ? merge(out[k], kv.second) : YAML::Clone(kv.second);
    }
    return out;
}

/**
 * Same layering as the Python loader for a document that names `robot:` but no `model:`:
 *   base_dir/robotune.yaml (defaults) -> the robot profile -> the document itself.
 * The profile is base_dir/robots/<name>/robot.yaml or a path to a profile file/directory; its relative paths
 * are made absolute. Documents that already carry a model (e.g. the merged config from Python) are used as-is.
 */
YAML::Node apply_profile(const YAML::Node& doc, const std::string& base_dir, bool doc_is_defaults) {
    if (!doc["robot"] || doc["model"]) return doc;
    const std::string name = doc["robot"].as<std::string>();
    fs::path f = fs::absolute(resolve(base_dir, name));
    if (fs::is_directory(f)) f /= "robot.yaml";
    if (!fs::is_regular_file(f)) f = fs::absolute(fs::path(base_dir) / "robots" / name / "robot.yaml");
    if (!fs::is_regular_file(f)) throw std::runtime_error("robot profile '" + name + "' not found");
    YAML::Node prof = YAML::LoadFile(f.string());
    const std::string dir = f.parent_path().lexically_normal().string();
    for (const char* key : {"model", "calibration_file"})
        if (prof[key] && !prof[key].as<std::string>().empty()) prof[key] = resolve(dir, prof[key].as<std::string>());
    YAML::Node defaults;
    const fs::path dflt = fs::path(base_dir) / "robotune.yaml";
    if (doc_is_defaults) {
        defaults = doc;
    } else if (fs::is_regular_file(dflt)) {
        defaults = YAML::LoadFile(dflt.string());
    }
    YAML::Node out = defaults.IsMap() ? merge(defaults, prof) : prof;
    if (!doc_is_defaults) out = merge(out, doc);
    out["robot"] = name;
    return out;
}

}  // namespace

Config Config::from_yaml(const std::string& yaml_text, const std::string& base_dir) {
    return from_node(apply_profile(YAML::Load(yaml_text), base_dir, false), base_dir);
}

Config Config::from_node(const YAML::Node& root, const std::string& base_dir) {
    Config c;
    c.base_dir = base_dir;
    std::string model = "model.yaml", calib;
    get(root, "model", model);
    get(root, "calibration_file", calib);
    get(root, "robot", c.robot);
    c.model_file = resolve(base_dir, model);
    c.calibration_file = resolve(base_dir, calib);

    // The joint count comes from the model; an explicit `dof` must agree with it.
    int dof = model_dof(c.model_file);
    if (root["dof"]) {
        const int d = root["dof"].as<int>();
        if (dof > 0 && d != dof)
            throw std::runtime_error("config: dof " + std::to_string(d) + " does not match the model (" +
                                     std::to_string(dof) + " joints)");
        dof = d;
    }
    if (dof < 0) dof = 7;
    if (dof < 1 || dof > kMaxJoints)
        throw std::runtime_error("config: the arm must have 1.." + std::to_string(kMaxJoints) + " joints");
    c.init_joint_vectors(dof);
    const int nj = dof;

    if (const auto a = root["arm"]) {
        get(a, "driver", c.arm.driver);
        get(a, "port", c.arm.port);
        get(a, "baudrate", c.arm.baudrate);
        get(a, "tx_gap_us", c.arm.tx_gap_us);
        get(a, "exclusive", c.arm.exclusive);
        get_vecn(a, "gear_ratio", c.arm.gear_ratio, nj);
        if (a["motor_ids"]) {
            if (static_cast<int>(a["motor_ids"].size()) != nj)
                throw std::runtime_error("config: arm.motor_ids needs " + std::to_string(nj) + " values");
            for (int i = 0; i < nj; ++i) c.arm.motor_ids[i] = a["motor_ids"][i].as<int>();
        }
        if (const auto m = a["mit"]) {
            auto& k = c.arm.mit;
            get_vecn(m, "p_max", k.p_max, nj);
            get_vecn(m, "v_max", k.v_max, nj);
            get_vecn(m, "t_max", k.t_max, nj);
            get_vecn(m, "kp_max", k.kp_max, nj);
            get_vecn(m, "kd_max", k.kd_max, nj);
            get(m, "feedback_id", k.feedback_id);
            get(m, "id_in_low_nibble", k.id_in_low_nibble);
            get(m, "clear_error_frame", k.clear_error_frame);
            get(m, "can_fd", k.can_fd);
            get(m, "tx_gap_us", k.tx_gap_us);
        }
        if (const auto p = a["piper"]) {
            get(p, "installation_pos", c.arm.piper.installation_pos);
            if (c.arm.piper.installation_pos < 0 || c.arm.piper.installation_pos > 3)
                throw std::runtime_error("config: arm.piper.installation_pos must be in 0..3");
        }
    }
    if (const auto n = root["control"]) {
        auto& k = c.control;
        get(n, "rate_hz", k.rate_hz);
        get(n, "rt_priority", k.rt_priority);
        get_vecn(n, "kp", k.kp, nj);
        get_vecn(n, "kd", k.kd, nj);
        get(n, "gravity_ratio", k.gravity_ratio);
        get(n, "inertia_ff_ratio", k.inertia_ff_ratio);
        get(n, "friction_ff_ratio", k.friction_ff_ratio);
        get_vecn(n, "tau_ff_max", k.tau_ff_max, nj);
        get(n, "limit_margin", k.limit_margin);
        get(n, "lead_limit", k.lead_limit);
        get(n, "tracking_fault", k.tracking_fault);
        get(n, "tracking_fault_time", k.tracking_fault_time);
        get(n, "velocity_fault", k.velocity_fault);
        get(n, "enable_ramp_s", k.enable_ramp_s);
        get(n, "gravity_ramp_s", k.gravity_ramp_s);
        get(n, "startup_recovery_margin", k.startup_recovery_margin);
        get(n, "feedback_stale_s", k.feedback_stale_s);
        get(n, "feedback_fault_s", k.feedback_fault_s);
        get(n, "fault_kp", k.fault_kp);
        get(n, "fault_kd", k.fault_kd);
        get(n, "fault_lead", k.fault_lead);
        get(n, "temp_fault_c", k.temp_fault_c);
        get(n, "ki", k.ki);
        get(n, "integral_limit_nm", k.integral_limit_nm);
        get(n, "integral_settle_s", k.integral_settle_s);
        if (k.rate_hz < 20 || k.rate_hz > 1000) throw std::runtime_error("config: control.rate_hz must be in [20, 1000]");
    }
    if (const auto n = root["friction"]) {
        get_vecn(n, "coulomb", c.friction.coulomb, nj);
        get_vecn(n, "viscous", c.friction.viscous, nj);
        get(n, "v_eps", c.friction.v_eps);
    }
    if (const auto n = root["limits"]) {
        auto& l = c.limits;
        get_vecn(n, "joint_vel", l.joint_vel, nj);
        get_vecn(n, "joint_acc", l.joint_acc, nj);
        get_vecn(n, "joint_jerk", l.joint_jerk, nj);
        get(n, "cart_lin_vel", l.cart_lin_vel);
        get(n, "cart_ang_vel", l.cart_ang_vel);
        get(n, "cart_lin_acc", l.cart_lin_acc);
        get(n, "cart_ang_acc", l.cart_ang_acc);
        get(n, "cart_lin_jerk", l.cart_lin_jerk);
        get(n, "cart_ang_jerk", l.cart_ang_jerk);
        get(n, "cart_vel_timeout", l.cart_vel_timeout);
    }
    if (const auto n = root["teach"]) {
        auto& t = c.teach;
        get_vecn(n, "kd_min", t.kd_min, nj);
        get_vecn(n, "kd_max", t.kd_max, nj);
        get(n, "v_ref", t.v_ref);
        get(n, "kd_alpha", t.kd_alpha);
        get(n, "v_safe", t.v_safe);
        get(n, "kd_safe", t.kd_safe);
        get(n, "friction_comp_ratio", t.friction_comp_ratio);
        get(n, "wall_margin", t.wall_margin);
        get(n, "wall_kp", t.wall_kp);
        get(n, "record_rate_hz", t.record_rate_hz);
    }
    if (const auto n = root["ik"]) {
        auto& k = c.ik;
        get(n, "max_iters", k.max_iters);
        get(n, "tol_pos", k.tol_pos);
        get(n, "tol_rot", k.tol_rot);
        get(n, "lambda", k.lambda);
        get(n, "nullspace_gain", k.nullspace_gain);
        get_vecn(n, "rest_q", k.rest_q, nj);
        get(n, "restarts", k.restarts);
        get(n, "path_tol_pos", k.path_tol_pos);
        get(n, "path_tol_rot", k.path_tol_rot);
    }
    if (const auto n = root["tcp"]) {
        get_vec3(n, "xyz", c.tcp_xyz);
        get_vec3(n, "rpy", c.tcp_rpy);
    }
    if (const auto n = root["payload"]) {
        get(n, "mass", c.payload_mass);
        get_vec3(n, "com_tcp", c.payload_com_tcp);
    }
    if (const auto n = root["gripper"]) {
        auto& g = c.gripper;
        g.can_fd = c.arm.mit.can_fd;
        get(n, "backend", g.backend);
        get(n, "network", g.network);
        get(n, "side", g.side);
        get(n, "motor_id", g.motor_id);
        get(n, "feedback_id", g.feedback_id);
        get(n, "id_in_low_nibble", g.id_in_low_nibble);
        get(n, "can_fd", g.can_fd);
        get(n, "p_max", g.p_max);
        get(n, "v_max", g.v_max);
        get(n, "t_max", g.t_max);
        get(n, "kp_max", g.kp_max);
        get(n, "kd_max", g.kd_max);
        get(n, "closed_rad", g.closed_rad);
        get(n, "open_rad", g.open_rad);
        get(n, "open_width_m", g.open_width_m);
        get(n, "kp", g.kp);
        get(n, "kd", g.kd);
        get(n, "speed_rad_s", g.speed_rad_s);
        get(n, "default_effort_nm", g.default_effort_nm);
        get(n, "max_effort_nm", g.max_effort_nm);
        get(n, "stale_s", g.stale_s);
        get(n, "stall_vel", g.stall_vel);
        get(n, "stall_time", g.stall_time);
        get(n, "reach_tol_rad", g.reach_tol_rad);
        if (std::abs(g.open_rad - g.closed_rad) < 1e-6 || g.open_width_m <= 0)
            throw std::runtime_error("config: gripper open/closed calibration is degenerate");
    }
    if (const auto n = root["sim"]) {
        auto& s = c.sim;
        get_vecn(n, "initial_q", s.initial_q, nj);
        get(n, "physics_dt", s.physics_dt);
        get_vecn(n, "armature", s.armature, nj);
        get(n, "friction_scale", s.friction_scale);
        get(n, "latency_s", s.latency_s);
        get(n, "gripper_object_width", s.gripper_object_width);
        get(n, "stiction_vel", s.stiction_vel);
    }
    if (c.gripper.backend == "mit_can") c.arm.mit.ignore_motor_id = c.gripper.motor_id;
    return c;
}

void Config::init_joint_vectors(int dof) {
    if (dof < 1 || dof > kMaxJoints) throw std::runtime_error("dof out of range");
    this->dof = dof;
    const auto c = [dof](double v) { return VecN::Constant(dof, v); };
    control.kp = c(100.0);
    control.kd = c(1.0);
    control.tau_ff_max = c(10.0);
    friction.coulomb = c(0.0);
    friction.viscous = c(0.0);
    limits.joint_vel = c(0.6);
    limits.joint_acc = c(2.0);
    limits.joint_jerk = c(10.0);
    teach.kd_min = c(0.05);
    teach.kd_max = c(0.5);
    ik.rest_q = c(0.0);
    sim.initial_q = c(0.0);
    sim.armature = c(0.01);
    arm.gear_ratio = VecN();
    arm.mit.p_max = c(12.5);
    arm.mit.v_max = c(45.0);
    arm.mit.t_max = c(18.0);
    arm.mit.kp_max = c(500.0);
    arm.mit.kd_max = c(5.0);
    for (int i = 0; i < kMaxJoints; ++i) arm.motor_ids[i] = i;
}

Config Config::from_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open config " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    const fs::path dir = fs::path(path).parent_path();
    // The bundled defaults file (next to robots/) puts the profile on top of itself, not underneath.
    const bool is_defaults = fs::path(path).filename() == "robotune.yaml" && fs::is_directory(dir / "robots");
    return from_node(apply_profile(YAML::Load(ss.str()), dir.string(), is_defaults), dir.string());
}

}  // namespace robotune
