// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/robotune.h"

#include <stdexcept>

namespace robotune {

namespace detail {
void register_transport_unlocked(const std::string& driver, TransportFactory factory);  // transport.cpp

void register_builtin_transports() {
    register_transport_unlocked("unitree_serial", [](const Config& c, const RobotModel& m) -> std::unique_ptr<ArmTransport> {
        if (c.calibration_file.empty())
            throw std::runtime_error("unitree_serial needs calibration_file (joint offsets of your arm)");
        return std::make_unique<UnitreeSerialTransport>(c.arm, load_joint_calibration(c.calibration_file, m.dof()),
                                                        m.dof());
    });
    register_transport_unlocked("mit_can", [](const Config& c, const RobotModel& m) -> std::unique_ptr<ArmTransport> {
        const int n = m.dof();
        std::unique_ptr<CanBus> bus;
        if (c.arm.port == "emulated") {
            std::vector<int> ids;
            std::vector<mit::Ranges> r;
            const auto& k = c.arm.mit;
            for (int i = 0; i < n; ++i) {
                ids.push_back(c.arm.motor_ids[i]);
                r.push_back({k.p_max[i], k.v_max[i], k.t_max[i], k.kp_max[i], k.kd_max[i]});
            }
            bus = std::make_unique<EmulatedMitBus>(ids, r, k.id_in_low_nibble, k.feedback_id);
        } else {
            bus = std::make_unique<SocketCanBus>(c.arm.port, c.arm.mit.can_fd);
        }
        // The emulator starts at zero: use identity calibration unless a file is given.
        return std::make_unique<MitCanTransport>(c.arm, load_joint_calibration(c.calibration_file, n), n,
                                                 std::move(bus));
    });
    register_transport_unlocked("piper_can", [](const Config& c, const RobotModel& m) -> std::unique_ptr<ArmTransport> {
        const int n = m.dof();
        std::unique_ptr<CanBus> bus;
        if (c.arm.port == "emulated") {
            bus = std::make_unique<EmulatedPiperBus>(c.gripper.open_width_m);
        } else {
            bus = std::make_unique<SocketCanBus>(c.arm.port, false);
        }
        return std::make_unique<PiperCanTransport>(c.arm, load_joint_calibration(c.calibration_file, n), n,
                                                   std::move(bus));
    });
}
}  // namespace detail

std::unique_ptr<ArmController> make_controller(const Config& cfg, bool sim) {
    RobotModel model = RobotModel::from_file(cfg.model_file);
    if (model.dof() != cfg.dof)
        throw std::runtime_error("model " + cfg.model_file + " has " + std::to_string(model.dof()) +
                                 " joints, config expects " + std::to_string(cfg.dof));
    std::unique_ptr<ArmTransport> transport;
    if (sim) {
        RobotModel sim_model = model;
        sim_model.set_tcp(make_iso(cfg.tcp_xyz, cfg.tcp_rpy));
        auto sim_t = std::make_unique<SimArmTransport>(sim_model, cfg.sim, cfg.friction);
        if (cfg.arm.driver == "unitree_serial") {
            sim_t->set_error_formatter([](uint32_t e) { return protocol::error_string(e); });
        } else if (cfg.arm.driver == "mit_can") {
            sim_t->set_error_formatter([](uint32_t e) {
                std::string s;
                for (int b = 0; b < 8; ++b)
                    if (e & (1u << b)) s += (s.empty() ? "" : ", ") + mit::status_string(8 + b);
                return e ? s : std::string("ok");
            });
        } else if (cfg.arm.driver == "piper_can") {
            sim_t->set_error_formatter([](uint32_t e) { return piper::foc_status_string(e); });
        }
        transport = std::move(sim_t);
    } else {
        transport = make_transport(cfg, model);
    }

    std::unique_ptr<GripperBackend> backend;
    std::string b = cfg.gripper.backend;
    if (sim && b != "none") b = "sim";
    if (b == "sim") {
        backend = std::make_unique<SimGripperBackend>(cfg.gripper, cfg.sim.gripper_object_width);
    } else if (b == "dex1_dds") {
        std::string err;
        backend = make_dex1_dds_backend(cfg.gripper, &err);
        if (!backend) throw std::runtime_error(err + " (set gripper.backend: none to run without the gripper)");
    } else if (b == "mit_can") {
        std::string err;
        backend = make_mit_can_gripper_backend(cfg.arm, cfg.gripper, &err);
        if (!backend) throw std::runtime_error(err);
    } else if (b == "piper_can") {
        std::string err;
        backend = make_piper_gripper_backend(transport.get(), cfg.gripper, &err);
        if (!backend) throw std::runtime_error(err);
    } else if (b != "none") {
        throw std::runtime_error("unknown gripper.backend '" + b + "'");
    }
    std::unique_ptr<GripperController> gripper;
    if (backend) gripper = std::make_unique<GripperController>(cfg.gripper, std::move(backend));
    return std::make_unique<ArmController>(cfg, std::move(model), std::move(transport), std::move(gripper));
}

}  // namespace robotune
