// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
// Minimal C++ use of robotune. Defaults to the simulator; pass --hardware to drive the real arm.
//   ./build/robotune_example [--hardware] [--robot NAME] [config.yaml]
// Without a config file the bundled defaults and the default robot profile (unitree_r1_7a) are used.
#include "robotune/robotune.h"

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    bool hw = false;
    std::string cfg_path = "python/robotune/resources/robotune.yaml", robot;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--hardware")) hw = true;
        else if (!std::strcmp(argv[i], "--robot") && i + 1 < argc) robot = argv[++i];
        else cfg_path = argv[i];
    }
    const robotune::Config cfg = robot.empty() ? robotune::Config::from_file(cfg_path)
                                            : robotune::Config::from_yaml("robot: " + robot + "\n", "python/robotune/resources");
    std::printf("robot %s, %d joints, driver %s\n", cfg.robot.c_str(), cfg.dof, cfg.arm.driver.c_str());
    auto arm = robotune::make_controller(cfg, !hw);
    std::string err;
    if (!arm->connect(&err) || !arm->enable(&err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const robotune::VecN p = arm->config().ik.rest_q;
    robotune::VecN q = p;
    q[0] += 0.3;
    for (const auto& target : {q, p}) {
        const uint64_t id = arm->move_joint(target, 0, 1.0, &err);
        if (!id || !arm->wait_motion(id, 30)) {
            std::fprintf(stderr, "move failed: %s %s\n", err.c_str(), arm->snapshot().fault_msg.c_str());
            return 1;
        }
    }
    const auto s = arm->snapshot();
    std::printf("state %s, tcp xyz %.4f %.4f %.4f, joint error %.2e rad\n", robotune::to_string(s.state),
                s.tcp.translation().x(), s.tcp.translation().y(), s.tcp.translation().z(), (s.q - p).cwiseAbs().maxCoeff());
    arm->disconnect();
    return 0;
}
