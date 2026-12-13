// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// robotune: control SDK for joint-module arms (default robot: Unitree R1-7A + DEX1-1). Single include for C++ users.
//
//   auto arm = robotune::make_controller(robotune::Config::from_file("python/robotune/resources/robotune.yaml"), /*sim=*/false);
//   arm->connect(&err); arm->enable(&err);
//   arm->wait_motion(arm->move_joint(q, 3.0, 1.0, &err), 10);

#include "robotune/config.h"
#include "robotune/controller.h"
#include "robotune/gripper.h"
#include "robotune/ik.h"
#include "robotune/model.h"
#include "robotune/protocol.h"
#include "robotune/sim.h"
#include "robotune/trajectory.h"
#include "robotune/transport.h"
#include "robotune/mit_can.h"
#include "robotune/piper_can.h"
#include "robotune/unitree_serial.h"

#include <memory>

namespace robotune {

constexpr const char* kVersion = "0.3.0";

/**
 * Build a controller from a config: serial bus + calibration (sim=false) or the physics simulator (sim=true).
 * The gripper backend follows gripper.backend ("dex1_dds" | "sim" | "none"); in simulation "dex1_dds" becomes "sim".
 * Throws std::runtime_error on bad files.
 */
std::unique_ptr<ArmController> make_controller(const Config& cfg, bool sim);

}  // namespace robotune
