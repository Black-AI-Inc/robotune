// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Damped-least-squares inverse kinematics (any joint count) with null-space posture control,
// joint-limit locking, random restarts, and a Cartesian straight-line planner (MoveL).

#include "robotune/config.h"
#include "robotune/model.h"
#include "robotune/trajectory.h"

#include <memory>
#include <string>

namespace robotune {

struct IKResult {
    bool ok = false;
    VecN q;
    double pos_err = 0.0, rot_err = 0.0;
    int iters = 0;
    std::string msg;
};

class IKSolver {
public:
    IKSolver(IKConfig cfg, VecN lower, VecN upper) : cfg_(std::move(cfg)), lo_(lower), hi_(upper) {}

    /** Local solve from seed. Negative arguments use the config values. */
    IKResult solve(const RobotModel& m, const Iso3& target, const VecN& seed, int max_iters = -1, double tol_pos = -1,
                   double tol_rot = -1) const;
    /** Local solve, then deterministic restarts; returns the solution closest to the seed. */
    IKResult solve_global(const RobotModel& m, const Iso3& target, const VecN& seed) const;
    /**
     * Joint velocity for a TCP twist [v; w] (base frame): DLS pseudo-inverse + optional null-space pull to rest_q,
     * with joints that would cross the limits within dt locked.
     */
    VecN velocity(const RobotModel& m, const VecN& q, const Vec6& twist, double dt, double nullspace_gain) const;

    const IKConfig& config() const { return cfg_; }
    const VecN& lower() const { return lo_; }
    const VecN& upper() const { return hi_; }

private:
    IKConfig cfg_;
    VecN lo_, hi_;
};

struct CartesianLimits {
    double lin_vel, ang_vel, lin_acc, ang_acc, lin_jerk, ang_jerk;
};

struct LinePlan {
    bool ok = false;
    std::string msg;
    std::shared_ptr<SampledTrajectory> traj;
};

/**
 * Straight TCP line from fk(q_start) to target with SLERP orientation, S-curve timing, IK on every
 * control sample. Fails (moves nothing) if any sample misses the tolerance or leaves the joint limits.
 * The duration is stretched automatically if the joint speed/acceleration limits would be exceeded.
 */
LinePlan plan_cartesian_line(const RobotModel& m, const IKSolver& ik, const VecN& q_start, const Iso3& target,
                             const CartesianLimits& lim, const VecN& joint_vmax, const VecN& joint_amax, double dt,
                             double duration, double speed_scale);

}  // namespace robotune
