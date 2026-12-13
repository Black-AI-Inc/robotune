// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Trajectory generation: jerk-limited S-curve on a path parameter, joint-space lines, sampled
// (teach / Cartesian) trajectories and an online velocity/acceleration-limited filter for streaming.

#include "robotune/common.h"

#include <memory>
#include <vector>

namespace robotune {

/** Rest-to-rest 7-segment jerk-limited profile for distance D (>= 0). */
class SCurve {
public:
    static SCurve plan(double distance, double vmax, double amax, double jmax);
    /** Same path, slowed down to the given duration (no effect if already longer). */
    SCurve stretched(double duration) const;

    double duration() const { return total_ / k_; }
    double distance() const { return distance_; }
    void eval(double t, double* s, double* sd, double* sdd) const;

private:
    struct Seg {
        double jerk, dt, s0, v0, a0;
    };
    std::vector<Seg> segs_;
    double total_ = 0.0;     // nominal duration
    double k_ = 1.0;         // time scale (<= 1 slows down)
    double distance_ = 0.0;
};

struct JointRef {
    explicit JointRef(int n = 0) : q(VecN::Zero(n)), dq(VecN::Zero(n)), ddq(VecN::Zero(n)) {}
    VecN q, dq, ddq;
};

class Trajectory {
public:
    virtual ~Trajectory() = default;
    virtual double duration() const = 0;
    virtual JointRef sample(double t) const = 0;
    JointRef start() const { return sample(0.0); }
    JointRef end() const { return sample(duration()); }
};

/** Straight line in joint space, synchronised S-curve on all joints. */
class LineJointTrajectory : public Trajectory {
public:
    LineJointTrajectory(const VecN& q0, const VecN& q1, const SCurve& s) : q0_(q0), dq_(q1 - q0), s_(s) {}
    double duration() const override { return s_.duration(); }
    JointRef sample(double t) const override;

private:
    VecN q0_, dq_;
    SCurve s_;
};

/** Uniformly sampled positions; velocities/accelerations by finite differences. */
class SampledTrajectory : public Trajectory {
public:
    SampledTrajectory(std::vector<VecN> q, double dt);
    double duration() const override { return dt_ * static_cast<double>(q_.size() - 1); }
    JointRef sample(double t) const override;
    const std::vector<VecN>& positions() const { return q_; }
    double dt() const { return dt_; }
    VecN max_abs_velocity() const;
    VecN max_abs_acceleration() const;

private:
    std::vector<VecN> q_, dq_, ddq_;
    double dt_;
};

/**
 * Plan a synchronised joint move with per-joint limits. duration <= 0 means "as fast as the limits allow";
 * a longer duration slows the profile down. speed_scale in (0, 1] stretches time by 1/speed_scale.
 */
std::shared_ptr<LineJointTrajectory> plan_joint_line(const VecN& q0, const VecN& q1, const VecN& vmax, const VecN& amax,
                                                     const VecN& jmax, double duration, double speed_scale);

/**
 * Smooth and re-time recorded waypoints (t, q) for playback at the control period dt.
 * Applies a zero-phase moving average (smooth_s window), resamples with Catmull-Rom splines, then slows
 * the whole trajectory down until it respects vmax/amax. speed scales the recorded timing.
 */
std::shared_ptr<SampledTrajectory> retime_waypoints(const std::vector<double>& t, const std::vector<VecN>& q, double dt,
                                                    const VecN& vmax, const VecN& amax, double speed, double smooth_s,
                                                    std::string* err);

/** Per-joint online limiter: tracks a moving target with |dq| <= vmax, |ddq| <= amax. */
class OnlineJointFilter {
public:
    /** dq empty = at rest. */
    void reset(const VecN& q, const VecN& dq = VecN());
    JointRef step(const VecN& target, double dt, const VecN& vmax, const VecN& amax);
    const VecN& q() const { return q_; }
    const VecN& dq() const { return dq_; }
    bool settled(const VecN& target, double tol) const;

private:
    VecN q_, dq_;
};

}  // namespace robotune
