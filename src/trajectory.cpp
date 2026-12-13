// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/trajectory.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace robotune {

SCurve SCurve::plan(double D, double V, double A, double J) {
    SCurve s;
    s.distance_ = std::max(D, 0.0);
    if (s.distance_ <= 1e-12) return s;
    if (V <= 0 || A <= 0 || J <= 0) throw std::invalid_argument("SCurve limits must be positive");
    auto phase = [&](double vp, double& tj, double& ta) {
        if (vp * J >= A * A) {
            tj = A / J;
            ta = vp / A - A / J;
        } else {
            tj = std::sqrt(vp / J);
            ta = 0.0;
        }
    };
    double vp = V, tj, ta;
    phase(vp, tj, ta);
    double d_acc = vp * (2 * tj + ta) / 2;
    double tv = 0.0;
    if (2 * d_acc > D) {
        const double v1 = 0.5 * A * (-A / J + std::sqrt((A / J) * (A / J) + 4 * D / A));
        vp = (v1 >= A * A / J) ? v1 : std::cbrt(D * D * J / 4.0);
        phase(vp, tj, ta);
    } else {
        tv = (D - 2 * d_acc) / vp;
    }
    const double plan[7][2] = {{J, tj}, {0, ta}, {-J, tj}, {0, tv}, {-J, tj}, {0, ta}, {J, tj}};
    double s0 = 0, v0 = 0, a0 = 0;
    for (const auto& p : plan) {
        const double j = p[0], dt = p[1];
        if (dt <= 0) continue;
        s.segs_.push_back({j, dt, s0, v0, a0});
        s0 += v0 * dt + a0 * dt * dt / 2 + j * dt * dt * dt / 6;
        v0 += a0 * dt + j * dt * dt / 2;
        a0 += j * dt;
        s.total_ += dt;
    }
    return s;
}

SCurve SCurve::stretched(double duration) const {
    SCurve s = *this;
    if (total_ > 0 && duration > total_) s.k_ = total_ / duration;
    return s;
}

void SCurve::eval(double t, double* s, double* sd, double* sdd) const {
    double ps = 0, pv = 0, pa = 0;
    if (segs_.empty()) {
        ps = distance_;
    } else {
        double tau = std::max(0.0, t * k_);
        if (tau >= total_) {
            ps = distance_;
        } else {
            for (const auto& g : segs_) {
                if (tau <= g.dt) {
                    ps = g.s0 + g.v0 * tau + g.a0 * tau * tau / 2 + g.jerk * tau * tau * tau / 6;
                    pv = g.v0 + g.a0 * tau + g.jerk * tau * tau / 2;
                    pa = g.a0 + g.jerk * tau;
                    break;
                }
                tau -= g.dt;
            }
            ps = std::min(ps, distance_);
        }
    }
    if (s) *s = ps;
    if (sd) *sd = pv * k_;
    if (sdd) *sdd = pa * k_ * k_;
}

JointRef LineJointTrajectory::sample(double t) const {
    double s, sd, sdd;
    s_.eval(t, &s, &sd, &sdd);
    const double d = s_.distance();
    JointRef r(static_cast<int>(q0_.size()));
    if (d <= 0) {
        r.q = q0_ + dq_;
        return r;
    }
    r.q = q0_ + dq_ * (s / d);
    r.dq = dq_ * (sd / d);
    r.ddq = dq_ * (sdd / d);
    return r;
}

SampledTrajectory::SampledTrajectory(std::vector<VecN> q, double dt) : q_(std::move(q)), dt_(dt) {
    if (q_.empty()) throw std::invalid_argument("empty trajectory");
    if (dt <= 0) throw std::invalid_argument("dt must be > 0");
    const size_t n = q_.size();
    const auto dof = q_.front().size();
    for (const auto& q : q_)
        if (q.size() != dof) throw std::invalid_argument("trajectory samples differ in size");
    dq_.assign(n, VecN::Zero(dof));
    ddq_.assign(n, VecN::Zero(dof));
    for (size_t i = 1; i + 1 < n; ++i) {
        dq_[i] = (q_[i + 1] - q_[i - 1]) / (2 * dt);
        ddq_[i] = (q_[i + 1] - 2 * q_[i] + q_[i - 1]) / (dt * dt);
    }
}

JointRef SampledTrajectory::sample(double t) const {
    JointRef r(static_cast<int>(q_.front().size()));
    const size_t n = q_.size();
    if (n == 1 || t <= 0) {
        r.q = q_.front();
        r.dq = dq_.front();
        r.ddq = ddq_.front();
        return r;
    }
    const double x = t / dt_;
    if (x >= static_cast<double>(n - 1)) {
        r.q = q_.back();
        return r;  // ends at rest
    }
    const size_t i = static_cast<size_t>(x);
    const double f = x - static_cast<double>(i);
    r.q = q_[i] + f * (q_[i + 1] - q_[i]);
    r.dq = dq_[i] + f * (dq_[i + 1] - dq_[i]);
    r.ddq = ddq_[i] + f * (ddq_[i + 1] - ddq_[i]);
    return r;
}

VecN SampledTrajectory::max_abs_velocity() const {
    VecN m = VecN::Zero(q_.front().size());
    for (const auto& v : dq_) m = m.cwiseMax(v.cwiseAbs());
    return m;
}

VecN SampledTrajectory::max_abs_acceleration() const {
    VecN m = VecN::Zero(q_.front().size());
    for (const auto& v : ddq_) m = m.cwiseMax(v.cwiseAbs());
    return m;
}

std::shared_ptr<LineJointTrajectory> plan_joint_line(const VecN& q0, const VecN& q1, const VecN& vmax, const VecN& amax,
                                                     const VecN& jmax, double duration, double speed_scale) {
    const VecN d = (q1 - q0).cwiseAbs();
    double V = 1e9, A = 1e9, J = 1e9;
    for (int i = 0; i < d.size(); ++i) {
        if (d[i] < 1e-9) continue;
        V = std::min(V, vmax[i] / d[i]);
        A = std::min(A, amax[i] / d[i]);
        J = std::min(J, jmax[i] / d[i]);
    }
    SCurve s = SCurve::plan(d.maxCoeff() < 1e-9 ? 0.0 : 1.0, V, A, J);
    speed_scale = clamp(speed_scale, 1e-3, 1.0);
    s = s.stretched(std::max(duration, s.duration() / speed_scale));
    return std::make_shared<LineJointTrajectory>(q0, q1, s);
}

namespace {

std::vector<VecN> moving_average(const std::vector<VecN>& x, int half) {
    if (half <= 0) return x;
    const int n = static_cast<int>(x.size());
    std::vector<VecN> y(x.size());
    for (int i = 0; i < n; ++i) {
        const int lo = std::max(0, i - half), hi = std::min(n - 1, i + half);
        const int w = std::min(i - lo, hi - i);  // symmetric window keeps the end points fixed
        VecN s = VecN::Zero(x[i].size());
        for (int k = i - w; k <= i + w; ++k) s += x[k];
        y[i] = s / (2 * w + 1);
    }
    return y;
}

VecN catmull_rom(const VecN& p0, const VecN& p1, const VecN& p2, const VecN& p3, double t) {
    const double t2 = t * t, t3 = t2 * t;
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
}

}  // namespace

std::shared_ptr<SampledTrajectory> retime_waypoints(const std::vector<double>& t, const std::vector<VecN>& q, double dt,
                                                    const VecN& vmax, const VecN& amax, double speed, double smooth_s,
                                                    std::string* err) {
    auto fail = [&](const std::string& m) -> std::shared_ptr<SampledTrajectory> {
        if (err) *err = m;
        return nullptr;
    };
    if (t.size() != q.size() || q.size() < 2) return fail("need >= 2 waypoints with matching times");
    for (size_t i = 1; i < t.size(); ++i)
        if (!(t[i] > t[i - 1])) return fail("waypoint times must be strictly increasing");
    if (speed <= 0) return fail("speed must be > 0");
    // Resample the raw recording on a uniform grid first so the smoothing window is in seconds.
    const double rec_dt = (t.back() - t.front()) / static_cast<double>(t.size() - 1);
    std::vector<VecN> uni;
    {
        size_t k = 0;
        for (double tt = t.front(); tt <= t.back() + 1e-12; tt += rec_dt) {
            while (k + 2 < t.size() && t[k + 1] < tt) ++k;
            const double f = clamp((tt - t[k]) / (t[k + 1] - t[k]), 0.0, 1.0);
            uni.push_back(q[k] + f * (q[k + 1] - q[k]));
        }
        if ((uni.back() - q.back()).norm() > 1e-12) uni.push_back(q.back());
    }
    const int half = static_cast<int>(std::round(smooth_s / rec_dt / 2));
    uni = moving_average(moving_average(uni, half), half);

    double scale = 1.0 / speed;  // playback time = recorded time * scale
    for (int attempt = 0; attempt < 8; ++attempt) {
        const double seg_t = rec_dt * scale;
        const double total = seg_t * static_cast<double>(uni.size() - 1);
        const size_t n = static_cast<size_t>(std::ceil(total / dt)) + 1;
        std::vector<VecN> out;
        out.reserve(n);
        const int m = static_cast<int>(uni.size());
        for (size_t i = 0; i < n; ++i) {
            const double x = std::min(static_cast<double>(i) * dt / seg_t, static_cast<double>(m - 1));
            const int k = std::min(static_cast<int>(x), m - 2);
            const double f = x - k;
            out.push_back(catmull_rom(uni[std::max(k - 1, 0)], uni[k], uni[k + 1], uni[std::min(k + 2, m - 1)], f));
        }
        auto traj = std::make_shared<SampledTrajectory>(std::move(out), dt);
        const double rv = traj->max_abs_velocity().cwiseQuotient(vmax).maxCoeff();
        const double ra = std::sqrt(traj->max_abs_acceleration().cwiseQuotient(amax).maxCoeff());
        const double r = std::max(rv, ra);
        if (r <= 1.0) return traj;
        scale *= r * 1.05;
    }
    return fail("could not re-time the recording within the joint limits");
}

void OnlineJointFilter::reset(const VecN& q, const VecN& dq) {
    q_ = q;
    dq_ = dq.size() == q.size() ? dq : VecN::Zero(q.size());
}

JointRef OnlineJointFilter::step(const VecN& target, double dt, const VecN& vmax, const VecN& amax) {
    JointRef r(static_cast<int>(q_.size()));
    for (int i = 0; i < q_.size(); ++i) {
        const double e = target[i] - q_[i];
        const double A = amax[i], V = vmax[i];
        // Largest speed from which the discrete system (q += v*dt, |dv| <= A*dt) can still stop at the target,
        // capped so a single step never jumps past it.
        const double ad = A * dt;
        double vdes = ad * (std::sqrt(0.25 + 2.0 * std::abs(e) / (ad * dt)) - 0.5);
        vdes = std::copysign(std::min({V, vdes, std::abs(e) / dt}), e);
        const double a = clamp((vdes - dq_[i]) / dt, -A, A);
        dq_[i] += a * dt;
        q_[i] += dq_[i] * dt;
        r.ddq[i] = a;
    }
    r.q = q_;
    r.dq = dq_;
    return r;
}

bool OnlineJointFilter::settled(const VecN& target, double tol) const {
    return (target - q_).cwiseAbs().maxCoeff() < tol && dq_.cwiseAbs().maxCoeff() < 1e-3;
}

}  // namespace robotune
