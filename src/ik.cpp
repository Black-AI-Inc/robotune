// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/ik.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace robotune {
namespace {

Vec6 pose_error(const Iso3& target, const Iso3& cur) {
    Vec6 e;
    e.head<3>() = target.translation() - cur.translation();
    e.tail<3>() = rotation_error(target.linear(), cur.linear());
    return e;
}

/** DLS step with optional locked joints (columns removed). */
VecN dls(const Jac& J, const Vec6& e, double lambda, const VecN& ns_dir, const JointArray<bool>& locked) {
    Jac Jl = J;
    const int n = static_cast<int>(J.cols());
    for (int i = 0; i < n; ++i)
        if (locked[i]) Jl.col(i).setZero();
    const Mat6 JJt = Jl * Jl.transpose() + lambda * lambda * Mat6::Identity();
    const Eigen::LDLT<Mat6> ldlt(JJt);
    VecN dq = Jl.transpose() * ldlt.solve(e);
    if (ns_dir.size() == n && ns_dir.squaredNorm() > 0) {
        // N = I - J^+ J, J^+ = J^T (J J^T + l^2 I)^-1
        VecN nd = ns_dir - Jl.transpose() * ldlt.solve(Jl * ns_dir);
        for (int i = 0; i < n; ++i)
            if (locked[i]) nd[i] = 0;
        dq += nd;
    }
    return dq;
}

}  // namespace

IKResult IKSolver::solve(const RobotModel& m, const Iso3& target, const VecN& seed, int max_iters, double tol_pos,
                         double tol_rot) const {
    IKResult r;
    VecN q = seed.cwiseMax(lo_).cwiseMin(hi_);
    const int iters = max_iters > 0 ? max_iters : cfg_.max_iters;
    const double tp = tol_pos > 0 ? tol_pos : cfg_.tol_pos, tr = tol_rot > 0 ? tol_rot : cfg_.tol_rot;
    const JointArray<bool> none{};
    for (int it = 0; it <= iters; ++it) {
        const Vec6 e = pose_error(target, m.fk(q));
        r.pos_err = e.head<3>().norm();
        r.rot_err = e.tail<3>().norm();
        r.iters = it;
        if (r.pos_err <= tp && r.rot_err <= tr) {
            r.ok = true;
            r.q = q;
            return r;
        }
        if (it == iters) break;
        // Limit the Cartesian step so the linearisation stays valid far from the target.
        Vec6 es = e;
        const double pn = es.head<3>().norm(), rn = es.tail<3>().norm();
        if (pn > 0.05) es.head<3>() *= 0.05 / pn;
        if (rn > 0.3) es.tail<3>() *= 0.3 / rn;
        // No null-space term here: with DLS damping it fights convergence. Posture preference comes from
        // picking the solution closest to the seed in solve_global().
        VecN dq = dls(m.jacobian(q), es, cfg_.lambda, VecN(), none);
        const double mx = dq.cwiseAbs().maxCoeff();
        if (mx > 0.3) dq *= 0.3 / mx;
        q = (q + dq).cwiseMax(lo_).cwiseMin(hi_);
    }
    r.q = q;
    std::ostringstream os;
    os << "IK did not converge (pos " << r.pos_err * 1000 << " mm, rot " << r.rot_err << " rad)";
    r.msg = os.str();
    return r;
}

IKResult IKSolver::solve_global(const RobotModel& m, const Iso3& target, const VecN& seed) const {
    IKResult best = solve(m, target, seed);
    if (best.ok) return best;
    uint64_t state = 0x9E3779B97F4A7C15ull;  // deterministic restarts
    auto rnd = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<double>(state >> 11) / static_cast<double>(1ull << 53);
    };
    double best_dist = 1e18;
    IKResult closest;
    for (int k = 0; k <= cfg_.restarts; ++k) {
        VecN s(lo_.size());
        if (k == 0 && cfg_.rest_q.size() == lo_.size()) {
            s = cfg_.rest_q;
        } else {
            for (int i = 0; i < lo_.size(); ++i) s[i] = lo_[i] + rnd() * (hi_[i] - lo_[i]);
        }
        IKResult r = solve(m, target, s);
        if (r.ok) {
            const double d = (r.q - seed).norm();
            if (d < best_dist) {
                best_dist = d;
                closest = r;
            }
        } else if (!closest.ok && r.pos_err + r.rot_err < best.pos_err + best.rot_err) {
            best = r;
        }
    }
    return closest.ok ? closest : best;
}

VecN IKSolver::velocity(const RobotModel& m, const VecN& q, const Vec6& twist, double dt, double ns_gain) const {
    const Jac J = m.jacobian(q);
    JointArray<bool> locked{};
    const int n = static_cast<int>(q.size());
    VecN dq = VecN::Zero(n);
    const VecN ns = (ns_gain != 0.0 && cfg_.rest_q.size() == n) ? VecN(ns_gain * (cfg_.rest_q - q)) : VecN();
    for (int pass = 0; pass < n; ++pass) {
        dq = dls(J, twist, cfg_.lambda, ns, locked);
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            if (locked[i]) continue;
            const double nq = q[i] + dq[i] * dt;
            if ((nq > hi_[i] && dq[i] > 0) || (nq < lo_[i] && dq[i] < 0)) {
                locked[i] = true;
                changed = true;
            }
        }
        if (!changed) break;
    }
    for (int i = 0; i < n; ++i)
        if (locked[i]) dq[i] = 0;
    return dq;
}

LinePlan plan_cartesian_line(const RobotModel& m, const IKSolver& ik, const VecN& q_start, const Iso3& target,
                             const CartesianLimits& lim, const VecN& joint_vmax, const VecN& joint_amax, double dt,
                             double duration, double speed_scale) {
    LinePlan plan;
    const Iso3 start = m.fk(q_start);
    const Vec3 dp = target.translation() - start.translation();
    const Eigen::AngleAxisd daa(start.linear().transpose() * target.linear());
    const double L = dp.norm(), th = std::abs(daa.angle());
    const Vec3 axis = daa.axis();
    // Path parameter s in [0, 1]: the tighter of the linear and angular limits.
    double V = 1e9, A = 1e9, J = 1e9;
    if (L > 1e-9) {
        V = std::min(V, lim.lin_vel / L);
        A = std::min(A, lim.lin_acc / L);
        J = std::min(J, lim.lin_jerk / L);
    }
    if (th > 1e-9) {
        V = std::min(V, lim.ang_vel / th);
        A = std::min(A, lim.ang_acc / th);
        J = std::min(J, lim.ang_jerk / th);
    }
    if (L <= 1e-9 && th <= 1e-9) {
        plan.ok = true;
        plan.traj = std::make_shared<SampledTrajectory>(std::vector<VecN>{q_start}, dt);
        return plan;
    }
    const SCurve base = SCurve::plan(1.0, V, A, J);
    speed_scale = clamp(speed_scale, 1e-3, 1.0);
    double T = std::max(duration, base.duration() / speed_scale);

    const IKConfig& c = ik.config();
    for (int attempt = 0; attempt < 6; ++attempt) {
        const SCurve s = base.stretched(T);
        const size_t n = static_cast<size_t>(std::ceil(s.duration() / dt)) + 1;
        std::vector<VecN> qs;
        qs.reserve(n);
        VecN q = q_start;
        bool failed = false;
        for (size_t i = 0; i < n; ++i) {
            double si;
            s.eval(std::min(static_cast<double>(i) * dt, s.duration()), &si, nullptr, nullptr);
            Iso3 x = Iso3::Identity();
            x.translation() = start.translation() + si * dp;
            x.linear() = start.linear() * Eigen::AngleAxisd(si * daa.angle(), axis).toRotationMatrix();
            // Converge each sample tightly: finite-differenced IK noise would otherwise show up as acceleration.
            const IKResult r = ik.solve(m, x, q, 50, 1e-8, 1e-7);
            if (!(r.pos_err <= c.path_tol_pos && r.rot_err <= c.path_tol_rot)) {
                std::ostringstream os;
                os << "MoveL: IK failed at " << int(100 * si) << "% of the path (pos " << r.pos_err * 1000 << " mm, rot "
                   << r.rot_err << " rad); target unreachable along a straight line or at a joint limit";
                plan.msg = os.str();
                failed = true;
                break;
            }
            if (!qs.empty() && (r.q - q).cwiseAbs().maxCoeff() > 0.2) {
                plan.msg = "MoveL: IK branch jump along the path (singularity?)";
                failed = true;
                break;
            }
            q = r.q;
            qs.push_back(q);
        }
        if (failed) return plan;
        auto traj = std::make_shared<SampledTrajectory>(std::move(qs), dt);
        const double rv = traj->max_abs_velocity().cwiseQuotient(joint_vmax).maxCoeff();
        const double ra = std::sqrt(traj->max_abs_acceleration().cwiseQuotient(joint_amax).maxCoeff());
        const double r = std::max(rv, ra);
        if (r <= 1.0) {
            plan.ok = true;
            plan.traj = traj;
            return plan;
        }
        T *= r * 1.05;
    }
    plan.msg = "MoveL: joint speed limits exceeded even after slowing down (near a singularity?)";
    return plan;
}

}  // namespace robotune
