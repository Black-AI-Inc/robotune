// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/model.h"

#include <yaml-cpp/yaml.h>

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace robotune {
namespace {

Vec3 vec3(const YAML::Node& n) {
    if (!n || !n.IsSequence() || n.size() != 3) throw std::runtime_error("model: expected 3-vector");
    return {n[0].as<double>(), n[1].as<double>(), n[2].as<double>()};
}

Mat3 inertia6(const YAML::Node& n) {
    if (!n || !n.IsSequence() || n.size() != 6) throw std::runtime_error("model: inertia needs [ixx,ixy,ixz,iyy,iyz,izz]");
    const double xx = n[0].as<double>(), xy = n[1].as<double>(), xz = n[2].as<double>(), yy = n[3].as<double>(),
                 yz = n[4].as<double>(), zz = n[5].as<double>();
    Mat3 m;
    m << xx, xy, xz, xy, yy, yz, xz, yz, zz;
    return m;
}

/** Motion transform child <- parent for a child frame at pose (R, p) in the parent. */
Mat6 motion_transform(const Iso3& parent_to_child) {
    const Mat3 rt = parent_to_child.linear().transpose();
    Mat6 x = Mat6::Zero();
    x.topLeftCorner<3, 3>() = rt;
    x.bottomRightCorner<3, 3>() = rt;
    x.bottomLeftCorner<3, 3>() = -rt * skew(parent_to_child.translation());
    return x;
}

Mat6 crm(const Vec6& v) {
    Mat6 m = Mat6::Zero();
    const Mat3 w = skew(v.head<3>());
    m.topLeftCorner<3, 3>() = w;
    m.bottomRightCorner<3, 3>() = w;
    m.bottomLeftCorner<3, 3>() = skew(v.tail<3>());
    return m;
}

Mat6 crf(const Vec6& v) { return -crm(v).transpose(); }

Iso3 joint_motion(const JointSpec& j, double q) {
    Iso3 t = j.origin;
    t.rotate(Eigen::AngleAxisd(q, j.axis));
    return t;
}

}  // namespace

Mat6 RigidInertia::spatial() const {
    Mat6 s = Mat6::Zero();
    const Mat3 cx = skew(com);
    s.topLeftCorner<3, 3>() = inertia + mass * cx * cx.transpose();
    s.topRightCorner<3, 3>() = mass * cx;
    s.bottomLeftCorner<3, 3>() = mass * cx.transpose();
    s.bottomRightCorner<3, 3>() = mass * Mat3::Identity();
    return s;
}

RigidInertia RigidInertia::transformed(const Iso3& a_from_b) const {
    RigidInertia r;
    r.mass = mass;
    r.com = a_from_b * com;
    r.inertia = a_from_b.linear() * inertia * a_from_b.linear().transpose();
    return r;
}

RigidInertia RigidInertia::combine(const RigidInertia& a, const RigidInertia& b) {
    RigidInertia r;
    r.mass = a.mass + b.mass;
    if (r.mass <= 0) return r;
    r.com = (a.mass * a.com + b.mass * b.com) / r.mass;
    auto shifted = [&](const RigidInertia& k) {
        const Vec3 d = k.com - r.com;
        return Mat3(k.inertia + k.mass * (d.squaredNorm() * Mat3::Identity() - d * d.transpose()));
    };
    r.inertia = shifted(a) + shifted(b);
    return r;
}

RobotModel RobotModel::from_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open model " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return from_yaml(ss.str());
}

RobotModel RobotModel::from_yaml(const std::string& text) {
    const YAML::Node root = YAML::Load(text);
    RobotModel m;
    if (root["name"]) m.name_ = root["name"].as<std::string>();
    if (root["gravity"]) m.gravity_ = vec3(root["gravity"]);
    const auto js = root["joints"];
    if (!js || !js.IsSequence() || js.size() < 1 || js.size() > static_cast<size_t>(kMaxJoints))
        throw std::runtime_error("model: needs 1.." + std::to_string(kMaxJoints) + " joints");
    m.n_ = static_cast<int>(js.size());
    m.joints_.resize(m.n_);
    for (int i = 0; i < m.n_; ++i) {
        const auto n = js[i];
        if (n["type"] && n["type"].as<std::string>() != "revolute")
            throw std::runtime_error("model: only revolute joints are supported (" + n["type"].as<std::string>() + ")");
        JointSpec& j = m.joints_[i];
        j.name = n["name"].as<std::string>();
        j.parent = n["parent"] ? n["parent"].as<std::string>() : "";
        j.child = n["child"] ? n["child"].as<std::string>() : "";
        j.origin = make_iso(vec3(n["origin_xyz"]), vec3(n["origin_rpy"]));
        j.axis = vec3(n["axis"]).normalized();
        j.lower = n["lower"].as<double>();
        j.upper = n["upper"].as<double>();
        j.effort = n["effort"] ? n["effort"].as<double>() : 0.0;
        j.velocity = n["velocity"] ? n["velocity"].as<double>() : 0.0;
        const auto in = n["inertial"];
        RigidInertia body;
        body.mass = in["mass"].as<double>();
        const Vec3 rpy = in["rpy"] ? vec3(in["rpy"]) : Vec3::Zero();
        const Mat3 r = rpy_to_matrix(rpy);
        body.com = vec3(in["com"]);
        body.inertia = r * inertia6(in["inertia"]) * r.transpose();
        m.links_[i] = body;
    }
    // Bodies fixed to the last link (gripper, adapter, ...), in its frame. "link7_payloads" is the old key.
    for (const char* key : {"tool_payloads", "link7_payloads"}) {
        if (const auto ps = root[key]) {
            for (const auto& p : ps) {
                RigidInertia b;
                b.mass = p["mass"].as<double>();
                b.com = vec3(p["com"]);
                b.inertia = inertia6(p["inertia"]);
                m.tool_fixed_ = RigidInertia::combine(m.tool_fixed_, b);
            }
        }
    }
    m.rebuild_inertias();
    return m;
}

void RobotModel::check_size(const VecN& v, const char* what) const {
    if (v.size() != n_)
        throw std::invalid_argument(std::string(what) + " needs " + std::to_string(n_) + " values, got " +
                                    std::to_string(v.size()));
}

VecN RobotModel::lower() const {
    VecN v(n_);
    for (int i = 0; i < n_; ++i) v[i] = joints_[i].lower;
    return v;
}
VecN RobotModel::upper() const {
    VecN v(n_);
    for (int i = 0; i < n_; ++i) v[i] = joints_[i].upper;
    return v;
}
VecN RobotModel::effort_limit() const {
    VecN v(n_);
    for (int i = 0; i < n_; ++i) v[i] = joints_[i].effort;
    return v;
}
VecN RobotModel::velocity_limit() const {
    VecN v(n_);
    for (int i = 0; i < n_; ++i) v[i] = joints_[i].velocity;
    return v;
}

void RobotModel::set_tcp(const Iso3& t) {
    tcp_ = t;
    rebuild_inertias();  // the object COM is expressed in the TCP frame
}

void RobotModel::set_object_payload(double mass, const Vec3& com_in_tcp, const Mat3& inertia) {
    if (mass < 0) throw std::invalid_argument("payload mass must be >= 0");
    object_mass_ = mass;
    object_com_tcp_ = com_in_tcp;
    object_inertia_ = inertia;
    rebuild_inertias();
}

double RobotModel::total_payload_mass() const { return tool_fixed_.mass + object_mass_; }

void RobotModel::rebuild_inertias() {
    eff_ = links_;
    if (n_ == 0) return;
    RigidInertia last = RigidInertia::combine(eff_[n_ - 1], tool_fixed_);
    if (object_mass_ > 0) {
        RigidInertia obj;
        obj.mass = object_mass_;
        obj.com = object_com_tcp_;
        obj.inertia = object_inertia_;
        last = RigidInertia::combine(last, obj.transformed(tcp_));
    }
    eff_[n_ - 1] = last;
    for (int i = 0; i < n_; ++i) {
        spatial_[i] = eff_[i].spatial();
        S_[i].setZero();
        S_[i].head<3>() = joints_[i].axis;
    }
}

JointArray<Iso3> RobotModel::link_poses(const VecN& q) const {
    check_size(q, "q");
    JointArray<Iso3> out;
    Iso3 t = Iso3::Identity();
    for (int i = 0; i < n_; ++i) {
        t = t * joint_motion(joints_[i], q[i]);
        out[i] = t;
    }
    return out;
}

Iso3 RobotModel::flange_pose(const VecN& q) const { return link_poses(q)[n_ - 1]; }

Iso3 RobotModel::fk(const VecN& q) const { return flange_pose(q) * tcp_; }

Jac RobotModel::jacobian(const VecN& q) const {
    const auto poses = link_poses(q);
    const Vec3 p = (poses[n_ - 1] * tcp_).translation();
    Jac j(6, n_);
    for (int i = 0; i < n_; ++i) {
        const Vec3 z = poses[i].linear() * joints_[i].axis;
        j.block<3, 1>(0, i) = z.cross(p - poses[i].translation());
        j.block<3, 1>(3, i) = z;
    }
    return j;
}

void RobotModel::transforms(const VecN& q, JointArray<Mat6>& X) const {
    check_size(q, "q");
    for (int i = 0; i < n_; ++i) X[i] = motion_transform(joint_motion(joints_[i], q[i]));
}

VecN RobotModel::rnea(const VecN& q, const VecN& v, const VecN& a, bool with_gravity) const {
    check_size(v, "v");
    check_size(a, "a");
    JointArray<Mat6> X;
    transforms(q, X);
    JointArray<Vec6> vel, acc, f;
    Vec6 v_prev = Vec6::Zero(), a_prev = Vec6::Zero();
    if (with_gravity) a_prev.tail<3>() = -gravity_;  // fictitious base acceleration
    for (int i = 0; i < n_; ++i) {
        vel[i] = X[i] * v_prev + S_[i] * v[i];
        acc[i] = X[i] * a_prev + S_[i] * a[i] + crm(vel[i]) * S_[i] * v[i];
        f[i] = spatial_[i] * acc[i] + crf(vel[i]) * spatial_[i] * vel[i];
        v_prev = vel[i];
        a_prev = acc[i];
    }
    VecN tau(n_);
    for (int i = n_ - 1; i >= 0; --i) {
        tau[i] = S_[i].dot(f[i]);
        if (i > 0) f[i - 1] += X[i].transpose() * f[i];
    }
    return tau;
}

VecN RobotModel::gravity_torque(const VecN& q) const {
    const VecN z = VecN::Zero(n_);
    return rnea(q, z, z, true);
}

VecN RobotModel::nonlinear(const VecN& q, const VecN& v) const { return rnea(q, v, VecN::Zero(n_), true); }

VecN RobotModel::coriolis(const VecN& q, const VecN& v) const { return rnea(q, v, VecN::Zero(n_), false); }

MatN RobotModel::mass_matrix(const VecN& q) const {
    JointArray<Mat6> X;
    transforms(q, X);
    JointArray<Mat6> ic = spatial_;
    for (int i = n_ - 1; i > 0; --i) ic[i - 1] += X[i].transpose() * ic[i] * X[i];
    MatN h = MatN::Zero(n_, n_);
    for (int i = n_ - 1; i >= 0; --i) {
        Vec6 f = ic[i] * S_[i];
        h(i, i) = S_[i].dot(f);
        int j = i;
        while (j > 0) {
            f = X[j].transpose() * f;
            --j;
            h(i, j) = h(j, i) = S_[j].dot(f);
        }
    }
    return h;
}

VecN RobotModel::forward_dynamics(const VecN& q, const VecN& v, const VecN& tau, const VecN& armature) const {
    check_size(tau, "tau");
    MatN m = mass_matrix(q);
    if (armature.size() == n_) m.diagonal() += armature;
    return m.ldlt().solve(tau - nonlinear(q, v));
}

}  // namespace robotune
