// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// Serial-chain rigid-body model of an arm with 1..kMaxJoints revolute joints (+ tool payload on the last link).
// Kinematics: FK, TCP Jacobian. Dynamics: RNEA, CRBA mass matrix, Coriolis, gravity, forward dynamics.
// Spatial algebra (Featherstone) internally, motion vectors as [angular; linear].
// Public Jacobians use the Pinocchio LOCAL_WORLD_ALIGNED convention: rows [linear; angular] at the TCP point.

#include "robotune/common.h"

#include <string>
#include <vector>

namespace robotune {

struct RigidInertia {
    double mass = 0.0;
    Vec3 com = Vec3::Zero();      // in the body frame
    Mat3 inertia = Mat3::Zero();  // about the COM, body axes

    /** 6x6 spatial inertia at the body origin, [angular; linear]. */
    Mat6 spatial() const;
    /** Express this inertia (given in frame B) in frame A, with T = A <- B. */
    RigidInertia transformed(const Iso3& a_from_b) const;
    /** Sum of two bodies expressed in the same frame. */
    static RigidInertia combine(const RigidInertia& a, const RigidInertia& b);
};

struct JointSpec {
    std::string name, parent, child;
    Iso3 origin = Iso3::Identity();  // parent link -> joint frame at q = 0
    Vec3 axis = Vec3::UnitZ();       // unit, joint frame
    double lower = -M_PI, upper = M_PI, effort = 0.0, velocity = 0.0;
};

class RobotModel {
public:
    static RobotModel from_file(const std::string& path);
    static RobotModel from_yaml(const std::string& text);

    const std::string& name() const { return name_; }
    int dof() const { return n_; }
    const std::vector<JointSpec>& joints() const { return joints_; }
    VecN lower() const;
    VecN upper() const;
    VecN effort_limit() const;
    VecN velocity_limit() const;

    const Iso3& tcp() const { return tcp_; }
    void set_tcp(const Iso3& flange_to_tcp);
    /** Extra rigid payload (grasped object) with COM in the TCP frame. mass = 0 removes it. */
    void set_object_payload(double mass, const Vec3& com_in_tcp, const Mat3& inertia_about_com = Mat3::Zero());
    double object_mass() const { return object_mass_; }
    Vec3 object_com() const { return object_com_tcp_; }
    /** Effective inertia of link i, including the tool and object on the last link. */
    const RigidInertia& link_inertia(int i) const { return eff_[i]; }
    double total_payload_mass() const;
    const Vec3& gravity() const { return gravity_; }
    void set_gravity(const Vec3& g) { gravity_ = g; }

    JointArray<Iso3> link_poses(const VecN& q) const;  // base -> link 1..dof (first dof entries)
    Iso3 fk(const VecN& q) const;                      // base -> TCP
    Iso3 flange_pose(const VecN& q) const;             // base -> last link
    Jac jacobian(const VecN& q) const;

    VecN rnea(const VecN& q, const VecN& v, const VecN& a, bool with_gravity = true) const;
    VecN gravity_torque(const VecN& q) const;
    VecN nonlinear(const VecN& q, const VecN& v) const;  // C(q,v) v + g(q)
    VecN coriolis(const VecN& q, const VecN& v) const;   // C(q,v) v
    MatN mass_matrix(const VecN& q) const;
    /** armature: rotor inertia per joint added to the mass-matrix diagonal (empty = none). */
    VecN forward_dynamics(const VecN& q, const VecN& v, const VecN& tau, const VecN& armature = VecN()) const;

    /** Throws std::invalid_argument unless v has dof entries. */
    void check_size(const VecN& v, const char* what) const;

private:
    void rebuild_inertias();
    /** Child <- parent motion transforms and joint subspaces at configuration q. */
    void transforms(const VecN& q, JointArray<Mat6>& X) const;

    std::string name_;
    int n_ = 0;
    std::vector<JointSpec> joints_;
    JointArray<RigidInertia> links_;  // from the URDF
    RigidInertia tool_fixed_;         // gripper / adapter etc. rigidly on the last link (its frame)
    JointArray<RigidInertia> eff_;
    JointArray<Mat6> spatial_;
    JointArray<Vec6> S_;
    Iso3 tcp_ = Iso3::Identity();
    double object_mass_ = 0.0;
    Vec3 object_com_tcp_ = Vec3::Zero();
    Mat3 object_inertia_ = Mat3::Zero();
    Vec3 gravity_{0, 0, -9.81};
};

}  // namespace robotune
