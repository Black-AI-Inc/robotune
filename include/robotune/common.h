// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <array>
#include <chrono>
#include <cstdint>
#include <string>

namespace robotune {

/**
 * Upper bound on the number of arm joints. The actual count (RobotModel::dof(), Config::dof) is chosen at run
 * time from the robot profile; joint vectors are dynamic with this fixed capacity, so the real-time loop never
 * allocates.
 */
constexpr int kMaxJoints = 8;

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using VecN = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, kMaxJoints, 1>;
using MatN = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, kMaxJoints, kMaxJoints>;
using Jac = Eigen::Matrix<double, 6, Eigen::Dynamic, Eigen::ColMajor, 6, kMaxJoints>;
/** One entry per joint; only the first dof entries are used. */
template <class T>
using JointArray = std::array<T, kMaxJoints>;
using Iso3 = Eigen::Isometry3d;
using Quat = Eigen::Quaterniond;
using Clock = std::chrono::steady_clock;

/** Seconds on the monotonic clock. */
inline double now_s() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

/** URDF convention: R = Rz(yaw) * Ry(pitch) * Rx(roll). */
inline Mat3 rpy_to_matrix(const Vec3& rpy) {
    return (Eigen::AngleAxisd(rpy.z(), Vec3::UnitZ()) * Eigen::AngleAxisd(rpy.y(), Vec3::UnitY()) *
            Eigen::AngleAxisd(rpy.x(), Vec3::UnitX()))
        .toRotationMatrix();
}

/** Inverse of rpy_to_matrix, pitch in [-pi/2, pi/2]. */
inline Vec3 matrix_to_rpy(const Mat3& r) {
    const double pitch = std::atan2(-r(2, 0), std::hypot(r(0, 0), r(1, 0)));
    double roll, yaw;
    if (std::abs(std::cos(pitch)) < 1e-9) {  // gimbal lock: put everything in yaw
        roll = 0.0;
        yaw = std::atan2(-r(0, 1), r(1, 1));
    } else {
        roll = std::atan2(r(2, 1), r(2, 2));
        yaw = std::atan2(r(1, 0), r(0, 0));
    }
    return {roll, pitch, yaw};
}

inline Iso3 make_iso(const Vec3& xyz, const Vec3& rpy) {
    Iso3 t = Iso3::Identity();
    t.linear() = rpy_to_matrix(rpy);
    t.translation() = xyz;
    return t;
}

/** Rotation error as an axis-angle vector: R_err = R_target * R_current^T (world frame). */
inline Vec3 rotation_error(const Mat3& target, const Mat3& current) {
    const Eigen::AngleAxisd aa(target * current.transpose());
    double angle = aa.angle();
    Vec3 axis = aa.axis();
    if (angle > M_PI) {
        angle = 2 * M_PI - angle;
        axis = -axis;
    }
    return axis * angle;
}

inline Mat3 skew(const Vec3& v) {
    Mat3 m;
    m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
    return m;
}

template <class T>
inline T clamp(T v, T lo, T hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

}  // namespace robotune
