// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
// Unit tests for the robotune core (no hardware). Run from the repository root: ./build/robotune_tests
// GCC 13 reports a false -Wstringop-overflow when copying Eigen vectors with a fixed maximum size (VecN).
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
#include "robotune/robotune.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <algorithm>
#include <vector>

using namespace robotune;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fail;                                                            \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
        }                                                                        \
    } while (0)
#define CHECK_NEAR(a, b, tol)                                                                          \
    do {                                                                                               \
        ++g_checks;                                                                                    \
        const double _a = (a), _b = (b);                                                               \
        if (!(std::abs(_a - _b) <= (tol))) {                                                          \
            ++g_fail;                                                                                  \
            std::printf("  FAIL %s:%d: %s=%.9g vs %s=%.9g (tol %g)\n", __FILE__, __LINE__, #a, _a, #b, _b, \
                        double(tol));                                                                  \
        }                                                                                              \
    } while (0)

static std::vector<std::pair<std::string, std::function<void()>>>& registry() {
    static std::vector<std::pair<std::string, std::function<void()>>> r;
    return r;
}
struct Reg {
    Reg(const char* n, std::function<void()> f) { registry().emplace_back(n, std::move(f)); }
};
#define TEST(name)                       \
    static void name();                  \
    static Reg reg_##name(#name, name);  \
    static void name()

static const char* kResources = "python/robotune/resources/";

/** Base config + the named robot profile (as the C++ loader resolves `robot:`). */
static Config load_config_for(const std::string& robot) {
    return Config::from_yaml("robot: " + robot + "\n", std::string(kResources));
}

static RobotModel load_model(const std::string& robot = "unitree_r1_7a") {
    Config c = load_config_for(robot);
    RobotModel m = RobotModel::from_file(c.model_file);
    m.set_tcp(make_iso(c.tcp_xyz, c.tcp_rpy));
    return m;
}

static const char* kRobots[] = {"unitree_r1_7a", "example_6dof", "agilex_piper", "openarm_v1", "i2rt_yam"};

static VecN random_q(const RobotModel& m, std::mt19937& rng, double margin = 0.05) {
    VecN q(m.dof());
    for (int i = 0; i < m.dof(); ++i) {
        std::uniform_real_distribution<double> d(m.lower()[i] + margin, m.upper()[i] - margin);
        q[i] = d(rng);
    }
    return q;
}

// ---------------------------------------------------------------- protocol (golden vectors from the vendor codec)

struct GoldenCmd {
    int id, mode, to;
    float tau, dq, q, kp, kd;
    uint8_t bytes[20];
};
static const GoldenCmd kGoldenCmd[] = {
    {0, 1, 1, 1.5f, -0.3f, 4.4366f, 100.f, 1.f, {0xFE,0xEE,0x90,0x00,0x78,0x00,0x9E,0xFF,0x37,0x4C,0x0B,0x00,0xE2,0x04,0x32,0x00,0xD5,0xB1,0x39,0x90}},
    {1, 1, 1, -2.25f, 0.5f, 0.0031f, 200.f, 1.41f, {0xFE,0xEE,0x91,0x00,0x4C,0xFF,0xA3,0x00,0x05,0x02,0x00,0x00,0xC4,0x09,0x46,0x00,0xF7,0xC7,0xB4,0x27}},
    {2, 1, 1, 0.7f, 0.1f, -5.5956f, 100.f, 1.f, {0xFE,0xEE,0x92,0x00,0x8D,0x00,0x0D,0x00,0x18,0x5C,0xFA,0xFF,0x2A,0x1F,0x3F,0x01,0x5A,0x3C,0xE6,0x6C}},
    {4, 0, 0, 0.f, 0.f, 0.f, 0.f, 0.f, {0xFE,0xEE,0x04,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x91,0xE5,0x5C,0x00}},
    {5, 1, 1, -0.4f, 2.0f, -5.49f, 100.f, 1.f, {0xFE,0xEE,0x95,0x00,0xC0,0xFF,0x46,0x01,0x8A,0x02,0xF9,0xFF,0x88,0x13,0xC8,0x00,0xC2,0x2F,0x5F,0xA5}},
    {6, 1, 0, 0.05f, -1.0f, 2.1366f, 20.f, 1.f, {0xFE,0xEE,0x16,0x00,0x08,0x00,0x5D,0xFF,0x6C,0xB8,0x02,0x00,0xE8,0x03,0xC8,0x00,0x14,0xC2,0x7F,0xCA}},
    {3, 1, 1, 500.f, -300.f, 1.0f, 999.f, 999.f, {0xFE,0xEE,0x93,0x00,0xFF,0x7F,0x00,0x80,0x0B,0x02,0x01,0x00,0xFF,0x7F,0xFF,0x7F,0x7A,0x25,0xB1,0x9C}},
};

TEST(protocol_encode_matches_vendor) {
    for (const auto& g : kGoldenCmd) {
        MotorCommand c;
        c.mode = static_cast<uint8_t>(g.mode);
        c.watchdog = g.to != 0;
        c.tau = g.tau;
        c.dq = g.dq;
        c.q = g.q;
        c.kp = g.kp;
        c.kd = g.kd;
        const auto p = protocol::encode_control(static_cast<uint8_t>(g.id), c);
        bool same = true;
        for (int i = 0; i < 20; ++i) same = same && p[i] == g.bytes[i];
        CHECK(same);
    }
    const uint8_t clear3[20] = {0xFE,0xEE,0x63,0x00,0x00,0xFF,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x62,0xC5,0x31,0x7D};
    const uint8_t reset5[20] = {0xFE,0xEE,0x75,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x54,0xCA,0x4B,0x73};
    const auto c = protocol::encode_clear(3), r = protocol::encode_reset(5);
    CHECK(std::equal(c.begin(), c.end(), clear3));
    CHECK(std::equal(r.begin(), r.end(), reset5));
}

TEST(protocol_decode_matches_vendor) {
    struct G {
        uint8_t b[26];
        int id, mode, to, td, tw;
        double v, tau, dq, q;
        uint32_t err;
        int warn;
    };
    const G gs[] = {
        {{0xFC,0xEE,0x90,0x23,0x29,0x30,0x78,0x00,0x9E,0xFF,0x79,0x29,0xED,0xFF,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x21,0xFB,0xE1,0xFC}, 0,1,1,35,41,24,1.5,-0.300660223,-7.39766407,0,0},
        {{0xFC,0xEE,0x13,0xFB,0x3C,0x2F,0x48,0xF4,0xF4,0x01,0xB1,0xCB,0x74,0x00,0x00,0x02,0x00,0x00,0x00,0xE0,0x00,0x00,0x5E,0xF3,0x46,0xAC}, 3,1,0,-5,60,23.5,-14.84375,3.87531996,115.870865,512,7},
        {{0xFC,0xEE,0x06,0x14,0x1E,0x60,0xFF,0x7F,0x00,0x80,0xFF,0xFF,0xFF,0xFF,0x01,0x04,0x00,0x00,0x00,0x20,0x00,0x00,0xDA,0x99,0x9A,0x60}, 6,0,0,20,30,48,204.793747,-201.061935,-1.19842252e-05,1025,1},
    };
    for (const auto& g : gs) {
        MotorFeedback f;
        CHECK(protocol::decode_feedback(g.b, &f));
        CHECK(f.id == g.id && f.mode == g.mode && f.timeout == g.to);
        CHECK(f.temp_driver == g.td && f.temp_winding == g.tw);
        CHECK_NEAR(f.voltage, g.v, 1e-9);
        CHECK_NEAR(f.tau, g.tau, 1e-4 * std::max(1.0, std::abs(g.tau)));
        CHECK_NEAR(f.dq, g.dq, 1e-5 * std::max(1.0, std::abs(g.dq)));
        CHECK_NEAR(f.q, g.q, 1e-5 * std::max(1.0, std::abs(g.q)));
        CHECK(f.error == g.err && f.warning == g.warn);
        uint8_t bad[26];
        std::copy(g.b, g.b + 26, bad);
        bad[10] ^= 1;
        CHECK(!protocol::decode_feedback(bad, &f));
    }
}

TEST(calibration_conversion_roundtrip) {
    const std::string example = std::string(kResources) + "robots/unitree_r1_7a/joint_calib.example.txt";
    bool refused = false;
    try {
        load_joint_calibration(example, 7);  // hardware path: the example must be rejected
    } catch (const std::runtime_error&) {
        refused = true;
    }
    CHECK(refused);
    Calibration cal = load_joint_calibration(example, 7, /*allow_example=*/true);
    CHECK_NEAR(cal[0].dir, -1, 0);
    CHECK_NEAR(cal[1].dir, 1, 0);
    // realistic per-unit offsets for the conversion round trip below
    const double offsets[7] = {4.4366, 0.0031, -5.5956, 4.2102, 0.3644, -5.4901, 2.1366};
    for (int i = 0; i < 7; ++i) cal[i].offset = offsets[i];
    for (int i = 0; i < 7; ++i) {
        JointCommand c{1, 0.3 - 0.1 * i, 0.2, -0.7, 150, 1.2};
        const MotorCommand m = UnitreeSerialTransport::to_motor(c, cal[i]);
        MotorFeedback f;
        f.q = m.q;
        f.dq = m.dq;
        f.tau = m.tau;
        const JointFeedback j = UnitreeSerialTransport::to_joint(f, cal[i]);
        CHECK_NEAR(j.q, c.q, 1e-12);
        CHECK_NEAR(j.dq, c.dq, 1e-12);
        CHECK_NEAR(j.tau, c.tau, 1e-12);
        CHECK_NEAR(m.kp, c.kp, 1e-12);  // |dir*scale| == 1
    }
}

// ---------------------------------------------------------------- trajectories

TEST(scurve_respects_limits) {
    for (double D : {1e-4, 0.01, 0.3, 1.0, 5.0}) {
        const double V = 0.6, A = 2.0, J = 10.0;
        const SCurve s = SCurve::plan(D, V, A, J);
        double p, v, a, pv = 0, pa = 0, pp = -1;
        const double h = 1e-4;
        bool ok = true;
        for (double t = 0; t <= s.duration() + 2 * h; t += h) {
            s.eval(t, &p, &v, &a);
            ok = ok && v <= V + 1e-9 && v >= -1e-9 && std::abs(a) <= A + 1e-9 && p >= pp - 1e-12;
            if (t > h) ok = ok && std::abs(a - pa) / h <= J * 1.01 + 1e-6 && std::abs(v - pv) / h <= A * 1.01;
            pv = v;
            pa = a;
            pp = p;
        }
        CHECK(ok);
        s.eval(s.duration(), &p, &v, &a);
        CHECK_NEAR(p, D, 1e-9);
        CHECK_NEAR(v, 0, 1e-9);
        const SCurve st = s.stretched(s.duration() * 2);
        CHECK_NEAR(st.duration(), s.duration() * 2, 1e-9);
        st.eval(st.duration(), &p, &v, &a);
        CHECK_NEAR(p, D, 1e-9);
    }
}

TEST(joint_line_is_synchronised) {
    VecN q0 = VecN::Zero(7), q1(7);
    q1 << 0.5, -0.2, 0.1, 0.0, 1.0, 0.05, -0.3;
    const auto tr = plan_joint_line(q0, q1, VecN::Constant(7, 0.6), VecN::Constant(7, 2), VecN::Constant(7, 10), 0, 1);
    CHECK(tr->duration() > 1.0 / 0.6);
    const JointRef mid = tr->sample(tr->duration() / 2);
    const VecN frac = (mid.q - q0).cwiseQuotient(q1 - q0 + VecN::Constant(7, 1e-30));
    for (int i = 0; i < 7; ++i)
        if (i != 3) CHECK_NEAR(frac[i], 0.5, 1e-6);
    CHECK((tr->end().q - q1).norm() < 1e-12);
    double vmax = 0;
    for (double t = 0; t < tr->duration(); t += 1e-3) vmax = std::max(vmax, tr->sample(t).dq.cwiseAbs().maxCoeff());
    CHECK(vmax <= 0.6 + 1e-9);
}

TEST(online_filter_converges_within_limits) {
    OnlineJointFilter f;
    f.reset(VecN::Zero(7));
    VecN target(7);
    target << 1.0, -0.5, 0.2, 0, 0.01, -1e-4, 0.3;
    const VecN V = VecN::Constant(7, 0.6), A = VecN::Constant(7, 2.0);
    double vmax = 0, amax = 0, overshoot = 0;
    for (int k = 0; k < 2000; ++k) {
        const JointRef r = f.step(target, 0.005, V, A);
        vmax = std::max(vmax, r.dq.cwiseAbs().maxCoeff());
        amax = std::max(amax, r.ddq.cwiseAbs().maxCoeff());
        for (int i = 0; i < 7; ++i)
            if (std::abs(target[i]) > 1e-9) overshoot = std::max(overshoot, (r.q[i] - target[i]) / target[i]);
    }
    CHECK(f.settled(target, 1e-6));
    CHECK(vmax <= 0.6 + 1e-9);
    CHECK(amax <= 2.0 + 1e-9);
    CHECK(overshoot < 1e-3);
}

// ---------------------------------------------------------------- model

TEST(model_loads_with_payload) {
    const RobotModel m = load_model();
    CHECK(m.dof() == 7);
    CHECK(m.joints()[0].name == "J1" && m.joints()[6].name == "J7");
    CHECK_NEAR(m.total_payload_mass(), 0.55, 1e-9);
    CHECK_NEAR(m.link_inertia(6).mass, 0.1048 + 0.55, 1e-9);
}

TEST(mass_matrix_symmetric_positive) {
    for (const char* robot : kRobots) {
    const RobotModel m = load_model(robot);
    std::mt19937 rng(1);
    for (int k = 0; k < 20; ++k) {
        const MatN M = m.mass_matrix(random_q(m, rng));
        CHECK((M - M.transpose()).cwiseAbs().maxCoeff() < 1e-12);
        CHECK(Eigen::SelfAdjointEigenSolver<MatN>(M).eigenvalues().minCoeff() > 0);
    }
    }
}

TEST(rnea_consistent_with_crba_and_fd) {
    for (const char* robot : kRobots) {
    const RobotModel m = load_model(robot);
    std::mt19937 rng(2);
    std::normal_distribution<double> n(0, 1);
    for (int k = 0; k < 20; ++k) {
        const VecN q = random_q(m, rng);
        VecN v(m.dof()), a(m.dof());
        for (int i = 0; i < m.dof(); ++i) {
            v[i] = n(rng);
            a[i] = n(rng);
        }
        const VecN tau = m.rnea(q, v, a);
        CHECK((tau - (m.mass_matrix(q) * a + m.nonlinear(q, v))).cwiseAbs().maxCoeff() < 1e-10);
        CHECK((m.forward_dynamics(q, v, tau) - a).cwiseAbs().maxCoeff() < 1e-8);
    }
    }
}

static double potential(const RobotModel& m, const VecN& q) {
    const auto poses = m.link_poses(q);
    double u = 0;
    for (int i = 0; i < m.dof(); ++i) {
        const auto& in = m.link_inertia(i);
        u -= in.mass * m.gravity().dot(poses[i] * in.com);
    }
    return u;
}

TEST(gravity_is_potential_gradient) {
    for (const char* robot : kRobots) {
    const RobotModel m = load_model(robot);
    std::mt19937 rng(3);
    for (int k = 0; k < 20; ++k) {
        const VecN q = random_q(m, rng);
        const VecN g = m.gravity_torque(q);
        for (int i = 0; i < m.dof(); ++i) {
            VecN qp = q, qm = q;
            qp[i] += 1e-6;
            qm[i] -= 1e-6;
            CHECK_NEAR(g[i], (potential(m, qp) - potential(m, qm)) / 2e-6, 1e-6);
        }
    }
    }
}

TEST(jacobian_matches_finite_difference) {
    for (const char* robot : kRobots) {
    const RobotModel m = load_model(robot);
    std::mt19937 rng(4);
    for (int k = 0; k < 20; ++k) {
        const VecN q = random_q(m, rng);
        const Jac J = m.jacobian(q);
        const Iso3 x = m.fk(q);
        for (int i = 0; i < m.dof(); ++i) {
            VecN qp = q;
            qp[i] += 1e-7;
            const Iso3 xp = m.fk(qp);
            const Vec3 dp = (xp.translation() - x.translation()) / 1e-7;
            const Vec3 dw = rotation_error(xp.linear(), x.linear()) / 1e-7;
            CHECK((dp - J.block<3, 1>(0, i)).norm() < 1e-5);
            CHECK((dw - J.block<3, 1>(3, i)).norm() < 1e-5);
        }
    }
    }
}

TEST(payload_changes_gravity_by_expected_amount) {
    for (const char* robot : kRobots) {
    RobotModel m = load_model(robot);
    std::mt19937 rng(5);
    const VecN q = random_q(m, rng);
    const VecN g0 = m.gravity_torque(q);
    m.set_object_payload(0.1, Vec3::Zero());
    const VecN g1 = m.gravity_torque(q);
    // A point mass at the TCP adds J_v^T * (m * -g).
    const Vec3 f = -0.1 * m.gravity();
    const VecN expected = m.jacobian(q).topRows<3>().transpose() * f;
    CHECK(((g1 - g0) - expected).cwiseAbs().maxCoeff() < 1e-10);
    }
}

// ---------------------------------------------------------------- IK

TEST(ik_roundtrip) {
    for (const char* robot : kRobots) {
    const RobotModel m = load_model(robot);
    Config c = load_config_for(robot);
    const VecN lo = m.lower().array() + 0.02, hi = m.upper().array() - 0.02;
    IKSolver ik(c.ik, lo, hi);
    std::mt19937 rng(6);
    std::normal_distribution<double> n(0, 0.1);
    int ok = 0, total = 0;
    for (int k = 0; k < 50; ++k) {
        const VecN q = random_q(m, rng, 0.1);
        VecN seed = q;
        for (int i = 0; i < m.dof(); ++i) seed[i] += n(rng);
        const IKResult r = ik.solve_global(m, m.fk(q), seed);
        ++total;
        if (r.ok) {
            ++ok;
            const Iso3 x = m.fk(r.q);
            CHECK((x.translation() - m.fk(q).translation()).norm() < 2e-4);
        }
    }
    std::printf("  %s: ik success %d/%d\n", robot, ok, total);
    CHECK(ok >= total * 0.95);
    }
}

TEST(cartesian_line_is_straight) {
    const RobotModel m = load_model();
    Config c = load_config_for("unitree_r1_7a");
    IKSolver ik(c.ik, m.lower().array() + 0.02, m.upper().array() - 0.02);
    const VecN q0 = c.ik.rest_q;
    Iso3 target = m.fk(q0);
    target.translation() += Vec3(0.03, -0.02, 0.04);
    target.linear() = target.linear() * Eigen::AngleAxisd(0.2, Vec3::UnitZ()).toRotationMatrix();
    const CartesianLimits lim{0.1, 0.5, 0.5, 2.0, 5.0, 20.0};
    const LinePlan p = plan_cartesian_line(m, ik, q0, target, lim, c.limits.joint_vel, c.limits.joint_acc, 0.005, 0, 1);
    CHECK(p.ok);
    if (!p.ok) {
        std::printf("  %s\n", p.msg.c_str());
        return;
    }
    const Vec3 a = m.fk(q0).translation(), b = target.translation();
    double dev = 0;
    for (const auto& q : p.traj->positions()) {
        const Vec3 x = m.fk(q).translation();
        const Vec3 ab = (b - a).normalized();
        dev = std::max(dev, ((x - a) - (x - a).dot(ab) * ab).norm());
    }
    std::printf("  line deviation %.3f mm, %zu samples\n", dev * 1000, p.traj->positions().size());
    CHECK(dev < 1e-3);
    CHECK((m.fk(p.traj->positions().back()).translation() - b).norm() < 1e-3);
}

// ---------------------------------------------------------------- profiles and config

TEST(profiles_load_with_their_joint_count) {
    const Config r1 = Config::from_file(std::string(kResources) + "robotune.yaml");  // default robot
    CHECK(r1.robot == "unitree_r1_7a" && r1.dof == 7 && r1.arm.driver == "unitree_serial");
    CHECK_NEAR(r1.control.kp[1], 200, 0);
    const Config ex = load_config_for("example_6dof");
    CHECK(ex.dof == 6 && ex.arm.driver == "mit_can" && ex.control.kp.size() == 6);
    CHECK_NEAR(ex.arm.mit.t_max[0], 54, 0);
    CHECK(ex.limits.joint_vel.size() == 6);
    CHECK_NEAR(ex.control.ki, 1.5, 0);  // from the defaults underneath the profile
    bool threw = false;
    try {
        Config::from_yaml("robot: example_6dof\ncontrol: {kp: [1, 2, 3]}\n", kResources);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);  // per-joint lists must match the model
    const Config broadcast = Config::from_yaml("robot: example_6dof\ncontrol: {kp: 42}\n", kResources);
    CHECK(broadcast.control.kp.size() == 6 && broadcast.control.kp[5] == 42);
}

TEST(model_rejects_wrong_sizes) {
    const RobotModel m = load_model("example_6dof");
    CHECK(m.dof() == 6);
    bool threw = false;
    try {
        m.fk(VecN::Zero(7));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

TEST(driver_registry) {
    const auto d = transport_drivers();
    CHECK(std::find(d.begin(), d.end(), "unitree_serial") != d.end());
    CHECK(std::find(d.begin(), d.end(), "mit_can") != d.end());
    Config c = load_config_for("example_6dof");
    const RobotModel m = load_model("example_6dof");
    c.arm.driver = "nope";
    bool threw = false;
    try {
        make_transport(c, m);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    struct Dummy : ArmTransport {
        std::string name() const override { return "dummy"; }
        bool open(std::string*) override { return true; }
        void close() override {}
        bool is_open() const override { return true; }
        void send(const JointCommands&) override {}
        void stop_all() override {}
        void clear_faults() override {}
        void reset_motors() override {}
        JointFeedbacks feedback() const override { return {}; }
        TransportStats stats() const override { return {}; }
    };
    register_transport("dummy", [](const Config&, const RobotModel&) { return std::make_unique<Dummy>(); });
    c.arm.driver = "dummy";
    CHECK(make_transport(c, m)->name() == "dummy");
}

// ---------------------------------------------------------------- MIT-mode CAN

TEST(mit_codec_layout_and_roundtrip) {
    const mit::Ranges r{12.5, 45.0, 18.0, 500.0, 5.0};
    // Zero command: every signed field at mid-scale, gains at zero.
    const auto z = mit::encode_command(0, 0, 0, 0, 0, r);
    const uint8_t zero_frame[8] = {0x80, 0x00, 0x80, 0x00, 0x00, 0x00, 0x08, 0x00};
    CHECK(std::equal(z.begin(), z.end(), zero_frame));
    // Full scale and clamping.
    const auto f = mit::encode_command(99, -99, 1e6, 1e6, 99, r);
    const uint8_t full[8] = {0xFF, 0xFF, 0x00, 0x0F, 0xFF, 0xFF, 0xFF, 0xFF};
    CHECK(std::equal(f.begin(), f.end(), full));
    double q, dq, kp, kd, tau;
    mit::decode_command(mit::encode_command(1.234, -3.5, 120, 2.2, -4.4, r), r, &q, &dq, &kp, &kd, &tau);
    CHECK_NEAR(q, 1.234, 25.0 / 65535);
    CHECK_NEAR(dq, -3.5, 90.0 / 4095);
    CHECK_NEAR(kp, 120, 500.0 / 4095);
    CHECK_NEAR(kd, 2.2, 5.0 / 4095);
    CHECK_NEAR(tau, -4.4, 36.0 / 4095);
    for (bool nib : {false, true}) {
        CanFrame fr;
        fr.len = 8;
        fr.data = mit::encode_reply(5, nib ? 1 : 0, -0.75, 2.0, 1.5, r, nib, 41, 52);
        mit::Reply rep;
        CHECK(mit::decode_reply(fr, r, nib, &rep));
        CHECK(rep.id == 5 && rep.status == (nib ? 1 : 0));
        CHECK_NEAR(rep.q, -0.75, 25.0 / 65535);
        CHECK_NEAR(rep.dq, 2.0, 90.0 / 4095);
        CHECK_NEAR(rep.tau, 1.5, 36.0 / 4095);
        CHECK(rep.has_temps && rep.temp_mos == 41 && rep.temp_rotor == 52);
    }
    const auto e = mit::special_frame(mit::kEnter);
    CHECK(e[0] == 0xFF && e[6] == 0xFF && e[7] == 0xFC);
}

static bool wait_for(const std::function<bool()>& f, double timeout_s) {
    const double end = now_s() + timeout_s;
    while (now_s() < end) {
        if (f()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return f();
}

TEST(mit_transport_on_emulated_bus) {
    for (bool nib : {false, true}) {
        ArmPortConfig pc;
        pc.driver = "mit_can";
        pc.port = "emulated";
        const int n = 2;
        pc.motor_ids[0] = 3;
        pc.motor_ids[1] = 7;
        pc.mit.p_max = VecN::Constant(n, 12.5);
        pc.mit.v_max = VecN::Constant(n, 45);
        pc.mit.t_max = VecN::Constant(n, 18);
        pc.mit.kp_max = VecN::Constant(n, 500);
        pc.mit.kd_max = VecN::Constant(n, 5);
        pc.mit.id_in_low_nibble = nib;
        pc.mit.clear_error_frame = true;
        Calibration cal;
        cal[1] = {-1.0, 1.0, 0.5};  // joint 2: reversed, offset 0.5 rad
        const mit::Ranges r{12.5, 45, 18, 500, 5};
        auto bus = std::make_unique<EmulatedMitBus>(std::vector<int>{3, 7}, std::vector<mit::Ranges>{r, r}, nib, -1);
        EmulatedMitBus* emu = bus.get();
        emu->set_position(7, 0.2);  // motor angle: joint = -0.2 + 0.5 = 0.3
        MitCanTransport t(pc, cal, n, std::move(bus));
        std::string err;
        CHECK(t.open(&err));
        JointCommands c{};
        c[0] = {1, 0, 0, 0, 0, 0};  // zero gains: no torque, but the motor is entered and replies
        c[1] = {1, 0, 0, 0, 0, 0};
        t.send(c);
        CHECK(wait_for([&] { auto f = t.feedback(); return f[0].valid && f[1].valid; }, 1.0));
        CHECK(emu->enabled(3) && emu->enabled(7));
        auto fb = t.feedback();
        CHECK_NEAR(fb[1].q, 0.3, 1e-3);
        CHECK(fb[0].mode == 1 && fb[1].mode == 1);
        // Hold joint 2 at 0.4 rad (motor -0.1): the emulated rotor converges to it.
        c[1] = {1, 0.4, 0, 0, 20, 1};
        for (int k = 0; k < 400; ++k) {
            t.send(c);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        fb = t.feedback();
        CHECK_NEAR(fb[1].q, 0.4, 5e-3);
        if (nib) {  // status nibble: faults are reported and cleared
            emu->set_fault(3, 0xA);
            t.send(c);
            CHECK(wait_for([&] { return t.feedback()[0].error != 0; }, 1.0));
            CHECK(t.error_string(t.feedback()[0].error) == "over-current");
            CHECK(t.feedback()[0].mode == 0);
            t.clear_faults();
            t.send(c);
            CHECK(wait_for([&] { auto f = t.feedback()[0]; return f.error == 0 && f.mode == 1; }, 1.0));
        }
        t.stop_all();
        CHECK(!emu->enabled(3) && !emu->enabled(7));
        t.close();
        CHECK(t.stats().frames_ok > 100);
    }
}

TEST(controller_runs_6dof_on_emulated_mit_bus) {
    Config c = load_config_for("example_6dof");
    c.arm.port = "emulated";
    c.control.gravity_ratio = 0.0;  // the emulator has no gravity
    c.friction.coulomb.setZero();
    auto arm = make_controller(c, false);
    std::string err;
    CHECK(arm->connect(&err, 1.0));
    CHECK(arm->enable(&err));
    VecN q(6);
    q << 0.2, -0.3, 0.5, 0.4, -0.2, 0.3;
    const uint64_t id = arm->move_joint(q, 0, 1.0, &err);
    CHECK(id > 0);
    CHECK(arm->wait_motion(id, 10.0));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const ArmSnapshot s = arm->snapshot();
    CHECK(s.state == ArmState::ENABLED);
    CHECK((s.q - q).cwiseAbs().maxCoeff() < 0.02);
    CHECK(arm->move_joint(VecN::Zero(7), 0, 1.0, &err) == 0);  // wrong size refused
    arm->disconnect();
}

TEST(tuning_params_apply_while_running_and_validate) {
    Config c = load_config_for("example_6dof");
    auto arm = make_controller(c, true);
    std::string err;
    CHECK(arm->connect(&err, 1.0));
    CHECK(arm->enable(&err));
    TuningParams p = arm->tuning();
    CHECK(p.kp.size() == 6 && p.friction_coulomb.size() == 6);
    p.kp[1] *= 1.5;
    p.ki = 0.7;
    p.lead_limit = 0.05;
    p.friction_coulomb[2] = 0.42;
    CHECK(arm->set_tuning(p, &err));
    const TuningParams q = arm->tuning();
    CHECK(std::abs(q.kp[1] - p.kp[1]) < 1e-12);
    CHECK(q.ki == 0.7 && q.lead_limit == 0.05 && q.friction_coulomb[2] == 0.42);
    TuningParams bad = q;
    bad.kd[0] = -1.0;
    CHECK(!arm->set_tuning(bad, &err) && err.find("control.kd") != std::string::npos);
    bad = q;
    bad.teach_kd_max[0] = bad.teach_kd_min[0] - 0.1;
    CHECK(!arm->set_tuning(bad, &err));
    bad = q;
    bad.kp.resize(5);
    CHECK(!arm->set_tuning(bad, &err));
    CHECK(arm->tuning().ki == 0.7);  // unchanged after the refusals
    CHECK(arm->snapshot().state == ArmState::ENABLED);
    arm->disconnect();
}

TEST(fault_hold_uses_configured_gravity_not_tuned) {
    // A tuning change that removes the gravity feed-forward must not also remove it from the fault hold.
    Config c = load_config_for("example_6dof");
    auto arm = make_controller(c, true);
    std::string err;
    CHECK(arm->connect(&err, 1.0));
    CHECK(arm->enable(&err));
    TuningParams p = arm->tuning();
    p.gravity_ratio = 0.0;
    p.tau_ff_max.setConstant(0.01);
    CHECK(arm->set_tuning(p, &err));
    arm->emergency_stop(false);  // latch DAMPING
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const ArmSnapshot s = arm->snapshot();
    CHECK(s.state == ArmState::DAMPING);
    double tff = 0;
    for (int i = 0; i < 6; ++i) tff = std::max(tff, std::abs(s.tau_ff[i]));
    CHECK(tff > 1.0);  // the configured gravity compensation (several N*m on J2), not 0.01 N*m
    arm->disconnect();
}

TEST(piper_protocol_packing) {
    // Verify 0x15A..0x15F encoding matches piper_sdk (pos 16b, vel 12b, kp 12b, kd[-5,5] 12b, tau[-8,8] 8b, 4-bit CRC).
    double q = 0, dq = 0, kp = 0, kd = 0, tau = 0;
    const auto enc = piper::encode_mit_command(1.234, -3.5, 120.0, 0.8, -2.5);
    const uint8_t expected_crc =
        static_cast<uint8_t>((enc[0] ^ enc[1] ^ enc[2] ^ enc[3] ^ enc[4] ^ enc[5] ^ enc[6]) & 0x0F);
    CHECK((enc[7] & 0x0F) == expected_crc);
    CHECK(piper::decode_mit_command(enc, &q, &dq, &kp, &kd, &tau));
    CHECK_NEAR(q, 1.234, 25.0 / 65535.0);
    CHECK_NEAR(dq, -3.5, 90.0 / 4095.0);
    CHECK_NEAR(kp, 120.0, 500.0 / 4095.0);
    CHECK_NEAR(kd, 0.8, 10.0 / 4095.0);
    CHECK_NEAR(tau, -2.5, 16.0 / 255.0);

    // Corrupt CRC nibble must fail decode.
    auto bad = enc;
    bad[7] ^= 0x01;
    CHECK(!piper::decode_mit_command(bad, &q, &dq, &kp, &kd, &tau));

    // Verify 0x251..0x256 current-to-torque coefficients (1.18125 for J1-3, 0.95844 for J4-6).
    CanFrame hs_f{piper::kIdHighSpdBase + 0, 8, piper::encode_high_spd(0, -1.25, 2.3625, 0.5)};
    piper::HighSpdFeedback hs;
    CHECK(piper::decode_high_spd(hs_f, 0, &hs));
    CHECK_NEAR(hs.dq, -1.25, 2e-3);
    CHECK_NEAR(hs.tau, 2.3625, 3e-3);
    CHECK_NEAR(hs.q, 0.5, 2e-3);

    CanFrame hs_w{piper::kIdHighSpdBase + 4, 8, piper::encode_high_spd(4, 0.75, -1.91688, -0.3)};
    CHECK(piper::decode_high_spd(hs_w, 4, &hs));
    CHECK_NEAR(hs.dq, 0.75, 2e-3);
    CHECK_NEAR(hs.tau, -1.91688, 3e-3);

    // Verify 0x2A5 joint pair (0.001 deg) and 0x2A8 gripper feedback (0.001 mm, 0.001 Nm).
    CanFrame jp{piper::kIdJoint12, 8, piper::encode_joint_pair(0.5235987756, -1.0471975512)};
    double j1 = 0, j2 = 0;
    CHECK(piper::decode_joint_pair(jp, &j1, &j2));
    CHECK_NEAR(j1, 0.5235987756, 1e-4);
    CHECK_NEAR(j2, -1.0471975512, 1e-4);

    const auto gc = piper::encode_gripper_ctrl(0.035, 1.5, 0x01, 0x00);
    CHECK(gc[6] == 0x01 && gc[7] == 0x00);
    CanFrame gf{piper::kIdGripperFb, 8, piper::encode_gripper_fb(0.035, 1.25, 0xC0)};
    piper::GripperFeedback g;
    CHECK(piper::decode_gripper(gf, &g));
    CHECK_NEAR(g.width_m, 0.035, 1e-5);
    CHECK_NEAR(g.effort_nm, 1.25, 2e-3);
    CHECK(g.status == 0xC0);
}

TEST(piper_transport_on_emulated_bus) {
    ArmPortConfig pc;
    pc.driver = "piper_can";
    pc.port = "emulated";
    pc.piper.installation_pos = 1;
    Calibration cal;
    auto bus = std::make_unique<EmulatedPiperBus>(0.07);
    EmulatedPiperBus* emu = bus.get();
    emu->set_position(1, 0.4);
    PiperCanTransport t(pc, cal, 6, std::move(bus));
    std::string err;
    CHECK(t.open(&err));
    CHECK(wait_for([&] {
        auto f = t.feedback();
        return f[0].valid && f[1].valid && f[5].valid && emu->mit_mode();
    }, 1.0));
    CHECK_NEAR(t.feedback()[1].q, 0.4, 1e-3);
    CHECK(emu->enabled(0) && t.feedback()[0].mode == 1);

    JointCommands c{};
    for (int i = 0; i < 6; ++i) c[i] = {1, 0, 0, 0, 25, 1.2};
    c[1].q = 0.6;
    for (int k = 0; k < 400; ++k) {
        t.send(c);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK_NEAR(t.feedback()[1].q, 0.6, 5e-3);

    // Fault injection via FOC status byte and clear via 0x150/0x471.
    emu->set_fault(2, 1u << 2);  // driver over-current
    CHECK(wait_for([&] { return t.feedback()[2].error != 0; }, 1.0));
    CHECK(t.error_string(t.feedback()[2].error) == "driver over-current");
    CHECK(t.feedback()[2].mode == 0);
    t.clear_faults();
    CHECK(wait_for([&] { auto f = t.feedback()[2]; return f.error == 0 && f.mode == 1; }, 1.0));

    t.stop_all();
    CHECK(!emu->enabled(0) && !emu->enabled(5));
    t.close();
    CHECK(t.stats().frames_ok > 50);
}

TEST(mit_can_gripper_emulated) {
    ArmPortConfig arm;
    arm.driver = "mit_can";
    arm.port = "emulated";
    GripperConfig gcfg;
    gcfg.backend = "mit_can";
    gcfg.motor_id = 7;
    gcfg.closed_rad = 0.0;
    gcfg.open_rad = 6.57;
    gcfg.open_width_m = 0.095;
    gcfg.kp = 20.0;
    gcfg.kd = 0.5;
    gcfg.speed_rad_s = 12.0;
    gcfg.reach_tol_rad = 0.2;
    std::string err;
    auto be = make_mit_can_gripper_backend(arm, gcfg, &err);
    CHECK(be != nullptr);
    GripperController gc(gcfg, std::move(be));
    CHECK(gc.open(&err));
    CHECK(wait_for([&] { gc.step(now_s(), 0.005); return gc.state().online; }, 1.0));
    gc.command(0.05, 1.5, 10.0, false);
    for (int k = 0; k < 300; ++k) {
        gc.step(now_s(), 0.005);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK_NEAR(gc.state().width, 0.05, 0.01);
    gc.close();
}

TEST(controller_runs_piper_openarm_yam) {
    // Emulated bus runs for all three added robots (agilex_piper: piper_can, openarm_v1: mit_can FD, i2rt_yam: mit_can).
    {
        Config c = load_config_for("agilex_piper");
        c.arm.port = "emulated";
        c.control.gravity_ratio = 0.0;
        c.friction.coulomb.setZero();
        auto arm = make_controller(c, false);
        std::string err;
        CHECK(arm->connect(&err, 1.0));
        CHECK(arm->enable(&err));
        VecN q = c.sim.initial_q;
        q[0] += 0.25;
        q[5] -= 0.25;
        const uint64_t id = arm->move_joint(q, 0, 1.0, &err);
        CHECK(id > 0);
        CHECK(arm->wait_motion(id, 10.0));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const ArmSnapshot s = arm->snapshot();
        CHECK(s.state == ArmState::ENABLED);
        CHECK((s.q - q).cwiseAbs().maxCoeff() < 0.02);
        CHECK(arm->gripper_command(0.03, 1.2, 0.1, false, &err));
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        CHECK_NEAR(arm->snapshot().gripper.width, 0.03, 0.01);
        arm->disconnect();
    }
    for (const char* name : {"openarm_v1", "i2rt_yam"}) {
        Config c = load_config_for(name);
        if (std::string(name) == "openarm_v1") {
            CHECK(c.dof == 7);
            CHECK(c.arm.mit.can_fd);
            CHECK(c.gripper.can_fd);
            CHECK(c.gripper.motor_id == 8);
        } else {
            CHECK(c.dof == 6);
            CHECK(!c.arm.mit.can_fd);
            CHECK(c.gripper.motor_id == 7);
        }
        c.arm.port = "emulated";
        c.control.gravity_ratio = 0.0;
        c.friction.coulomb.setZero();
        auto arm = make_controller(c, false);
        std::string err;
        CHECK(arm->connect(&err, 1.0));
        CHECK(arm->enable(&err));
        VecN q = c.sim.initial_q;
        q[0] += 0.2;
        const uint64_t id = arm->move_joint(q, 0, 1.0, &err);
        CHECK(id > 0);
        CHECK(arm->wait_motion(id, 10.0));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK((arm->snapshot().q - q).cwiseAbs().maxCoeff() < 0.02);
        arm->disconnect();
    }
    // Physics simulator runs for every new robot profile including gripper.
    for (const char* name : {"agilex_piper", "openarm_v1", "i2rt_yam"}) {
        Config c = load_config_for(name);
        auto arm = make_controller(c, true);
        std::string err;
        CHECK(arm->connect(&err, 1.0));
        CHECK(arm->enable(&err));
        VecN q = c.sim.initial_q;
        q[0] += 0.15;
        const uint64_t id = arm->move_joint(q, 0, 0.8, &err);
        CHECK(id > 0);
        CHECK(arm->wait_motion(id, 10.0));
        arm->disconnect();
    }
}

int main() {
    for (auto& [name, fn] : registry()) {
        const int before = g_fail;
        std::printf("[ RUN ] %s\n", name.c_str());
        try {
            fn();
        } catch (const std::exception& e) {
            ++g_fail;
            std::printf("  EXCEPTION %s\n", e.what());
        }
        std::printf("[ %s ] %s\n", g_fail == before ? " OK " : "FAIL", name.c_str());
    }
    std::printf("\n%d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
