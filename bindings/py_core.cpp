// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
// pybind11 bindings: robotune._core. The friendly API lives in python/robotune/interface.py.
#include "robotune/robotune.h"

#include <algorithm>

#include <pybind11/eigen.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace robotune;

namespace {

using Mat4 = Eigen::Matrix4d;
using Rel = py::call_guard<py::gil_scoped_release>;

Iso3 to_iso(const Mat4& m) {
    Iso3 t = Iso3::Identity();
    t.matrix() = m;
    return t;
}

py::dict motor_dict(const JointFeedback& f) {
    py::dict d;
    d["valid"] = f.valid;
    d["stamp"] = f.stamp;
    d["count"] = f.count;
    d["q"] = f.q;
    d["dq"] = f.dq;
    d["tau"] = f.tau;
    d["mode"] = f.mode;
    d["timeout"] = f.timeout;
    d["error"] = f.error;
    d["error_str"] = protocol::error_string(f.error);
    d["warning"] = f.warning;
    d["warning_str"] = protocol::warning_string(f.warning);
    d["temp_driver"] = f.temp_driver;
    d["temp_winding"] = f.temp_winding;
    d["voltage"] = f.voltage;
    return d;
}

py::dict gripper_dict(const GripperState& g) {
    py::dict d;
    d["status"] = to_string(g.status);
    d["online"] = g.online;
    d["width"] = g.width;
    d["q"] = g.q;
    d["dq"] = g.dq;
    d["tau"] = g.tau;
    d["target_width"] = g.target_width;
    d["effort"] = g.effort;
    d["object_width"] = g.object_width;
    d["stamp"] = g.stamp;
    return d;
}

py::dict snapshot_dict(const ArmSnapshot& s) {
    py::dict d;
    d["state"] = to_string(s.state);
    d["motion"] = to_string(s.motion);
    d["faults"] = s.faults;
    d["faults_str"] = fault_string(s.faults);
    d["fault_msg"] = s.fault_msg;
    d["stamp"] = s.stamp;
    d["q"] = s.q;
    d["dq"] = s.dq;
    d["tau"] = s.tau;
    d["q_ref"] = s.q_ref;
    d["dq_ref"] = s.dq_ref;
    d["ddq_ref"] = s.ddq_ref;
    d["tau_ff"] = s.tau_ff;
    d["kp"] = s.kp;
    d["kd"] = s.kd;
    d["gravity"] = s.gravity;
    d["tcp"] = Mat4(s.tcp.matrix());
    py::list motors;
    const int n = static_cast<int>(s.q.size());
    for (int i = 0; i < n; ++i) motors.append(motor_dict(s.motors[i]));
    d["motors"] = motors;
    d["gripper"] = gripper_dict(s.gripper);
    py::dict loop;
    loop["rate_hz"] = s.loop.rate_hz;
    loop["period_mean"] = s.loop.period_mean;
    loop["period_max"] = s.loop.period_max;
    loop["compute_mean"] = s.loop.compute_mean;
    loop["compute_max"] = s.loop.compute_max;
    loop["ticks"] = s.loop.ticks;
    loop["overruns"] = s.loop.overruns;
    loop["realtime"] = s.loop.realtime;
    loop["feedback_age_max"] = s.loop.feedback_age_max;
    d["loop"] = loop;
    py::dict bus;
    bus["sends"] = s.bus.sends;
    bus["frames_ok"] = s.bus.frames_ok;
    bus["frames_bad"] = s.bus.frames_bad;
    bus["write_errors"] = s.bus.write_errors;
    bus["frames_per_joint"] = std::vector<uint64_t>(s.bus.frames_per_joint.begin(), s.bus.frames_per_joint.begin() + n);
    d["bus"] = bus;
    d["stiffness_ramp"] = s.stiffness_ramp;
    d["recovering"] = s.recovering;
    d["motion_id"] = s.motion_id;
    d["finished_id"] = s.finished_id;
    d["finished_ok"] = s.finished_ok;
    d["finished_msg"] = s.finished_msg;
    d["recording"] = s.recording;
    d["recorded"] = s.recorded;
    return d;
}

/** Run f(&err) without the GIL, then build (result, err) with the GIL held. */
template <class F>
py::tuple with_err(F f) {
    std::string err;
    decltype(f(&err)) r;
    {
        py::gil_scoped_release rel;
        r = f(&err);
    }
    return py::make_tuple(r, err);
}

SimArmTransport* sim_of(ArmController& c) {
    auto* s = dynamic_cast<SimArmTransport*>(c.transport());
    if (!s) throw std::runtime_error("not a simulated arm");
    return s;
}

}  // namespace

// ---------------------------------------------------------------- tuning parameters <-> {dotted name: value}
template <class F>
void for_each_tuning_field(TuningParams& p, F&& f) {
    f("control.kp", &p.kp);
    f("control.kd", &p.kd);
    f("control.gravity_ratio", &p.gravity_ratio);
    f("control.inertia_ff_ratio", &p.inertia_ff_ratio);
    f("control.friction_ff_ratio", &p.friction_ff_ratio);
    f("control.tau_ff_max", &p.tau_ff_max);
    f("control.lead_limit", &p.lead_limit);
    f("control.ki", &p.ki);
    f("control.integral_limit_nm", &p.integral_limit_nm);
    f("control.integral_settle_s", &p.integral_settle_s);
    f("friction.coulomb", &p.friction_coulomb);
    f("friction.viscous", &p.friction_viscous);
    f("friction.v_eps", &p.friction_v_eps);
    f("teach.kd_min", &p.teach_kd_min);
    f("teach.kd_max", &p.teach_kd_max);
    f("teach.v_ref", &p.teach_v_ref);
    f("teach.kd_alpha", &p.teach_kd_alpha);
    f("teach.friction_comp_ratio", &p.teach_friction_comp_ratio);
    f("limits.joint_vel", &p.joint_vel);
    f("limits.joint_acc", &p.joint_acc);
    f("limits.joint_jerk", &p.joint_jerk);
}

struct TuningToDict {
    py::dict* d;
    void operator()(const char* k, double* v) const { (*d)[k] = *v; }
    void operator()(const char* k, VecN* v) const { (*d)[k] = std::vector<double>(v->data(), v->data() + v->size()); }
};

struct TuningFromDict {
    const py::dict* d;
    int n;
    void operator()(const char* k, double* v) const {
        if (d->contains(k)) *v = (*d)[k].cast<double>();
    }
    void operator()(const char* k, VecN* v) const {
        if (!d->contains(k)) return;
        py::object o = (*d)[k];
        if (py::isinstance<py::float_>(o) || py::isinstance<py::int_>(o)) {
            *v = VecN::Constant(n, o.cast<double>());
            return;
        }
        const auto x = o.cast<std::vector<double>>();
        if (static_cast<int>(x.size()) != n)
            throw py::value_error(std::string(k) + " needs " + std::to_string(n) + " values, got " + std::to_string(x.size()));
        v->resize(n);
        for (int i = 0; i < n; ++i) (*v)[i] = x[static_cast<size_t>(i)];
    }
};

py::dict tuning_to_dict(TuningParams p) {
    py::dict d;
    for_each_tuning_field(p, TuningToDict{&d});
    return d;
}

void tuning_from_dict(TuningParams& p, const py::dict& d) {
    std::vector<std::string> known;
    for_each_tuning_field(p, [&](const char* k, auto*) { known.emplace_back(k); });
    for (auto item : d) {
        const auto k = item.first.cast<std::string>();
        if (std::find(known.begin(), known.end(), k) == known.end())
            throw py::key_error("unknown tuning parameter '" + k + "'");
    }
    for_each_tuning_field(p, TuningFromDict{&d, static_cast<int>(p.kp.size())});
}


PYBIND11_MODULE(_core, m) {
    m.doc() = "robotune C++ core: real-time controller, dynamics, IK and joint-module drivers";
    m.attr("__version__") = kVersion;
#ifdef ROBOTUNE_WITH_DDS
    m.attr("WITH_DDS") = true;
#else
    m.attr("WITH_DDS") = false;
#endif
    m.attr("MAX_JOINTS") = kMaxJoints;
    m.def("transport_drivers", &transport_drivers, "Registered arm drivers (config arm.driver)");

    // ---------------------------------------------------------------- config
    py::class_<Config>(m, "Config")
        .def_static("from_file", &Config::from_file)
        .def_static("from_yaml", &Config::from_yaml, py::arg("text"), py::arg("base_dir"))
        .def_readonly("dof", &Config::dof)
        .def_readonly("robot", &Config::robot)
        .def_property_readonly("driver", [](const Config& c) { return c.arm.driver; })
        .def_readonly("model_file", &Config::model_file)
        .def_readonly("calibration_file", &Config::calibration_file)
        .def_property_readonly("port", [](const Config& c) { return c.arm.port; })
        .def_property_readonly("rate_hz", [](const Config& c) { return c.control.rate_hz; })
        .def_property_readonly("rest_q", [](const Config& c) { return c.ik.rest_q; })
        .def_property_readonly("tcp", [](const Config& c) { return Mat4(make_iso(c.tcp_xyz, c.tcp_rpy).matrix()); })
        .def_property_readonly("gripper_backend", [](const Config& c) { return c.gripper.backend; })
        .def_property_readonly("gripper_open_width", [](const Config& c) { return c.gripper.open_width_m; })
        .def_property_readonly("limit_margin", [](const Config& c) { return c.control.limit_margin; });

    // ---------------------------------------------------------------- model
    py::class_<RobotModel>(m, "RobotModel")
        .def_static("from_file", &RobotModel::from_file)
        .def_static("from_yaml", &RobotModel::from_yaml)
        .def_property_readonly("name", &RobotModel::name)
        .def_property_readonly("dof", &RobotModel::dof)
        .def_property_readonly("joint_names",
                               [](const RobotModel& r) {
                                   std::vector<std::string> n;
                                   for (const auto& j : r.joints()) n.push_back(j.name);
                                   return n;
                               })
        .def_property_readonly("lower", &RobotModel::lower)
        .def_property_readonly("upper", &RobotModel::upper)
        .def_property_readonly("effort_limit", &RobotModel::effort_limit)
        .def_property_readonly("velocity_limit", &RobotModel::velocity_limit)
        .def_property_readonly("gravity", &RobotModel::gravity)
        .def_property_readonly("tcp", [](const RobotModel& r) { return Mat4(r.tcp().matrix()); })
        .def("set_tcp", [](RobotModel& r, const Mat4& t) { r.set_tcp(to_iso(t)); })
        .def("set_object_payload", &RobotModel::set_object_payload, py::arg("mass"), py::arg("com_in_tcp"),
             py::arg("inertia") = Mat3::Zero())
        .def_property_readonly("total_payload_mass", &RobotModel::total_payload_mass)
        .def("link_mass", [](const RobotModel& r, int i) { return r.link_inertia(i).mass; })
        .def("link_com", [](const RobotModel& r, int i) { return r.link_inertia(i).com; })
        .def("link_inertia", [](const RobotModel& r, int i) { return r.link_inertia(i).inertia; })
        .def("fk", [](const RobotModel& r, const VecN& q) { return Mat4(r.fk(q).matrix()); })
        .def("flange_pose", [](const RobotModel& r, const VecN& q) { return Mat4(r.flange_pose(q).matrix()); })
        .def("link_poses",
             [](const RobotModel& r, const VecN& q) {
                 std::vector<Mat4> out;
                 const auto poses = r.link_poses(q);
                 for (int i = 0; i < r.dof(); ++i) out.push_back(poses[i].matrix());
                 return out;
             })
        .def("jacobian", &RobotModel::jacobian)
        .def("rnea", &RobotModel::rnea, py::arg("q"), py::arg("v"), py::arg("a"), py::arg("with_gravity") = true)
        .def("gravity_torque", &RobotModel::gravity_torque)
        .def("nonlinear", &RobotModel::nonlinear)
        .def("coriolis", &RobotModel::coriolis)
        .def("mass_matrix", &RobotModel::mass_matrix)
        .def("forward_dynamics", &RobotModel::forward_dynamics, py::arg("q"), py::arg("v"), py::arg("tau"),
             py::arg("armature") = VecN());

    // ---------------------------------------------------------------- IK / trajectories
    py::class_<IKSolver>(m, "IKSolver")
        .def(py::init([](const Config& c, const VecN& lo, const VecN& hi) { return IKSolver(c.ik, lo, hi); }))
        .def(
            "solve",
            [](const IKSolver& s, const RobotModel& mdl, const Mat4& target, const VecN& seed, bool global) {
                const IKResult r = global ? s.solve_global(mdl, to_iso(target), seed) : s.solve(mdl, to_iso(target), seed);
                py::dict d;
                d["ok"] = r.ok;
                d["q"] = r.q;
                d["pos_err"] = r.pos_err;
                d["rot_err"] = r.rot_err;
                d["iters"] = r.iters;
                d["msg"] = r.msg;
                return d;
            },
            py::arg("model"), py::arg("target"), py::arg("seed"), py::arg("global_search") = true)
        .def("velocity", &IKSolver::velocity, py::arg("model"), py::arg("q"), py::arg("twist"), py::arg("dt"),
             py::arg("nullspace_gain") = 0.0);

    py::class_<Trajectory, std::shared_ptr<Trajectory>>(m, "Trajectory")
        .def_property_readonly("duration", &Trajectory::duration)
        .def("sample", [](const Trajectory& t, double s) {
            const JointRef r = t.sample(s);
            return py::make_tuple(r.q, r.dq, r.ddq);
        });
    m.def(
        "plan_joint_line",
        [](const VecN& q0, const VecN& q1, const VecN& v, const VecN& a, const VecN& j, double duration, double speed) {
            return std::static_pointer_cast<Trajectory>(plan_joint_line(q0, q1, v, a, j, duration, speed));
        },
        py::arg("q0"), py::arg("q1"), py::arg("vmax"), py::arg("amax"), py::arg("jmax"), py::arg("duration") = 0.0,
        py::arg("speed_scale") = 1.0);

    // ---------------------------------------------------------------- controller
    py::class_<ArmController>(m, "Controller")
        .def(py::init([](const Config& c, bool sim) { return make_controller(c, sim); }), py::arg("config"),
             py::arg("sim") = false)
        .def("connect", [](ArmController& c, double t) { return with_err([&](std::string* e) { return c.connect(e, t); }); },
             py::arg("feedback_timeout") = 1.5)
        .def("disconnect", &ArmController::disconnect, Rel())
        .def("enable", [](ArmController& c) { return with_err([&](std::string* e) { return c.enable(e); }); })
        .def("disable", [](ArmController& c) { return with_err([&](std::string* e) { return c.disable(e); }); })
        .def("emergency_stop", &ArmController::emergency_stop, py::arg("release") = false, Rel())
        .def("recover", [](ArmController& c) { return with_err([&](std::string* e) { return c.recover(e); }); })
        .def("reset_faults", [](ArmController& c) { return with_err([&](std::string* e) { return c.reset_faults(e); }); })
        .def(
            "move_joint",
            [](ArmController& c, const VecN& q, double d, double s) {
                return with_err([&](std::string* e) { return c.move_joint(q, d, s, e); });
            },
            py::arg("q"), py::arg("duration") = 0.0, py::arg("speed_scale") = 1.0)
        .def(
            "move_pose",
            [](ArmController& c, const Mat4& t, double d, double s) {
                return with_err([&](std::string* e) { return c.move_pose(to_iso(t), d, s, e); });
            },
            py::arg("target"), py::arg("duration") = 0.0, py::arg("speed_scale") = 1.0)
        .def(
            "move_line",
            [](ArmController& c, const Mat4& t, double d, double s) {
                return with_err([&](std::string* e) { return c.move_line(to_iso(t), d, s, e); });
            },
            py::arg("target"), py::arg("duration") = 0.0, py::arg("speed_scale") = 1.0)
        .def(
            "play_waypoints",
            [](ArmController& c, const std::vector<double>& t, const Eigen::MatrixXd& q, double speed) {
                if (q.cols() != c.dof() || q.rows() != static_cast<long>(t.size()))
                    throw std::invalid_argument("q must be N x dof with N == len(t)");
                std::vector<VecN> qs;
                for (long i = 0; i < q.rows(); ++i) qs.push_back(q.row(i).transpose());
                return with_err([&](std::string* e) { return c.play_waypoints(t, qs, speed, e); });
            },
            py::arg("t"), py::arg("q"), py::arg("speed") = 1.0)
        .def(
            "joint_stream",
            [](ArmController& c, const VecN& q) { return with_err([&](std::string* e) { return c.joint_stream(q, e); }); })
        .def(
            "cartesian_velocity",
            [](ArmController& c, const Vec6& tw, bool tool) {
                return with_err([&](std::string* e) { return c.cartesian_velocity(tw, tool, e); });
            },
            py::arg("twist"), py::arg("tool_frame") = false)
        .def("cancel_motion", &ArmController::cancel_motion, Rel())
        .def("wait_motion", &ArmController::wait_motion, py::arg("motion_id"), py::arg("timeout"), Rel())
        .def("is_moving", &ArmController::is_moving)
        .def("set_teach", [](ArmController& c, bool on) { return with_err([&](std::string* e) { return c.set_teach(on, e); }); })
        .def("start_recording", [](ArmController& c) { return with_err([&](std::string* e) { return c.start_recording(e); }); })
        .def("stop_recording",
             [](ArmController& c) {
                 const TeachRecording r = c.stop_recording();
                 Eigen::MatrixXd q(static_cast<long>(r.q.size()), c.dof());
                 for (size_t i = 0; i < r.q.size(); ++i) q.row(static_cast<long>(i)) = r.q[i].transpose();
                 py::dict d;
                 d["rate_hz"] = r.rate_hz;
                 d["t"] = r.t;
                 d["q"] = q;
                 d["gripper_width"] = r.gripper_width;
                 return d;
             })
        .def(
            "gripper_command",
            [](ArmController& c, double w, double effort, double speed, bool grasp) {
                return with_err([&](std::string* e) { return c.gripper_command(w, effort, speed, grasp, e); });
            },
            py::arg("width"), py::arg("effort") = 0.0, py::arg("speed") = 0.0, py::arg("grasp") = false)
        .def("set_joint_gains", &ArmController::set_joint_gains)
        .def("set_feedforward", &ArmController::set_feedforward, py::arg("gravity"), py::arg("inertia"),
             py::arg("friction"))
        .def("set_joint_limits", &ArmController::set_joint_limits, py::arg("vel"), py::arg("acc"), py::arg("jerk"))
        .def(
            "set_cartesian_limits",
            [](ArmController& c, double lv, double av, double la, double aa, double lj, double aj) {
                c.set_cartesian_limits({lv, av, la, aa, lj, aj});
            },
            py::arg("lin_vel"), py::arg("ang_vel"), py::arg("lin_acc"), py::arg("ang_acc"), py::arg("lin_jerk"),
            py::arg("ang_jerk"))
        .def("set_tcp", [](ArmController& c, const Mat4& t) { c.set_tcp(to_iso(t)); }, Rel())
        .def("set_payload", &ArmController::set_payload, py::arg("mass"), py::arg("com_in_tcp"), Rel())
        .def("tuning", [](const ArmController& c) { return tuning_to_dict(c.tuning()); },
             "Current tuning parameters as {dotted name: value}")
        .def(
            "set_tuning",
            [](ArmController& c, const py::dict& d) {
                TuningParams p = c.tuning();
                tuning_from_dict(p, d);
                return with_err([&](std::string* e) { return c.set_tuning(p, e); });
            },
            py::arg("params"), "Change some or all tuning parameters ({dotted name: value}); -> (ok, error)")
        .def("snapshot", [](const ArmController& c) { return snapshot_dict(c.snapshot()); })
        .def("model", &ArmController::model)
        .def_property_readonly("dof", &ArmController::dof)
        .def_property_readonly("soft_lower", &ArmController::soft_lower)
        .def_property_readonly("soft_upper", &ArmController::soft_upper)
        .def_property_readonly("gripper_backend",
                               [](ArmController& c) { return c.gripper() ? c.gripper()->backend_name() : "none"; })
        .def_property_readonly("transport_name", [](ArmController& c) { return c.transport()->name(); })
        .def("pop_events", &ArmController::pop_events)
        .def("start_log", [](ArmController& c, const std::string& p) { return with_err([&](std::string* e) { return c.start_log(p, e); }); })
        .def("stop_log", &ArmController::stop_log, Rel())
        // ---- simulation hooks (raise on hardware)
        .def("sim_set_external_wrench",
             [](ArmController& c, const Vec6& w, double d) { sim_of(c)->set_external_wrench(w, d); }, py::arg("wrench"),
             py::arg("duration"))
        .def("sim_set_external_torque",
             [](ArmController& c, const VecN& t, double d) { sim_of(c)->set_external_torque(t, d); }, py::arg("tau"),
             py::arg("duration"))
        .def("sim_inject_motor_error", [](ArmController& c, int j, uint32_t code) { sim_of(c)->inject_motor_error(j, code); })
        .def("sim_set_feedback_dropout", [](ArmController& c, bool d) { sim_of(c)->set_feedback_dropout(d); })
        .def("sim_true_q", [](ArmController& c) { return sim_of(c)->true_q(); })
        .def("sim_set_state", [](ArmController& c, const VecN& q) { sim_of(c)->set_state(q); })
        .def("sim_set_true_payload",
             [](ArmController& c, double mass, const Vec3& com) { sim_of(c)->set_true_payload(mass, com); })
        .def("sim_set_object_width", [](ArmController& c, double w) {
            auto* g = c.gripper() ? dynamic_cast<SimGripperBackend*>(c.gripper()->backend()) : nullptr;
            if (!g) throw std::runtime_error("no simulated gripper");
            g->set_object_width(w);
        });
}
