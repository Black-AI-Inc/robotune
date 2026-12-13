// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#include "robotune/controller.h"

#include <pthread.h>
#include <sched.h>
#include <time.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace robotune {
namespace {

std::string jname(int i) { return "J" + std::to_string(i + 1); }

double smoothstep(double x) {
    x = clamp(x, 0.0, 1.0);
    return x * x * (3 - 2 * x);
}

timespec to_ts(double t) {
    timespec ts;
    ts.tv_sec = static_cast<time_t>(t);
    ts.tv_nsec = static_cast<long>((t - static_cast<double>(ts.tv_sec)) * 1e9);
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }
    return ts;
}

VecN soft_limit(const RobotModel& m, double margin, bool upper) {
    return upper ? VecN(m.upper().array() - margin) : VecN(m.lower().array() + margin);
}

RobotModel prepared(RobotModel m, const Config& c) {
    m.set_tcp(make_iso(c.tcp_xyz, c.tcp_rpy));
    if (c.payload_mass > 0) m.set_object_payload(c.payload_mass, c.payload_com_tcp);
    return m;
}

}  // namespace

const char* to_string(ArmState s) {
    switch (s) {
        case ArmState::DISCONNECTED: return "DISCONNECTED";
        case ArmState::IDLE: return "IDLE";
        case ArmState::ENABLED: return "ENABLED";
        case ArmState::MOVING: return "MOVING";
        case ArmState::TEACH: return "TEACH";
        case ArmState::DAMPING: return "DAMPING";
        case ArmState::ERROR: return "ERROR";
    }
    return "?";
}

const char* to_string(MotionMode m) {
    switch (m) {
        case MotionMode::NONE: return "NONE";
        case MotionMode::HOLD: return "HOLD";
        case MotionMode::TRAJECTORY: return "TRAJECTORY";
        case MotionMode::JOINT_STREAM: return "JOINT_STREAM";
        case MotionMode::CART_VEL: return "CART_VEL";
        case MotionMode::STOPPING: return "STOPPING";
    }
    return "?";
}

std::string fault_string(uint32_t f) {
    if (!f) return "none";
    static const std::pair<uint32_t, const char*> k[] = {
        {FAULT_COMM, "comm"},       {FAULT_MOTOR_ERROR, "motor_error"}, {FAULT_MOTOR_MODE, "motor_mode"},
        {FAULT_TRACKING, "tracking"}, {FAULT_VELOCITY, "velocity"},     {FAULT_LIMIT, "limit"},
        {FAULT_ESTOP, "estop"},     {FAULT_TEMPERATURE, "temperature"}};
    std::string s;
    for (const auto& [b, n] : k)
        if (f & b) s += (s.empty() ? "" : "|") + std::string(n);
    return s;
}

ArmController::ArmController(Config cfg, RobotModel model, std::unique_ptr<ArmTransport> transport,
                             std::unique_ptr<GripperController> gripper)
    : cfg_(std::move(cfg)),
      model_(prepared(std::move(model), cfg_)),
      n_(model_.dof()),
      ik_(cfg_.ik, soft_limit(model_, cfg_.control.limit_margin, false), soft_limit(model_, cfg_.control.limit_margin, true)),
      lo_(soft_limit(model_, cfg_.control.limit_margin, false)),
      hi_(soft_limit(model_, cfg_.control.limit_margin, true)),
      kp_(cfg_.control.kp),
      kd_(cfg_.control.kd),
      gravity_ratio_(cfg_.control.gravity_ratio),
      inertia_ratio_(cfg_.control.inertia_ff_ratio),
      friction_ratio_(cfg_.control.friction_ff_ratio),
      hold_gravity_ratio_(cfg_.control.gravity_ratio),
      hold_tau_ff_max_(cfg_.control.tau_ff_max),
      vmax_(cfg_.limits.joint_vel),
      amax_(cfg_.limits.joint_acc),
      jmax_(cfg_.limits.joint_jerk),
      cart_{cfg_.limits.cart_lin_vel, cfg_.limits.cart_ang_vel, cfg_.limits.cart_lin_acc,
            cfg_.limits.cart_ang_acc, cfg_.limits.cart_lin_jerk, cfg_.limits.cart_ang_jerk},
      transport_(std::move(transport)),
      gripper_(std::move(gripper)) {
    const int n = n_;
    if (cfg_.dof != n)
        throw std::runtime_error("config is for " + std::to_string(cfg_.dof) + " joints but the model has " +
                                 std::to_string(n));
    const std::pair<const VecN*, const char*> vecs[] = {
        {&cfg_.control.kp, "control.kp"},          {&cfg_.control.kd, "control.kd"},
        {&cfg_.control.tau_ff_max, "control.tau_ff_max"}, {&cfg_.friction.coulomb, "friction.coulomb"},
        {&cfg_.friction.viscous, "friction.viscous"}, {&cfg_.limits.joint_vel, "limits.joint_vel"},
        {&cfg_.limits.joint_acc, "limits.joint_acc"}, {&cfg_.limits.joint_jerk, "limits.joint_jerk"},
        {&cfg_.teach.kd_min, "teach.kd_min"},      {&cfg_.teach.kd_max, "teach.kd_max"},
        {&cfg_.ik.rest_q, "ik.rest_q"}};
    for (const auto& [v, name] : vecs) model_.check_size(*v, name);
    for (VecN* v : {&q_, &dq_, &tau_, &q_ref_, &dq_ref_, &ddq_ref_, &tau_ff_, &kp_cmd_, &kd_cmd_, &grav_, &hold_q_,
                    &integ_, &stop_target_, &teach_v_, &stream_target_})
        *v = VecN::Zero(n);
    filter_.reset(q_);
    teach_kd_ = cfg_.teach.kd_max;
    publish(now_s());
}

ArmController::~ArmController() {
    disconnect();
    stop_log();
}

// ============================================================ request plumbing

ArmController::Result ArmController::call(Handler fn, double timeout_s) {
    if (!running_) return fn();  // no loop thread: nothing to race with
    auto req = std::make_shared<Request>();
    req->fn = std::move(fn);
    auto fut = req->done.get_future();
    {
        std::lock_guard<std::mutex> lk(req_mtx_);
        reqs_.push_back(req);
    }
    if (fut.wait_for(std::chrono::duration<double>(timeout_s)) != std::future_status::ready)
        return {false, "control loop did not answer (timeout)"};
    return fut.get();
}

void ArmController::process_requests() {
    std::deque<std::shared_ptr<Request>> q;
    {
        std::lock_guard<std::mutex> lk(req_mtx_);
        q.swap(reqs_);
    }
    for (auto& r : q) {
        try {
            r->result = r->fn();
        } catch (const std::exception& e) {
            r->result = {false, e.what()};
        }
        answered_.push_back(r);
    }
}

void ArmController::answer_requests() {
    for (auto& r : answered_) r->done.set_value(r->result);
    answered_.clear();
}

void ArmController::push_event(const std::string& e) {
    std::lock_guard<std::mutex> lk(event_mtx_);
    events_.push_back(e);
    while (events_.size() > 200) events_.pop_front();
}

std::vector<std::string> ArmController::pop_events() {
    std::lock_guard<std::mutex> lk(event_mtx_);
    std::vector<std::string> out(events_.begin(), events_.end());
    events_.clear();
    return out;
}

// ============================================================ lifecycle

bool ArmController::connect(std::string* err, double timeout_s) {
    if (running_) return true;
    std::string e;
    if (!transport_->open(&e)) {
        if (err) *err = "arm transport: " + e;
        return false;
    }
    if (gripper_ && gripper_->available()) {
        std::string ge;
        if (!gripper_->open(&ge)) push_event("gripper unavailable: " + ge);
    }
    state_ = ArmState::IDLE;
    motion_ = MotionMode::NONE;
    faults_ = 0;
    running_ = true;
    thread_ = std::thread([this] { loop(); });

    const double deadline = now_s() + timeout_s;
    while (now_s() < deadline) {
        const ArmSnapshot s = snapshot();
        bool all = true;
        for (int i = 0; i < n_; ++i) all = all && s.motors[i].valid;
        if (all) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const ArmSnapshot s = snapshot();
    std::string missing;
    for (int i = 0; i < n_; ++i)
        if (!s.motors[i].valid) missing += " " + jname(i);
    disconnect();
    if (err) *err = "no feedback from" + missing + " (power, cable, port " + cfg_.arm.port + "?)";
    return false;
}

void ArmController::disconnect() {
    if (running_) {
        running_ = false;
        if (thread_.joinable()) thread_.join();
    }
    if (transport_) transport_->close();
    if (gripper_) gripper_->close();
    state_ = ArmState::DISCONNECTED;
    motion_ = MotionMode::NONE;
    {
        std::lock_guard<std::mutex> lk(snap_mtx_);
        snap_.state = state_;
        snap_.motion = motion_;
    }
    // Release anyone blocked in wait_motion.
    std::lock_guard<std::mutex> lk(done_mtx_);
    if (motion_open_) {
        finished_.push_back({motion_id_, false, "disconnected"});
        motion_open_ = false;
    }
    done_cv_.notify_all();
}

bool ArmController::enable(std::string* err) {
    Result r = call([this]() -> Result {
        if (state_ == ArmState::ENABLED || state_ == ArmState::MOVING) return {};
        if (state_ != ArmState::IDLE)
            return {false, std::string("cannot enable from ") + to_string(state_) + " (use recover / reset_faults)"};
        const double now = now_s();
        std::string bad;
        for (int i = 0; i < n_; ++i) {
            const auto& f = fb_[i];
            if (!f.valid || now - f.stamp > 4 * cfg_.control.feedback_stale_s) bad += " " + jname(i) + ":no-feedback";
            else if (f.error) bad += " " + jname(i) + ":" + transport_->error_string(f.error);
        }
        if (!bad.empty()) return {false, "motors not ready:" + bad};
        const RobotModel& m = model_;
        const double marg = cfg_.control.startup_recovery_margin;
        for (int i = 0; i < n_; ++i) {
            if (q_[i] < m.lower()[i] - marg || q_[i] > m.upper()[i] + marg) {
                std::ostringstream os;
                os << jname(i) << " at " << q_[i] << " rad is outside [" << m.lower()[i] << ", " << m.upper()[i]
                   << "] by more than " << marg << " rad: move it back by hand (check calibration)";
                return {false, os.str()};
            }
        }
        q_ref_ = q_;
        dq_ref_.setZero();
        ddq_ref_.setZero();
        filter_.reset(q_ref_);
        stiff_ramp_ = 0;
        grav_ramp_ = 0;
        track_t_ = 0;
        reset_integral();
        mode_drop_t_.fill(0);
        faults_ = 0;
        fault_msg_.clear();
        motion_ = MotionMode::HOLD;
        state_ = ArmState::ENABLED;
        const VecN inside = q_.cwiseMax(lo_).cwiseMin(hi_);
        if ((inside - q_).cwiseAbs().maxCoeff() > 1e-6) {
            pending_recovery_ = plan_joint_line(q_, inside, 0.25 * vmax_, 0.25 * amax_, 0.25 * jmax_, 0, 1);
            push_event("enable: joints outside the soft limits, moving them back after the ramp");
        }
        return {};
    });
    if (!r.ok) {
        if (err) *err = r.msg;
        return false;
    }
    return wait_ready(err, "enable");
}

bool ArmController::wait_ready(std::string* err, const char* what) {
    // Block until the stiffness ramp and any automatic move back inside the limits are complete.
    const double t_req = now_s();
    const double deadline = t_req + cfg_.control.enable_ramp_s + 30.0;
    while (now_s() < deadline) {
        const ArmSnapshot s = snapshot();
        if (s.stamp <= t_req) {  // not yet published after the request
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        if (s.state == ArmState::ERROR || s.state == ArmState::DAMPING || s.state == ArmState::IDLE) {
            if (err) *err = std::string(what) + " aborted: " + s.fault_msg;
            return false;
        }
        if (s.stiffness_ramp >= 1.0 && s.state == ArmState::ENABLED && !s.recovering) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (err) *err = std::string(what) + " timed out";
    return false;
}

bool ArmController::disable(std::string* err) {
    Result r = call([this]() -> Result {
        if (motion_open_) finish_motion(false, "disabled");
        state_ = (state_ == ArmState::DISCONNECTED) ? state_ : ArmState::IDLE;
        motion_ = MotionMode::NONE;
        traj_.reset();
        pending_recovery_.reset();
        stiff_ramp_ = grav_ramp_ = 0;
        push_event("disabled: torque released (arm is limp)");
        return {};
    });
    if (!r.ok && err) *err = r.msg;
    return r.ok;
}

void ArmController::emergency_stop(bool release) {
    if (!running_) return;
    estop_ = release ? 2 : 1;
}

bool ArmController::recover(std::string* err) {
    Result r = call([this]() -> Result {
        if (state_ == ArmState::ENABLED || state_ == ArmState::MOVING) return {};
        if (state_ != ArmState::DAMPING)
            return {false, std::string("recover only works from DAMPING (state is ") + to_string(state_) + ")"};
        const double now = now_s();
        for (int i = 0; i < n_; ++i) {
            if (!fb_[i].valid || now - fb_[i].stamp > 4 * cfg_.control.feedback_stale_s)
                return {false, jname(i) + ": no fresh feedback"};
            if (fb_[i].error) return {false, jname(i) + ": " + transport_->error_string(fb_[i].error)};
        }
        const RobotModel& m = model_;
        const double marg = cfg_.control.startup_recovery_margin;
        for (int i = 0; i < n_; ++i)
            if (q_[i] < m.lower()[i] - marg || q_[i] > m.upper()[i] + marg)
                return {false, jname(i) + " is too far outside its limits to recover"};
        q_ref_ = q_;
        dq_ref_.setZero();
        ddq_ref_.setZero();
        filter_.reset(q_ref_);
        stiff_ramp_ = 0;
        grav_ramp_ = 1;
        track_t_ = 0;
        reset_integral();
        faults_ = 0;
        fault_msg_.clear();
        motion_ = MotionMode::HOLD;
        state_ = ArmState::ENABLED;
        const VecN inside = q_.cwiseMax(lo_).cwiseMin(hi_);
        if ((inside - q_).cwiseAbs().maxCoeff() > 1e-6)
            pending_recovery_ = plan_joint_line(q_, inside, 0.25 * vmax_, 0.25 * amax_, 0.25 * jmax_, 0, 1);
        push_event("recovered: holding at the current position");
        return {};
    });
    if (!r.ok) {
        if (err) *err = r.msg;
        return false;
    }
    return wait_ready(err, "recover");
}

bool ArmController::reset_faults(std::string* err) {
    Result r = call([this]() -> Result {
        transport_->clear_faults();
        if (state_ == ArmState::ERROR) {
            hold_q_ = q_;
            state_ = ArmState::DAMPING;
            mode_drop_t_.fill(0);
            motor_check_after_ = now_s() + 0.2;
            faults_ &= ~(FAULT_COMM | FAULT_MOTOR_ERROR | FAULT_MOTOR_MODE);
            push_event("faults cleared: damping hold; call recover() to resume");
        } else if (state_ == ArmState::IDLE) {
            faults_ = 0;
            fault_msg_.clear();
        }
        return {};
    });
    if (!r.ok && err) *err = r.msg;
    return r.ok;
}

// ============================================================ motion API

bool ArmController::at_rest() const {
    if (motion_ == MotionMode::HOLD || motion_ == MotionMode::NONE) return true;
    if (motion_ == MotionMode::JOINT_STREAM) return dq_ref_.cwiseAbs().maxCoeff() < 1e-4;
    return false;
}

uint64_t ArmController::start_motion(MotionMode mode, std::shared_ptr<Trajectory> traj) {
    if (motion_open_) finish_motion(false, "preempted");
    motion_id_ = next_id_++;
    motion_open_ = true;
    motion_ = mode;
    traj_ = std::move(traj);
    traj_t0_ = now_s();
    return motion_id_;
}

void ArmController::finish_motion(bool ok, const std::string& msg) {
    if (!motion_open_) return;
    motion_open_ = false;
    std::lock_guard<std::mutex> lk(done_mtx_);
    finished_.push_back({motion_id_, ok, msg});
    while (finished_.size() > 128) finished_.pop_front();
    done_cv_.notify_all();
}

bool ArmController::settle_streaming(std::string* err) {
    ArmSnapshot s = snapshot();
    const bool streaming = s.motion == MotionMode::JOINT_STREAM || s.motion == MotionMode::CART_VEL ||
                           s.motion == MotionMode::STOPPING;
    if (!streaming) return true;
    if (s.motion == MotionMode::JOINT_STREAM && s.dq_ref.cwiseAbs().maxCoeff() < 1e-4) return true;
    if (s.motion != MotionMode::STOPPING) cancel_motion();
    const double deadline = now_s() + 5.0;
    while (now_s() < deadline) {
        s = snapshot();
        if (s.motion == MotionMode::HOLD || s.motion == MotionMode::NONE) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (err) *err = "could not stop the streaming motion";
    return false;
}

uint64_t ArmController::move_joint(const VecN& q, double duration, double speed_scale, std::string* err) {
    if (q.size() != n_) {
        if (err) *err = "target needs " + std::to_string(n_) + " joint values, got " + std::to_string(q.size());
        return 0;
    }
    for (int i = 0; i < n_; ++i) {
        if (!std::isfinite(q[i]) || q[i] < lo_[i] - 1e-9 || q[i] > hi_[i] + 1e-9) {
            std::ostringstream os;
            os << jname(i) << " target " << q[i] << " outside the soft limits [" << lo_[i] << ", " << hi_[i] << "]";
            if (err) *err = os.str();
            return 0;
        }
    }
    if (!settle_streaming(err)) return 0;
    const ArmSnapshot s = snapshot();
    VecN v, a, j;
    {
        std::lock_guard<std::mutex> lk(param_mtx_);
        v = vmax_;
        a = amax_;
        j = jmax_;
    }
    return play(plan_joint_line(s.q_ref, q, v, a, j, duration, speed_scale), err);
}

uint64_t ArmController::move_pose(const Iso3& target, double duration, double speed_scale, std::string* err) {
    if (!settle_streaming(err)) return 0;
    const RobotModel m = model();
    const ArmSnapshot s = snapshot();
    const IKResult r = ik_.solve_global(m, target, s.q_ref);
    if (!r.ok) {
        if (err) *err = "EndPoseCtrl: " + r.msg;
        return 0;
    }
    return move_joint(r.q, duration, speed_scale, err);
}

uint64_t ArmController::move_line(const Iso3& target, double duration, double speed_scale, std::string* err) {
    if (!settle_streaming(err)) return 0;
    const RobotModel m = model();
    const ArmSnapshot s = snapshot();
    VecN v, a;
    CartesianLimits c;
    {
        std::lock_guard<std::mutex> lk(param_mtx_);
        v = vmax_;
        a = amax_;
        c = cart_;
    }
    const LinePlan p =
        plan_cartesian_line(m, ik_, s.q_ref, target, c, v, a, 1.0 / cfg_.control.rate_hz, duration, speed_scale);
    if (!p.ok) {
        if (err) *err = p.msg;
        return 0;
    }
    return play(p.traj, err);
}

uint64_t ArmController::play(std::shared_ptr<Trajectory> traj, std::string* err) {
    if (!traj) {
        if (err) *err = "no trajectory";
        return 0;
    }
    // Validate the whole trajectory against the soft limits before anything moves.
    const double dt = 1.0 / cfg_.control.rate_hz;
    for (double t = 0; t <= traj->duration() + dt; t += dt) {
        const VecN q = traj->sample(std::min(t, traj->duration())).q;
        for (int i = 0; i < n_; ++i)
            if (q[i] < lo_[i] - 1e-6 || q[i] > hi_[i] + 1e-6) {
                if (err) *err = "trajectory leaves the soft limit of " + jname(i);
                return 0;
            }
    }
    uint64_t id = 0;
    Result r = call([&]() -> Result {
        if (state_ != ArmState::ENABLED && state_ != ArmState::MOVING)
            return {false, std::string("arm is ") + to_string(state_) + ", not ENABLED"};
        if (pending_recovery_) return {false, "startup recovery still running"};
        if (!at_rest()) return {false, "arm is moving: wait_for_motion() or cancel_motion() first"};
        const double gap = (traj->start().q - q_ref_).cwiseAbs().maxCoeff();
        if (gap > 2e-3) return {false, "trajectory does not start at the current reference (gap " + std::to_string(gap) + " rad)"};
        id = start_motion(MotionMode::TRAJECTORY, traj);
        return {};
    });
    if (!r.ok) {
        if (err) *err = r.msg;
        return 0;
    }
    return id;
}

uint64_t ArmController::play_waypoints(const std::vector<double>& t, const std::vector<VecN>& q, double speed,
                                       std::string* err) {
    for (const auto& w : q)
        if (w.size() != n_) {
            if (err) *err = "waypoints need " + std::to_string(n_) + " joint values";
            return 0;
        }
    VecN v, a;
    {
        std::lock_guard<std::mutex> lk(param_mtx_);
        v = vmax_;
        a = amax_;
    }
    auto traj = retime_waypoints(t, q, 1.0 / cfg_.control.rate_hz, v, a, speed, 0.05, err);
    if (!traj) return 0;
    if (!settle_streaming(err)) return 0;
    const ArmSnapshot s = snapshot();
    if ((traj->start().q - s.q_ref).cwiseAbs().maxCoeff() > 2e-3) {
        const uint64_t id = move_joint(traj->start().q, 0, 0.5, err);
        if (!id) return 0;
        if (!wait_motion(id, 120)) {
            if (err) *err = "approach move to the first waypoint failed";
            return 0;
        }
    }
    return play(traj, err);
}

bool ArmController::joint_stream(const VecN& target, std::string* err) {
    if (target.size() != n_) {
        if (err) *err = "target needs " + std::to_string(n_) + " joint values";
        return false;
    }
    if (!target.allFinite()) {
        if (err) *err = "non-finite target";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(stream_mtx_);
        stream_target_ = target.cwiseMax(lo_).cwiseMin(hi_);
    }
    if (snapshot().motion == MotionMode::JOINT_STREAM) return true;
    Result r = call([this]() -> Result {
        if (state_ != ArmState::ENABLED && state_ != ArmState::MOVING)
            return {false, std::string("arm is ") + to_string(state_) + ", not ENABLED"};
        if (pending_recovery_) return {false, "startup recovery still running"};
        if (motion_ == MotionMode::JOINT_STREAM) return {};
        filter_.reset(q_ref_, dq_ref_);  // continue smoothly from whatever was running
        start_motion(MotionMode::JOINT_STREAM, nullptr);
        return {};
    });
    if (!r.ok && err) *err = r.msg;
    return r.ok;
}

bool ArmController::cartesian_velocity(const Vec6& twist_in, bool tool_frame, std::string* err) {
    if (!twist_in.allFinite()) {
        if (err) *err = "non-finite twist";
        return false;
    }
    Vec6 tw = twist_in;
    const ArmSnapshot s = snapshot();
    if (tool_frame) {
        const Mat3 r = s.tcp.linear();
        tw.head<3>() = r * twist_in.head<3>();
        tw.tail<3>() = r * twist_in.tail<3>();
    }
    {
        std::lock_guard<std::mutex> lk(stream_mtx_);
        twist_target_ = tw;
        twist_stamp_ = now_s();
    }
    if (s.motion == MotionMode::CART_VEL) return true;
    Result r = call([this]() -> Result {
        if (state_ != ArmState::ENABLED && state_ != ArmState::MOVING)
            return {false, std::string("arm is ") + to_string(state_) + ", not ENABLED"};
        if (pending_recovery_) return {false, "startup recovery still running"};
        if (motion_ == MotionMode::CART_VEL) return {};
        twist_ = model_.jacobian(q_ref_) * dq_ref_;  // continuous hand-over
        twist_idle_t_ = 0;
        start_motion(MotionMode::CART_VEL, nullptr);
        return {};
    });
    if (!r.ok && err) *err = r.msg;
    return r.ok;
}

void ArmController::cancel_motion() {
    call([this]() -> Result {
        if (motion_ == MotionMode::TRAJECTORY || motion_ == MotionMode::JOINT_STREAM || motion_ == MotionMode::CART_VEL) {
            // Brake to the nearest stopping point with the acceleration limit.
            stop_target_ = q_ref_ + dq_ref_.cwiseProduct(dq_ref_.cwiseAbs()).cwiseQuotient(2.0 * amax_);
            stop_target_ = stop_target_.cwiseMax(lo_).cwiseMin(hi_);
            filter_.reset(q_ref_, dq_ref_);
            motion_ = MotionMode::STOPPING;
            traj_.reset();
            finish_motion(false, "cancelled");
        }
        return {};
    });
}

bool ArmController::wait_motion(uint64_t id, double timeout_s) {
    if (id == 0) return false;
    std::unique_lock<std::mutex> lk(done_mtx_);
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(timeout_s));
    while (true) {
        for (auto it = finished_.rbegin(); it != finished_.rend(); ++it)
            if (it->id == id) return it->ok;
        if (!finished_.empty() && finished_.front().id > id) return false;  // too old to know
        if (!running_) return false;
        if (done_cv_.wait_until(lk, deadline) == std::cv_status::timeout) return false;
    }
}

bool ArmController::is_moving() const {
    const ArmSnapshot s = snapshot();
    return s.state == ArmState::MOVING;
}

// ============================================================ teach / recording / gripper

bool ArmController::set_teach(bool on, std::string* err) {
    Result r = call([this, on]() -> Result {
        if (on) {
            if (state_ == ArmState::TEACH) return {};
            if (state_ != ArmState::ENABLED || !at_rest() || pending_recovery_)
                return {false, std::string("teach mode needs an ENABLED arm at rest (state ") + to_string(state_) + ")"};
            if (motion_open_) finish_motion(false, "teach mode");
            teach_v_ = dq_;
            teach_kd_ = cfg_.teach.kd_max;
            motion_ = MotionMode::NONE;
            state_ = ArmState::TEACH;
            push_event("teach mode on: zero stiffness + gravity/friction compensation");
        } else {
            if (state_ != ArmState::TEACH) return {};
            q_ref_ = q_;
            dq_ref_.setZero();
            ddq_ref_.setZero();
            filter_.reset(q_ref_);
            stiff_ramp_ = 0;  // stiffness comes back smoothly; gravity stays on
            reset_integral();
            motion_ = MotionMode::HOLD;
            state_ = ArmState::ENABLED;
            push_event("teach mode off: holding the current pose");
        }
        return {};
    });
    if (!r.ok && err) *err = r.msg;
    return r.ok;
}

bool ArmController::start_recording(std::string*) {
    std::lock_guard<std::mutex> lk(rec_mtx_);
    rec_ = TeachRecording{};
    rec_.rate_hz = cfg_.teach.record_rate_hz;
    rec_t0_ = now_s();
    rec_next_ = rec_t0_;
    recording_ = true;
    return true;
}

TeachRecording ArmController::stop_recording() {
    std::lock_guard<std::mutex> lk(rec_mtx_);
    recording_ = false;
    return rec_;
}

bool ArmController::gripper_command(double width, double effort, double speed, bool grasp, std::string* err) {
    if (!gripper_ || !gripper_->available()) {
        if (err) *err = "no gripper configured";
        return false;
    }
    if (!running_) {
        if (err) *err = "not connected";
        return false;
    }
    if (!gripper_->state().online) {
        if (err) *err = "gripper offline (is dex1_1_gripper_server running on '" + cfg_.gripper.network + "'?)";
        return false;
    }
    gripper_->command(width, effort, speed, grasp);
    return true;
}

// ============================================================ parameters

void ArmController::set_joint_gains(const VecN& kp, const VecN& kd) {
    if (kp.size() != n_ || kd.size() != n_) throw std::invalid_argument("kp/kd need one value per joint");
    std::lock_guard<std::mutex> lk(param_mtx_);
    kp_ = kp.cwiseMax(0.0).cwiseMin(400.0);
    kd_ = kd.cwiseMax(0.0).cwiseMin(10.0);
}

void ArmController::set_feedforward(double g, double i, double f) {
    std::lock_guard<std::mutex> lk(param_mtx_);
    gravity_ratio_ = clamp(g, 0.0, 1.5);
    inertia_ratio_ = clamp(i, 0.0, 1.5);
    friction_ratio_ = clamp(f, 0.0, 1.5);
}

void ArmController::set_joint_limits(const VecN& v, const VecN& a, const VecN& j) {
    if (v.size() != n_ || a.size() != n_ || j.size() != n_)
        throw std::invalid_argument("joint limits need one value per joint");
    std::lock_guard<std::mutex> lk(param_mtx_);
    vmax_ = v.cwiseMax(1e-3);
    amax_ = a.cwiseMax(1e-3);
    jmax_ = j.cwiseMax(1e-3);
}

void ArmController::set_cartesian_limits(const CartesianLimits& lim) {
    std::lock_guard<std::mutex> lk(param_mtx_);
    cart_ = lim;
}

CartesianLimits ArmController::cart_limits() const {
    std::lock_guard<std::mutex> lk(param_mtx_);
    return cart_;
}

void ArmController::set_tcp(const Iso3& t) {
    call([this, t]() -> Result {
        std::lock_guard<std::mutex> lk(model_mtx_);
        model_.set_tcp(t);
        return {};
    });
}

void ArmController::set_payload(double mass, const Vec3& com) {
    call([this, mass, com]() -> Result {
        std::lock_guard<std::mutex> lk(model_mtx_);
        model_.set_object_payload(std::max(mass, 0.0), com);
        return {};
    });
}

TuningParams ArmController::tuning() const {
    std::lock_guard<std::mutex> lk(param_mtx_);
    TuningParams p;
    p.kp = kp_;
    p.kd = kd_;
    p.gravity_ratio = gravity_ratio_;
    p.inertia_ff_ratio = inertia_ratio_;
    p.friction_ff_ratio = friction_ratio_;
    p.tau_ff_max = cfg_.control.tau_ff_max;
    p.lead_limit = cfg_.control.lead_limit;
    p.ki = cfg_.control.ki;
    p.integral_limit_nm = cfg_.control.integral_limit_nm;
    p.integral_settle_s = cfg_.control.integral_settle_s;
    p.friction_coulomb = cfg_.friction.coulomb;
    p.friction_viscous = cfg_.friction.viscous;
    p.friction_v_eps = cfg_.friction.v_eps;
    p.teach_kd_min = cfg_.teach.kd_min;
    p.teach_kd_max = cfg_.teach.kd_max;
    p.teach_v_ref = cfg_.teach.v_ref;
    p.teach_kd_alpha = cfg_.teach.kd_alpha;
    p.teach_friction_comp_ratio = cfg_.teach.friction_comp_ratio;
    p.joint_vel = vmax_;
    p.joint_acc = amax_;
    p.joint_jerk = jmax_;
    return p;
}

bool ArmController::set_tuning(const TuningParams& p, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    const std::pair<const VecN*, const char*> vecs[] = {
        {&p.kp, "control.kp"}, {&p.kd, "control.kd"}, {&p.tau_ff_max, "control.tau_ff_max"},
        {&p.friction_coulomb, "friction.coulomb"}, {&p.friction_viscous, "friction.viscous"},
        {&p.teach_kd_min, "teach.kd_min"}, {&p.teach_kd_max, "teach.kd_max"}, {&p.joint_vel, "limits.joint_vel"},
        {&p.joint_acc, "limits.joint_acc"}, {&p.joint_jerk, "limits.joint_jerk"}};
    for (const auto& [v, name] : vecs) {
        if (v->size() != n_) return fail(std::string(name) + " needs " + std::to_string(n_) + " values");
        if (!v->allFinite() || (v->array() < 0).any()) return fail(std::string(name) + " must be finite and >= 0");
    }
    const std::pair<double, const char*> scalars[] = {
        {p.gravity_ratio, "control.gravity_ratio"}, {p.inertia_ff_ratio, "control.inertia_ff_ratio"},
        {p.friction_ff_ratio, "control.friction_ff_ratio"}, {p.lead_limit, "control.lead_limit"},
        {p.ki, "control.ki"}, {p.integral_limit_nm, "control.integral_limit_nm"},
        {p.integral_settle_s, "control.integral_settle_s"}, {p.friction_v_eps, "friction.v_eps"},
        {p.teach_v_ref, "teach.v_ref"}, {p.teach_kd_alpha, "teach.kd_alpha"},
        {p.teach_friction_comp_ratio, "teach.friction_comp_ratio"}};
    for (const auto& [v, name] : scalars)
        if (!std::isfinite(v) || v < 0) return fail(std::string(name) + " must be finite and >= 0");
    if (p.lead_limit <= 0) return fail("control.lead_limit must be > 0");
    if (p.friction_v_eps <= 0 || p.teach_v_ref <= 0) return fail("friction.v_eps and teach.v_ref must be > 0");
    if (p.teach_kd_alpha <= 0 || p.teach_kd_alpha > 1) return fail("teach.kd_alpha must be in (0, 1]");
    if ((p.teach_kd_max.array() < p.teach_kd_min.array()).any()) return fail("teach.kd_max must be >= teach.kd_min");
    if ((p.joint_vel.array() <= 0).any() || (p.joint_acc.array() <= 0).any() || (p.joint_jerk.array() <= 0).any())
        return fail("joint speed limits must be > 0");

    // Scalars and gains the loop copies under param_mtx_ every cycle.
    {
        std::lock_guard<std::mutex> lk(param_mtx_);
        kp_ = p.kp.cwiseMin(400.0);
        kd_ = p.kd.cwiseMin(10.0);
        gravity_ratio_ = std::min(p.gravity_ratio, 1.5);
        inertia_ratio_ = std::min(p.inertia_ff_ratio, 1.5);
        friction_ratio_ = std::min(p.friction_ff_ratio, 1.5);
        vmax_ = p.joint_vel.cwiseMax(1e-3);
        amax_ = p.joint_acc.cwiseMax(1e-3);
        jmax_ = p.joint_jerk.cwiseMax(1e-3);
    }
    // Config fields the loop reads directly: changed on the loop thread, between cycles.
    const Result r = call([this, p]() -> Result {
        std::lock_guard<std::mutex> lk(param_mtx_);
        ControlConfig& cc = cfg_.control;
        cc.tau_ff_max = p.tau_ff_max;
        cc.lead_limit = p.lead_limit;
        cc.ki = p.ki;
        cc.integral_limit_nm = p.integral_limit_nm;
        cc.integral_settle_s = p.integral_settle_s;
        cfg_.friction.coulomb = p.friction_coulomb;
        cfg_.friction.viscous = p.friction_viscous;
        cfg_.friction.v_eps = p.friction_v_eps;
        TeachConfig& tc = cfg_.teach;
        tc.kd_min = p.teach_kd_min;
        tc.kd_max = p.teach_kd_max;
        tc.v_ref = p.teach_v_ref;
        tc.kd_alpha = p.teach_kd_alpha;
        tc.friction_comp_ratio = p.teach_friction_comp_ratio;
        integ_ = integ_.cwiseMax(-cc.integral_limit_nm).cwiseMin(cc.integral_limit_nm);
        return {};
    });
    if (!r.ok) return fail(r.msg);
    return true;
}

RobotModel ArmController::model() const {
    std::lock_guard<std::mutex> lk(model_mtx_);
    return model_;
}

ArmSnapshot ArmController::snapshot() const {
    std::lock_guard<std::mutex> lk(snap_mtx_);
    return snap_;
}

// ============================================================ faults

void ArmController::soft_fault(uint32_t code, const std::string& msg) {
    faults_ |= code;
    if (state_ == ArmState::ENABLED || state_ == ArmState::MOVING || state_ == ArmState::TEACH) {
        hold_q_ = q_;
        state_ = ArmState::DAMPING;
        motion_ = MotionMode::NONE;
        traj_.reset();
        pending_recovery_.reset();
        fault_msg_ = msg;
        finish_motion(false, msg);
        push_event("SOFT FAULT -> DAMPING: " + msg);
    }
}

void ArmController::hard_fault(uint32_t code, const std::string& msg) {
    faults_ |= code;
    if (state_ == ArmState::ENABLED || state_ == ArmState::MOVING || state_ == ArmState::TEACH ||
        state_ == ArmState::DAMPING) {
        if (state_ != ArmState::DAMPING) hold_q_ = q_;
        state_ = ArmState::ERROR;
        motion_ = MotionMode::NONE;
        traj_.reset();
        pending_recovery_.reset();
        fault_msg_ = msg;
        finish_motion(false, msg);
        push_event("HARD FAULT -> ERROR: " + msg);
    }
}

// ============================================================ integral

void ArmController::reset_integral() {
    integ_.setZero();
    hold_t_ = 0;
    integ_sign_.fill(0);
    integ_frozen_.fill(false);
}

void ArmController::update_integral(double dt, const VecN& kp) {
    const ControlConfig& cc = cfg_.control;
    if (cc.ki <= 0 || stiff_ramp_ < 1.0) return;
    const bool holding = motion_ == MotionMode::HOLD || (motion_ == MotionMode::JOINT_STREAM && at_rest());
    if (!holding) {
        // Fade the integral out during motions; friction changes direction once the joint moves.
        integ_ *= std::max(0.0, 1.0 - dt / 0.2);
        hold_t_ = 0;
        integ_sign_.fill(0);
        integ_frozen_.fill(false);
        return;
    }
    hold_t_ += dt;
    if (hold_t_ < cc.integral_settle_s) return;
    for (int i = 0; i < n_; ++i) {
        if (integ_frozen_[i]) continue;
        const double e = q_ref_[i] - q_[i];
        const int s = e > 2e-5 ? 1 : (e < -2e-5 ? -1 : 0);
        if (s != 0 && integ_sign_[i] != 0 && s != integ_sign_[i]) {
            integ_frozen_[i] = true;  // slipped past the target: stop pushing until the next motion
            continue;
        }
        if (s != 0) integ_sign_[i] = s;
        integ_[i] = clamp(integ_[i] + cc.ki * kp[i] * e * dt, -cc.integral_limit_nm, cc.integral_limit_nm);
    }
}

// ============================================================ loop

void ArmController::loop() {
    sched_param sp{};
    sp.sched_priority = cfg_.control.rt_priority;
    stats_ = LoopStats{};
    stats_.realtime = cfg_.control.rt_priority > 0 && pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) == 0;
    const double period = 1.0 / cfg_.control.rate_hz;
    double next = now_s();
    double last = next;
    while (running_) {
        const double t0 = now_s();
        tick(t0, period);
        const double t1 = now_s();
        // statistics
        const double per = t0 - last;
        last = t0;
        ++stats_.ticks;
        if (stats_.ticks > 1) {
            stats_.period_mean = stats_.period_mean == 0 ? per : 0.99 * stats_.period_mean + 0.01 * per;
            stats_.period_max = std::max(stats_.period_max * 0.9999, per);
            if (per > 2.0 * period) ++stats_.overruns;
        }
        const double comp = t1 - t0;
        stats_.compute_mean = stats_.compute_mean == 0 ? comp : 0.99 * stats_.compute_mean + 0.01 * comp;
        stats_.compute_max = std::max(stats_.compute_max * 0.9999, comp);
        stats_.rate_hz = stats_.period_mean > 0 ? 1.0 / stats_.period_mean : 0;
        next += period;
        if (next < t1 - period) next = t1;  // fell far behind: resynchronise
        const timespec ts = to_ts(next);
        // now_s() uses steady_clock == CLOCK_MONOTONIC on Linux
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
        }
    }
}

void ArmController::compute_reference(double now, double dt) {
    VecN vmax, amax;
    {
        std::lock_guard<std::mutex> lk(param_mtx_);
        vmax = vmax_;
        amax = amax_;
    }
    if (motion_ == MotionMode::HOLD && pending_recovery_ && stiff_ramp_ >= 1.0) {
        auto t = pending_recovery_;
        pending_recovery_.reset();
        traj_ = t;
        traj_t0_ = now;
        motion_ = MotionMode::TRAJECTORY;  // internal motion, no id
    }
    switch (motion_) {
        case MotionMode::NONE:
        case MotionMode::HOLD:
            dq_ref_.setZero();
            ddq_ref_.setZero();
            break;
        case MotionMode::TRAJECTORY: {
            const double t = now - traj_t0_;
            if (t >= traj_->duration()) {
                q_ref_ = traj_->end().q;
                dq_ref_.setZero();
                ddq_ref_.setZero();
                traj_.reset();
                motion_ = MotionMode::HOLD;
                finish_motion(true, "done");
            } else {
                const JointRef r = traj_->sample(t);
                q_ref_ = r.q;
                dq_ref_ = r.dq;
                ddq_ref_ = r.ddq;
            }
            break;
        }
        case MotionMode::JOINT_STREAM: {
            VecN target;
            {
                std::lock_guard<std::mutex> lk(stream_mtx_);
                target = stream_target_;
            }
            const JointRef r = filter_.step(target, dt, vmax, amax);
            q_ref_ = r.q;
            dq_ref_ = r.dq;
            ddq_ref_ = r.ddq;
            break;
        }
        case MotionMode::STOPPING: {
            const JointRef r = filter_.step(stop_target_, dt, vmax, amax);
            q_ref_ = r.q;
            dq_ref_ = r.dq;
            ddq_ref_ = r.ddq;
            if (filter_.settled(stop_target_, 1e-5)) {
                dq_ref_.setZero();
                ddq_ref_.setZero();
                motion_ = MotionMode::HOLD;
            }
            break;
        }
        case MotionMode::CART_VEL: {
            const CartesianLimits c = cart_limits();
            Vec6 target;
            double stamp;
            {
                std::lock_guard<std::mutex> lk(stream_mtx_);
                target = twist_target_;
                stamp = twist_stamp_;
            }
            if (now - stamp > cfg_.limits.cart_vel_timeout) target.setZero();
            // Magnitude limits, then acceleration-limited ramp of the commanded twist.
            if (target.head<3>().norm() > c.lin_vel) target.head<3>() *= c.lin_vel / target.head<3>().norm();
            if (target.tail<3>().norm() > c.ang_vel) target.tail<3>() *= c.ang_vel / target.tail<3>().norm();
            Vec3 dv = target.head<3>() - twist_.head<3>(), dw = target.tail<3>() - twist_.tail<3>();
            if (dv.norm() > c.lin_acc * dt) dv *= c.lin_acc * dt / dv.norm();
            if (dw.norm() > c.ang_acc * dt) dw *= c.ang_acc * dt / dw.norm();
            twist_.head<3>() += dv;
            twist_.tail<3>() += dw;
            VecN dq = ik_.velocity(model_, q_ref_, twist_, dt, cfg_.ik.nullspace_gain);
            const double sv = dq.cwiseAbs().cwiseQuotient(vmax).maxCoeff();
            if (sv > 1.0) dq /= sv;
            const VecN ddq = (dq - dq_ref_) / dt;
            const double sa = ddq.cwiseAbs().cwiseQuotient(amax).maxCoeff();
            if (sa > 1.0) dq = dq_ref_ + (dq - dq_ref_) / sa;
            ddq_ref_ = (dq - dq_ref_) / dt;
            dq_ref_ = dq;
            q_ref_ = (q_ref_ + dq * dt).cwiseMax(lo_).cwiseMin(hi_);
            if (target.isZero() && twist_.norm() < 1e-9 && dq.cwiseAbs().maxCoeff() < 1e-6) {
                twist_idle_t_ += dt;
                if (twist_idle_t_ > 0.5) {
                    dq_ref_.setZero();
                    ddq_ref_.setZero();
                    motion_ = MotionMode::HOLD;
                    finish_motion(true, "velocity command ended");
                }
            } else {
                twist_idle_t_ = 0;
            }
            break;
        }
    }
    state_ = at_rest() ? ArmState::ENABLED : ArmState::MOVING;
}

void ArmController::tick(double now, double dt) {
    fb_ = transport_->feedback();
    bool all_valid = true;
    double age_max = 0;
    for (int i = 0; i < n_; ++i) {
        const auto& f = fb_[i];
        if (!f.valid) {
            all_valid = false;
            continue;
        }
        age_max = std::max(age_max, now - f.stamp);
        q_[i] = f.q;
        dq_[i] = f.dq;
        tau_[i] = f.tau;
    }
    stats_.feedback_age_max = age_max;

    process_requests();

    if (const int e = estop_.exchange(0)) {
        if (e == 2) {
            if (motion_open_) finish_motion(false, "emergency stop (release)");
            state_ = ArmState::IDLE;
            motion_ = MotionMode::NONE;
            traj_.reset();
            pending_recovery_.reset();
            push_event("EMERGENCY STOP: torque released");
        } else {
            soft_fault(FAULT_ESTOP, "emergency stop");
        }
    }

    VecN kp, kd;
    double g_ratio, i_ratio, f_ratio;
    {
        std::lock_guard<std::mutex> lk(param_mtx_);
        kp = kp_;
        kd = kd_;
        g_ratio = gravity_ratio_;
        i_ratio = inertia_ratio_;
        f_ratio = friction_ratio_;
    }
    const ControlConfig& cc = cfg_.control;

    // ---- health monitoring while torque is on
    const bool active = state_ == ArmState::ENABLED || state_ == ArmState::MOVING || state_ == ArmState::TEACH ||
                        state_ == ArmState::DAMPING;
    if (active) {
        if (!all_valid || age_max > cc.feedback_fault_s) {
            std::ostringstream os;
            os << "feedback lost (oldest " << age_max * 1000 << " ms)";
            hard_fault(FAULT_COMM, os.str());
        } else if (now >= motor_check_after_) {
            for (int i = 0; i < n_; ++i) {
                if (fb_[i].error) {
                    hard_fault(FAULT_MOTOR_ERROR, jname(i) + " motor error: " + transport_->error_string(fb_[i].error));
                    break;
                }
                mode_drop_t_[i] = fb_[i].mode == 0 ? mode_drop_t_[i] + dt : 0.0;
                if (mode_drop_t_[i] > 0.1) {
                    hard_fault(FAULT_MOTOR_MODE, jname(i) + " left FOC mode");
                    break;
                }
                if (cc.temp_fault_c > 0 && fb_[i].temp_winding >= cc.temp_fault_c) {
                    soft_fault(FAULT_TEMPERATURE, jname(i) + " winding temperature " + std::to_string(fb_[i].temp_winding) + " C");
                    break;
                }
            }
        }
    }

    // ---- references and monitors
    if (state_ == ArmState::ENABLED || state_ == ArmState::MOVING) {
        stiff_ramp_ = std::min(1.0, stiff_ramp_ + (cc.enable_ramp_s > 0 ? dt / cc.enable_ramp_s : 1.0));
        grav_ramp_ = std::min(1.0, grav_ramp_ + (cc.gravity_ramp_s > 0 ? dt / cc.gravity_ramp_s : 1.0));
        compute_reference(now, dt);
        if (stiff_ramp_ >= 1.0) {
            const VecN err = q_ref_ - q_;
            int worst;
            const double e = err.cwiseAbs().maxCoeff(&worst);
            track_t_ = e > cc.tracking_fault ? track_t_ + dt : 0.0;
            if (track_t_ > cc.tracking_fault_time) {
                std::ostringstream os;
                os << jname(worst) << " tracking error " << e << " rad (limit " << cc.tracking_fault << ")";
                soft_fault(FAULT_TRACKING, os.str());
            }
        }
        if (state_ == ArmState::ENABLED || state_ == ArmState::MOVING) {
            int worst;
            const double v = dq_.cwiseAbs().maxCoeff(&worst);
            if (v > cc.velocity_fault) soft_fault(FAULT_VELOCITY, jname(worst) + " overspeed " + std::to_string(v) + " rad/s");
        }
        if (state_ == ArmState::ENABLED || state_ == ArmState::MOVING) {
            const double marg = cc.startup_recovery_margin + 0.05;
            for (int i = 0; i < n_; ++i)
                if (q_[i] < model_.lower()[i] - marg || q_[i] > model_.upper()[i] + marg) {
                    soft_fault(FAULT_LIMIT, jname(i) + " beyond its joint limit");
                    break;
                }
        }
    }

    // ---- commands for the current state
    JointCommands cmds{};
    const VecN lead = VecN::Constant(n_, cc.lead_limit);
    switch (state_) {
        case ArmState::DISCONNECTED:
        case ArmState::IDLE:
            // Zero-torque FOC: keeps the feedback flowing without applying torque.
            q_ref_ = q_;
            dq_ref_.setZero();
            ddq_ref_.setZero();
            tau_ff_.setZero();
            kp_cmd_.setZero();
            kd_cmd_.setZero();
            grav_ = model_.gravity_torque(q_);
            for (auto& c : cmds) c = JointCommand{1, 0, 0, 0, 0, 0};
            break;
        case ArmState::ENABLED:
        case ArmState::MOVING: {
            grav_ = model_.gravity_torque(q_ref_);
            VecN ff = g_ratio * grav_ramp_ * grav_;
            if (i_ratio > 0) ff += i_ratio * model_.rnea(q_ref_, dq_ref_, ddq_ref_, false);
            if (f_ratio > 0) ff += f_ratio * cfg_.friction.torque(dq_ref_, 1.0, 0.0);
            update_integral(dt, kp);
            ff += integ_;
            tau_ff_ = ff.cwiseMax(-cc.tau_ff_max).cwiseMin(cc.tau_ff_max);
            const double s = smoothstep(stiff_ramp_);
            kp_cmd_ = s * kp;
            kd_cmd_ = kd;
            const VecN qc = q_ + (q_ref_ - q_).cwiseMax(-lead).cwiseMin(lead);
            for (int i = 0; i < n_; ++i) cmds[i] = {1, qc[i], dq_ref_[i], tau_ff_[i], kp_cmd_[i], kd_cmd_[i]};
            break;
        }
        case ArmState::TEACH: {
            const TeachConfig& tc = cfg_.teach;
            teach_v_ = 0.3 * dq_ + 0.7 * teach_v_;
            grav_ = model_.gravity_torque(q_);
            VecN ff = g_ratio * grav_;
            for (int i = 0; i < n_; ++i) {
                const double v = teach_v_[i];
                double kd_raw = tc.kd_min[i] + (tc.kd_max[i] - tc.kd_min[i]) / (1.0 + (v / tc.v_ref) * (v / tc.v_ref));
                if (std::abs(v) > tc.v_safe) kd_raw = std::max(kd_raw, tc.kd_safe);  // runaway guard
                teach_kd_[i] = tc.kd_alpha * kd_raw + (1 - tc.kd_alpha) * teach_kd_[i];
                ff[i] += tc.friction_comp_ratio * cfg_.friction.coulomb[i] * std::tanh(v / cfg_.friction.v_eps);
                double qc = q_[i], k = 0.0;
                if (q_[i] > hi_[i] - tc.wall_margin) {
                    qc = hi_[i] - tc.wall_margin;
                    k = tc.wall_kp;
                } else if (q_[i] < lo_[i] + tc.wall_margin) {
                    qc = lo_[i] + tc.wall_margin;
                    k = tc.wall_kp;
                }
                qc = q_[i] + clamp(qc - q_[i], -cc.lead_limit, cc.lead_limit);
                kp_cmd_[i] = k;
                kd_cmd_[i] = teach_kd_[i];
                q_ref_[i] = qc;
                cmds[i] = {1, qc, 0, 0, k, teach_kd_[i]};
            }
            tau_ff_ = ff.cwiseMax(-cc.tau_ff_max).cwiseMin(cc.tau_ff_max);
            for (int i = 0; i < n_; ++i) cmds[i].tau = tau_ff_[i];
            dq_ref_.setZero();
            ddq_ref_.setZero();
            break;
        }
        case ArmState::DAMPING:
        case ArmState::ERROR: {
            grav_ = model_.gravity_torque(q_);
            tau_ff_ = (hold_gravity_ratio_ * grav_).cwiseMax(-hold_tau_ff_max_).cwiseMin(hold_tau_ff_max_);
            // Soft hold that never springs back: if something pushes the arm away (collision, hand), the hold
            // point is dragged along so the restoring torque stays below fault_kp * fault_lead.
            const VecN fl = VecN::Constant(n_, cc.fault_lead);
            hold_q_ = q_ + (hold_q_ - q_).cwiseMax(-fl).cwiseMin(fl);
            const VecN qc = hold_q_;
            kp_cmd_.setConstant(cc.fault_kp);
            kd_cmd_.setConstant(cc.fault_kd);
            q_ref_ = hold_q_;
            dq_ref_.setZero();
            ddq_ref_.setZero();
            for (int i = 0; i < n_; ++i) cmds[i] = {1, qc[i], 0, tau_ff_[i], cc.fault_kp, cc.fault_kd};
            break;
        }
    }
    transport_->send(cmds);
    if (gripper_ && gripper_->available()) gripper_->step(now, dt);

    {
        std::lock_guard<std::mutex> lk(rec_mtx_);
        if (recording_ && now >= rec_next_) {
            rec_.t.push_back(now - rec_t0_);
            rec_.q.push_back(q_);
            rec_.gripper_width.push_back(gripper_ && gripper_->available() && gripper_->state().online
                                             ? gripper_->state().width
                                             : -1.0);
            rec_next_ += 1.0 / rec_.rate_hz;
            if (rec_next_ < now) rec_next_ = now;
        }
    }
    publish(now);
    answer_requests();

    if (logging_) {
        char buf[64];
        std::string row;
        row.reserve(1200);
        std::snprintf(buf, sizeof buf, "%.6f,%d,%d", now, static_cast<int>(state_), static_cast<int>(motion_));
        row += buf;
        auto add = [&](const VecN& v) {
            for (int i = 0; i < n_; ++i) {
                std::snprintf(buf, sizeof buf, ",%.6g", v[i]);
                row += buf;
            }
        };
        add(q_);
        add(dq_);
        add(tau_);
        add(q_ref_);
        add(dq_ref_);
        add(tau_ff_);
        add(kp_cmd_);
        std::snprintf(buf, sizeof buf, ",%.6g\n", gripper_ ? gripper_->state().width : -1.0);
        row += buf;
        std::lock_guard<std::mutex> lk(log_mtx_);
        log_rows_.push_back(std::move(row));
        log_cv_.notify_one();
    }
}

void ArmController::publish(double now) {
    ArmSnapshot s;
    s.state = state_;
    s.motion = motion_;
    s.faults = faults_;
    s.fault_msg = fault_msg_;
    s.stamp = now;
    s.q = q_;
    s.dq = dq_;
    s.tau = tau_;
    s.q_ref = q_ref_;
    s.dq_ref = dq_ref_;
    s.ddq_ref = ddq_ref_;
    s.tau_ff = tau_ff_;
    s.kp = kp_cmd_;
    s.kd = kd_cmd_;
    s.gravity = grav_;
    s.tcp = model_.fk(q_);
    s.motors = fb_;
    if (gripper_ && gripper_->available()) s.gripper = gripper_->state();
    s.loop = stats_;
    if (transport_) s.bus = transport_->stats();
    s.stiffness_ramp = stiff_ramp_;
    s.recovering = pending_recovery_ != nullptr || (motion_ == MotionMode::TRAJECTORY && !motion_open_);
    s.motion_id = motion_id_;
    {
        std::lock_guard<std::mutex> lk(done_mtx_);
        if (!finished_.empty()) {
            s.finished_id = finished_.back().id;
            s.finished_ok = finished_.back().ok;
            s.finished_msg = finished_.back().msg;
        }
    }
    {
        std::lock_guard<std::mutex> lk(rec_mtx_);
        s.recording = recording_;
        s.recorded = rec_.t.size();
    }
    std::lock_guard<std::mutex> lk(snap_mtx_);
    snap_ = std::move(s);
}

// ============================================================ logging

bool ArmController::start_log(const std::string& path, std::string* err) {
    stop_log();
    auto f = std::make_shared<std::ofstream>(path);
    if (!*f) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    *f << "t,state,motion";
    for (const char* k : {"q", "dq", "tau", "q_ref", "dq_ref", "tau_ff", "kp"})
        for (int i = 1; i <= n_; ++i) *f << "," << k << i;
    *f << ",gripper_width\n";
    logging_ = true;
    log_thread_ = std::thread([this, f] {
        while (true) {
            std::vector<std::string> rows;
            {
                std::unique_lock<std::mutex> lk(log_mtx_);
                log_cv_.wait_for(lk, std::chrono::milliseconds(100));
                rows.swap(log_rows_);
                if (!logging_ && rows.empty()) break;
            }
            for (const auto& r : rows) *f << r;
            f->flush();
        }
    });
    return true;
}

void ArmController::stop_log() {
    if (!log_thread_.joinable()) return;
    logging_ = false;
    log_cv_.notify_all();
    log_thread_.join();
}

}  // namespace robotune
