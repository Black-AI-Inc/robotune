// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
#pragma once
// ArmController: the resident real-time loop and state machine of the SDK.
//
//   DISCONNECTED --connect--> IDLE --enable--> ENABLED <--> MOVING
//                               ^                 |  ^
//                            disable        teach |  | teach off
//                               |                 v  |
//                               +------------- TEACH
//   soft fault (tracking, velocity, limit, e-stop)  -> DAMPING --recover--> ENABLED
//   hard fault (comm lost, motor error/mode drop)   -> ERROR   --reset_faults--> DAMPING
//
// Every state change happens on the loop thread; the public API posts requests and waits for them.
// DAMPING/ERROR hold the arm softly (fault_kp/fault_kd + gravity) instead of releasing torque.

#include "robotune/config.h"
#include "robotune/gripper.h"
#include "robotune/ik.h"
#include "robotune/model.h"
#include "robotune/trajectory.h"
#include "robotune/transport.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace robotune {

enum class ArmState : int { DISCONNECTED = 0, IDLE, ENABLED, MOVING, TEACH, DAMPING, ERROR };
enum class MotionMode : int { NONE = 0, HOLD, TRAJECTORY, JOINT_STREAM, CART_VEL, STOPPING };
const char* to_string(ArmState s);
const char* to_string(MotionMode m);

enum Fault : uint32_t {
    FAULT_NONE = 0,
    FAULT_COMM = 1u << 0,
    FAULT_MOTOR_ERROR = 1u << 1,
    FAULT_MOTOR_MODE = 1u << 2,
    FAULT_TRACKING = 1u << 3,
    FAULT_VELOCITY = 1u << 4,
    FAULT_LIMIT = 1u << 5,
    FAULT_ESTOP = 1u << 6,
    FAULT_TEMPERATURE = 1u << 7,
};
std::string fault_string(uint32_t faults);

struct LoopStats {
    double rate_hz = 0, period_mean = 0, period_max = 0, compute_mean = 0, compute_max = 0;
    uint64_t ticks = 0, overruns = 0;
    bool realtime = false;
    double feedback_age_max = 0;
};

struct ArmSnapshot {
    ArmState state = ArmState::DISCONNECTED;
    MotionMode motion = MotionMode::NONE;
    uint32_t faults = 0;
    std::string fault_msg;
    double stamp = 0;
    VecN q, dq, tau;  // measured, URDF frame
    VecN q_ref, dq_ref, ddq_ref;
    VecN tau_ff, kp, kd;
    VecN gravity;
    Iso3 tcp = Iso3::Identity();  // FK of the measured joints
    JointFeedbacks motors{};
    GripperState gripper;
    LoopStats loop;
    TransportStats bus;
    double stiffness_ramp = 0;  // 0..1
    bool recovering = false;    // automatic move back inside the soft limits in progress
    uint64_t motion_id = 0, finished_id = 0;
    bool finished_ok = true;
    std::string finished_msg;
    bool recording = false;
    size_t recorded = 0;
};

struct TeachRecording {
    double rate_hz = 100;
    std::vector<double> t;
    std::vector<VecN> q;
    std::vector<double> gripper_width;  // -1 when no gripper
};

/** The parameters that may change while the control loop runs: the surface that parameter search and
 *  AI agents tune. Per-joint vectors have one entry per arm joint. Field meanings follow Config. */
struct TuningParams {
    VecN kp, kd;                                       // control.kp / control.kd
    double gravity_ratio = 1.0, inertia_ff_ratio = 1.0, friction_ff_ratio = 0.5;
    VecN tau_ff_max;                                   // control.tau_ff_max
    double lead_limit = 0.1;                           // control.lead_limit (rad)
    double ki = 1.5, integral_limit_nm = 3.0, integral_settle_s = 0.3;
    VecN friction_coulomb, friction_viscous;           // friction.coulomb / friction.viscous
    double friction_v_eps = 0.05;
    VecN teach_kd_min, teach_kd_max;                   // teach.kd_min / teach.kd_max
    double teach_v_ref = 0.5, teach_kd_alpha = 0.2, teach_friction_comp_ratio = 0.6;
    VecN joint_vel, joint_acc, joint_jerk;             // limits.joint_*
};

class ArmController {
public:
    ArmController(Config cfg, RobotModel model, std::unique_ptr<ArmTransport> transport,
                  std::unique_ptr<GripperController> gripper);
    ~ArmController();
    ArmController(const ArmController&) = delete;
    ArmController& operator=(const ArmController&) = delete;

    // --- lifecycle ---
    bool connect(std::string* err, double feedback_timeout_s = 1.5);
    void disconnect();
    bool enable(std::string* err);
    bool disable(std::string* err);
    void emergency_stop(bool release);
    bool recover(std::string* err);
    bool reset_faults(std::string* err);

    // --- motion (return a motion id > 0, or 0 with *err set) ---
    uint64_t move_joint(const VecN& q, double duration, double speed_scale, std::string* err);
    uint64_t move_pose(const Iso3& target, double duration, double speed_scale, std::string* err);
    uint64_t move_line(const Iso3& target, double duration, double speed_scale, std::string* err);
    /** Run a trajectory that starts at the current reference (e.g. a re-timed recording). */
    uint64_t play(std::shared_ptr<Trajectory> traj, std::string* err);
    /** Re-time recorded waypoints and play them; moves to the first point first if needed. */
    uint64_t play_waypoints(const std::vector<double>& t, const std::vector<VecN>& q, double speed, std::string* err);
    /** Streaming joint target, smoothed by the online velocity/acceleration limiter. */
    bool joint_stream(const VecN& target, std::string* err);
    /** Streaming TCP twist [v; w]; stops by itself after limits.cart_vel_timeout without a new command. */
    bool cartesian_velocity(const Vec6& twist, bool tool_frame, std::string* err);
    void cancel_motion();
    /** true if the motion finished successfully; false on timeout, fault or preemption. */
    bool wait_motion(uint64_t id, double timeout_s);
    bool is_moving() const;

    // --- teach / recording ---
    bool set_teach(bool on, std::string* err);
    bool start_recording(std::string* err);
    TeachRecording stop_recording();

    // --- gripper (the joint after the arm joints) ---
    bool gripper_command(double width, double effort, double speed, bool grasp, std::string* err);

    // --- parameters ---
    void set_joint_gains(const VecN& kp, const VecN& kd);
    void set_feedforward(double gravity_ratio, double inertia_ratio, double friction_ratio);
    void set_joint_limits(const VecN& vel, const VecN& acc, const VecN& jerk);
    void set_cartesian_limits(const CartesianLimits& lim);
    void set_tcp(const Iso3& flange_to_tcp);
    void set_payload(double mass, const Vec3& com_in_tcp);
    /** Everything in TuningParams, read consistently. */
    TuningParams tuning() const;
    /** Replace the tuning surface while the loop runs (validated; nothing changes on error). Takes effect at the
     *  next control cycle. */
    bool set_tuning(const TuningParams& p, std::string* err);

    // --- state ---
    ArmSnapshot snapshot() const;
    RobotModel model() const;
    const Config& config() const { return cfg_; }
    int dof() const { return n_; }
    VecN soft_lower() const { return lo_; }
    VecN soft_upper() const { return hi_; }
    ArmTransport* transport() { return transport_.get(); }
    GripperController* gripper() { return gripper_.get(); }

    bool start_log(const std::string& path, std::string* err);
    void stop_log();
    /** Warnings and fault messages since the last call. */
    std::vector<std::string> pop_events();

private:
    struct Result {
        bool ok = true;
        std::string msg;
    };
    using Handler = std::function<Result()>;
    struct Request {
        Handler fn;
        std::promise<Result> done;
        Result result;
    };

    Result call(Handler fn, double timeout_s = 2.0);
    bool wait_ready(std::string* err, const char* what);
    /** Brake an active stream (JointCtrl / velocity) so a point-to-point motion can start from rest. */
    bool settle_streaming(std::string* err);
    void loop();
    void tick(double now, double dt);
    void process_requests();
    /** Hand the results of this cycle's requests back to their callers. Called after publish(), so a caller
     *  that returns from call() already sees the request's effect in snapshot() (arm_state, ...). */
    void answer_requests();
    void compute_reference(double now, double dt);
    void soft_fault(uint32_t code, const std::string& msg);
    void hard_fault(uint32_t code, const std::string& msg);
    void finish_motion(bool ok, const std::string& msg);
    uint64_t start_motion(MotionMode mode, std::shared_ptr<Trajectory> traj);
    bool at_rest() const;
    void publish(double now);
    CartesianLimits cart_limits() const;

    // configuration (loop-owned copies; changed through requests)
    Config cfg_;
    RobotModel model_;
    int n_;                         // number of joints
    mutable std::mutex model_mtx_;  // guards model_ for readers outside the loop
    IKSolver ik_;
    VecN lo_, hi_;  // soft limits (URDF minus margin)
    VecN kp_, kd_;
    double gravity_ratio_, inertia_ratio_, friction_ratio_;
    // The fault hold (DAMPING / ERROR) uses the configured gravity feed-forward, never the tuned one: a bad tuning
    // value (gravity_ratio 0, a tiny tau_ff_max) must not also disable the hold that catches its fault.
    double hold_gravity_ratio_;
    VecN hold_tau_ff_max_;
    VecN vmax_, amax_, jmax_;
    CartesianLimits cart_;

    std::unique_ptr<ArmTransport> transport_;
    std::unique_ptr<GripperController> gripper_;

    // loop thread
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::mutex req_mtx_;
    std::deque<std::shared_ptr<Request>> reqs_;
    std::vector<std::shared_ptr<Request>> answered_;  // control thread only: handled, waiting for publish()
    std::atomic<int> estop_{0};  // 1 damping, 2 release

    // loop state
    ArmState state_ = ArmState::DISCONNECTED;
    MotionMode motion_ = MotionMode::NONE;
    uint32_t faults_ = 0;
    std::string fault_msg_;
    JointFeedbacks fb_{};
    VecN q_, dq_, tau_;
    VecN q_ref_, dq_ref_, ddq_ref_;
    VecN tau_ff_, kp_cmd_, kd_cmd_, grav_;
    VecN hold_q_;  // latched position for DAMPING/ERROR
    double stiff_ramp_ = 0, grav_ramp_ = 0;
    // hold integrator: removes the stiction band at rest, frozen per joint after a sign change (stick-slip)
    VecN integ_;
    double hold_t_ = 0;
    JointArray<int> integ_sign_{};
    JointArray<bool> integ_frozen_{};
    void reset_integral();
    void update_integral(double dt, const VecN& kp);
    double track_t_ = 0;
    JointArray<double> mode_drop_t_{};
    double motor_check_after_ = 0;  // grace period after reset_faults (stale error flags in flight)
    std::shared_ptr<Trajectory> traj_;
    double traj_t0_ = 0;
    std::shared_ptr<Trajectory> pending_recovery_;  // automatic move back inside the soft limits
    OnlineJointFilter filter_;
    VecN stop_target_;
    VecN teach_v_, teach_kd_;
    Vec6 twist_ = Vec6::Zero();
    double twist_idle_t_ = 0;

    // streaming inputs (written by the API, read by the loop)
    mutable std::mutex stream_mtx_;
    VecN stream_target_;
    Vec6 twist_target_ = Vec6::Zero();
    double twist_stamp_ = 0;

    // motion bookkeeping
    struct Finished {
        uint64_t id;
        bool ok;
        std::string msg;
    };
    std::atomic<uint64_t> next_id_{1};
    uint64_t motion_id_ = 0;
    bool motion_open_ = false;  // motion_id_ has not been finished yet
    mutable std::mutex done_mtx_;
    std::condition_variable done_cv_;
    std::deque<Finished> finished_;

    // parameters shared with API threads
    mutable std::mutex param_mtx_;

    // events for the user (warnings, faults)
    mutable std::mutex event_mtx_;
    std::deque<std::string> events_;
    void push_event(const std::string& e);

    // recording
    std::mutex rec_mtx_;
    bool recording_ = false;
    TeachRecording rec_;
    double rec_t0_ = 0, rec_next_ = 0;

    // snapshot
    mutable std::mutex snap_mtx_;
    ArmSnapshot snap_;
    LoopStats stats_;

    // logging
    std::mutex log_mtx_;
    std::condition_variable log_cv_;
    std::vector<std::string> log_rows_;
    std::thread log_thread_;
    std::atomic<bool> logging_{false};
};

}  // namespace robotune
