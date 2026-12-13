// Copyright (c) 2026 Black AI Inc.
// SPDX-License-Identifier: MIT
// DEX1-1 backend: talks to Unitree's dex1_1_gripper_server (serial <-> DDS bridge, run with sudo).
#include "robotune/gripper.h"

#include <unitree/idl/go2/MotorCmds_.hpp>
#include <unitree/idl/go2/MotorStates_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include <mutex>

namespace robotune {
namespace {

using CmdMsg = unitree_go::msg::dds_::MotorCmds_;
using StateMsg = unitree_go::msg::dds_::MotorStates_;

std::mutex g_factory_mtx;
std::string g_factory_iface;
bool g_factory_init = false;

class Dex1DdsBackend : public GripperBackend {
public:
    explicit Dex1DdsBackend(const GripperConfig& cfg) : cfg_(cfg) {}
    ~Dex1DdsBackend() override { close(); }

    std::string name() const override { return "dex1_dds:" + cfg_.side + "@" + cfg_.network; }

    bool open(std::string* err) override {
        try {
            {
                std::lock_guard<std::mutex> lk(g_factory_mtx);
                if (!g_factory_init) {
                    unitree::robot::ChannelFactory::Instance()->Init(0, cfg_.network);
                    g_factory_init = true;
                    g_factory_iface = cfg_.network;
                } else if (g_factory_iface != cfg_.network) {
                    if (err) *err = "DDS already initialised on interface " + g_factory_iface;
                    return false;
                }
            }
            const std::string base = "rt/dex1/" + cfg_.side;
            pub_ = std::make_shared<unitree::robot::ChannelPublisher<CmdMsg>>(base + "/cmd");
            pub_->InitChannel();
            sub_ = std::make_shared<unitree::robot::ChannelSubscriber<StateMsg>>(base + "/state");
            sub_->InitChannel([this](const void* m) { on_state(*static_cast<const StateMsg*>(m)); }, 1);
            msg_.cmds().resize(1);
            return true;
        } catch (const std::exception& e) {
            if (err) *err = std::string("DEX1 DDS init failed: ") + e.what();
            return false;
        }
    }

    void close() override {
        if (sub_) sub_->CloseChannel();
        sub_.reset();
        if (pub_) pub_->CloseChannel();
        pub_.reset();
    }

    void command(double q, double dq, double tau, double kp, double kd) override {
        if (!pub_) return;
        auto& c = msg_.cmds()[0];
        c.mode(1);
        c.q(static_cast<float>(q));
        c.dq(static_cast<float>(dq));
        c.tau(static_cast<float>(tau));
        c.kp(static_cast<float>(kp));
        c.kd(static_cast<float>(kd));
        pub_->Write(msg_);
    }

    GripperRaw state() const override {
        std::lock_guard<std::mutex> lk(mtx_);
        return raw_;
    }

private:
    void on_state(const StateMsg& m) {
        if (m.states().empty()) return;
        const auto& s = m.states()[0];
        std::lock_guard<std::mutex> lk(mtx_);
        raw_ = {true, now_s(), s.q(), s.dq(), s.tau_est()};
    }

    GripperConfig cfg_;
    std::shared_ptr<unitree::robot::ChannelPublisher<CmdMsg>> pub_;
    std::shared_ptr<unitree::robot::ChannelSubscriber<StateMsg>> sub_;
    CmdMsg msg_;
    mutable std::mutex mtx_;
    GripperRaw raw_;
};

}  // namespace

std::unique_ptr<GripperBackend> make_dex1_dds_backend(const GripperConfig& cfg, std::string*) {
    return std::make_unique<Dex1DdsBackend>(cfg);
}

}  // namespace robotune
