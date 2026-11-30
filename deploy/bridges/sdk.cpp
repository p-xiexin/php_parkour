// SDK transport endpoints: simulator producer and strictly passive subscriber.
// Use the official C++ SDK and generated IDL, not a parallel message format.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <booster/robot/channel/channel_publisher.hpp>
#include <booster/robot/channel/channel_subscriber.hpp>
#include <booster/robot/b1/b1_api_const.hpp>
#include <booster/idl/b1/LowCmd.h>
#include <booster/idl/b1/LowState.h>
#include <array>
#include <chrono>
#include <mutex>
#include <vector>

namespace py = pybind11;
using namespace booster::robot;
using namespace booster_interface::msg;

class SimBridge {
    std::mutex mutex_;
    std::vector<std::array<double, 5>> command_;
    uint64_t received_ = 0;
    ChannelPublisher<LowState> publisher_{"rt/low_state"};
    ChannelSubscriber<LowCmd> subscriber_;
public:
    SimBridge() : subscriber_(b1::kTopicJointCtrl, [this](const void* raw) {
        const auto& msg = *static_cast<const LowCmd*>(raw);
        std::lock_guard<std::mutex> lock(mutex_);
        command_.clear();
        for (const auto& m : msg.motor_cmd())
            command_.push_back({m.q(), m.dq(), m.tau(), m.kp(), m.kd()});
        ++received_;
    }) {
        // Simulation-only: never discover an external robot interface.
        ChannelFactory::Instance()->Init(73, "127.0.0.1");
        publisher_.InitChannel();
        subscriber_.InitChannel();
    }
    auto command() {
        std::lock_guard<std::mutex> lock(mutex_);
        return std::make_pair(received_, command_);
    }
    bool publish(const std::vector<std::array<double, 3>>& joints,
                 const std::array<double, 3>& rpy,
                 const std::array<double, 3>& gyro,
                 const std::array<double, 3>& acc) {
        LowState state;
        state.motor_state_serial().resize(joints.size());
        for (size_t i = 0; i < joints.size(); ++i) {
            auto& m = state.motor_state_serial()[i];
            m.q(joints[i][0]); m.dq(joints[i][1]); m.tau_est(joints[i][2]);
        }
        for (size_t i = 0; i < 3; ++i) {
            state.imu_state().rpy()[i] = rpy[i];
            state.imu_state().gyro()[i] = gyro[i];
            state.imu_state().acc()[i] = acc[i];
        }
        return publisher_.Write(&state);
    }
};

class StateSubscriber {
    using Clock = std::chrono::steady_clock;
    std::mutex mutex_;
    uint64_t state_count_ = 0, command_count_ = 0;
    Clock::time_point state_at_, command_at_;
    std::vector<std::array<double, 3>> joints_;
    std::vector<std::array<double, 5>> command_;
    std::array<double, 3> rpy_{}, gyro_{}, acc_{};
    int command_type_ = -1;
    ChannelSubscriber<LowState> states_;
    ChannelSubscriber<LowCmd> commands_;
public:
    StateSubscriber(int domain, const std::string& interface) :
        states_("rt/low_state", [this](const void* raw) {
            const auto& msg = *static_cast<const LowState*>(raw);
            std::lock_guard<std::mutex> lock(mutex_);
            joints_.clear();
            for (const auto& m : msg.motor_state_serial())
                joints_.push_back({m.q(), m.dq(), m.tau_est()});
            for (int i=0; i<3; ++i) {
                rpy_[i]=msg.imu_state().rpy()[i];
                gyro_[i]=msg.imu_state().gyro()[i];
                acc_[i]=msg.imu_state().acc()[i];
            }
            state_at_=Clock::now(); ++state_count_;
        }),
        commands_(b1::kTopicJointCtrl, [this](const void* raw) {
            const auto& msg = *static_cast<const LowCmd*>(raw);
            std::lock_guard<std::mutex> lock(mutex_);
            command_.clear();
            command_type_=static_cast<int>(msg.cmd_type());
            for (const auto& m : msg.motor_cmd())
                command_.push_back({m.q(),m.dq(),m.tau(),m.kp(),m.kd()});
            command_at_=Clock::now(); ++command_count_;
        }) {
        ChannelFactory::Instance()->Init(domain, interface);
        states_.InitChannel(); commands_.InitChannel();
    }
    py::dict snapshot() {
        std::lock_guard<std::mutex> lock(mutex_);
        auto now=Clock::now();
        py::dict out;
        out["state_count"]=state_count_; out["command_count"]=command_count_;
        out["state_age"]=state_count_ ? py::cast(std::chrono::duration<double>(now-state_at_).count()) : py::none();
        out["command_age"]=command_count_ ? py::cast(std::chrono::duration<double>(now-command_at_).count()) : py::none();
        out["joints"]=joints_; out["rpy"]=rpy_; out["gyro"]=gyro_; out["acc"]=acc_;
        out["command"]=command_; out["command_type"]=command_type_;
        return out;
    }
};

PYBIND11_MODULE(booster_sdk_transport, m) {
    py::class_<SimBridge>(m, "SimBridge")
        .def(py::init<>())
        .def("command", &SimBridge::command)
        .def("publish", &SimBridge::publish);
    py::class_<StateSubscriber>(m, "StateSubscriber")
        .def(py::init<int, const std::string&>())
        .def("snapshot", &StateSubscriber::snapshot);
}
