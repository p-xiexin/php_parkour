"""Holosoma interface using the current official Booster Python SDK."""

import threading
import time

import booster_robotics_sdk_python as sdk
import numpy as np
from scipy.spatial.transform import Rotation

from booster_deploy.robots.t2 import T2_31DOF_CFG
from holosoma_inference.sdk.base.base_interface import BaseInterface

from deploy.robots.t2 import hardware_position_limits


class T2Interface(BaseInterface):
    def __init__(self, robot_config, domain_id=73, interface_str="127.0.0.1", use_joystick=False,
                 *, read_only=False, hardware_pd=None):
        super().__init__(robot_config, domain_id, interface_str, use_joystick)
        if not read_only:
            hardware_position_limits()
        # An empty interface selects the configured Booster DDS XML participant.
        sdk.ChannelFactory.Instance().Init(domain_id, interface_str)
        self.indices = [T2_31DOF_CFG.joint_names.index(n) for n in robot_config.dof_names]
        self.hardware_pd = hardware_pd if hardware_pd is not None else (
            T2_31DOF_CFG.joint_stiffness, T2_31DOF_CFG.joint_damping)
        self.received = threading.Event()
        self._kp_level = 1.
        self._kd_level = 1.
        self.state = None
        self.receive_count = 0
        self.receive_stamp = 0.
        self.subscriber = sdk.B1LowStateSubscriber(self._receive)
        self.subscriber.InitChannel()
        self.publisher = None
        if not read_only:
            self.publisher = sdk.B1LowCmdPublisher()
            self.publisher.InitChannel()

    def _receive(self, msg):
        if len(msg.motor_state_serial) != len(T2_31DOF_CFG.joint_names):
            return
        joints = [msg.motor_state_serial[i] for i in self.indices]
        quat = Rotation.from_euler("xyz", msg.imu_state.rpy).as_quat(scalar_first=True)
        self.state = np.concatenate([
            np.zeros(3), quat, [m.q for m in joints],
            np.zeros(3), msg.imu_state.gyro, [m.dq for m in joints],
            np.zeros(6), [m.tau_est for m in joints],
            msg.imu_state.acc, np.zeros(28),
        ])[None]
        self.receive_count += 1
        self.receive_stamp = time.monotonic()
        self.received.set()

    def get_low_state(self):
        if not self.received.wait(timeout=10):
            raise TimeoutError("No 31-joint T2 low state received from the configured DDS participant")
        state = self.state.copy()
        if not np.isfinite(state).all():
            raise ValueError('Non-finite T2 low state')
        return state

    def send_low_command(self, cmd_q, cmd_dq, cmd_tau, dof_pos_latest=None,
                         kp_override=None, kd_override=None):
        if self.publisher is None:
            raise RuntimeError("Read-only T2 interface has no motor-command publisher")
        q = np.array(T2_31DOF_CFG.default_joint_pos)
        dq, tau = np.zeros(31), np.zeros(31)
        kp, kd = (np.array(gains, dtype=float) for gains in self.hardware_pd)
        count = len(self.indices)
        q[self.indices] = np.asarray(cmd_q).reshape(count)
        if not np.isfinite(q).all():
            raise ValueError('Non-finite T2 joint position target')
        np.clip(q, *hardware_position_limits(), out=q)
        dq[self.indices] = np.asarray(cmd_dq).reshape(count)
        tau[self.indices] = np.asarray(cmd_tau).reshape(count)
        policy_kp = self.robot_config.motor_kp if kp_override is None else kp_override
        policy_kd = self.robot_config.motor_kd if kd_override is None else kd_override
        kp[self.indices] = np.asarray(policy_kp).reshape(count) * self._kp_level
        kd[self.indices] = np.asarray(policy_kd).reshape(count) * self._kd_level
        if kp_override is not None and not np.any(kp_override):
            kp[:] = 0.  # Damping includes the six wrist joints.
        motors = []
        for i in range(31):
            motor = sdk.MotorCmd()
            motor.q, motor.dq, motor.tau = float(q[i]), float(dq[i]), float(tau[i])
            motor.kp, motor.kd, motor.weight = float(kp[i]), float(kd[i]), 1.0
            motors.append(motor)
        command = sdk.LowCmd()
        command.cmd_type = sdk.LowCmdType.SERIAL
        command.motor_cmd = motors
        if not self.publisher.Write(command):
            raise RuntimeError("Official Booster SDK failed to publish T2 command")

    def get_joystick_msg(self):
        return None  # Host PS5 inputs are handled by Holosoma's input provider.

    def get_joystick_key(self, wc_msg=None):
        return None

    @property
    def kp_level(self):
        return self._kp_level

    @kp_level.setter
    def kp_level(self, value):
        self._kp_level = value

    @property
    def kd_level(self):
        return self._kd_level

    @kd_level.setter
    def kd_level(self, value):
        self._kd_level = value


class BoosterOwnership:
    label = 'Booster SDK'

    def __init__(self):
        self.client = sdk.B1LocoClient()
        self.client.Init()
        self.pending_mode = None
        self.mode_report = None
        self.states = sdk.B1RobotStatesSubscriber(self._on_mode)
        self.states.InitChannel()

    def _on_mode(self, msg):
        self.mode_report = (time.monotonic(), msg.current_mode)

    def request_mode(self, target):
        """替换待确认目标，提交模式请求后立即返回，让手柄继续轮询。"""
        self.pending_mode = None
        sent_at = time.monotonic()
        body = sdk.ChangeModeParameter(target).to_json_str()
        code = self.client.SendApiRequestFireAndForget(sdk.LocoApiId.kChangeMode, body)
        if code != 0:
            raise RuntimeError(f'模式请求发送失败：{target}, code={code}')
        self.pending_mode = (target, sent_at)

    def poll_mode(self):
        """只接受本次请求之后收到的目标模式回报。"""
        target, sent_at = self.pending_mode
        report = self.mode_report
        if report and report[0] > sent_at and report[1] == int(target):
            self.pending_mode = None
            return target
        if time.monotonic() - sent_at > 3.:
            self.pending_mode = None
            raise TimeoutError(f'机器人未确认模式：{target}')
        return None

    def _change_mode(self, mode):
        code = self.client.ChangeMode(mode)
        if code not in (None, 0):
            raise RuntimeError(f'ChangeMode({mode}) failed: {code}')
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if self.client.GetMode().mode == mode:
                return
            time.sleep(.05)
        raise TimeoutError(f'SDK mode confirmation timed out: {mode}')

    def acquire(self):
        code = self.client.SetCustomModeEntryPolicy(sdk.CustomModeEntryPolicy.kZeroTorque)
        # Python SDK 1.6.5 returns None on success and raises on RPC failure.
        if code not in (None, 0):
            raise RuntimeError(f'SetCustomModeEntryPolicy failed: {code}')
        self._change_mode(sdk.RobotMode.kCustom)

    def release(self):
        self.pending_mode = None
        self._change_mode(sdk.RobotMode.kDamping)
