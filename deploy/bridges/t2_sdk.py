"""Holosoma interface using the current official Booster Python SDK."""

import threading
import time

import booster_robotics_sdk_python as sdk
import numpy as np
from scipy.spatial.transform import Rotation

from booster_deploy.robots.t2 import T2_31DOF_CFG
from holosoma_inference.sdk.base.base_interface import BaseInterface


class T2Interface(BaseInterface):
    def __init__(self, robot_config, domain_id=73, interface_str="127.0.0.1", use_joystick=False):
        super().__init__(robot_config, domain_id, interface_str, use_joystick)
        # Physical interfaces must be selected explicitly by the interactive runner.
        sdk.ChannelFactory.Instance().Init(domain_id, interface_str)
        self.indices = [T2_31DOF_CFG.joint_names.index(n) for n in robot_config.dof_names]
        self.received = threading.Event()
        self._kp_level = 1.
        self._kd_level = 1.
        self.state = None
        self.receive_count = 0
        self.receive_stamp = 0.
        self.subscriber = sdk.B1LowStateSubscriber(self._receive)
        self.subscriber.InitChannel()
        self.publisher = sdk.B1LowCmdPublisher()
        self.publisher.InitChannel()

    def _receive(self, msg):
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
            raise TimeoutError("No T2 simulator state received on DDS domain 73 / loopback")
        return self.state.copy()

    def send_low_command(self, cmd_q, cmd_dq, cmd_tau, dof_pos_latest=None,
                         kp_override=None, kd_override=None):
        q = np.array(T2_31DOF_CFG.default_joint_pos)
        dq, tau = np.zeros(31), np.zeros(31)
        kp = np.array(T2_31DOF_CFG.joint_stiffness)
        kd = np.array(T2_31DOF_CFG.joint_damping)
        q[self.indices] = np.asarray(cmd_q).reshape(25)
        dq[self.indices] = np.asarray(cmd_dq).reshape(25)
        tau[self.indices] = np.asarray(cmd_tau).reshape(25)
        kp[self.indices] = np.asarray(self.robot_config.motor_kp if kp_override is None else kp_override).reshape(25) * self._kp_level
        kd[self.indices] = np.asarray(self.robot_config.motor_kd if kd_override is None else kd_override).reshape(25) * self._kd_level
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

    def _mode(self, mode):
        code = self.client.ChangeMode(mode)
        if code != 0:
            raise RuntimeError(f'ChangeMode({mode}) failed: {code}')
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if self.client.GetMode().mode == mode:
                return
            time.sleep(.05)
        raise TimeoutError(f'SDK mode confirmation timed out: {mode}')

    def acquire(self):
        code = self.client.SetCustomModeEntryPolicy(sdk.CustomModeEntryPolicy.kZeroTorque)
        if code != 0:
            raise RuntimeError(f'SetCustomModeEntryPolicy failed: {code}')
        self._mode(sdk.RobotMode.kCustom)

    def release(self):
        self._mode(sdk.RobotMode.kDamping)
