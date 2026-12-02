"""T2 设备会话。管理设备生命周期、SDK 模式确认和关节发送权限。"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum, auto
import time

from holosoma_inference.config.config_types.inference import InferenceConfig

from deploy.bridges.t2_sdk import BoosterOwnership, T2Interface
from deploy.inference.depth import DepthInput
from deploy.inference.inputs import PS5Input
from deploy.inference.policy import Policy, policy_config
from deploy.robots.t2 import T2Contract
from deploy.sim.control import SimulatorOwnership


class ControlAccess(Enum):
    LOCKED = auto()
    ARMED = auto()   # 已尝试接管，尚无关节发送权限，退出时仍需释放。
    CUSTOM = auto()


class GatedInterface(T2Interface):
    access = ControlAccess.LOCKED

    def send_low_command(self, *args, **kwargs):
        if self.access is not ControlAccess.CUSTOM:
            raise RuntimeError('Motor publication attempted before confirmed takeover')
        return super().send_low_command(*args, **kwargs)


@dataclass
class Session:
    config: InferenceConfig
    control_dt: float
    interface: GatedInterface
    depth: DepthInput
    inputs: PS5Input
    ownership: BoosterOwnership | SimulatorOwnership

    @property
    def access(self):
        return self.interface.access

    @property
    def custom_confirmed(self):
        return self.access is ControlAccess.CUSTOM

    @property
    def is_hardware(self):
        return isinstance(self.ownership, BoosterOwnership)

    @property
    def pending_mode(self):
        pending = self.ownership.pending_mode if self.is_hardware else None
        return pending[0] if pending is not None else None

    def missing_inputs(self):
        """读取最新深度，列出尚未就绪或已过期的输入。"""
        self.depth.poll()
        now = time.monotonic()
        missing = [name for name, ready in (
            ('机器人', self.interface.receive_count and now - self.interface.receive_stamp < .5),
            ('深度', self.depth.frame is not None and now - self.depth.stamp < .5),
            ('遥控器', self.inputs.ready)) if not ready]
        if isinstance(self.ownership, SimulatorOwnership) and self.ownership.reset_count is None:
            missing.append('仿真状态')
        return missing

    def poll_startup_inputs(self):
        """启动期间读取手柄和仿真状态，返回仍需等待的输入。"""
        self.inputs.poll()
        self.poll_sim_reset()
        return self.missing_inputs()

    def poll_sim_reset(self):
        """仿真重置同时撤销关节权限，丢弃重置前的摇杆和按键。"""
        if not isinstance(self.ownership, SimulatorOwnership) or not self.ownership.poll_reset():
            return False
        self.interface.access = ControlAccess.LOCKED
        self.inputs.zero()
        return True

    def acquire(self):
        """在确认接管前保留释放责任，确认后才开关节发送。"""
        self.interface.access = ControlAccess.ARMED
        self.ownership.acquire()
        self.interface.access = ControlAccess.CUSTOM

    def release(self):
        self.ownership.release()
        self.interface.access = ControlAccess.LOCKED
        self.inputs.zero()

    def request_mode(self, target):
        """先停止关节发送，再发异步 SDK 请求。请求失败时仍能用手柄释放。"""
        self.interface.access = ControlAccess.ARMED
        self.ownership.request_mode(target)

    def poll_mode(self):
        return self.ownership.poll_mode()

    def send_walk_velocity(self, velocity):
        forward, lateral, yaw = velocity
        self.ownership.client.MoveCommand(.3 * forward, .3 * lateral, .5 * yaw)

    def send_joint_command(self, command):
        self.interface.send_low_command(command.q, command.dq, command.tau,
                                        kp_override=command.kp, kd_override=command.kd)

    def shutdown(self, policy: Policy):
        """退出时在 Custom 连续发送半秒阻尼，随后关闭关节发送并释放控制权。"""
        try:
            if self.custom_confirmed:
                end = time.monotonic() + .5
                while time.monotonic() < end:
                    self.send_joint_command(policy.damping_command())
                    time.sleep(self.control_dt)
        finally:
            if self.access is not ControlAccess.LOCKED:
                self.interface.access = ControlAccess.ARMED
                self.ownership.release()
                self.interface.access = ControlAccess.LOCKED


@contextmanager
def open_session(cfg, contract: T2Contract):
    config = policy_config(contract)
    with ExitStack() as resources:
        inputs = PS5Input(cfg.ps5_device)
        resources.callback(inputs.close)
        depth = DepthInput(cfg.depth_shm)
        resources.callback(depth.close)
        # Initialize the DDS factory on the receiver before constructing the RPC client.
        interface = GatedInterface(config.robot, cfg.domain_id, cfg.interface, hardware_pd=contract.hardware_pd)
        resources.callback(interface.subscriber.CloseChannel)
        resources.callback(interface.publisher.CloseChannel)

        if cfg.sim:
            ownership = SimulatorOwnership(cfg.world_endpoint)
            resources.callback(ownership.close)
        else:
            ownership = BoosterOwnership()
            resources.callback(ownership.states.CloseChannel)
        yield Session(config, contract.control_dt, interface, depth, inputs, ownership)
