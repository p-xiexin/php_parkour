"""T2 手柄状态机。根据按键、输入就绪情况和控制权选择本拍模式。"""

from dataclasses import dataclass, field
from enum import Enum

from booster_robotics_sdk_python import RobotMode

from deploy.inference.inputs import Request
from deploy.inference.runtime import ControlAccess, Session


class Mode(Enum):
    WAIT = '待接管'
    CUSTOM_DAMPING = '阻尼'
    STAND_RAMP = '站姿过渡'
    STAND_HOLD = '站姿保持'
    POLICY = 'Policy 运行'
    WALK = '官方 Walk'
    OFFICIAL_DAMPING = '官方阻尼'


ZERO_VELOCITY = (0., 0., 0.)


@dataclass
class FSM:
    mode: Mode = Mode.WAIT
    missing: list[str] = field(default_factory=list)
    velocity: tuple[float, float, float] = ZERO_VELOCITY

    def select_mode(self, requests: list[Request], io: Session) -> Mode | None:
        """选择目标模式。None 表示沿用当前模式。"""
        if io.poll_sim_reset():
            self.velocity = ZERO_VELOCITY
            return Mode.WAIT

        match io.access:
            case ControlAccess.LOCKED:
                return self._locked_mode(requests, io)
            case ControlAccess.ARMED:
                return self._official_mode(requests, io)
            case ControlAccess.CUSTOM:
                return self._custom_mode(requests, io)

    def _locked_mode(self, requests, io):
        """输入就绪后，接受新的接管请求。"""
        self.missing = io.missing_inputs()
        if self.missing:
            io.inputs.discard_pending()
            return None
        if Request.TOGGLE_CONTROL in requests:
            return Mode.CUSTOM_DAMPING
        return None

    def _custom_mode(self, requests, io):
        """已持有关节控制权。按键边沿触发入态动作，普通拍沿用当前模式。"""
        if Request.TOGGLE_CONTROL in requests:
            self.velocity = ZERO_VELOCITY
            return Mode.WAIT
        self._require_inputs(io)
        if Request.DAMPING in requests:
            return Mode.CUSTOM_DAMPING
        if Request.STAND in requests:
            return Mode.STAND_RAMP
        if self.mode is Mode.STAND_HOLD and Request.POLICY in requests:
            return Mode.POLICY
        if io.is_hardware and Request.WALK in requests:
            self.velocity = ZERO_VELOCITY
            io.request_mode(RobotMode.kWalking)
        return None

    def _official_mode(self, requests, io):
        """优先处理阻尼和锁定，再处理 SDK 回报和当前官方模式的按键。"""
        if io.is_hardware and Request.DAMPING in requests:
            self.velocity = ZERO_VELOCITY
            io.request_mode(RobotMode.kDamping)
            return None
        if Request.TOGGLE_CONTROL in requests:
            self.velocity = ZERO_VELOCITY
            return Mode.WAIT

        if io.pending_mode is not None:
            confirmed = io.poll_mode()
            if confirmed == RobotMode.kWalking:
                return Mode.WALK
            if confirmed == RobotMode.kDamping:
                return Mode.OFFICIAL_DAMPING
            return None

        if self.mode is Mode.OFFICIAL_DAMPING and Request.STAND in requests:
            self.missing = io.missing_inputs()
            if self.missing:
                return None
            io.acquire()
            self._require_inputs(io)
            return Mode.STAND_RAMP

        return None

    def _require_inputs(self, io):
        self.missing = io.missing_inputs()
        if self.missing:
            raise TimeoutError('数据未就绪：' + ' / '.join(self.missing))
