"""Host-side PS5 input and T2 operator bindings."""

from collections import deque
from enum import Enum, auto
import errno
import time

import evdev
from holosoma_inference.inputs.api.commands import VelCmd
from deploy.ps5 import find_ps5


class Button(Enum):
    CROSS = '×'
    CIRCLE = '○'
    TRIANGLE = '△'
    SQUARE = '□'
    L1 = 'L1'
    R1 = 'R1'
    L2 = 'L2'
    R2 = 'R2'
    L2_R2_HOLD = '长按 L2+R2 1 秒'


class Request(Enum):
    POLICY = auto()
    DAMPING = auto()
    STAND = auto()
    WALK = auto()
    TOGGLE_CONTROL = auto()


# 修改 infer 手柄操作时只改这张表，控制台提示也从这里读取。
BINDINGS = {
    Button.CROSS: Request.DAMPING,
    Button.CIRCLE: Request.POLICY,
    Button.TRIANGLE: Request.STAND,
    Button.SQUARE: Request.WALK,
    Button.L2_R2_HOLD: Request.TOGGLE_CONTROL,
}


def button_label(request: Request) -> str:
    labels = [button.value for button, action in BINDINGS.items() if action is request]
    return ' / '.join(labels) or '未绑定'


_EVDEV_BUTTONS = {
    evdev.ecodes.BTN_SOUTH: Button.CROSS,
    evdev.ecodes.BTN_EAST: Button.CIRCLE,
    evdev.ecodes.BTN_NORTH: Button.TRIANGLE,
    evdev.ecodes.BTN_WEST: Button.SQUARE,
    evdev.ecodes.BTN_TL: Button.L1,
    evdev.ecodes.BTN_TR: Button.R1,
    evdev.ecodes.ABS_Z: Button.L2,
    evdev.ecodes.ABS_RZ: Button.R2,
}


class PS5Input:
    TRIGGERS = {evdev.ecodes.ABS_Z, evdev.ecodes.ABS_RZ}

    def __init__(self, path=None):
        self.path = path
        self.device = None
        self.receive_count = 0
        self.axes = {}
        self.values = {}
        self._presses = []
        self.next_scan = 0.
        self.hint = '请连接手柄'
        self.button_history = deque(maxlen=6)
        self.keys = set()
        self.previous_buttons = set()
        self.combo_released = False
        self.combo_since = None

    @property
    def ready(self):
        return self.device is not None

    @property
    def button_status(self):
        return '  '.join(self.button_history)

    def start(self):
        """Connection is polled without blocking the control loop."""

    def _connect(self):
        now = time.monotonic()
        if now < self.next_scan:
            return
        self.next_scan = now + 1.
        path = self.path if self.path is not None else find_ps5()
        if path is None:
            return
        device = evdev.InputDevice(path)
        try:
            axes = {code: device.absinfo(code) for code in
                    (evdev.ecodes.ABS_X, evdev.ecodes.ABS_Y, evdev.ecodes.ABS_RX,
                     evdev.ecodes.ABS_Z, evdev.ecodes.ABS_RZ)}
        except BaseException:
            device.close()
            raise
        self.device = device
        self.axes = axes
        self.values = {code: info.value for code, info in axes.items()}
        self.keys = set(device.active_keys())
        self.previous_buttons = self._button_set()
        self.combo_released = False
        self.combo_since = None
        self._presses.clear()
        self.hint = ''

    def close(self):
        if self.device is not None:
            self.device.close()
            self.device = None
        self._presses.clear()
        self.values.clear()
        self.keys.clear()
        self.previous_buttons.clear()
        self.combo_released = False
        self.combo_since = None
        self.hint = '请连接手柄'

    def _drain(self):
        event = self.device.read_one()
        while event is not None:
            if event.type == evdev.ecodes.EV_SYN and event.code == evdev.ecodes.SYN_REPORT:
                self.receive_count += 1
                self._record_buttons()
            if event.type == evdev.ecodes.EV_ABS and event.code in self.axes:
                self.values[event.code] = event.value
            if event.type == evdev.ecodes.EV_KEY:
                if event.value:
                    self.keys.add(event.code)
                else:
                    self.keys.discard(event.code)
            event = self.device.read_one()

    def _button_set(self):
        pressed = set(self.keys)
        for code in (evdev.ecodes.ABS_Z, evdev.ecodes.ABS_RZ):
            info = self.axes[code]
            if (self.values[code]-info.min)/(info.max-info.min) > .73:
                pressed.add(code)
        return pressed

    def _record_buttons(self):
        buttons = self._button_set()
        pressed = buttons - self.previous_buttons
        new_presses = [button for code, button in _EVDEV_BUTTONS.items() if code in pressed]
        if new_presses:
            self.button_history.append('+'.join(button.value for button in new_presses))
            self._presses.extend(new_presses)
        self.previous_buttons = buttons
        # Observe releases within an evdev batch, not only the last state.
        if not self.TRIGGERS.issubset(buttons):
            self.combo_since = None
        if not self.TRIGGERS.intersection(buttons):
            self.combo_released = True

    def _poll_trigger_hold(self):
        buttons = self._button_set()
        if not self.TRIGGERS.intersection(buttons):
            self.combo_released = True
        if self.TRIGGERS.issubset(buttons) and self.combo_released:
            now = time.monotonic()
            if self.combo_since is None:
                self.combo_since = now
            if now-self.combo_since >= 1.:
                self._presses.append(Button.L2_R2_HOLD)
                self.combo_since = None
                self.combo_released = False
        else:
            self.combo_since = None

    def _axis(self, code):
        info = self.axes[code]
        value = 2 * (self.values[code] - info.min) / (info.max - info.min) - 1
        return 0. if abs(value) < .12 else -value

    def poll(self):
        # Draining evdev updates both axes and queued button edges.
        velocity = self.poll_velocity()
        return velocity, self.poll_commands()

    def poll_velocity(self):
        try:
            if self.device is None:
                self._connect()
            if self.device is not None:
                self._drain()
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ENODEV, errno.ENXIO):
                raise
            self.close()
        if not self.ready:
            return VelCmd((0., 0.), 0.)
        self._poll_trigger_hold()
        return VelCmd((self._axis(evdev.ecodes.ABS_Y), self._axis(evdev.ecodes.ABS_X)),
                      self._axis(evdev.ecodes.ABS_RX))

    def poll_commands(self) -> list[Request]:
        requests = [BINDINGS[button] for button in self._presses if button in BINDINGS]
        self._presses.clear()
        return requests

    def discard_pending(self):
        """丢弃积压按键和未完成的长按，等待下一次新按键。"""
        self._presses.clear()
        self.combo_since = None
        self.combo_released = self.ready and self.TRIGGERS.isdisjoint(self._button_set())

    def zero(self):
        for code in (evdev.ecodes.ABS_X, evdev.ecodes.ABS_Y, evdev.ecodes.ABS_RX):
            if code in self.axes:
                info = self.axes[code]
                self.values[code] = (info.min+info.max)/2
        self._presses.clear()
        self.combo_since = None
        self.combo_released = False
