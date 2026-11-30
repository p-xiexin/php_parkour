"""Host-side PS5 input with hot-plug detection and held takeover controls."""

from collections import deque
import errno
import time

import evdev
from holosoma_inference.inputs.api.commands import StateCommand, VelCmd


def find_ps5():
    """Select one DualSense gamepad, excluding its touchpad and motion devices."""
    candidates = []
    axes = {evdev.ecodes.ABS_X, evdev.ecodes.ABS_Y, evdev.ecodes.ABS_RX, evdev.ecodes.ABS_Z, evdev.ecodes.ABS_RZ}
    buttons = {evdev.ecodes.BTN_SOUTH, evdev.ecodes.BTN_EAST, evdev.ecodes.BTN_NORTH}
    for path in sorted(evdev.list_devices()):
        device = evdev.InputDevice(path)
        try:
            caps = device.capabilities(absinfo=False)
            dualsense = device.info.vendor == 0x054c and (
                device.info.product in (0x0ce6, 0x0df2) or 'dualsense' in device.name.lower())
            if dualsense and axes.issubset(caps.get(evdev.ecodes.EV_ABS, [])) and buttons.issubset(caps.get(evdev.ecodes.EV_KEY, [])):
                candidates.append(path)
        finally:
            device.close()
    if not candidates:
        return None
    if len(candidates) > 1:
        raise RuntimeError('检测到多个 PS5 手柄，请用 --ps5-device 指定：' + ', '.join(candidates))
    return candidates[0]


class PS5Input:
    BUTTONS = {
        evdev.ecodes.BTN_SOUTH: StateCommand.START,
        evdev.ecodes.BTN_EAST: StateCommand.STOP,
        evdev.ecodes.BTN_NORTH: StateCommand.INIT,
        evdev.ecodes.BTN_TL: StateCommand.STAND_TOGGLE,
    }

    def __init__(self, path=None):
        self.path = path
        self.device = None
        self.receive_count = 0
        self.axes = {}
        self.values = {}
        self.commands = []
        self.next_scan = 0.
        self.hint = '请连接手柄'
        self.button_history = deque(maxlen=6)
        self.button_status = ''
        self.keys = set()
        self.previous_buttons = set()
        self.combo_released = False
        self.combo_since = None

    @property
    def ready(self):
        return self.device is not None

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
        self.commands.clear()
        self.hint = ''

    def close(self):
        if self.device is not None:
            self.device.close()
            self.device = None
        self.commands.clear()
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
        labels = {evdev.ecodes.BTN_SOUTH:'×', evdev.ecodes.BTN_EAST:'○',
                  evdev.ecodes.BTN_NORTH:'△', evdev.ecodes.BTN_WEST:'□',
                  evdev.ecodes.BTN_TL:'L1', evdev.ecodes.BTN_TR:'R1',
                  evdev.ecodes.ABS_Z:'L2', evdev.ecodes.ABS_RZ:'R2'}
        pressed = buttons-self.previous_buttons
        names = [label for code,label in labels.items() if code in pressed]
        if names:
            self.button_history.append('+'.join(names))
            self.button_status = '  '.join(self.button_history)
        for code in pressed:
            if code in self.BUTTONS:
                self.commands.append(self.BUTTONS[code])
        self.previous_buttons = buttons
        # Observe releases within an evdev batch, not only the last state.
        triggers = {evdev.ecodes.ABS_Z, evdev.ecodes.ABS_RZ}
        if not triggers.issubset(buttons):
            self.combo_since = None
        if not triggers.intersection(buttons):
            self.combo_released = True

    def _poll_takeover(self):
        triggers = {evdev.ecodes.ABS_Z, evdev.ecodes.ABS_RZ}
        buttons = self._button_set()
        if not triggers.intersection(buttons):
            self.combo_released = True
        if triggers.issubset(buttons) and self.combo_released:
            now = time.monotonic()
            if self.combo_since is None:
                self.combo_since = now
            if now-self.combo_since >= 1.:
                self.commands.append('takeover')
                self.combo_since = None
                self.combo_released = False
        else:
            self.combo_since = None

    def _axis(self, code):
        info = self.axes[code]
        value = 2 * (self.values[code] - info.min) / (info.max - info.min) - 1
        return 0. if abs(value) < .12 else -value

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
        self._poll_takeover()
        return VelCmd((self._axis(evdev.ecodes.ABS_Y), self._axis(evdev.ecodes.ABS_X)),
                      self._axis(evdev.ecodes.ABS_RX))

    def poll_commands(self):
        commands, self.commands = self.commands, []
        return commands

    def zero(self):
        for code in (evdev.ecodes.ABS_X, evdev.ecodes.ABS_Y, evdev.ecodes.ABS_RX):
            if code in self.axes:
                info = self.axes[code]
                self.values[code] = (info.min+info.max)/2
        self.commands.clear()
        self.combo_since = None
        self.combo_released = False
