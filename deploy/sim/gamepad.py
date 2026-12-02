"""Non-exclusive controller input for simulation-only actions."""

import errno
import sys
import time

from evdev import InputDevice, ecodes as e

from deploy.ps5 import find_ps5


_HAT_AXES = (e.ABS_HAT0X, e.ABS_HAT0Y)
_DIRECTIONS = {
    (e.ABS_HAT0Y, -1): 'raise', (e.ABS_HAT0Y, 1): 'lower',
    (e.ABS_HAT0X, -1): 'lower_fine', (e.ABS_HAT0X, 1): 'raise_fine',
}
_DISCONNECTED = (errno.ENOENT, errno.ENODEV, errno.ENXIO, errno.EIO)


class SimGamepad:
    def __init__(self, path=None):
        self.path = path
        self.gamepad = None
        self.hat = {}
        self.next_scan = 0.
        self.warning = ''

    def _connect(self):
        now = time.monotonic()
        if self.gamepad is not None or now < self.next_scan:
            return
        self.next_scan = now + 1.
        try:
            path = self.path or find_ps5()
            if path is None:
                self.warning = ''
                return
            gamepad = InputDevice(path, readonly=True)
            try:
                self.hat = {axis: gamepad.absinfo(axis).value for axis in _HAT_AXES}
            except BaseException:
                gamepad.close()
                raise
            self.gamepad = gamepad
            self.warning = ''
        except (OSError, RuntimeError) as error:
            warning = str(error)
            if warning != self.warning and getattr(error, 'errno', None) not in _DISCONNECTED:
                print(f'SIM_GAMEPAD: {warning}', file=sys.stderr, flush=True)
            self.warning = warning

    def poll(self):
        self._connect()
        if self.gamepad is None:
            return []
        actions = []
        reset = False
        try:
            while (event := self.gamepad.read_one()) is not None:
                if (event.type, event.code, event.value) == (e.EV_KEY, e.BTN_WEST, 1):
                    reset = True
                if event.type == e.EV_ABS and event.code in self.hat and self.hat[event.code] != event.value:
                    self.hat[event.code] = event.value
                    action = _DIRECTIONS.get((event.code, event.value))
                    if action is not None:
                        actions.append(action)
        except OSError as error:
            if error.errno not in _DISCONNECTED:
                raise
            self.close()
            return []
        return ['reset'] if reset else actions

    def close(self):
        if self.gamepad is not None:
            self.gamepad.close()
            self.gamepad = None
