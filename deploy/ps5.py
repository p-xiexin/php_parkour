"""Discover the local DualSense gamepad without claiming it exclusively."""

import evdev


def find_ps5():
    """Select one DualSense gamepad, excluding its touchpad and motion devices."""
    e = evdev.ecodes
    axes = {e.ABS_X, e.ABS_Y, e.ABS_RX, e.ABS_Z, e.ABS_RZ}
    buttons = {e.BTN_SOUTH, e.BTN_EAST, e.BTN_NORTH}
    candidates = []
    for path in sorted(evdev.list_devices()):
        try:
            device = evdev.InputDevice(path, readonly=True)
        except OSError:
            continue  # The device may have disconnected since enumeration.
        try:
            caps = device.capabilities(absinfo=False)
            dualsense = device.info.vendor == 0x054c and (
                device.info.product in (0x0ce6, 0x0df2) or 'dualsense' in device.name.lower())
            if dualsense and axes.issubset(caps.get(e.EV_ABS, [])) and buttons.issubset(caps.get(e.EV_KEY, [])):
                candidates.append(path)
        finally:
            device.close()
    if len(candidates) > 1:
        raise RuntimeError('检测到多个 PS5 手柄，请用 --ps5-device 指定：' + ', '.join(candidates))
    return candidates[0] if candidates else None
