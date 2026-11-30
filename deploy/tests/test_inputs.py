"""Hot-plug waiting must not arm control or synthesize input events."""
import errno
import unittest
from unittest.mock import Mock, patch
from evdev import AbsInfo, ecodes as E
from deploy.inference.inputs import PS5Input


class InputTests(unittest.TestCase):
    def test_wait_then_connect_without_synthetic_commands(self):
        device = Mock()
        device.absinfo.return_value = AbsInfo(128,0,255,0,0,0)
        device.active_keys.return_value = []
        device.read_one.return_value = None
        with patch('deploy.inference.inputs.time.monotonic', return_value=0.) as clock, \
             patch('deploy.inference.inputs.find_ps5', side_effect=[None,'/dev/input/event1']) as scan, \
             patch('evdev.InputDevice', return_value=device):
            inputs = PS5Input()
            self.assertFalse(inputs.ready)
            self.assertEqual(inputs.poll_velocity().lin_vel,(0.,0.))
            self.assertEqual(inputs.hint,'请连接手柄')
            clock.return_value = .5
            inputs.poll_velocity()
            self.assertEqual(scan.call_count,1)
            clock.return_value = 1.1
            inputs.poll_velocity()
            self.assertTrue(inputs.ready)
            self.assertEqual(inputs.poll_commands(),[])
            self.assertEqual(inputs.receive_count,0)
            device.read_one.side_effect = OSError(errno.ENODEV,'unplugged')
            self.assertEqual(inputs.poll_velocity().lin_vel,(0.,0.))
            self.assertFalse(inputs.ready)
            device.close.assert_called_once()
            inputs.close()

    def test_explicit_missing_path_waits_too(self):
        with patch('evdev.InputDevice',side_effect=FileNotFoundError(errno.ENOENT,'not plugged in')):
            inputs=PS5Input('/dev/input/by-id/test')
            self.assertEqual(inputs.poll_velocity().lin_vel,(0.,0.))
            self.assertFalse(inputs.ready)
            inputs.close()

    def trigger_input(self):
        inputs = PS5Input()
        inputs.axes = {code: AbsInfo(0,0,255,0,0,0) for code in (E.ABS_Z,E.ABS_RZ)}
        inputs.values = {code: 0 for code in inputs.axes}
        return inputs

    def test_hold_requires_full_second_and_release_before_repeat(self):
        inputs = self.trigger_input()
        with patch('deploy.inference.inputs.time.monotonic', return_value=0.) as clock:
            inputs._poll_takeover()
            inputs.values[E.ABS_Z] = 255
            inputs._poll_takeover()
            clock.return_value = 2.
            inputs._poll_takeover()
            self.assertEqual(inputs.poll_commands(), [])
            inputs.values[E.ABS_RZ] = 255
            inputs._poll_takeover()
            clock.return_value = 2.9
            inputs._poll_takeover()
            self.assertEqual(inputs.poll_commands(), [])
            clock.return_value = 3.
            inputs._poll_takeover()
            self.assertEqual(inputs.poll_commands(), ['takeover'])
            clock.return_value = 6.
            inputs._poll_takeover()
            self.assertEqual(inputs.poll_commands(), [])
            inputs.values = dict.fromkeys(inputs.axes, 0)
            inputs._poll_takeover()
            inputs.values = dict.fromkeys(inputs.axes, 255)
            inputs._poll_takeover()
            clock.return_value = 7.
            inputs._poll_takeover()
            self.assertEqual(inputs.poll_commands(), ['takeover'])

    def test_initial_held_triggers_do_not_take_over(self):
        inputs = self.trigger_input()
        inputs.values = dict.fromkeys(inputs.axes, 255)
        with patch('deploy.inference.inputs.time.monotonic', side_effect=[0., 5.]):
            inputs._poll_takeover()
            inputs._poll_takeover()
        self.assertEqual(inputs.poll_commands(), [])

    def test_button_queue_records_edges_and_keeps_last_six(self):
        inputs = self.trigger_input()
        self.assertEqual(inputs.button_status, '')
        for code in [E.BTN_SOUTH,E.BTN_EAST,E.BTN_NORTH,E.BTN_WEST,E.BTN_TL,E.BTN_TR,E.BTN_SOUTH]:
            inputs.keys = {code}
            inputs._record_buttons()
            inputs._record_buttons()
            inputs.keys.clear()
            inputs._record_buttons()
        self.assertEqual(list(inputs.button_history), ['○','△','□','L1','R1','×'])
        self.assertEqual(inputs.receive_count, 0)
