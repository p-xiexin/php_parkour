"""Hot-plug waiting must not arm control or synthesize input events."""
import errno
import unittest
from unittest.mock import Mock, patch
from evdev import AbsInfo, InputEvent, ecodes as E
from rich.console import Console
from deploy.inference.console import panel
from deploy.inference.inputs import BINDINGS, Button, PS5Input, Request
from deploy.sim.gamepad import SimGamepad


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

    @patch.dict(BINDINGS, {Button.L2_R2_HOLD: Request.WALK}, clear=True)
    def test_hold_requires_full_second_and_release_before_repeat(self):
        inputs = self.trigger_input()
        with patch('deploy.inference.inputs.time.monotonic', return_value=0.) as clock:
            inputs._poll_trigger_hold()
            inputs.values[E.ABS_Z] = 255
            inputs._poll_trigger_hold()
            clock.return_value = 2.
            inputs._poll_trigger_hold()
            self.assertEqual(inputs.poll_commands(), [])
            inputs.values[E.ABS_RZ] = 255
            inputs._poll_trigger_hold()
            clock.return_value = 2.9
            inputs._poll_trigger_hold()
            self.assertEqual(inputs.poll_commands(), [])
            clock.return_value = 3.
            inputs._poll_trigger_hold()
            self.assertEqual(inputs.poll_commands(), [Request.WALK])
            clock.return_value = 6.
            inputs._poll_trigger_hold()
            self.assertEqual(inputs.poll_commands(), [])
            inputs.values = dict.fromkeys(inputs.axes, 0)
            inputs._poll_trigger_hold()
            inputs.values = dict.fromkeys(inputs.axes, 255)
            inputs._poll_trigger_hold()
            clock.return_value = 7.
            inputs._poll_trigger_hold()
            self.assertEqual(inputs.poll_commands(), [Request.WALK])

    def test_initial_held_triggers_do_not_take_over(self):
        inputs = self.trigger_input()
        inputs.values = dict.fromkeys(inputs.axes, 255)
        with patch('deploy.inference.inputs.time.monotonic', side_effect=[0., 5.]):
            inputs._poll_trigger_hold()
            inputs._poll_trigger_hold()
        self.assertEqual(inputs.poll_commands(), [])

    @patch.dict(BINDINGS, {Button.L2_R2_HOLD: Request.TOGGLE_CONTROL}, clear=True)
    def test_preparation_discards_partial_hold_and_accepts_fresh_hold(self):
        inputs = self.trigger_input()
        inputs.device = Mock()
        with patch('deploy.inference.inputs.time.monotonic', return_value=0.) as clock:
            inputs._poll_trigger_hold()
            inputs.values = dict.fromkeys(inputs.axes, 255)
            inputs._poll_trigger_hold()
            inputs.discard_pending()
            clock.return_value = 2.
            inputs._poll_trigger_hold()
            self.assertEqual(inputs.poll_commands(), [])

            inputs.values = dict.fromkeys(inputs.axes, 0)
            inputs.discard_pending()
            inputs.values = dict.fromkeys(inputs.axes, 255)
            inputs._poll_trigger_hold()
            clock.return_value = 3.
            inputs._poll_trigger_hold()
            self.assertEqual(inputs.poll_commands(), [Request.TOGGLE_CONTROL])

    def test_remapping_reaches_input_events_and_policy_hints(self):
        inputs = self.trigger_input()
        with patch.dict(BINDINGS, {
            Button.CIRCLE: Request.STAND,
            Button.TRIANGLE: Request.DAMPING,
        }, clear=True):
            for code in (E.BTN_EAST, E.BTN_NORTH):
                inputs.keys = {code}
                inputs._record_buttons()
                inputs.keys.clear()
                inputs._record_buttons()
            self.assertEqual(inputs.poll_commands(), [Request.STAND, Request.DAMPING])
            self.assertEqual(list(inputs.button_history), ['○', '△'])

            console = Console(width=100, color_system=None)
            with console.capture() as output:
                console.print(panel({'state': 'Policy 运行'}))
            self.assertIn('○ 返回站姿', output.get())
            self.assertIn('△ 阻尼', output.get())

    @patch.dict(BINDINGS, {Button.SQUARE: Request.WALK}, clear=True)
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
        self.assertEqual(inputs.poll_commands(), [Request.WALK])
        self.assertEqual(inputs.receive_count, 0)


class SimGamepadTests(unittest.TestCase):
    def test_dpad_only_moves_on_edges_and_square_overrides_sim_actions(self):
        device = Mock()
        device.absinfo.return_value = AbsInfo(0,-1,1,0,0,0)

        def batch(*events):
            device.read_one.side_effect = [InputEvent(0,0,*event) for event in events] + [None]

        gamepad = SimGamepad('/dev/input/fake-dualsense')
        with patch('deploy.sim.gamepad.InputDevice', return_value=device) as open_device:
            batch((E.EV_ABS,E.ABS_HAT0Y,-1), (E.EV_ABS,E.ABS_HAT0Y,-1), (E.EV_ABS,E.ABS_HAT0Y,0),
                  (E.EV_ABS,E.ABS_HAT0Y,1), (E.EV_ABS,E.ABS_HAT0X,-1), (E.EV_ABS,E.ABS_HAT0X,1))
            self.assertEqual(gamepad.poll(), ['raise','lower','lower_fine','raise_fine'])
            batch((E.EV_KEY,E.BTN_SOUTH,1), (E.EV_KEY,E.BTN_LEFT,1), (E.EV_KEY,E.BTN_WEST,2))
            self.assertEqual(gamepad.poll(), [])
            batch((E.EV_ABS,E.ABS_HAT0X,-1), (E.EV_KEY,E.BTN_WEST,1))
            self.assertEqual(gamepad.poll(), ['reset'])
            open_device.assert_called_once_with('/dev/input/fake-dualsense', readonly=True)
        gamepad.close()
        device.close.assert_called_once()
