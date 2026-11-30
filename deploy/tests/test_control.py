"""Ownership and motor-publication invariants; no robot or simulator required."""
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
from holosoma_inference.inputs.api.commands import StateCommand as C
from deploy.inference.runtime import PolicyRuntime, GatedInterface


def runtime():
    r = PolicyRuntime.__new__(PolicyRuntime)
    p = Mock()
    p.num_dofs = 25
    p._stiff_hold_kd = np.ones(25)
    p._damping_mode_active = False
    p.STIFF_BLEND_TICKS = 100
    p._stiff_blend_count = 0
    p._handle_stop_policy.side_effect = lambda: setattr(p, '_damping_mode_active', True)
    r.policy = p
    r.interface = Mock(enabled=False)
    r.interface.get_low_state.return_value = np.zeros((1, 60))
    r.depth = Mock()
    r.inputs = Mock(ready=True, hint="")
    r.inputs.poll_velocity.return_value = NS(lin_vel=(1., 0.), ang_vel=.2)
    r.inputs.poll_commands.return_value = []
    r.ownership = Mock()
    r.state = '只读准备'
    r.missing = []
    r.acquired = False
    r.takeover_attempted = False
    r.velocity = (0., 0., 0.)
    r.error = ''
    r._ready = Mock(return_value=[])
    r.refresh_status = Mock()
    r.contract = NS(control_dt=.01, bundle=Path("model"))
    return r


class ControlTests(unittest.TestCase):
    def take(self, r):
        r.step()
        r.inputs.poll_commands.return_value = ['takeover']; r.step()

    def test_preparation_is_inference_only_and_early_takeover_ignored(self):
        r = runtime()
        r.inputs.poll_commands.return_value = ['takeover']; r.step()
        self.assertEqual(r.state, '待接管')
        r.policy.rl_inference.assert_called_once()
        r.policy.policy_action.assert_not_called()
        r.interface.send_low_command.assert_not_called()
        r.ownership.acquire.assert_not_called()

    def test_takeover_requires_confirmation_before_publish(self):
        r = runtime()
        r.step()
        r.ownership.acquire.side_effect = RuntimeError('RPC rejected')
        with self.assertRaisesRegex(RuntimeError, 'RPC rejected'):
            r.inputs.poll_commands.return_value = ['takeover']; r.step()
        self.assertFalse(r.acquired)
        self.assertFalse(r.interface.enabled)
        r.interface.send_low_command.assert_not_called()

    def test_a_is_gated_by_completed_transition_and_b_wins(self):
        r = runtime(); self.take(r)
        self.assertEqual(r.state, '阻尼')
        r.inputs.poll_commands.return_value = [C.START]; r.step()
        self.assertEqual(r.state, '阻尼')
        r.inputs.poll_commands.return_value = [C.INIT]; r.step()
        self.assertEqual(r.state, '站姿过渡')
        r.inputs.poll_commands.return_value = [C.START]; r.step()
        self.assertEqual(r.state, '站姿过渡')
        r.policy._stiff_blend_count = 101; r.step()
        self.assertEqual(r.state, '站姿保持')
        r.step(); self.assertEqual(r.state, 'Policy 运行')
        r.inputs.poll_commands.return_value = [C.START, C.INIT, C.STOP]; r.step()
        self.assertEqual(r.state, '阻尼')
        self.assertEqual(r.velocity, (0., 0., 0.))

    def test_fault_damps_without_state_reads_and_does_not_resume(self):
        r = runtime(); self.take(r)
        r.interface.get_low_state.reset_mock()
        r.fault(TimeoutError('depth stale'))
        r.interface.get_low_state.assert_not_called()
        self.assertEqual(r.state, '异常')
        r.inputs.poll_commands.return_value = [C.START]; r.step()
        self.assertEqual(r.state, '异常')
        r.inputs.poll_commands.return_value = [C.STOP]; r.step()
        self.assertEqual(r.state, '阻尼')

    def test_missing_controller_blocks_takeover_and_hotplug_still_requires_takeover(self):
        import time
        r = runtime()
        r._ready = PolicyRuntime._ready.__get__(r)
        r.interface.receive_count = 1
        r.interface.receive_stamp = time.monotonic()
        r.depth.frame = np.zeros((1,1,58,87))
        r.depth.stamp = time.monotonic()
        r.inputs.ready = False
        r.inputs.poll_commands.return_value = ['takeover']; r.step()
        self.assertEqual(r.state, '只读准备')
        self.assertIn('遥控器', r.missing)
        r.policy.rl_inference.assert_not_called()
        r.interface.send_low_command.assert_not_called()
        r.inputs.ready = True
        r.inputs.poll_commands.return_value = ['takeover']; r.step()
        self.assertEqual(r.state, '待接管')
        r.ownership.acquire.assert_not_called()
        r.inputs.poll_commands.return_value = ['takeover']; r.step()
        self.assertEqual(r.state, '阻尼')
        r.inputs.ready = False
        r.inputs.poll_commands.return_value = []
        with self.assertRaises(TimeoutError) as error:
            r.step()
        r.fault(error.exception)
        self.assertEqual(r.state, '异常')
        r.inputs.ready = True
        r.step()
        self.assertEqual(r.state, '异常')

    def test_lock_releases_ownership_and_closes_gate(self):
        r = runtime(); self.take(r)
        r.step()
        r.ownership.release.assert_called_once()
        self.assertFalse(r.acquired)
        self.assertFalse(r.interface.enabled)
        self.assertEqual(r.state, '待接管')
        r.inputs.zero.assert_called_once()

    def test_failed_release_keeps_damping_available(self):
        r = runtime(); self.take(r)
        r.ownership.release.side_effect = RuntimeError('release rejected')
        with self.assertRaisesRegex(RuntimeError, 'release rejected'):
            r.step()
        self.assertTrue(r.acquired)
        self.assertTrue(r.interface.enabled)
        r.fault(RuntimeError('release rejected'))
        self.assertEqual(r.state, '异常')

    def test_gate_rejects_motor_publish(self):
        g = GatedInterface.__new__(GatedInterface)
        with self.assertRaisesRegex(RuntimeError, 'before confirmed takeover'):
            g.send_low_command(None, None, None)

    def test_readonly_exit_does_not_command_or_release(self):
        r = runtime(); r.stop()
        r.interface.send_low_command.assert_not_called()
        r.ownership.release.assert_not_called()

    def test_acquired_exit_damps_and_releases(self):
        r = runtime(); self.take(r); r.stop()
        r.ownership.release.assert_called_once()
        self.assertFalse(r.interface.enabled)
        kw = r.interface.send_low_command.call_args.kwargs
        self.assertFalse(np.any(kw['kp_override']))
        self.assertTrue(np.all(kw['kd_override']>0))

    def test_polling_does_not_create_received_frequency(self):
        r = runtime()
        r.refresh_status = PolicyRuntime.refresh_status.__get__(r)
        r.interface.receive_count = r.depth.receive_count = r.inputs.receive_count = 7
        r.policy.inference_count = 1
        r.policy.inference_ms = 2
        r.policy.active_velocity_command_idx = 0
        r.policy.SPEED_MODE_LABELS = ['LOW']
        r.policy.speed_mode = 0
        r.interface.receive_stamp = 0
        r.depth.stamp = 0
        r.ownership.label = 'test'
        r.samples = deque()
        for _ in range(4):r.refresh_status()
        self.assertEqual(r.status['rates'], [0.]*4)


if __name__ == '__main__':
    unittest.main()
