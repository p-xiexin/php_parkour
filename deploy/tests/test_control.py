"""Ownership and motor-publication invariants; no robot or simulator required."""
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch
import booster_robotics_sdk_python as sdk
import numpy as np
from deploy.inference.inputs import Request
from deploy.inference.console import Dashboard
from deploy.inference.inputs import PS5Input
from deploy.inference.policy import Policy, JointCommand
from deploy.inference.fsm import FSM, Mode
from deploy.inference.run import prepare, run_task, tick
from deploy.inference.runtime import ControlAccess, Session, GatedInterface
from deploy.bridges.t2_sdk import BoosterOwnership
from deploy.sim.control import SimulatorOwnership


def runtime():
    policy = Mock(spec=Policy)
    policy.num_dofs = 25
    policy._stiff_hold_kd = np.ones(25)
    policy._damping_mode_active = False
    policy._handle_stop_policy.side_effect = lambda: setattr(policy, '_damping_mode_active', True)
    policy.damping_command.side_effect = lambda: Policy.damping_command(policy)
    policy.ramp_done = False
    policy.use_policy_action = True
    zero = np.zeros(25)
    policy.standing_command.return_value = JointCommand(zero, zero, zero)
    policy.decode_action.return_value = JointCommand(zero, zero, zero)
    policy.measure_inference.side_effect = nullcontext
    policy.latency_tracker = Mock()
    policy.latency_tracker.measure.side_effect = lambda _: nullcontext()

    io = Session(None, .01, Mock(access=ControlAccess.LOCKED), Mock(), Mock(ready=True, hint=''), Mock())
    io.interface.get_low_state.return_value = np.zeros((1, 60))
    io.inputs.poll_velocity.return_value = NS(lin_vel=(1., 0.), ang_vel=.2)
    io.inputs.poll_commands.return_value = []
    io.inputs.poll.side_effect = lambda: PS5Input.poll(io.inputs)
    io.missing_inputs = Mock(return_value=[])
    return FSM(), policy, io


class ControlTests(unittest.TestCase):
    def take(self, fsm, policy, io):
        io.inputs.poll_commands.return_value = [Request.TOGGLE_CONTROL]
        tick(fsm, policy, io)

    def test_preparation_is_inference_only_and_early_takeover_ignored(self):
        fsm, policy, io = runtime()
        io.missing_inputs.side_effect = [['深度'], []]
        pending_edges = [Request.TOGGLE_CONTROL]
        io.inputs.poll_commands.side_effect = lambda: [pending_edges.pop()] if pending_edges else []
        policy.rl_inference.side_effect = lambda _: pending_edges.append(Request.TOGGLE_CONTROL)
        trace = Mock()
        trace.attach_mock(policy.reset_history, 'reset_history')
        trace.attach_mock(policy.rl_inference, 'rl_inference')

        prepare(policy, io, Mock())

        self.assertEqual(trace.mock_calls, [
            call.reset_history(), call.rl_inference(io.interface.get_low_state.return_value), call.reset_history(),
        ])
        self.assertEqual(io.missing_inputs.call_count, 2)
        io.missing_inputs.side_effect = None
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode, Mode.WAIT)
        policy.rl_inference.assert_called_once()
        policy.decode_action.assert_not_called()
        io.interface.send_low_command.assert_not_called()
        io.ownership.acquire.assert_not_called()
        pending_edges.append(Request.TOGGLE_CONTROL)
        tick(fsm, policy, io)
        io.ownership.acquire.assert_called_once_with()

    def test_warmup_failure_never_enters_control_loop(self):
        _, policy, io = runtime()
        policy.rl_inference.side_effect = ValueError('invalid warmup output')
        with patch('deploy.inference.run.tick', side_effect=AssertionError('control started')) as control_tick, \
                patch('deploy.inference.run.signal.signal'), self.assertRaisesRegex(ValueError, 'invalid warmup output'):
            run_task(policy, io, Mock())
        control_tick.assert_not_called()
        io.interface.send_low_command.assert_not_called()
        io.ownership.release.assert_not_called()

    def test_takeover_requires_confirmation_before_publish(self):
        fsm, policy, io = runtime()
        tick(fsm, policy, io)
        io.ownership.acquire.side_effect = RuntimeError('RPC rejected')
        with self.assertRaisesRegex(RuntimeError, 'RPC rejected'):
            io.inputs.poll_commands.return_value = [Request.TOGGLE_CONTROL]
            tick(fsm, policy, io)
        self.assertFalse(io.custom_confirmed)
        self.assertEqual(io.interface.access, ControlAccess.ARMED)
        io.interface.send_low_command.assert_not_called()

    def test_a_is_gated_by_completed_transition_and_b_wins(self):
        fsm, policy, io = runtime()
        self.take(fsm, policy, io)
        self.assertEqual(fsm.mode.value, '阻尼')
        io.inputs.poll_commands.return_value = [Request.POLICY]
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode.value, '阻尼')
        io.inputs.poll_commands.return_value = [Request.STAND]
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode.value, '站姿过渡')
        io.inputs.poll_commands.return_value = [Request.POLICY]
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode.value, '站姿过渡')
        policy.ramp_done = True
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode.value, '站姿保持')
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode.value, 'Policy 运行')
        io.inputs.poll_commands.return_value = [Request.POLICY, Request.STAND, Request.DAMPING]
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode.value, '阻尼')
        self.assertEqual(fsm.velocity, (0., 0., 0.))

    def test_first_policy_tick_seeds_history_before_inference_and_send(self):
        fsm, policy, io = runtime()
        self.take(fsm, policy, io)
        fsm.mode = Mode.STAND_HOLD
        io.inputs.poll_commands.return_value = [Request.POLICY]
        seed, observation_state = np.ones((1, 60)), np.full((1, 60), 2.)
        io.interface.get_low_state.side_effect = [seed, observation_state]
        trace = Mock()
        for name in ('reset_history', 'prepare_obs_for_rl', 'infer_action', 'remember_action', 'decode_action'):
            trace.attach_mock(getattr(policy, name), name)
        trace.attach_mock(io.interface.send_low_command, 'send_low_command')

        tick(fsm, policy, io)

        self.assertEqual([event[0] for event in trace.mock_calls], [
            'reset_history', 'prepare_obs_for_rl', 'infer_action', 'remember_action', 'decode_action', 'send_low_command',
        ])
        self.assertIs(policy.reset_history.call_args.args[0], seed)
        self.assertIs(policy.prepare_obs_for_rl.call_args.args[0], observation_state)
        action = policy.infer_action.return_value
        policy.remember_action.assert_called_once_with(action)
        policy.decode_action.assert_called_once_with(action)

    def test_repeated_stand_button_restarts_ramp_and_hold_requires_successful_send(self):
        fsm, policy, io = runtime()
        self.take(fsm, policy, io)
        io.inputs.poll_commands.return_value = [Request.STAND]
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode, Mode.STAND_RAMP)

        policy.ramp_done = True
        io.interface.send_low_command.side_effect = RuntimeError('publish failed')
        with self.assertRaisesRegex(RuntimeError, 'publish failed'):
            tick(fsm, policy, io)
        self.assertEqual(policy._handle_init_state.call_count, 2)
        self.assertEqual(fsm.mode, Mode.STAND_RAMP)

    def test_control_error_ends_loop_and_damps_without_state_reads(self):
        fsm, policy, io = runtime()
        self.take(fsm, policy, io)
        io.inputs.poll_commands.return_value = []
        io.missing_inputs.return_value = ['深度']
        io.inputs.poll.reset_mock()
        io.interface.get_low_state.reset_mock()
        policy.damping_command.reset_mock()
        ui = Mock()
        ui.update.side_effect = AssertionError('Control loop continued after error')

        with patch('deploy.inference.run.prepare'), patch('deploy.inference.run.FSM', return_value=fsm), \
                patch('deploy.inference.run.signal.signal'), \
                self.assertRaisesRegex(TimeoutError, '深度'):
            run_task(policy, io, ui)

        io.inputs.poll.assert_called_once_with()
        io.interface.get_low_state.assert_not_called()
        policy.damping_command.assert_called()
        io.ownership.release.assert_called_once_with()
        self.assertEqual(io.access, ControlAccess.LOCKED)

    def test_depth_heartbeat_falls_back_to_stand_with_policy_mode_displayed(self):
        fsm, policy, io = runtime()
        self.take(fsm, policy, io)
        fsm.mode = Mode.POLICY
        io.inputs.poll_commands.return_value = []
        io.interface.send_low_command.reset_mock()
        policy._check_depth_liveness.side_effect = lambda: setattr(policy, 'use_policy_action', False)

        tick(fsm, policy, io)

        self.assertEqual(fsm.mode, Mode.POLICY)
        policy.standing_command.assert_called_once_with(io.interface.get_low_state.return_value)
        policy.prepare_obs_for_rl.assert_not_called()
        io.interface.send_low_command.assert_called_once()

    def test_missing_controller_blocks_takeover_and_hotplug_still_requires_takeover(self):
        import time
        fsm, policy, io = runtime()
        del io.missing_inputs
        io.interface.receive_count = 1
        io.interface.receive_stamp = time.monotonic()
        io.depth.frame = np.zeros((1,1,58,87))
        io.depth.stamp = time.monotonic()
        io.inputs.ready = False
        io.inputs.poll_commands.return_value = [Request.TOGGLE_CONTROL]
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode, Mode.WAIT)
        self.assertIn('遥控器', fsm.missing)
        policy.rl_inference.assert_not_called()
        io.interface.send_low_command.assert_not_called()
        io.inputs.ready = True
        io.inputs.poll_commands.return_value = []
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode, Mode.WAIT)
        policy.rl_inference.assert_not_called()
        io.ownership.acquire.assert_not_called()
        io.inputs.poll_commands.return_value = [Request.TOGGLE_CONTROL]
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode.value, '阻尼')
        io.inputs.ready = False
        io.inputs.poll_commands.return_value = []
        with self.assertRaisesRegex(TimeoutError, '遥控器'):
            tick(fsm, policy, io)

    def test_lock_releases_ownership_and_closes_gate(self):
        fsm, policy, io = runtime()
        self.take(fsm, policy, io)
        tick(fsm, policy, io)
        io.ownership.release.assert_called_once()
        self.assertFalse(io.custom_confirmed)
        self.assertEqual(io.interface.access, ControlAccess.LOCKED)
        self.assertEqual(fsm.mode.value, '待接管')
        io.inputs.zero.assert_called_once()

    def test_walk_ignores_policy_and_remains_steerable_until_damping(self):
        fsm, policy, io = runtime()
        io.ownership = BoosterOwnership.__new__(BoosterOwnership)
        client = io.ownership.client = Mock()
        client.SetCustomModeEntryPolicy.return_value = None
        client.ChangeMode.return_value = None
        client.GetMode.return_value = NS(mode=sdk.RobotMode.kCustom)
        client.SendApiRequestFireAndForget.return_value = 0
        io.ownership.pending_mode = io.ownership.mode_report = None
        self.take(fsm, policy, io)
        io.interface.send_low_command.reset_mock()
        io.inputs.poll_commands.return_value = [Request.WALK]
        tick(fsm, policy, io)
        io.ownership._on_mode(NS(current_mode=int(sdk.RobotMode.kWalking)))
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode, Mode.WALK)
        self.assertFalse(io.custom_confirmed)
        self.assertEqual(io.access, ControlAccess.ARMED)
        for requests in ([], [Request.POLICY]):
            with self.subTest(requests=requests):
                client.reset_mock()
                io.inputs.poll_commands.return_value = requests
                tick(fsm, policy, io)
                self.assertEqual(fsm.mode, Mode.WALK)
                self.assertIsNone(io.pending_mode)
                self.assertEqual(client.mock_calls, [call.MoveCommand(.3, 0., .1)])
                io.interface.send_low_command.assert_not_called()
        io.inputs.poll_commands.return_value = [Request.DAMPING]
        tick(fsm, policy, io)
        io.ownership._on_mode(NS(current_mode=int(sdk.RobotMode.kDamping)))
        io.inputs.poll_commands.return_value = []
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode, Mode.OFFICIAL_DAMPING)
        io.interface.send_low_command.assert_not_called()

    def test_circle_supersedes_unconfirmed_walk(self):
        fsm, policy, io = runtime()
        io.ownership = Mock(spec=BoosterOwnership)
        self.take(fsm, policy, io)
        io.interface.send_low_command.reset_mock()
        io.inputs.poll_commands.return_value = [Request.WALK]
        tick(fsm, policy, io)
        io.inputs.poll_commands.return_value = [Request.DAMPING, Request.WALK]
        tick(fsm, policy, io)
        self.assertEqual(io.ownership.request_mode.call_args_list, [
            call(sdk.RobotMode.kWalking), call(sdk.RobotMode.kDamping)])
        io.ownership.poll_mode.assert_not_called()
        io.interface.send_low_command.assert_not_called()

    def test_square_is_ignored_while_locked_and_by_sim_infer(self):
        fsm, policy, io = runtime()
        io.ownership = Mock(spec=BoosterOwnership)
        io.inputs.poll_commands.return_value = [Request.WALK]
        tick(fsm, policy, io)
        tick(fsm, policy, io)
        io.ownership.request_mode.assert_not_called()
        io.ownership = Mock(spec=SimulatorOwnership)
        io.ownership.poll_reset.return_value = False
        self.take(fsm, policy, io)
        io.inputs.poll_commands.return_value = [Request.WALK]
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode, Mode.CUSTOM_DAMPING)
        self.assertTrue(io.custom_confirmed)

    def test_sim_reset_closes_gate_and_discards_same_tick_takeover(self):
        fsm, policy, io = runtime()
        io.ownership = Mock(spec=SimulatorOwnership)
        io.ownership.poll_reset.return_value = False
        self.take(fsm, policy, io)
        self.assertTrue(io.custom_confirmed)
        io.interface.send_low_command.reset_mock()
        io.ownership.poll_reset.return_value = True
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode, Mode.WAIT)
        self.assertFalse(io.custom_confirmed)
        self.assertEqual(io.interface.access, ControlAccess.LOCKED)
        io.inputs.zero.assert_called_once()
        io.interface.send_low_command.assert_not_called()
        io.ownership.release.assert_not_called()
        self.assertEqual(io.ownership.acquire.call_count, 1)
        io.ownership.poll_reset.return_value = False
        io.inputs.poll_commands.return_value = []
        tick(fsm, policy, io)
        self.assertEqual(fsm.mode.value, '待接管')
        io.inputs.poll_commands.return_value = [Request.TOGGLE_CONTROL]
        tick(fsm, policy, io)
        self.assertTrue(io.custom_confirmed)
        self.assertEqual(io.ownership.acquire.call_count, 2)
        policy.rl_inference.assert_not_called()

    def test_shutdown_retries_failed_release_and_control_error_propagates(self):
        fsm, policy, io = runtime()
        self.take(fsm, policy, io)
        io.ownership.release.side_effect = [RuntimeError('release rejected'), None]
        io.inputs.poll.reset_mock()
        ui = Mock()
        ui.update.side_effect = AssertionError('Control loop continued after failed release')

        with patch('deploy.inference.run.prepare'), patch('deploy.inference.run.FSM', return_value=fsm), \
                patch('deploy.inference.run.signal.signal'), \
                self.assertRaisesRegex(RuntimeError, 'release rejected'):
            run_task(policy, io, ui)

        io.inputs.poll.assert_called_once_with()
        self.assertEqual(io.ownership.release.call_count, 2)
        self.assertEqual(io.access, ControlAccess.LOCKED)

    def test_gate_rejects_motor_publish(self):
        g = GatedInterface.__new__(GatedInterface)
        with self.assertRaisesRegex(RuntimeError, 'before confirmed takeover'):
            g.send_low_command(None, None, None)

    def test_readonly_exit_does_not_command_or_release(self):
        _, policy, io = runtime()
        io.shutdown(policy)
        io.interface.send_low_command.assert_not_called()
        io.ownership.release.assert_not_called()

    def test_acquired_exit_damps_and_releases(self):
        fsm, policy, io = runtime()
        self.take(fsm, policy, io)
        io.shutdown(policy)
        io.ownership.release.assert_called_once()
        self.assertEqual(io.interface.access, ControlAccess.LOCKED)
        kw = io.interface.send_low_command.call_args.kwargs
        self.assertFalse(np.any(kw['kp_override']))
        self.assertTrue(np.all(kw['kd_override']>0))

    def test_polling_does_not_create_received_frequency(self):
        fsm, policy, io = runtime()
        dashboard = Dashboard()
        io.interface.receive_count = io.depth.receive_count = io.inputs.receive_count = 7
        policy.inference_count = 1
        policy.inference_ms = 2
        io.ownership.label = 'test'
        for _ in range(4):
            dashboard.update(fsm, policy, io)
        self.assertEqual(dashboard.status['rates'], [0.]*4)


class BoosterOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.ownership = BoosterOwnership.__new__(BoosterOwnership)
        self.ownership.client = self.client = Mock()

    def test_python_void_returns_still_require_mode_confirmation(self):
        self.client.SetCustomModeEntryPolicy.return_value = None
        self.client.ChangeMode.return_value = None
        self.client.GetMode.side_effect = [NS(mode=sdk.RobotMode.kCustom), NS(mode=sdk.RobotMode.kDamping)]
        self.ownership.acquire()
        self.ownership.release()
        self.assertEqual(self.client.mock_calls, [
            call.SetCustomModeEntryPolicy(sdk.CustomModeEntryPolicy.kZeroTorque),
            call.ChangeMode(sdk.RobotMode.kCustom), call.GetMode(),
            call.ChangeMode(sdk.RobotMode.kDamping), call.GetMode(),
        ])

    def test_entry_policy_error_blocks_custom_mode(self):
        self.client.SetCustomModeEntryPolicy.side_effect = RuntimeError('RPC rejected')
        with self.assertRaisesRegex(RuntimeError, 'RPC rejected'):
            self.ownership.acquire()
        self.client.ChangeMode.assert_not_called()

    def test_void_change_mode_does_not_skip_confirmation_timeout(self):
        self.client.ChangeMode.return_value = None
        self.client.GetMode.return_value = NS(mode=sdk.RobotMode.kDamping)
        with patch('deploy.bridges.t2_sdk.time.monotonic', side_effect=[0., 0., 3.1]), \
             patch('deploy.bridges.t2_sdk.time.sleep'):
            with self.assertRaisesRegex(TimeoutError, 'mode confirmation timed out'):
                self.ownership._change_mode(sdk.RobotMode.kCustom)


if __name__ == '__main__':
    unittest.main()
