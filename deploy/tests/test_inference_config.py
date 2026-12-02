import argparse
from contextlib import redirect_stderr
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import onnx

from deploy.inference.config import DEFAULT_CONFIG, load_inference_settings, parse_config, require_robot_pd
from deploy.robots.t2 import T2Contract, hardware_position_limits
from deploy.bridges.t2_sdk import T2Interface
from booster_deploy.robots.t2 import T2_31DOF_CFG


class ConfigTests(unittest.TestCase):
    def test_read_only_sdk_interface_does_not_create_a_publisher(self):
        config = Mock(dof_names=T2_31DOF_CFG.joint_names)
        with patch('deploy.bridges.t2_sdk.sdk') as sdk:
            receiver = T2Interface(config, 0, '', read_only=True)
            sdk.ChannelFactory.Instance().Init.assert_called_once_with(0, '')
            sdk.B1LowStateSubscriber.return_value.InitChannel.assert_called_once()
            sdk.B1LowCmdPublisher.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'no motor-command publisher'):
                receiver.send_low_command(None, None, None)

    def test_yaml_and_cli_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'infer.yaml'
            path.write_text('bundle: yaml-model\ndomain_id: 12\nsim: true\npd:\n'
                            '  waist_roll_joint: {kp: 0, kd: null}\n')
            parser = argparse.ArgumentParser()
            parser.add_argument('--bundle')
            parser.add_argument('--domain-id', type=int, default=0)
            args = parse_config(parser, ['--config', str(path), '--bundle', 'cli-model'])
            self.assertEqual(args.bundle, 'cli-model')
            self.assertEqual(args.domain_id, 12)
            self.assertTrue(args.sim)
            self.assertIsNone(args.pd)

    def test_real_mode_without_pd_reports_an_error(self):
        cases = [('sim: false\n', []), ('sim: true\n', ['--source', 'robot']),
                 ('sim: false\npd: {}\n', [])]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'infer.yaml'
            for config, cli in cases:
                with self.subTest(config=config, cli=cli):
                    path.write_text('bundle: model\n' + config)
                    parser = argparse.ArgumentParser()
                    parser.add_argument('--bundle')
                    error = StringIO()
                    with redirect_stderr(error), self.assertRaises(SystemExit):
                        parse_config(parser, ['--config', str(path), *cli])
                    self.assertIn('sim: false requires pd in the configuration file', error.getvalue())

    def test_defaults_start_both_modes_without_a_bundle_argument(self):
        for source_args, sim in (([], True), (['--source', 'robot'], False)):
            with self.subTest(sim=sim):
                parser = argparse.ArgumentParser()
                parser.add_argument('--bundle')
                parser.add_argument('--log-file', type=Path)
                parser.add_argument('--depth-shm')
                parser.add_argument('--ps5-device')
                parser.add_argument('--domain-id', type=int)
                args = parse_config(parser, source_args)
                self.assertEqual(args.sim, sim)
                self.assertEqual(args.bundle, '.local/models/t2-student-31dof-booster-pd')
                self.assertEqual(args.log_file, Path('.local/inference.log'))
                self.assertIsNone(args.depth_shm)
                self.assertIsNone(args.ps5_device)
                self.assertIsNone(args.robot_ip)
                if sim:
                    self.assertIsNone(args.pd)
                else:
                    self.assertEqual(args.pd['waist_roll_joint']['kd'], 2.754549)

    def test_unknown_joint_or_invalid_gain_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'infer.yaml'
            for line in ('waist_rol_joint: {kp: 1, kd: 1}', 'waist_roll_joint: {kp: 1, kd: -1}',
                         'waist_roll_joint: {kp: 1, kd: .nan}', 'waist_roll_joint: {kp: 1, kd: true}',
                         'waist_roll_joint: {kp: 1}', 'waist_roll_joint: {kp: 1, kd: null}'):
                with self.subTest(line=line):
                    path.write_text(f'sim: false\npd:\n  {line}\n')
                    _, pd = load_inference_settings(path)
                    with self.assertRaisesRegex(ValueError, 'pd.waist_rol'):
                        require_robot_pd(pd)

    def contract(self, names, pd=None, **gains):
        model = onnx.ModelProto()
        metadata = {'joint_names': ','.join(names), 'default_joint_pos': ','.join(['0'] * len(names)),
                    'control_dt': '0.02', **gains}
        onnx.helper.set_model_props(model, metadata)
        with patch('deploy.robots.t2.onnx.load', return_value=model):
            return T2Contract.load('model', pd=pd)

    def packet(self, contract, *, damping=False, targets=None):
        config = contract.inference_config().robot
        self.assertEqual(config.stiff_startup_kp, contract.kp)
        self.assertEqual(config.stiff_startup_kd, contract.kd)
        self.assertEqual(config.num_joints, len(contract.names))
        interface = T2Interface.__new__(T2Interface)
        interface.robot_config = config
        interface.indices = list(contract.hardware_indices)
        interface.hardware_pd = contract.hardware_pd
        interface._kp_level = interface._kd_level = 1.
        interface.publisher = Mock()
        interface.publisher.Write.return_value = True
        zero = np.zeros(config.num_joints)
        override = zero if damping else None
        interface.send_low_command(zero if targets is None else targets, zero, zero, kp_override=override)
        return interface.publisher.Write.call_args.args[0].motor_cmd

    def test_sim_reads_checkpoint_gains_in_joint_order(self):
        names = [n for n in reversed(T2_31DOF_CFG.joint_names) if 'wrist' not in n]
        kp = list(map(str, np.arange(25) + 30.))
        kd = list(map(str, np.arange(25) * .1 + 1.))
        contract = self.contract(names, kp=','.join(kp), kd=','.join(kd))
        motors = self.packet(contract)
        np.testing.assert_allclose([motors[i].kp for i in contract.hardware_indices], list(map(float, kp)))
        np.testing.assert_allclose([motors[i].kd for i in contract.hardware_indices], list(map(float, kd)))

    def test_default_real_profile_covers_both_model_variants_without_checkpoint_gains(self):
        _, pd = load_inference_settings(DEFAULT_CONFIG)
        hardware = T2_31DOF_CFG.joint_names
        self.assertEqual(set(pd), set(hardware))
        self.assertEqual(pd['waist_roll_joint'], {'kp': 132.424295, 'kd': 2.754549})
        for locked in (True, False):
            with self.subTest(locked=locked):
                names = [n for n in reversed(hardware) if not locked or 'wrist' not in n]
                contract = self.contract(names, pd, kd='invalid checkpoint gain')
                motors = self.packet(contract)
                self.assertEqual(len(motors), 31)
                np.testing.assert_allclose([m.kp for m in motors], [pd[n]['kp'] for n in hardware])
                np.testing.assert_allclose([m.kd for m in motors], [pd[n]['kd'] for n in hardware])
                motors = self.packet(contract, damping=True)
                self.assertTrue(all(m.kp == 0. for m in motors))
                np.testing.assert_allclose([m.kd for m in motors], [pd[n]['kd'] for n in hardware])

    def test_real_mode_does_not_fill_missing_joint_from_checkpoint(self):
        names = T2_31DOF_CFG.joint_names
        _, pd = load_inference_settings(DEFAULT_CONFIG)
        del pd['waist_roll_joint']
        with self.assertRaisesRegex(ValueError, 'missing: waist_roll_joint'):
            self.contract(names, pd, kp=','.join(['1'] * len(names)), kd=','.join(['1'] * len(names)))

    def test_sim_requires_checkpoint_gains(self):
        names = T2_31DOF_CFG.joint_names
        with self.assertRaisesRegex(ValueError, 'missing checkpoint kp'):
            self.contract(names)

    def test_sdk_packet_clips_absolute_targets_by_serial_joint_limits(self):
        _, pd = load_inference_settings(DEFAULT_CONFIG)
        hardware = T2_31DOF_CFG.joint_names
        lower, upper = hardware_position_limits()
        np.testing.assert_allclose(np.rad2deg([lower[16], upper[16]]), [-43., 32.], atol=1e-4)
        for locked in (True, False):
            with self.subTest(locked=locked):
                names = [name for name in reversed(hardware) if not locked or 'wrist' not in name]
                contract = self.contract(names, pd)
                indices = list(contract.hardware_indices)
                within = (lower[indices] + upper[indices]) / 2
                for requested, expected in ((lower[indices] - 1., lower[indices]),
                                            (upper[indices] + 1., upper[indices]), (within, within)):
                    motors = self.packet(contract, targets=requested)
                    np.testing.assert_allclose([motors[i].q for i in indices], expected, atol=1e-7)
                    if locked:
                        fixed = [i for i, name in enumerate(hardware) if 'wrist' in name]
                        np.testing.assert_allclose([motors[i].q for i in fixed],
                                                   np.asarray(T2_31DOF_CFG.default_joint_pos)[fixed])
