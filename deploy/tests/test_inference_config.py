import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from deploy.inference.run import parse_config
from deploy.robots.t2 import T2Contract
from deploy.bridges.t2_sdk import T2Interface
from booster_deploy.robots.t2 import T2_31DOF_CFG


class ConfigTests(unittest.TestCase):
    def test_yaml_and_cli_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'infer.yaml'
            path.write_text('bundle: yaml-model\ndomain_id: 12\n')
            parser=argparse.ArgumentParser()
            parser.add_argument('--bundle')
            parser.add_argument('--domain-id',type=int,default=0)
            args=parse_config(parser,['--config',str(path),'--bundle','cli-model'])
            self.assertEqual(args.bundle,'cli-model')
            self.assertEqual(args.domain_id,12)

    def test_pd_is_not_a_yaml_option(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'infer.yaml'
            path.write_text('bundle: model\npd: {}\n')
            parser=argparse.ArgumentParser()
            parser.add_argument('--bundle')
            parser.error=Mock(side_effect=ValueError)
            with self.assertRaises(ValueError):
                parse_config(parser,['--config',str(path)])

    def test_checkpoint_pd_reaches_sdk_in_joint_order(self):
        names=tuple(reversed([n for n in T2_31DOF_CFG.joint_names if 'wrist' not in n]))
        indices=tuple(T2_31DOF_CFG.joint_names.index(n) for n in names)
        kp=tuple(np.arange(25)+30.)
        kd=tuple(np.arange(25)*.1+1.)
        contract=T2Contract(Path('model'),names,indices,(0.,)*25,kp,kd,.02)
        config=contract.inference_config().robot
        interface=T2Interface.__new__(T2Interface)
        interface.robot_config=config
        interface.indices=list(indices)
        interface._kp_level=interface._kd_level=1.
        interface.publisher=Mock()
        interface.publisher.Write.return_value=True
        interface.send_low_command(np.zeros(25),np.zeros(25),np.zeros(25))
        motors=interface.publisher.Write.call_args.args[0].motor_cmd
        np.testing.assert_allclose([motors[i].kp for i in indices],kp)
        np.testing.assert_allclose([motors[i].kd for i in indices],kd)
        self.assertEqual(config.stiff_startup_kp,kp)
        self.assertEqual(config.stiff_startup_kd,kd)
