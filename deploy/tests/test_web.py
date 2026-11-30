"""Unknown measurements and stale-stream semantics for the read-only Web backend."""
import unittest
import numpy as np
from deploy.robots.scene import make_scene
from deploy.web.state import RobotState


class SDK:
    def __init__(self):
        self.value=dict(state_count=1,command_count=0,state_age=.01,command_age=None,
                        joints=np.zeros((31,3)).tolist(),rpy=[0,0,0],gyro=[0,0,0],acc=[0,0,9.8],
                        command=[],command_type=-1)
    def snapshot(self):return self.value


class WebStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.model=make_scene()

    def setUp(self):
        self.sdk=SDK()
        self.reader=RobotState(self.model,self.sdk,'robot','ipc:///tmp/php-web-test-no-camera')

    def tearDown(self):self.reader.close()

    def test_robot_has_no_fabricated_position_or_contact(self):
        state,pose=self.reader.read()
        self.assertIsNone(state['robot']['world_position'])
        self.assertIsNone(state['world'])
        self.assertFalse(pose['position_known'])
        self.assertIsNone(state['joints']['target'])
        self.assertIsNone(self.reader.world_socket)
        self.assertEqual(len(state['joints']['actual']),31)

    def test_stale_state_is_not_refreshed_by_polling(self):
        self.reader.read()
        self.sdk.value['state_age']=1
        state,pose=self.reader.read()
        self.assertEqual(state['streams']['state']['status'],'stale')
        self.assertIsNone(state['joints']['actual'])
        self.assertIsNone(pose)
        self.assertEqual(state['streams']['state']['hz'],0.)

    def test_commands_require_serial_type_and_freshness(self):
        self.sdk.value.update(command_count=1,command_age=.01,command_type=1,command=np.zeros((31,5)).tolist())
        state,_=self.reader.read()
        self.assertEqual(len(state['joints']['target']),31)
        self.sdk.value['command_type']=0
        self.assertIsNone(self.reader.read()[0]['joints']['target'])
        self.sdk.value.update(command_type=1,command_age=1.)
        self.assertIsNone(self.reader.read()[0]['joints']['target'])


if __name__=='__main__':unittest.main()
