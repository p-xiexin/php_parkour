"""Unknown measurements and stale-stream semantics for the read-only Web backend."""
import unittest
from unittest.mock import patch
import time
import uuid
import numpy as np
from deploy.bridges.depth import DepthSharedMemoryWriter
from deploy.robots.scene import make_scene
from deploy.web.server import WebServer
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
        self.reader=RobotState(self.model,self.sdk,'robot','php_web_test_no_camera')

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

    def test_web_displays_raw_shared_memory_depth(self):
        name='php_web_depth_'+uuid.uuid4().hex
        writer=DepthSharedMemoryWriter(name)
        reader=RobotState(self.model,self.sdk,'robot',name)
        try:
            writer.publish(np.full((60,106),1.25,np.float32),stamp=time.monotonic())
            state,_=reader.read()
            self.assertEqual(state['streams']['depth']['status'],'live')
            self.assertEqual((len(state['depth']['pixels']),len(state['depth']['pixels'][0])),(60,106))
            self.assertEqual(state['depth']['pixels'][0][0],1.25)
        finally:
            reader.close();writer.close()

    def open_dashboard(self, source):
        with patch('deploy.web.server.RobotScene'):
            dashboard = WebServer(self.model, '127.0.0.1', 0, source)
        self.addCleanup(dashboard.close)
        return dashboard

    def test_depth_panel_marks_missing_stale_and_new_frames(self):
        dashboard = self.open_dashboard('robot')
        state, pose = self.reader.read()
        dashboard.publish(state, pose, update_status=True)
        self.assertTrue(dashboard.no_image.visible)
        self.assertFalse(dashboard.image.visible)
        self.assertIsNone(dashboard.sim_controls)

        state['depth']['pixels'] = np.array([[0.3, 3.0]], dtype=np.float32)
        depth = state['streams']['depth']
        depth.update(count=1, status='live', age_ms=3.)
        dashboard.publish(state, None, update_status=True)
        self.assertTrue(dashboard.image.visible)
        self.assertFalse(dashboard.no_image.visible)
        displayed = dashboard.image.image
        self.assertEqual(tuple(displayed[0, 0]), (255, 255, 255))
        self.assertEqual(tuple(displayed[0, -1]), (0, 0, 0))

        depth.update(status='stale', age_ms=650.)
        dashboard.publish(state, None, update_status=True)
        self.assertIn('Stale', dashboard.depth_panel.label)
        self.assertIs(dashboard.image.image, displayed)

        state['depth']['pixels'] = np.array([[3.0, 0.3]], dtype=np.float32)
        depth.update(count=2, status='live', age_ms=1.)
        dashboard.publish(state, None, update_status=True)
        self.assertEqual(dashboard.depth_panel.label, 'Depth')
        self.assertEqual(tuple(dashboard.image.image[0, 0]), (0, 0, 0))

    def test_sim_controls_require_a_live_world_stream(self):
        dashboard = self.open_dashboard('sim')
        state, _ = self.reader.read()
        state['source'] = 'sim'
        self.assertFalse(dashboard.sim_controls.visible)
        for status in ('absent', 'live', 'stale', 'live'):
            with self.subTest(status=status):
                state['streams']['world']['status'] = status
                dashboard.publish(state, None, update_status=True)
                self.assertEqual(dashboard.sim_controls.visible, status == 'live')


if __name__=='__main__':unittest.main()
