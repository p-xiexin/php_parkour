"""Read-only measurement model. Unknown world state stays unknown on hardware."""
from collections import deque
import time

import mujoco
import numpy as np
import zmq
from scipy.spatial.transform import Rotation
from booster_deploy.robots.t2 import T2_31DOF_CFG
from deploy.bridges.depth import DepthSubscriber


class RobotState:
    def __init__(self, model, sdk, source, depth_endpoint, world_endpoint=None):
        self.model, self.sdk, self.source = model, sdk, source
        self.data = mujoco.MjData(model)
        self.names = T2_31DOF_CFG.joint_names
        self.addresses = [model.joint(n).qposadr[0] for n in self.names]
        self.limits = np.rad2deg([model.joint(n).range for n in self.names]).tolist()
        self.depth = DepthSubscriber(depth_endpoint)
        self.world_socket = None
        if source == 'sim':
            self.world_socket = zmq.Context.instance().socket(zmq.SUB)
            self.world_socket.setsockopt(zmq.CONFLATE, 1)
            self.world_socket.setsockopt(zmq.SUBSCRIBE, b'')
            self.world_socket.connect(world_endpoint)
        self.world = None
        self.world_count = 0
        self.samples = deque()
        self.events = deque(maxlen=100)
        self.previous_states = {}
        self.pose_count = 0

    def read(self):
        now = time.monotonic()
        sdk = self.sdk.snapshot()
        self.depth.poll()
        if self.world_socket is not None and self.world_socket.poll(0):
            self.world = self.world_socket.recv_json()
            self.world_count += 1
        counts = [sdk['state_count'], sdk['command_count'], self.depth.receive_count, self.world_count]
        self.samples.append((now, counts))
        while len(self.samples)>2 and self.samples[1][0] < now-1:
            self.samples.popleft()
        t, previous = self.samples[0]
        rates = [(a-b)/(now-t) if now>t else 0. for a,b in zip(counts, previous)]
        ages = [sdk['state_age'], sdk['command_age'], now-self.depth.stamp if self.depth.frame is not None else None,
                now-self.world['stamp'] if self.world else None]
        streams = {}
        for key, count, age, hz in zip(('state','command','depth','world'), counts, ages, rates):
            status = 'absent' if age is None else ('stale' if age>.5 else 'live')
            streams[key] = dict(count=count, hz=hz, age_ms=age*1000 if age is not None else None, status=status)
            if self.previous_states.get(key) != status:
                self.events.append(f'{time.strftime("%H:%M:%S", time.gmtime())} UTC | {key}: {status}')
                self.previous_states[key] = status
        feedback = np.asarray(sdk['joints']) if streams['state']['status']=='live' else None
        if feedback is not None and (feedback.shape != (31,3) or not np.isfinite(feedback).all()):
            raise ValueError('Invalid T2 SDK joint feedback; expected 31 finite q/dq/tau values')
        # SERIAL = 1 in the official Booster SDK. Parallel commands are not serial joint targets.
        command = np.asarray(sdk['command']) if streams['command']['status']=='live' and sdk['command_type']==1 else None
        if command is not None and (command.shape != (31,5) or not np.isfinite(command).all()):
            raise ValueError('Invalid T2 serial joint command')
        world = self.world if self.source=='sim' and streams['world']['status']=='live' else None
        position = world['position'] if world else None
        display_position = position if position is not None else [0.,0.,1.]
        pose = None
        if feedback is not None and sdk['state_count'] != self.pose_count:
            self.pose_count = sdk['state_count']
            self.data.qpos[:3] = display_position
            self.data.qpos[3:7] = Rotation.from_euler('xyz', sdk['rpy']).as_quat(scalar_first=True)
            self.data.qpos[self.addresses] = feedback[:,0]
            mujoco.mj_forward(self.model, self.data)
            pose = dict(stamp=now, position=display_position, position_known=position is not None,
                        bodies=dict(position=self.data.xpos.tolist(),quaternion=self.data.xquat.tolist()))
        pixels = None
        if self.depth.frame is not None:
            pixels = np.round((self.depth.frame.reshape(58,87)+.5)*2.7+.3,3).tolist()
        state = dict(stamp=now, source=self.source, streams=streams,
                     robot=dict(world_position=position,
                                rpy_deg=np.rad2deg(sdk['rpy']).tolist() if feedback is not None else None,
                                gyro=sdk['gyro'] if feedback is not None else None,
                                acceleration=sdk['acc'] if feedback is not None else None),
                     joints=dict(names=self.names, limits=self.limits,
                                 actual=np.rad2deg(feedback[:,0]).tolist() if feedback is not None else None,
                                 velocity=feedback[:,1].tolist() if feedback is not None else None,
                                 effort=feedback[:,2].tolist() if feedback is not None else None,
                                 target=np.rad2deg(command[:,0]).tolist() if command is not None else None),
                     depth=dict(pixels=pixels), world=world, events=list(self.events),
                     command_type=sdk['command_type'] if sdk['command_count'] else None)
        return state, pose

    def close(self):
        self.depth.close()
        if self.world_socket is not None:
            self.world_socket.close(linger=0)
