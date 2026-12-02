"""SDK/camera Web service with local simulation harness and reset controls."""
import argparse
from contextlib import closing
from pathlib import Path
import time

import mujoco
from booster_sdk_transport import StateSubscriber
from deploy.bridges.dds_profiles import has_booster_profile
from deploy.bridges.depth import ROBOT_DEPTH_SHM, SIM_DEPTH_SHM
from deploy.web.state import RobotState
from deploy.robots.scene import make_scene, TEST_COURSE
from deploy.robots.t2 import T2_MJCF_PATH
from deploy.web.server import WebServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=('sim','robot'), required=True)
    parser.add_argument('--interface', help='Local DDS interface IPv4; omit to use the robot DDS XML profile')
    parser.add_argument('--domain-id', type=int)
    parser.add_argument('--depth-shm', help='Raw depth shared memory (defaults to the selected source)')
    parser.add_argument('--world-endpoint', default='ipc:///tmp/php-t2-world.sock')
    parser.add_argument('--terrain', type=Path, help='Simulation terrain, matching sim')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    if args.source=='robot' and not args.interface and not has_booster_profile():
        parser.error('--source robot requires a Booster DDS XML profile or --interface')
    if args.source=='robot' and args.terrain:
        parser.error('Hardware state has no measured terrain; --terrain is simulation-only')
    domain = args.domain_id if args.domain_id is not None else (73 if args.source=='sim' else 0)
    if args.source == 'sim':
        model = make_scene(args.terrain or TEST_COURSE)
    else:
        model = mujoco.MjModel.from_xml_path(str(T2_MJCF_PATH))
    sdk = StateSubscriber(domain, args.interface or ('' if args.source=='robot' else '127.0.0.1'))
    depth_shm = args.depth_shm or (ROBOT_DEPTH_SHM if args.source == 'robot' else SIM_DEPTH_SHM)
    with (
        closing(RobotState(model, sdk, args.source, depth_shm, args.world_endpoint)) as robot_state,
        closing(WebServer(model, args.host, args.port, args.source)) as server,
    ):
        last_status = 0.
        try:
            while True:
                start = time.monotonic()
                state, pose = robot_state.read()
                publish_status = start-last_status >= .2
                server.publish(state, pose, update_status=publish_status)
                if publish_status:
                    last_status = start
                time.sleep(max(0., 1/30-(time.monotonic()-start)))
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
