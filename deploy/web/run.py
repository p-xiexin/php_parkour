"""SDK/camera Web service with local simulation harness and reset controls."""
import argparse
from pathlib import Path
import time

from booster_sdk_transport import StateSubscriber
from deploy.web.state import RobotState
from deploy.robots.scene import make_scene, TEST_COURSE
from deploy.web.server import WebServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=('sim','robot'), required=True)
    parser.add_argument('--interface', help='Local DDS interface IPv4; required for robot')
    parser.add_argument('--domain-id', type=int)
    parser.add_argument('--depth-endpoint', default='ipc:///tmp/php-t2-depth.sock')
    parser.add_argument('--world-endpoint', default='ipc:///tmp/php-t2-world.sock')
    parser.add_argument('--terrain', type=Path, help='Simulation terrain, matching sim')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    if args.source=='robot' and not args.interface:
        parser.error('--source robot requires an explicit --interface')
    if args.source=='robot' and args.terrain:
        parser.error('Hardware state has no measured terrain; --terrain is simulation-only')
    domain = args.domain_id if args.domain_id is not None else (73 if args.source=='sim' else 0)
    model = make_scene(args.terrain if args.terrain is not None else (TEST_COURSE if args.source == 'sim' else None))
    sdk = StateSubscriber(domain, args.interface or '127.0.0.1')
    robot_state = RobotState(model, sdk, args.source, args.depth_endpoint, args.world_endpoint)
    server = WebServer(model, args.host, args.port, args.source)
    last_status = 0.
    try:
        while True:
            start = time.monotonic()
            state, pose = robot_state.read()
            publish_status = start-last_status >= .2
            server.publish(state=state if publish_status else None, pose=pose)
            if publish_status:
                last_status = start
            time.sleep(max(0., 1/30-(time.monotonic()-start)))
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        robot_state.close()


if __name__ == '__main__':
    main()
