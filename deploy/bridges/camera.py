"""Convert raw simulator camera frames into the policy's depth contract."""

import argparse
import struct
import time

import numpy as np
import zmq
from deploy.bridges.depth import DepthPublisher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera-endpoint', default='ipc:///tmp/php-t2-camera.sock')
    parser.add_argument('--depth-endpoint', default='ipc:///tmp/php-t2-depth.sock')
    parser.add_argument('--seconds', type=float, default=0, help='0 = until Ctrl+C')
    args = parser.parse_args()
    source = zmq.Context.instance().socket(zmq.SUB)
    source.setsockopt(zmq.CONFLATE, 1)
    source.setsockopt(zmq.SUBSCRIBE, b'')
    source.connect(args.camera_endpoint)
    depth = DepthPublisher(args.depth_endpoint)
    begin = time.monotonic()
    try:
        while args.seconds == 0 or time.monotonic()-begin < args.seconds:
            if not source.poll(100):
                continue
            packet = source.recv()
            stamp = struct.unpack_from('<d', packet)[0]
            frame = np.frombuffer(packet, dtype=np.float32, offset=8).reshape(60, 106)
            depth.publish(frame, stamp=stamp)
    except KeyboardInterrupt:
        pass
    finally:
        source.close(linger=0)
        depth.close()


if __name__ == '__main__':
    main()
