"""Collect onboard depth over SSH and publish metric frames locally."""

import argparse
import io
import json
from pathlib import Path
import shlex
import struct
import subprocess

import numpy as np

from deploy.bridges.depth import DepthSharedMemoryWriter, ROBOT_DEPTH_SHM


CAPTURE_SCRIPT = Path(__file__).with_name("camera_capture.py")
ROS_CAPTURE_SCRIPT = Path(__file__).with_name("camera_ros_capture.py")
PACKET_LENGTH = struct.Struct("!I")
MAX_PACKET_BYTES = 1_000_000


def read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise EOFError("Onboard camera SSH stream ended")
        data.extend(chunk)
    return data


def relay_frames(stream, writer):
    last_packet = last_frame = -1
    while True:
        size, = PACKET_LENGTH.unpack(read_exact(stream, PACKET_LENGTH.size))
        if not 0 < size <= MAX_PACKET_BYTES:
            raise ValueError(f"Invalid camera packet size: {size}")
        with np.load(io.BytesIO(read_exact(stream, size)), allow_pickle=False) as payload:
            image = payload["depth"]
            metadata = json.loads(str(payload["meta"]))
        if not isinstance(metadata, dict):
            raise ValueError("Invalid camera metadata")
        packet = metadata.get("packet_id")
        frame = metadata.get("frame_number")
        if any(type(value) is not int or value < 0 for value in (packet, frame)):
            raise ValueError("Invalid camera packet or frame ID")
        if packet <= last_packet:
            continue
        last_packet = packet
        if frame <= last_frame:
            continue
        writer.publish(image)
        if last_frame < 0:
            print(f"CAMERA_READY: raw depth shm {writer.name}", flush=True)
        last_frame = frame


def open_capture(args):
    ssh = ["ssh", "-T", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=3",
           "-o", "ServerAliveCountMax=2", "-o", "ClearAllForwardings=yes"]
    if args.ssh_control:
        ssh += ["-S", str(args.ssh_control), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
    script = CAPTURE_SCRIPT
    command = shlex.join([args.python, "-Bu", "-"])
    if args.source == 'booster-ros':
        script = ROS_CAPTURE_SCRIPT
        command += ' ' + shlex.join(['--topic', args.topic, '--unit-scale', str(args.unit_scale)])
        command = ('export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST RCUTILS_LOGGING_USE_STDOUT=0; '
                   'source /opt/ros/kilted/setup.bash >&2 && '
                   'source /opt/booster/BoosterRos2Interface/install/local_setup.bash >&2 && exec ' + command)
        command = 'bash -c ' + shlex.quote(command)
    with script.open("rb") as source:
        return subprocess.Popen(
            [*ssh, "--", args.host, command],
            stdin=source, stdout=subprocess.PIPE,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Onboard SSH destination, e.g. USER@ROBOT_HOST")
    parser.add_argument("--python", default="python3", help="Onboard Python executable")
    parser.add_argument("--source", choices=('realsense', 'booster-ros'), default='realsense')
    parser.add_argument("--topic", default='/boostercamera/head/depth', help="Booster ROS depth topic")
    parser.add_argument("--unit-scale", type=float, default=.001, help="Meters per incoming ROS depth unit")
    parser.add_argument("--ssh-control", type=Path, help="Reuse an authenticated SSH control socket")
    parser.add_argument("--depth-shm", default=ROBOT_DEPTH_SHM, help="Local raw depth shared memory")
    args = parser.parse_args()
    try:
        writer = DepthSharedMemoryWriter(args.depth_shm)
        try:
            with open_capture(args) as capture:
                try:
                    relay_frames(capture.stdout, writer)
                finally:
                    if capture.poll() is None:
                        capture.terminate()
                        try:
                            capture.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            capture.kill()
        finally:
            writer.close()
    except KeyboardInterrupt:
        pass
    except (EOFError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Camera bridge failed: {error}\n")


if __name__ == "__main__":
    main()
