"""Read the onboard Booster ROS depth and CameraInfo topics over SSH."""

import argparse
import io
import json
import struct
import sys

import cv2
import numpy as np


def training_maps(info):
    """Map the training camera's rays into the real camera image using intrinsics."""
    intrinsics = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(info.d, dtype=np.float64)
    if (not np.isfinite(intrinsics).all() or not np.isfinite(distortion).all()
            or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0):
        raise ValueError('Invalid depth camera intrinsics')
    if distortion.any() and info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
        raise ValueError(f'Unsupported depth distortion model: {info.distortion_model}')
    focal = 53 / np.tan(np.deg2rad(89.5 / 2))
    target = np.array([[focal, 0., 53.], [0., focal, 30.], [0., 0., 1.]])
    return cv2.initUndistortRectifyMap(intrinsics, distortion, None, target, (106, 60), cv2.CV_32FC1)


def metric_frame(image, maps, unit_scale):
    if image.encoding not in ('32FC1', '16UC1'):
        raise ValueError(f'Unsupported depth encoding: {image.encoding}')
    dtype = np.dtype('f4' if image.encoding == '32FC1' else 'u2').newbyteorder('>' if image.is_bigendian else '<')
    raw = np.ndarray((image.height, image.width), dtype=dtype, buffer=image.data,
                     strides=(image.step, dtype.itemsize))
    sampled = cv2.remap(raw.astype(np.float32, copy=False), *maps, cv2.INTER_NEAREST)
    meters = sampled * np.float32(unit_scale)
    valid = np.isfinite(meters) & (meters > 0)
    return np.where(valid, meters, np.float32(3.)), float(valid.mean())


def main():
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topic', required=True)
    parser.add_argument('--unit-scale', type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.unit_scale) or args.unit_scale <= 0:
        parser.error('--unit-scale must be positive and finite')

    cv2.setNumThreads(1)
    rclpy.init(args=['--ros-args', '--disable-rosout-logs', '--disable-external-lib-logs'])
    node = rclpy.create_node('php_t2_depth_bridge', enable_rosout=False, start_parameter_services=False)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
    camera = None
    maps = None
    packet_id = 0

    def set_camera(info):
        nonlocal camera, maps
        key = (info.height, info.width, info.header.frame_id, tuple(info.k), tuple(info.d), info.distortion_model)
        if camera != key:
            maps = training_maps(info)
            camera = key
            print(f'Onboard depth {info.width}x{info.height}, {info.header.frame_id}, scale={args.unit_scale:g}',
                  file=sys.stderr, flush=True)

    def send(image):
        nonlocal packet_id
        if camera is None or camera[:3] != (image.height, image.width, image.header.frame_id):
            return
        depth, valid_fraction = metric_frame(image, maps, args.unit_scale)
        if not valid_fraction:
            return
        packet_id += 1
        meta = json.dumps({'packet_id': packet_id, 'frame_number': packet_id, 'valid_fraction': valid_fraction})
        with io.BytesIO() as buffer:
            np.savez(buffer, depth=depth, meta=np.array(meta))
            payload = buffer.getvalue()
        sys.stdout.buffer.write(struct.pack('!I', len(payload)) + payload)
        sys.stdout.buffer.flush()

    try:
        node.create_subscription(CameraInfo, args.topic + '/camera_info', set_camera, qos)
        node.create_subscription(Image, args.topic, send, qos)
        rclpy.spin(node)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
