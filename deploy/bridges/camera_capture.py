"""Onboard RealSense capture, streamed as length-prefixed NumPy packets on stdout."""

import io
import json
import struct
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs


def main():
    width, height = 848, 480
    target_width, target_height = 106, 60
    target_fov = 89.5
    context = rs.context()
    devices = list(context.query_devices())
    while not devices:
        time.sleep(2)
        devices = list(context.query_devices())
    if len(devices) != 1:
        raise RuntimeError(f"Expected exactly one RealSense camera, found {len(devices)}")

    pipeline = rs.pipeline()
    config = rs.config()
    serial = devices[0].get_info(rs.camera_info.serial_number)
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, 30)
    profile = pipeline.start(config)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        intrinsics = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        # Same intrinsics-only remap as the backup, with no mounting-pose correction.
        cx, cy = target_width / 2, target_height / 2
        focal = cx / np.tan(np.deg2rad(target_fov / 2))
        maps = np.array([
            rs.rs2_project_point_to_pixel(intrinsics, [(x - cx) / focal, (y - cy) / focal, 1.0])
            for y in range(target_height) for x in range(target_width)
        ], dtype=np.float32).reshape(target_height, target_width, 2)
        map_x, map_y = maps[..., 0], maps[..., 1]
        inside = (map_x >= 0) & (map_x < width) & (map_y >= 0) & (map_y < height)

        packet_id = 0
        while True:
            frame = pipeline.wait_for_frames(3000).get_depth_frame()
            if not frame:
                continue
            meters = np.asanyarray(frame.get_data()).astype(np.float32) * scale
            depth = cv2.remap(meters, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            valid = (depth > 0) & inside
            depth = np.where(valid, depth, np.float32(3.0))
            packet_id += 1
            metadata = {
                "packet_id": packet_id,
                "frame_number": frame.get_frame_number(),
                "device_timestamp_ms": frame.get_timestamp(),
                "capture_wall_s": time.time(),
                "valid_fraction": float(valid.mean()),
                "serial": serial,
            }
            with io.BytesIO() as buffer:
                np.savez_compressed(buffer, depth=depth, meta=np.array(json.dumps(metadata)))
                payload = buffer.getvalue()
            sys.stdout.buffer.write(struct.pack("!I", len(payload)) + payload)
            sys.stdout.buffer.flush()
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
