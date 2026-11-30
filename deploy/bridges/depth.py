"""Timestamped depth transport between local simulation and inference."""

import struct
import time

import numpy as np
import torch
import torch.nn.functional as F
import zmq


def preprocess_depth(metric_depth):
    """Training's deterministic path, without stochastic augmentation or latency."""
    frame = torch.from_numpy(np.asarray(metric_depth, dtype=np.float32).copy())[None, None].clamp(.3, 3.)
    frame = F.interpolate(frame[:, :, 2:, 4:-4], size=(58, 87),
                          mode="bicubic", align_corners=False, antialias=True)
    # Keep the training ordering: bicubic can undershoot at depth edges.
    frame = frame.clamp(max=3.)
    frame[frame < .15] = 3.
    return ((frame[0, 0] - .3) / 2.7 - .5).numpy().astype(np.float32)


class DepthPublisher:
    def __init__(self, endpoint):
        self.socket = zmq.Context.instance().socket(zmq.PUB)
        self.socket.bind(endpoint)

    def publish(self, metric_depth, stamp=None):
        image = preprocess_depth(metric_depth)
        stamp = time.monotonic() if stamp is None else stamp
        self.socket.send(struct.pack("<d", stamp) + image.tobytes())

    def close(self):
        self.socket.close(linger=0)


class DepthSubscriber:
    def __init__(self, endpoint):
        self.socket = zmq.Context.instance().socket(zmq.SUB)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.connect(endpoint)
        self.frame = None
        self.stamp = 0.
        self.receive_count = 0

    def start(self):
        self.get_latest()

    def poll(self, wait_ms=0):
        if self.socket.poll(wait_ms):
            packet = self.socket.recv()
            stamp = struct.unpack_from("<d", packet)[0]
            if stamp != self.stamp:
                self.receive_count += 1
            self.stamp = stamp
            self.frame = np.frombuffer(packet, dtype=np.float32, offset=8).reshape(1, 1, 58, 87)

    def get_latest(self):
        self.poll(10000 if self.frame is None else 0)
        if time.monotonic() - self.stamp > .5:
            raise TimeoutError("Simulation depth stream missing or more than 0.5 s old")
        return self.frame

    def close(self):
        self.socket.close(linger=0)
