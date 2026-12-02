"""Inference-owned conversion from raw metric depth to the policy tensor."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from deploy.bridges.depth import DepthSharedMemoryReader


def preprocess_depth(metric_depth):
    """Training's deterministic path, without augmentation or artificial latency."""
    frame = torch.from_numpy(np.asarray(metric_depth, dtype=np.float32).copy())[None, None].clamp(.3, 3.)
    frame = F.interpolate(
        frame[:, :, 2:, 4:-4], size=(58, 87), mode="bicubic", align_corners=False, antialias=True
    )
    # Preserve training order: bicubic interpolation can undershoot at edges.
    frame = frame.clamp(max=3.)
    frame[frame < .15] = 3.
    return ((frame[0, 0] - .3) / 2.7 - .5).numpy().astype(np.float32)


class DepthInput:
    """Holosoma sensor adapter that preprocesses only newly received raw frames."""

    def __init__(self, name):
        self.reader = DepthSharedMemoryReader(name)
        self.frame = None
        self.stamp = 0.0
        self.receive_count = 0

    def poll(self, wait_ms=0):
        if not self.reader.poll(wait_ms):
            return False
        self.frame = preprocess_depth(self.reader.frame)[None, None]
        self.stamp = self.reader.stamp
        self.receive_count = self.reader.receive_count
        return True

    def get_latest(self):
        self.poll(10000 if self.frame is None else 0)
        if self.frame is None or time.monotonic() - self.stamp > .5:
            raise TimeoutError("Raw depth shared memory is missing or more than 0.5 s old")
        return self.frame

    def close(self):
        self.reader.close()
