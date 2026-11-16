"""训练各阶段的 CPU 与 CUDA 耗时。"""

import time

import torch


class PhaseTimer:
    def __init__(self):
        self.events = {
            name: (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for name in ("sample", "world", "policy")
        }
        self.host_started = {}
        self.host_seconds = {}

    def reset(self):
        self.host_seconds.clear()

    def start(self, name):
        self.host_started[name] = time.perf_counter()
        self.events[name][0].record()

    def stop(self, name):
        self.events[name][1].record()
        self.host_seconds[name] = time.perf_counter() - self.host_started[name]

    def compute(self):
        # Call after scalar metric reads have completed the CUDA stream.
        return {
            key: value
            for name, host_seconds in self.host_seconds.items()
            for key, value in (
                (f"{name}_host_seconds", host_seconds),
                (
                    f"{name}_gpu_seconds",
                    self.events[name][0].elapsed_time(self.events[name][1]) / 1000,
                ),
            )
        }
