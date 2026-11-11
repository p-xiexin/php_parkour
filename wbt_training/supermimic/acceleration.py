"""Complete tensor-path compilation, numerical guards and optional timing."""
from __future__ import annotations

import torch
import time
from functools import partial


def require_finite(condition, message):
    if condition.is_cuda:
        # Runs on the current stream before the optimizer's queued kernels.
        # A failed device assertion aborts the CUDA context; continuing after a
        # corrupt update is intentionally unsupported. No .item()/bool sync.
        torch._assert_async(condition, message)
    elif not bool(condition):
        raise FloatingPointError(message)


class StageTimer:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.marks = []
        if enabled:
            self.mark("start")

    def mark(self, name):
        if not self.enabled:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.marks.append((name, time.perf_counter(), event))

    def finish(self):
        if not self.enabled:
            return {}
        self.marks[-1][2].synchronize()
        result = {}
        for before, after in zip(self.marks, self.marks[1:]):
            name = after[0]
            result[f"timing/{name}/host_ms"] = (after[1]-before[1])*1000
            result[f"timing/{name}/cuda_stream_ms"] = before[2].elapsed_time(after[2])
        return result


def compile_training(learner, world_loss, *, bf16):
    learner.model.enable_acceleration(compile_model=False, bf16=bf16)
    learner.enable_acceleration(compile_paths=True)
    return torch.compile(partial(world_loss, learner.model, learner.task),
        fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})


def compilation_stats():
    from torch._dynamo.utils import counters
    return {"compiled_graphs": counters["stats"]["unique_graphs"],
            "graph_breaks": sum(counters["graph_break"].values())}
