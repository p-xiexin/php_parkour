"""Captured updates adapted from HybridRobotics/supermimic (Apache-2.0).

Copyright 2026 The SuperMimic Authors.
LoNG adaptation for caller-owned training state.
PHP modification: allow serialized updates to share a stream and memory pool.
"""

from collections.abc import Callable

import torch
from tensordict import TensorDict


class CapturedUpdate:
    """Capture a complete update on CUDA after three real warmup calls.

    Pass fixed-shape data batches on one device with requires_grad=False.
    Run trainable encoders, backward and optimizer steps inside the update.
    Keep parameters, buffers and optimizer state at stable addresses. Input
    fields and replay metric keys can be reassigned independently. Clone
    metric tensors to keep them past the next replay. CPU inputs run eagerly.
    """

    def __init__(self, fn: Callable[[TensorDict], dict[str, torch.Tensor]], *, stream=None, pool=None):
        self._stream, self._pool = stream, pool
        self._fn = fn
        self._warmup = 3
        self._inputs: TensorDict | None = None
        self._graph: torch.cuda.CUDAGraph | None = None

    @torch.no_grad()
    def _copy_inputs(self, inputs: TensorDict) -> None:
        # TensorDict.update_ can leave missing fields stale or broadcast a batch.
        static = self._inputs
        fields = set(inputs.keys(include_nested=True, leaves_only=True))
        if inputs.batch_size != static.batch_size or fields != set(
            static.keys(include_nested=True, leaves_only=True)
        ):
            raise ValueError("Captured input batch size or fields changed")
        for key in fields:
            source, target = inputs[key], static[key]
            if (
                source.shape != target.shape
                or source.dtype != target.dtype
                or source.device != target.device
            ):
                raise ValueError(f"Captured input {key} changed shape, dtype or device")
        static.update_(inputs)

    def __call__(self, inputs: TensorDict) -> dict[str, torch.Tensor]:
        if inputs.requires_grad:
            raise ValueError("CapturedUpdate expects inputs with requires_grad=False")

        if self._inputs is None:
            device = inputs.device
            if device is None:
                devices = {t.device for t in inputs.values(True, True)}
                if len(devices) != 1:
                    raise ValueError("CapturedUpdate expects inputs on one device")
                device = devices.pop()
            if device.type != "cuda":
                return self._fn(inputs.copy())
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=device)

        # Copies, warmup, capture and replay must be ordered on the same stream.
        # The caller consumes each result before reusing the shared workspace.
        current = torch.cuda.current_stream(self._stream.device)
        self._stream.wait_stream(current)
        try:
            with torch.cuda.stream(self._stream):
                if self._inputs is None:
                    self._inputs = inputs.clone()
                else:
                    self._copy_inputs(inputs)
                if self._warmup:
                    self._warmup -= 1
                    return self._fn(self._inputs.copy())
                if self._graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=self._stream, pool=self._pool):
                        self._outputs = self._fn(self._inputs.copy())
                    self._graph = graph
                self._graph.replay()
                return self._outputs.copy()
        finally:
            current.wait_stream(self._stream)
