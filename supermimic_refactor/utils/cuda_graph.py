"""Capture and replay a single fixed-shape teacher update."""
from __future__ import annotations

import torch
from torch.utils._pytree import tree_map
from wbt_training.supermimic.utils.rng import restore_rng, rng_state


class CapturedUpdate:
    """Capture one tensor batch after models and optimizers are restored."""

    def __init__(self, update, modules, optimizers) -> None:
        self.compute = update
        self.modules, self.optimizers = modules, optimizers
        self.parameters = tuple(parameter for module in modules for parameter in module.parameters())
        self.device = self.parameters[0].device
        self.stream = torch.cuda.Stream(device=self.device)
        self.captured = None

    def _snapshot(self):
        buffers = tuple(buffer for module in self.modules for buffer in module.buffers())
        return (
            [(tensor, tensor.detach().clone()) for tensor in (*self.parameters, *buffers)],
            [{parameter: {name: value.detach().clone() for name, value in slots.items()}
              for parameter, slots in optimizer.state.items()} for optimizer in self.optimizers],
            [parameter.grad for parameter in self.parameters],
            rng_state(),
        )

    @torch.no_grad()
    def _restore(self, snapshot) -> None:
        tensors, optimizer_states, gradients, rng = snapshot
        for tensor, saved in tensors:
            tensor.copy_(saved)
        for optimizer, saved in zip(self.optimizers, optimizer_states, strict=True):
            for parameter, slots in optimizer.state.items():
                previous = saved.get(parameter, {})
                for name, value in slots.items():
                    if name in previous:
                        value.copy_(previous[name])
                    else:
                        # 首次预执行分配 Adam/Muon 槽，清零并保留固定地址。
                        value.zero_()
        for parameter, gradient in zip(self.parameters, gradients, strict=True):
            parameter.grad = gradient
        restore_rng(rng)

    def _capture(self, batch):
        inputs = tree_map(lambda value: value.detach().clone(), batch)
        snapshot = self._snapshot()
        try:
            # 在捕获流完成首次前向、反传和优化器分配，再恢复到更新前。
            for _ in range(3):
                self.compute(inputs)
            self.stream.synchronize()
            self._restore(snapshot)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                outputs = self.compute(inputs)
            return graph, inputs, outputs, [parameter.grad for parameter in self.parameters]
        finally:
            self._restore(snapshot)

    def update(self, batch):
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        try:
            with torch.cuda.stream(self.stream):
                if self.captured is None:
                    self.captured = self._capture(batch)
                graph, inputs, outputs, gradients = self.captured
                with torch.no_grad():
                    tree_map(lambda dst, src: dst.copy_(src), inputs, batch)
                    graph.replay()
        finally:
            current.wait_stream(self.stream)
        # replay 只执行 GPU 操作，梯度引用仍需在 Python 侧恢复。
        for parameter, gradient in zip(self.parameters, gradients, strict=True):
            parameter.grad = gradient
        return outputs
