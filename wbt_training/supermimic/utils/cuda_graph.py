"""固定输入缓冲与双分支更新的 CUDA Graph。"""
from __future__ import annotations

import torch
from torch.utils._pytree import tree_map

from .rng import restore_rng, rng_state


class CapturedUpdate:
    """捕获包含反传和优化器的完整更新；准备调用不计作学习步骤。"""

    def __init__(self, update, modules, optimizers, warmup=3):
        self.compute, self.warmup = update, warmup
        self.modules, self.optimizers = tuple(modules), list(optimizers)
        self.device = next(self.modules[0].parameters()).device
        self.stream = torch.cuda.Stream(device=self.device)
        self.parameters = [p for module in self.modules for p in module.parameters()]
        # 当前训练固定学习率。恢复权重和优化器后，首次 update 才捕获；图不写入 checkpoint。
        self.graphs = {}

    def _snapshot(self):
        tensors = [value for module in self.modules
                   for value in (*module.parameters(), *module.buffers())]
        return dict(
            tensors=[(value, value.detach().clone()) for value in tensors],
            optimizers=[{p: {name: value.detach().clone() if isinstance(value, torch.Tensor) else value
                            for name, value in state.items()}
                         for p, state in optimizer.state.items()} for optimizer in self.optimizers],
            gradients=[p.grad for p in self.parameters], rng=rng_state())

    def _restore(self, state):
        with torch.no_grad():
            for value, saved in state['tensors']:
                value.copy_(saved)
            for optimizer, saved in zip(self.optimizers, state['optimizers']):
                for parameter, slots in optimizer.state.items():
                    previous = saved.get(parameter, {})
                    for name, value in slots.items():
                        if isinstance(value, torch.Tensor):
                            if name in previous:
                                value.copy_(previous[name])
                            else:
                                # 首次准备分配 Adam/Muon 状态；零动量、step=0 保留首次更新语义。
                                value.zero_()
                        elif name in previous:
                            slots[name] = previous[name]
            for parameter, gradient in zip(self.parameters, state['gradients']):
                parameter.grad = gradient
        restore_rng(state['rng'])

    def prepare(self, batches, alignment_batch=None, *, use_alignment):
        key = (alignment_batch is not None, use_alignment)
        if key in self.graphs:
            return
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        # 首次前向/反传也在捕获流执行，避免 autograd 留下默认流依赖。
        with torch.cuda.stream(self.stream):
            inputs = tree_map(lambda value: value.detach().clone() if isinstance(value, torch.Tensor) else value,
                              (batches, alignment_batch))
            state = self._snapshot()
            for _ in range(self.warmup):
                self.compute(*inputs, use_alignment=use_alignment)
            self.stream.synchronize()
            self._restore(state)
            graph = torch.cuda.CUDAGraph()
            # 有/无有效标签可任意交替，各自使用独立内存池。
            with torch.cuda.graph(graph, stream=self.stream):
                outputs = self.compute(*inputs, use_alignment=use_alignment)
            gradients = [p.grad for p in self.parameters]
            self._restore(state)
            self.graphs[key] = (graph, inputs, outputs, gradients)
        current.wait_stream(self.stream)

    def update(self, batches, alignment_batch=None, *, use_alignment):
        self.prepare(batches, alignment_batch, use_alignment=use_alignment)
        graph, inputs, outputs, gradients = self.graphs[(alignment_batch is not None, use_alignment)]
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream), torch.no_grad():
            tree_map(lambda dst, src: dst.copy_(src) if isinstance(dst, torch.Tensor) else None,
                     inputs, (batches, alignment_batch))
            graph.replay()
        current.wait_stream(self.stream)
        # replay 不执行 Python 的 zero_grad/set_to_none，恢复本图对应的梯度绑定。
        for parameter, gradient in zip(self.parameters, gradients):
            parameter.grad = gradient
        return outputs
