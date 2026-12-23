"""Running statistics shared by G1 networks."""

import torch
from torch import Tensor, nn


class RunningNorm(nn.Module):
    """Per-feature population statistics, updated only from real observations."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("count", torch.zeros((), dtype=torch.long))
        self.register_buffer("_mean", torch.zeros(1, dim))
        self.register_buffer("_var", torch.ones(1, dim))
        self.register_buffer("_std", torch.ones(1, dim))

    @torch.no_grad()
    def update(self, samples: Tensor) -> None:
        if not self.training or samples.numel() == 0:
            return
        x = samples.reshape(-1, samples.shape[-1])
        mean = x.mean(0, keepdim=True)
        var = x.var(0, unbiased=False, keepdim=True)

        # Merge by sample count. The variance correction uses both the old and new means.
        self.count.add_(x.shape[0])
        weight = x.shape[0] / self.count
        delta = mean - self._mean
        self._mean.add_(weight * delta)
        self._var.add_(weight * (var - self._var + delta * (mean - self._mean)))
        torch.sqrt(self._var, out=self._std)  # Keep the buffer address stable for CUDA graphs.

    def forward(self, x: Tensor) -> Tensor:
        return (x - self._mean) / (self._std + 1e-2)
