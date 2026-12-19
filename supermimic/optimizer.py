"""Use Adam on the network boundaries and Muon on hidden MLP matrices."""

import math

import torch
from torch import nn


class Muon(torch.optim.Optimizer):
    """Orthogonalized Nesterov momentum for the PyTorch 2.7 IsaacSim environment."""

    def __init__(self, params, lr: float, dtype: torch.dtype):
        super().__init__(params, dict(lr=lr, momentum=.95, weight_decay=.1))
        self.dtype = dtype

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, beta = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                momentum = state["momentum_buffer"].lerp_(p.grad, 1 - beta)
                update = p.grad.lerp(momentum, beta).to(self.dtype)

                # Newton-Schulz on the smaller Gram matrix, then match Adam's RMS step scale.
                tall = p.shape[0] > p.shape[1]
                if tall:
                    update = update.T
                update = update / update.norm().clamp_min(1e-7)
                for _ in range(5):
                    gram = update @ update.T
                    correction = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                    update = torch.addmm(update, correction, update, beta=3.4445)
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(update.T if tall else update, alpha=-lr * .2 * math.sqrt(max(p.shape)))


def build_optimizers(model, lr: float):
    """Group only interior linear weights of the three MLPs. The terrain CNN stays on Adam."""
    def split(module, mlp, beta2=.999, dtype=torch.bfloat16):
        hidden = [layer.weight for layer in mlp if isinstance(layer, nn.Linear)][1:-1]
        matrices = set(hidden)
        params = [p for p in module.parameters() if p not in matrices]
        cuda = params[0].is_cuda
        adam = torch.optim.Adam(params, lr=lr, betas=(.9, beta2), fused=cuda, capturable=cuda)
        return adam, Muon(hidden, lr, dtype)

    return {
        "world_model": split(model.wm, model.wm.dynamics, dtype=torch.bfloat16 if model.bf16 else torch.float32),
        "actor": split(model.actor, model.actor.network, beta2=.95),
        "critic": split(model.critic, model.critic.network),
    }
