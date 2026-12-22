"""Use Adam on the network boundaries and Muon on hidden MLP matrices."""

import math

import torch
from torch import nn


def cosine_lr(step: int, lr: float, lr_min: float, decay_steps: int) -> float:
    """Decay from the initial rate to a fixed floor over completed policy updates."""
    progress = min(step / decay_steps, 1.)
    return lr_min + .5 * (lr - lr_min) * (1 + math.cos(math.pi * progress))


class Muon(torch.optim.Optimizer):
    """Orthogonalized Nesterov momentum for the PyTorch 2.7 IsaacSim environment."""

    def __init__(self, params, lr: float | torch.Tensor, dtype: torch.dtype):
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
                update = update.T if tall else update
                scale = .2 * math.sqrt(max(p.shape))
                p.mul_(1 - lr * group["weight_decay"])
                if isinstance(lr, torch.Tensor):
                    # A Python alpha would freeze the actor rate at CUDA graph capture.
                    p.addcmul_(update, lr, value=-scale)
                else:
                    p.add_(update, alpha=-lr * scale)


def build_optimizers(model, train):
    """Return optimizer pairs and the device learning rate shared by Actor Adam and Muon."""
    lr = train.lr
    if train.policy.lr_decay_steps <= 0 or not 0 <= train.policy.lr_min <= lr:
        raise ValueError("Actor decay needs positive lr_decay_steps and 0 <= lr_min <= train.lr")

    def split(module, mlp, rate=lr, beta2=.999, dtype=torch.bfloat16):
        # Only interior MLP weights go to Muon. The terrain CNN stays on Adam.
        hidden = [layer.weight for layer in mlp if isinstance(layer, nn.Linear)][1:-1]
        matrices = set(hidden)
        params = [p for p in module.parameters() if p not in matrices]
        cuda = params[0].is_cuda
        adam = torch.optim.Adam(params, lr=rate, betas=(.9, beta2), fused=cuda, capturable=cuda)
        return adam, Muon(hidden, rate, dtype)

    actor_lr = next(model.actor.parameters()).new_tensor(lr, dtype=torch.float32)
    optimizers = {
        "world_model": split(model.wm, model.wm.dynamics, dtype=torch.bfloat16 if model.bf16 else torch.float32),
        "actor": split(model.actor, model.actor.network, rate=actor_lr, beta2=.95),
        "critic": split(model.critic, model.critic.network),
    }
    return optimizers, actor_lr
