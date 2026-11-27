"""Muon/Adam construction kept outside neural-network definitions."""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import nn

from .policy.model import Policy, ValueNetwork
from .world_model.model import WorldModel


class Muon(torch.optim.Optimizer):
    """Orthogonalized momentum update for hidden two-dimensional MLP weights."""

    def __init__(self, params: Iterable[torch.Tensor], lr: float = 2e-4,
                 weight_decay: float = .1, momentum: float = .95,
                 ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
                 ns_steps: int = 5, eps: float = 1e-7) -> None:
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                     ns_coefficients=ns_coefficients, ns_steps=ns_steps, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            a, b, c = group["ns_coefficients"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.ndim != 2:
                    raise ValueError("Muon accepts only matrix parameters")
                state = self.state[parameter]
                momentum = state.setdefault("momentum_buffer", torch.zeros_like(parameter.grad))
                momentum.lerp_(parameter.grad, 1 - group["momentum"])
                update = parameter.grad.lerp(momentum, group["momentum"]).bfloat16()
                transposed = parameter.shape[0] > parameter.shape[1]
                if transposed:
                    update = update.T
                update = update / update.norm().clamp_min(group["eps"])
                for _ in range(group["ns_steps"]):
                    gram = update @ update.T
                    correction = torch.addmm(gram, gram, gram, beta=b, alpha=c)
                    update = torch.addmm(update, correction, update, beta=a)
                if transposed:
                    update = update.T
                lr = group["lr"]
                parameter.mul_(1 - lr * group["weight_decay"])
                parameter.add_(update, alpha=-lr * .2 * math.sqrt(max(parameter.shape)))
        return loss


def _optimizers(parameters: Iterable[nn.Parameter], muon: Iterable[nn.Parameter], *,
                lr: float, betas: tuple[float, float], device: torch.device) -> list[torch.optim.Optimizer]:
    muon = list(muon); muon_ids = {id(parameter) for parameter in muon}
    adam = [parameter for parameter in parameters if id(parameter) not in muon_ids]
    result: list[torch.optim.Optimizer] = []
    if adam:
        kwargs = dict(lr=torch.tensor(lr, device=device) if device.type == "cuda" else lr,
                      betas=betas)
        if device.type == "cuda":
            kwargs.update(fused=True, capturable=True)
        result.append(torch.optim.Adam(adam, **kwargs))
    if muon:
        result.append(Muon(muon, lr=lr))
    return result


def world_optimizers(model: WorldModel, *, lr: float = 2e-4) -> list[torch.optim.Optimizer]:
    muon = [model.dynamics[3].weight, model.dynamics[6].weight,
            model.depth_dynamics[3].weight]
    return _optimizers(model.parameters(), muon, lr=lr, betas=(.9, .999),
                       device=next(model.parameters()).device)


def policy_optimizers(actor: Policy, branch: int, *, lr: float = 2e-4) -> list[torch.optim.Optimizer]:
    if branch == 0:
        modules = (actor.reference_encoder, actor.controller)
        muon = [actor.reference_encoder[3].weight, actor.controller[3].weight,
                actor.controller[6].weight]
    elif branch == 1:
        modules = (actor.depth_encoder, actor.command_features, actor.command_head)
        muon = [actor.command_features[3].weight]
    else:
        raise ValueError("policy branch must be 0 (reference) or 1 (command)")
    parameters = (parameter for module in modules for parameter in module.parameters())
    return _optimizers(parameters, muon, lr=lr, betas=(.9, .95),
                       device=next(actor.parameters()).device)


def critic_optimizers(critic: ValueNetwork, *, lr: float = 2e-4) -> list[torch.optim.Optimizer]:
    return _optimizers(critic.parameters(), [critic.network[3].weight], lr=lr,
                       betas=(.9, .999), device=next(critic.parameters()).device)
