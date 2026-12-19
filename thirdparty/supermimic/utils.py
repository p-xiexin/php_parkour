"""GAE adapted from HybridRobotics/supermimic (Apache-2.0).

Copyright 2026 The SuperMimic Authors.
Modified for FP32 soft returns and caller-controlled freezing.
"""

from contextlib import contextmanager

import torch


@contextmanager
def frozen(*modules):
    """Freeze weights and running stats while retaining derivatives w.r.t. inputs."""
    # Each parent can reset a shared child's mode when train() recurses.
    training = [
        (m, m.training)
        for model in modules
        for _, m in model.named_modules(remove_duplicate=False)
    ]
    flags = {p: p.requires_grad for model in modules for p in model.parameters()}
    try:
        for model in modules:
            model.eval().requires_grad_(False)
        yield
    finally:
        for m, mode in training:
            if m.training != mode:
                m.train(mode)
        for p, flag in flags.items():
            p.requires_grad_(flag)


# Soft lambda returns (SuperMimic, Sec. 3.3, Eq. (3)).
def gae_returns(
    values: torch.Tensor,
    last_value: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """Compute FP32 lambda returns for a time-major rollout with soft termination."""
    values, last_value = values.float(), last_value.float()
    rewards, dones = rewards.float(), dones.float()
    returns = torch.empty_like(values)
    discounts = gamma * (1 - dones)
    target = next_value = last_value
    # Recur on returns directly to avoid cancelling small rewards against V_t.
    for t in reversed(range(values.shape[0])):
        target = rewards[t] + discounts[t] * torch.lerp(next_value, target, lam)
        returns[t] = target
        next_value = values[t]
    return returns
