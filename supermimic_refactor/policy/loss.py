"""Pure actor, critic and latent-alignment losses."""
from __future__ import annotations

import torch


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def imagined_actor_loss(
    rewards: torch.Tensor,
    soft_dones: torch.Tensor,
    terminal_value: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Maximize discounted imagined return with analytic survival probability."""
    if rewards.shape != soft_dones.shape or rewards.shape[1:] != terminal_value.shape:
        raise ValueError("expected H rewards/dones and one terminal value per batch item")

    # 1. 沿想象轨迹累计存活概率、折扣奖励和末端 bootstrap 价值。
    survival = torch.ones_like(terminal_value)
    G = torch.zeros_like(terminal_value)
    for t in range(len(rewards)):
        G = G + gamma**t * survival * rewards[t]
        survival = survival * (1 - soft_dones[t])
    G = G + gamma**len(rewards) * survival * terminal_value

    # 2. 优化器最小化负回报；诊断项不参与反向传播。
    total = -G.mean()
    return total, {
        "imagined_return": G.detach().mean(),
        "final_survival": survival.detach().mean(),
    }


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
@torch.no_grad()
def lambda_value_targets(
    rewards: torch.Tensor,
    soft_dones: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """Construct detached lambda targets from [H, ...] rewards/dones and [H+1, ...] values."""
    expected = (rewards.shape[0] + 1, *rewards.shape[1:])
    if soft_dones.shape != rewards.shape or values.shape != expected:
        raise ValueError("expected identical reward/done shapes and one extra value timestep")
    G, G_seq = values[-1], []
    for t in range(len(rewards) - 1, -1, -1):
        G = rewards[t] + gamma * (1 - soft_dones[t]) * ((1 - lam) * values[t + 1] + lam * G)
        G_seq.append(G)
    return torch.stack(G_seq[::-1])


def latent_alignment_loss(
    pred_latent: torch.Tensor,
    ref_latent: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Match command/depth latent predictions to stopped reference latents."""
    if pred_latent.shape != ref_latent.shape:
        raise ValueError("pred_latent and ref_latent must have the same shape")
    if mask is not None and mask.shape != pred_latent.shape[:-1]:
        raise ValueError("mask must match the latent leading dimensions")

    # 只让有效参考样本贡献潜变量通道均方误差。
    error = pred_latent - ref_latent.detach()
    if mask is None:
        total = error.square().mean()
    else:
        valid = mask.bool()
        error = torch.where(valid[..., None], error, 0.)
        total = error.square().sum() / (valid.sum().clamp_min(1) * pred_latent.shape[-1])
    return total, {"loss_latent_alignment": total.detach()}


def critic_loss(
    pred_values: torch.Tensor,
    ref_values: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Fit predicted scalar values to detached lambda-return targets."""
    if pred_values.shape != ref_values.shape:
        raise ValueError("pred_values and ref_values must have the same shape")
    if mask is not None and mask.shape != pred_values.shape:
        raise ValueError("mask must match the value shape")

    # 价值目标不接收梯度，可选 mask 用于忽略补齐的序列项。
    error = pred_values - ref_values.detach()
    if mask is None:
        total = error.square().mean()
    else:
        valid = mask.bool()
        error = torch.where(valid, error, 0.)
        total = error.square().sum() / valid.sum().clamp_min(1)
    return total, {"loss_value": total.detach()}


__all__ = ["imagined_actor_loss", "lambda_value_targets", "latent_alignment_loss", "critic_loss"]
