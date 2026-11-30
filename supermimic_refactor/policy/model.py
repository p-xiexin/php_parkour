"""Policy and value-network definitions."""
from __future__ import annotations

import torch
from torch import nn

from . import (
    ACTION_DIM,
    HISTORY_LENGTH,
    POLICY_LATENT_DIM,
    PROPRIO_DIM,
    REFERENCE_DIM,
)


class Policy(nn.Module):
    """Mimic 策略网络。

    参考目标 g_ref → 参考编码器 → z_ref ┐
                                        ├→ 控制器 → 关节动作 a
    本体历史 h_prop ────────────────────┘
    """

    def __init__(self) -> None:
        super().__init__()
        history_dim = HISTORY_LENGTH * PROPRIO_DIM

        # 将参考目标编码为控制器使用的运动潜变量。
        self.reference_encoder = nn.Sequential(
            nn.Linear(REFERENCE_DIM, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, POLICY_LATENT_DIM), nn.Tanh(),
        )

        # 从本体历史和运动潜变量预测关节动作。
        self.controller = nn.Sequential(
            nn.Linear(history_dim + POLICY_LATENT_DIM, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, ACTION_DIM),
        )
        with torch.no_grad():
            self.controller[-1].weight.mul_(0.01)
            self.controller[-1].bias.zero_()

    def forward(self, proprio_history: torch.Tensor, reference_goal: torch.Tensor) -> torch.Tensor:
        """由本体历史和参考目标计算未裁剪动作。"""
        h_prop = proprio_history.flatten(-2)
        z_ref = self.reference_encoder(reference_goal)
        return self.controller(torch.cat((h_prop, z_ref), -1))


class ValueNetwork(nn.Module):
    """将已组装的价值观测映射为标量状态价值。"""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations)
