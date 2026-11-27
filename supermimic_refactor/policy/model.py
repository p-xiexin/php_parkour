"""Policy and value-network definitions."""
from __future__ import annotations

import torch
from torch import nn

from . import (
    ACTION_DIM,
    COMMAND_DIM,
    DEPTH_LATENT_DIM,
    HISTORY_LENGTH,
    POLICY_LATENT_DIM,
    PROPRIO_DIM,
    REFERENCE_DIM,
)


class _DepthEncoder(nn.Module):
    """PHP 58x87 depth backbone reproduced locally to keep Policy framework-free."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(64, DEPTH_LATENT_DIM), nn.ELU(),
        )

    def forward(self, depth_norm: torch.Tensor) -> torch.Tensor:
        if depth_norm.shape[-3:] != (1, 58, 87):
            raise ValueError("depth_norm must end with [1, 58, 87]")
        leading = depth_norm.shape[:-3]
        return self.network(depth_norm.reshape(-1, 1, 58, 87)).reshape(*leading, DEPTH_LATENT_DIM)


class Policy(nn.Module):
    """双分支策略网络。

    参考目标 g_ref ──> 参考编码器 ──> z_ref ───────────────┐
                                                            ├─> 共享控制器 ──> 动作 a
    深度图 d_norm ──> PHP 深度 CNN ──> z_depth              │
                                      ↓                     │
    本体历史 h_prop ─────────────> 指令特征 ──┐              │
                                              ├─> z_cmd ─────┘
    速度指令 c_cmd ───────────────────────────┘

    网络只负责从已准备好的输入计算动作，不处理观测构造、噪声、动作裁剪或 PD 目标。
    """

    def __init__(self) -> None:
        super().__init__()
        history_dim = HISTORY_LENGTH * PROPRIO_DIM

        # 参考目标直接编码成共享控制器使用的运动潜变量。
        self.reference_encoder = nn.Sequential(
            nn.Linear(REFERENCE_DIM, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, POLICY_LATENT_DIM), nn.Tanh(),
        )

        # 保留 PHP 深度 CNN 的结构和激活，但不依赖在线框架实现。
        self.depth_encoder = nn.Sequential(
            _DepthEncoder(),
            nn.LayerNorm(DEPTH_LATENT_DIM, elementwise_affine=False), nn.Tanh(),
        )

        # 先融合本体历史与视觉特征，再在末级显式注入三维速度指令。
        self.command_features = nn.Sequential(
            nn.Linear(history_dim + DEPTH_LATENT_DIM, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 256), nn.LayerNorm(256, elementwise_affine=False), nn.Tanh(),
        )
        self.command_head = nn.Sequential(
            nn.Linear(256 + COMMAND_DIM, POLICY_LATENT_DIM), nn.Tanh(),
        )

        # 两个分支共用同一个控制器，将本体历史和运动潜变量映射为关节动作。
        self.controller = nn.Sequential(
            nn.Linear(history_dim + POLICY_LATENT_DIM, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, ACTION_DIM),
        )
        with torch.no_grad():
            self.controller[-1].weight.mul_(0.01)
            self.controller[-1].bias.zero_()

    def forward(self, proprio_history: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """由本体历史和目标潜变量计算未裁剪动作。"""
        h_prop = proprio_history.flatten(-2)
        return self.controller(torch.cat((h_prop, latent), -1))

    def encode_reference(self, reference_goal: torch.Tensor) -> torch.Tensor:
        return self.reference_encoder(reference_goal)

    def encode_depth(self, depth_norm: torch.Tensor) -> torch.Tensor:
        return self.depth_encoder(depth_norm)

    def encode_command(
        self,
        proprio_history: torch.Tensor,
        command: torch.Tensor,
        depth_latent: torch.Tensor,
    ) -> torch.Tensor:
        # 视觉输入限幅后与本体历史融合，原始速度指令只进入最终潜变量头。
        h_prop = proprio_history.flatten(-2)
        z_depth_clip = depth_latent.clamp(-1.0, 1.0)
        h_cmd = self.command_features(torch.cat((h_prop, z_depth_clip), -1))
        return self.command_head(torch.cat((h_cmd, command), -1))

    def reference(self, proprio_history: torch.Tensor, reference_goal: torch.Tensor) -> torch.Tensor:
        return self(proprio_history, self.encode_reference(reference_goal))

    def command_from_latent(
        self,
        proprio_history: torch.Tensor,
        command: torch.Tensor,
        depth_latent: torch.Tensor,
    ) -> torch.Tensor:
        return self(proprio_history, self.encode_command(proprio_history, command, depth_latent))

    def command(
        self,
        proprio_history: torch.Tensor,
        command: torch.Tensor,
        depth_norm: torch.Tensor,
    ) -> torch.Tensor:
        return self.command_from_latent(proprio_history, command, self.encode_depth(depth_norm))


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
