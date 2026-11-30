"""World-model neural networks and kinematic state integration."""
from __future__ import annotations

import torch
from torch import nn

from . import CANONICAL_STATE_DIM, NUM_JOINTS, PHYSICAL_CONTEXT_DIM, STATE_DOT_DIM
from .geometry import axis_angle_to_quat, quat_apply, quat_mul, quat_norm, quat_rotate_inverse


class WorldModel(nn.Module):
    """世界模型网络结构。

    本体周围高程图 → 地形 CNN → z_terrain ┐
                                           ├→ 运动预测网络 → state_dot
    状态 / PD 目标 / 物理上下文 ──────────┘

    模型只定义网络和增量预测，不负责归一化统计、状态积分及损失计算。
    """

    terrain_latent_dim = 32
    heightmap_shape = (15, 23)

    def __init__(self) -> None:
        super().__init__()

        # 将两通道局部高程图编码为紧凑的地形特征。
        rows, columns = self.heightmap_shape
        terrain_flat_dim = 16 * ((rows + 3) // 4) * ((columns + 3) // 4)
        self.terrain_encoder = nn.Sequential(
            nn.Conv2d(2, 8, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(), nn.Linear(terrain_flat_dim, 64), nn.ELU(),
            nn.Linear(64, self.terrain_latent_dim), nn.ELU(),
        )

        # 根据状态、实际 PD 目标、物理上下文和地形预测 35 维速度增量。
        dynamics_input_dim = (
            CANONICAL_STATE_DIM + NUM_JOINTS + PHYSICAL_CONTEXT_DIM + self.terrain_latent_dim
        )
        self.dynamics = nn.Sequential(
            nn.Linear(dynamics_input_dim, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, STATE_DOT_DIM),
        )

    def forward(
        self,
        state_norm: torch.Tensor,
        applied_targets_norm: torch.Tensor,
        terrain: torch.Tensor,
        context_norm: torch.Tensor,
    ) -> torch.Tensor:
        """预测机体系速度增量。"""
        z_terrain = self.terrain_encoder(terrain.reshape(-1, 2, *self.heightmap_shape))
        z_terrain = z_terrain.reshape(*state_norm.shape[:-1], self.terrain_latent_dim)
        features = torch.cat((state_norm, applied_targets_norm, context_norm, z_terrain), -1)
        return self.dynamics(features)


def integrate_state(
    state: torch.Tensor,
    state_dot: torch.Tensor,
    *,
    dt: float,
    physics_substeps: int,
) -> torch.Tensor:
    """将 ``state_dot[..., 35]`` 运动学积分为下一步 PHP 状态。"""
    if dt <= 0 or physics_substeps < 1:
        raise ValueError("dt and physics_substeps must be positive")
    p_w, quat_xyzw, v_w, omega_w = state[..., :3], state[..., 3:7], state[..., 7:10], state[..., 10:13]
    q, qd = state[..., 13:42], state[..., 42:]
    dv_b, domega_b, dqd = state_dot[..., :3], state_dot[..., 3:6], state_dot[..., 6:]

    # PHP 使用 xyzw；先把世界角速度转换到机体系，再积分局部速度增量。
    quat_wb_norm = quat_norm(quat_xyzw)
    omega_b = quat_rotate_inverse(quat_wb_norm, omega_w)

    # 速度增量视为控制周期内逐步形成，用子步平均系数积分位置、姿态和关节角。
    c = (physics_substeps + 1) / (2 * physics_substeps)
    dv_w = quat_apply(quat_wb_norm, dv_b)
    p_next_w = p_w + dt * (v_w + c * dv_w)
    quat_next_wb_norm = quat_norm(quat_mul(
        quat_wb_norm, axis_angle_to_quat(dt * (omega_b + c * domega_b))
    ))
    quat_next_wb_norm = torch.where(quat_next_wb_norm[..., 3:] < 0, -quat_next_wb_norm, quat_next_wb_norm)
    q_next = q + dt * (qd + c * dqd)

    # PHP 状态保存世界系根速度，并使用 xyzw 四元数顺序。
    omega_next_w = quat_apply(quat_wb_norm, omega_b + domega_b)
    return torch.cat((p_next_w, quat_next_wb_norm, v_w + dv_w, omega_next_w, q_next, qd + dqd), -1)
