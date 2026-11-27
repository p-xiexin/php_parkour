"""Pure sequence losses for the SuperMimic world model."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from . import NUM_JOINTS, PHP_STATE_DIM, ROOT_STATE_DIM
from .geometry import quat_error_magnitude, quat_norm, quat_rotate_inverse


class WorldModelLoss(nn.Module):
    """Bryson-scaled state loss over predicted and reference PHP sequences.

    Root linear and angular velocities are diagnostics rather than supervised
    channels.  The 70 loss channels are root position (3), root rotation
    matrix (9), joint position (29), and joint velocity (29).
    """

    def __init__(
        self,
        root_position_scale: float = .01,
        root_orientation_scale: float = .02,
        joint_position_scale: float = .1,
        joint_velocity_scale: float = 3.14,
    ) -> None:
        super().__init__()
        if min(root_position_scale, root_orientation_scale,
               joint_position_scale, joint_velocity_scale) <= 0:
            raise ValueError("world-model loss scales must be positive")
        self.root_position_scale = float(root_position_scale)
        self.root_orientation_scale = float(root_orientation_scale)
        self.joint_position_scale = float(joint_position_scale)
        self.joint_velocity_scale = float(joint_velocity_scale)

    def forward(
        self,
        pred_seq: torch.Tensor,
        ref_seq: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute loss for PHP state sequences shaped ``[..., 71]``.

        Args:
            pred_seq: Predicted PHP state sequence, ``[..., 71]``.
            ref_seq: Supervision reference sequence, ``[..., 71]``.
            mask: Optional validity mask shaped ``[...]``. Invalid entries do
                not contribute. An entirely invalid batch returns a
                differentiable zero loss.
        """

        if pred_seq.shape != ref_seq.shape or pred_seq.shape[-1] != PHP_STATE_DIM:
            raise ValueError(f"pred_seq and ref_seq must have the same [..., {PHP_STATE_DIM}] shape")
        if mask is not None and mask.shape != pred_seq.shape[:-1]:
            raise ValueError("mask must match pred_seq and ref_seq leading dimensions")

        # 1. 屏蔽无效序列项，避免 padding 中的 NaN 进入四元数和误差计算。
        valid = None if mask is None else mask.bool()
        s_hat_seq = pred_seq if valid is None else torch.where(valid[..., None], pred_seq, 0.)
        s_ref_seq = ref_seq if valid is None else torch.where(valid[..., None], ref_seq, 0.)

        # 2. 构造 70 个监督通道：根位置 3、根旋转矩阵 9、关节位置 29、关节速度 29。
        e_p = (s_hat_seq[..., :3] - s_ref_seq[..., :3]) / self.root_position_scale
        R_hat = _rotation_matrix(s_hat_seq[..., 3:7])
        R_ref = _rotation_matrix(s_ref_seq[..., 3:7])
        # SO(3) chordal loss: 0.5||R_hat-R_ref||_F² = 3-tr(R_refᵀR_hat) = 2(1-cosθ).
        # 它与 0.5(R_refᵀR_hat-R_hatᵀR_ref)^∨ 只在小角度下二阶一致，并非全局恒等；
        # 后者在 θ=π 时会退化为零。因此保留 PHP 的矩阵差，sqrt(0.5) 只用于对齐尺度。
        e_R = (R_hat - R_ref) * .5**.5 / self.root_orientation_scale
        joint_velocity_start = ROOT_STATE_DIM + NUM_JOINTS
        e_q = (s_hat_seq[..., ROOT_STATE_DIM:joint_velocity_start]
               - s_ref_seq[..., ROOT_STATE_DIM:joint_velocity_start]) / self.joint_position_scale
        e_qd = (s_hat_seq[..., joint_velocity_start:]
                - s_ref_seq[..., joint_velocity_start:]) / self.joint_velocity_scale

        # 3. 各组在有效样本和组内通道上取均值，再按通道数还原为统一的 70 通道均值。
        n_valid = max(pred_seq[..., 0].numel(), 1) if valid is None else valid.sum().clamp_min(1)
        loss_p = e_p.square().sum() / (n_valid * 3)
        loss_R = e_R.square().sum() / (n_valid * 9)
        loss_q = e_q.square().sum() / (n_valid * NUM_JOINTS)
        loss_qd = e_qd.square().sum() / (n_valid * NUM_JOINTS)
        loss_dim = 3 + 9 + 2 * NUM_JOINTS
        loss_s = (3*loss_p + 9*loss_R + NUM_JOINTS*(loss_q + loss_qd)) / loss_dim
        return loss_s, {
            "loss_root_position": loss_p.detach(),
            "loss_root_orientation": loss_R.detach(),
            "loss_joint_position": loss_q.detach(),
            "loss_joint_velocity": loss_qd.detach(),
        }


def _rotation_matrix(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """将 PHP xyzw 四元数转成展平的 3x3 旋转矩阵。"""
    quat_xyzw = F.normalize(quat_xyzw, dim=-1)
    x, y, z, w = quat_xyzw.unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y),
    ), -1)


def depth_prediction_loss(pred_seq: torch.Tensor, ref_seq: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the latent MSE relative to the mean channel variance."""
    ref_seq = ref_seq.detach()
    variance = ref_seq.flatten(0, 1).var(0, unbiased=False).mean().clamp_min(1e-6)
    loss = (pred_seq - ref_seq).square().mean() / variance
    return loss, {"loss_depth": loss.detach()}


@torch.no_grad()
def world_model_rmse(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute the previous run's per-channel physical RMSE on valid replay targets."""
    def rms(error):
        return error.square().mean().sqrt()

    joint_velocity = ROOT_STATE_DIM + NUM_JOINTS
    q_pred, q_target = pred[..., 3:7], target[..., 3:7]
    omega_pred = quat_rotate_inverse(quat_norm(q_pred), pred[..., 10:13])
    omega_target = quat_rotate_inverse(quat_norm(q_target), target[..., 10:13])
    # 转角是 SO(3) 对数向量的模，沿用三个旋转通道的均方口径。
    return {
        "root_position_rmse_m": rms(pred[..., :3] - target[..., :3]),
        "root_orientation_rmse_rad": rms(quat_error_magnitude(q_target, q_pred)) / 3**.5,
        "root_linear_velocity_rmse_m_per_s": rms(pred[..., 7:10] - target[..., 7:10]),
        "root_angular_velocity_rmse_rad_per_s": rms(omega_pred - omega_target),
        "joint_position_rmse_rad": rms(pred[..., ROOT_STATE_DIM:joint_velocity] -
                                                  target[..., ROOT_STATE_DIM:joint_velocity]),
        "joint_velocity_rmse_rad_per_s": rms(pred[..., joint_velocity:] - target[..., joint_velocity:]),
    }


__all__ = ["WorldModelLoss", "depth_prediction_loss", "world_model_rmse"]
