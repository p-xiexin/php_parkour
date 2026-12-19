"""G1 state supervision on continuous, time-major replay windows."""

from math import sqrt

import torch
from torch import Tensor

from thirdparty.supermimic import WorldModelBatch

from .. import NUM_JOINTS
from ..geom.rotations import quat_error_magnitude, quat_norm, quat_rotate_inverse, quat_to_matrix


def world_model_loss(prediction: Tensor, batch: WorldModelBatch, *,
                     root_position_scale: float, root_orientation_scale: float,
                     joint_position_scale: float, joint_velocity_scale: float) -> tuple[Tensor, dict[str, Tensor]]:
    """Compare predicted and recorded post-control states [K, B, 71]."""
    if prediction.shape != batch.targets.shape:
        raise ValueError("Predictions and targets must have matching time and batch axes")

    dims = (3, 4, 3, 3, NUM_JOINTS, NUM_JOINTS)
    p, quat, v_w, omega_w, q, qd = prediction.split(dims, -1)
    p_ref, quat_ref, v_w_ref, omega_w_ref, q_ref, qd_ref = batch.targets.split(dims, -1)

    # Chordal rotation error: 0.5 ||R - R_ref||_F² = 2 (1 - cos θ).
    e_R = quat_to_matrix(quat) - quat_to_matrix(quat_ref)
    loss_p = ((p - p_ref) / root_position_scale).square().mean()
    loss_R = (e_R * sqrt(.5) / root_orientation_scale).square().mean()
    loss_q = ((q - q_ref) / joint_position_scale).square().mean()
    loss_qd = ((qd - qd_ref) / joint_velocity_scale).square().mean()

    # Weight all 70 channels equally. Root velocities are diagnostics only.
    total = (3 * loss_p + 9 * loss_R + NUM_JOINTS * (loss_q + loss_qd)) / (12 + 2 * NUM_JOINTS)

    with torch.no_grad():
        # Report rotation in radians per axis and angular velocity in each body's frame.
        angle = quat_error_magnitude(quat_ref, quat)
        omega_b = quat_rotate_inverse(quat_norm(quat), omega_w)
        omega_b_ref = quat_rotate_inverse(quat_norm(quat_ref), omega_w_ref)
        terms = {
            "WorldModel/loss_root_position": loss_p.detach(),
            "WorldModel/loss_root_orientation": loss_R.detach(),
            "WorldModel/loss_joint_position": loss_q.detach(),
            "WorldModel/loss_joint_velocity": loss_qd.detach(),
            "WorldModel/root_position_rmse_m": loss_p.sqrt() * root_position_scale,
            "WorldModel/root_orientation_rmse_rad": angle.square().mean().sqrt() / sqrt(3),
            "WorldModel/root_linear_velocity_rmse_m_per_s": (v_w - v_w_ref).square().mean().sqrt(),
            "WorldModel/root_angular_velocity_rmse_rad_per_s": (omega_b - omega_b_ref).square().mean().sqrt(),
            "WorldModel/joint_position_rmse_rad": loss_q.sqrt() * joint_position_scale,
            "WorldModel/joint_velocity_rmse_rad_per_s": loss_qd.sqrt() * joint_velocity_scale,
        }
    return total, terms
