"""Differentiable PHP5 tracking reward and termination for imagined visual control."""

from functools import partial

import torch
from torch import Tensor

from ... import NUM_JOINTS
from ...g1.php5 import tracking_error
from ...geom.rotations import align_reference, quat_inverse, quat_mul, quat_norm, yaw_angle


def bind_reward(env, gamma: float):
    """Bind the same six tracking terms, two penalties and thresholds as the real task."""
    terms = env.reward_manager.cfg.terms
    tracking = (
        "motion_global_ref_position_error_exp", "motion_global_ref_orientation_error_exp",
        "motion_relative_body_position_error_exp", "motion_relative_body_orientation_error_exp",
        "motion_global_body_lin_vel", "motion_global_body_ang_vel",
    )
    weights = tuple(terms[k].weight for k in tracking)
    reward = partial(
        reward_and_termination, dt=float(env.dt), joint_limits=env.simulator.dof_pos_limits,
        weights=weights, sigmas=tuple(terms[k].params["sigma"] for k in tracking),
        action_rate=terms["action_rate_l2"].weight, joint_limit=terms["limits_dof_pos"].weight,
        thresholds=env.termination_manager.cfg.terms["bad_tracking"].params,
    )
    return reward, sum(weights) * env.dt / (1 - gamma)


def _angle_sq(q: Tensor, target: Tensor) -> Tensor:
    # Equivalent to (trace(RᵀR_ref)−1)/2 with the acos clamp from SuperVisualMimic.
    cos = 2 * (quat_norm(q) * quat_norm(target)).sum(-1).square() - 1
    return cos.clamp(-1 + 1e-7, 1 - 1e-7).acos().square()


def reward_and_termination(frame, action, next_frame, *, dt, joint_limits, weights, sigmas,
                           action_rate, joint_limit, thresholds):
    """Score the predicted post-action pose against the current reference."""
    ref = frame.context.reference
    p_w, quat_w_b, v_w, omega_w = next_frame.bodies
    # SuperVisualMimic tracking_reward re-anchors only body poses, at the predicted pelvis.
    root, quat = p_w[..., 0, :], quat_w_b[..., 0, :]
    ref_root, ref_quat = ref.body_pos_w[..., 0, :], ref.body_quat_w[..., 0, :]
    delta_yaw = yaw_angle(quat_mul(quat, quat_inverse(ref_quat)))
    target_pos, target_quat = align_reference(ref.body_pos_w, ref.body_quat_w, 0, root, delta_yaw)
    errors_sq = (
        (root - ref_root).square().sum(-1),
        _angle_sq(quat, ref_quat),
        (p_w - target_pos).square().sum(-1).mean(-1),
        _angle_sq(quat_w_b, target_quat).mean(-1),
        (v_w - ref.body_lin_vel_w).square().sum(-1).mean(-1),
        (omega_w - ref.body_ang_vel_w).square().sum(-1).mean(-1),
    )
    reward = sum(w * torch.exp(-e / sigma**2) for w, e, sigma in zip(weights, errors_sq, sigmas, strict=True))
    q = next_frame.state[..., 13:13 + NUM_JOINTS]
    lower, upper = joint_limits.unbind(-1)
    violation = (lower - q).clamp_min(0.) + (q - upper).clamp_min(0.)
    reward = reward + action_rate * (action - frame.previous_action).square().sum(-1)
    reward = reward + joint_limit * violation.sum(-1)

    # SuperVisualMimic, Sec. 3.3, Eq. (6). The smooth failure probability discounts future rewards.
    error = tracking_error(root, quat, ref_root, ref_quat, **thresholds)
    return dt * reward, torch.sigmoid((error - 1.) / .05)
