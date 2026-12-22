"""Differentiable G1 tracking reward and soft termination for one imagined step."""

from functools import partial

import torch
from torch import Tensor

from .. import NUM_JOINTS
from ..geom.rotations import (
    quat_apply, quat_error_magnitude, quat_inverse, quat_mul, quat_norm, quat_rotate_inverse, yaw_angle,
)
from .observation import Frame


def standing_error(q, ref, *, leg_count, body_ids, linear_speed, angular_speed):
    """Track the reference legs only while the reference pelvis, ankles and legs are still."""
    # STOP can start during the final stride. Never gate the penalty on the robot's own motion.
    v, omega = ref.body_lin_vel_w, ref.body_ang_vel_w
    still = ref.joint_vel[..., :leg_count].abs().amax(-1) < angular_speed
    for i in body_ids:
        still = still & (v[..., i, :].square().sum(-1) < linear_speed**2)
        still = still & (omega[..., i, :].square().sum(-1) < angular_speed**2)
    error = q[..., :leg_count] - ref.joint_pos[..., :leg_count]
    return still * error.square().sum(-1)


def stand_still(env, **params):
    """Holosoma applies weight and dt after evaluating this term."""
    return standing_error(env.simulator.dof_pos, env.command_manager.get_state("motion_command"), **params)


def bind_reward(env, gamma: float):
    """Bind the WBT reward terms and their discounted upper bound for value targets."""
    motion = env.command_manager.get_state("motion_command").motion_cfg
    tracking = env.termination_manager.cfg.terms["bad_tracking"].params
    end_ids = [motion.body_names_to_track.index(name) for name in tracking["bad_motion_body_pos_body_names"]]
    thresholds = (tracking["bad_ref_pos_threshold"], tracking["bad_ref_ori_threshold"],
                  tracking["bad_motion_body_pos_threshold"])

    # Imagined states have no contact-force history.
    terms = env.reward_manager.cfg.terms
    tracking_names = (
        "motion_global_ref_position_error_exp", "motion_global_ref_orientation_error_exp",
        "motion_relative_body_position_error_exp", "motion_relative_body_orientation_error_exp",
        "motion_global_body_lin_vel", "motion_global_body_ang_vel",
    )
    tracking_terms = [terms[name] for name in tracking_names]
    action_rate = terms["action_rate_l2"]
    joint_limit = terms["limits_dof_pos"]
    standing = terms["stand_still"]
    limits = env.simulator.hard_dof_pos_limits
    mid = limits.mean(-1)
    half = .5 * joint_limit.params["soft_dof_pos_limit"] * (limits[..., 1] - limits[..., 0])
    reward = partial(
        reward_and_termination, dt=float(env.dt), joint_limits=(mid - half, mid + half),
        anchor_id=motion.body_names_to_track.index(motion.body_name_ref[0]),
        end_effector_ids=torch.tensor(end_ids, device=env.device), thresholds=thresholds,
        leg_error=partial(standing_error, **standing.params), standing_weight=standing.weight,
        tracking_weights=tuple(term.weight for term in tracking_terms),
        sigmas=tuple(term.params["sigma"] for term in tracking_terms),
        action_rate_weight=action_rate.weight, joint_limit_weight=joint_limit.weight,
    )
    max_reward = sum(max(term.weight, 0.) for term in terms.values()) * env.dt
    return reward, max_reward / (1 - gamma)


def _aligned_reference(frame: Frame, anchor_id: int) -> tuple[Tensor, Tensor]:
    # PHP stores the first alignment before the action. Later steps use the imagined pre-step pose.
    if frame.context.aligned_reference is not None:
        return frame.context.aligned_reference

    ref = frame.context.reference
    p_w, quat_w_b = frame.bodies[:2]
    p_ref_w = ref.body_pos_w[..., anchor_id, :]
    delta = quat_mul(quat_w_b[..., anchor_id, :], quat_inverse(ref.body_quat_w[..., anchor_id, :]))
    half_yaw = yaw_angle(quat_norm(delta)) / 2
    zero = torch.zeros_like(half_yaw)
    alignment = torch.stack((zero, zero, half_yaw.sin(), half_yaw.cos()), -1).unsqueeze(-2)

    # Match the anchor's horizontal position and heading while retaining the reference height.
    origin = torch.cat((p_w[..., anchor_id, :2], p_ref_w[..., 2:]), -1)
    offsets = ref.body_pos_w - p_ref_w.unsqueeze(-2)
    return origin.unsqueeze(-2) + quat_apply(alignment, offsets), quat_mul(alignment, ref.body_quat_w)


def reward_and_termination(
    frame: Frame, action: Tensor, next_frame: Frame, *, dt: float, joint_limits: tuple[Tensor, Tensor],
    anchor_id: int, end_effector_ids: Tensor, tracking_weights: tuple[float, ...], sigmas: tuple[float, ...],
    action_rate_weight: float, joint_limit_weight: float, leg_error, standing_weight: float,
    thresholds: tuple[float, float, float],
) -> tuple[Tensor, Tensor]:
    """Score state t+1 against reference t. All body indices follow the tracked-body order.

    Tracking weights and sigmas follow errors_sq. Penalties are applied separately.
    """
    ref = frame.context.reference
    p_w, quat_w_b, v_w, omega_w = next_frame.bodies
    target_p_w, target_quat_w_b = _aligned_reference(frame, anchor_id)
    anchor_quat = quat_w_b[..., anchor_id, :]
    ref_quat = ref.body_quat_w[..., anchor_id, :]
    anchor_error = ref.body_pos_w[..., anchor_id, :] - p_w[..., anchor_id, :]
    body_error = target_p_w - p_w

    # Only body poses are aligned. PHP tracks anchor poses and all velocities in world axes.
    errors_sq = (
        anchor_error.square().sum(-1),
        quat_error_magnitude(ref_quat, anchor_quat).square(),
        body_error.square().sum(-1).mean(-1),
        quat_error_magnitude(target_quat_w_b, quat_w_b).square().mean(-1),
        (ref.body_lin_vel_w - v_w).square().sum(-1).mean(-1),
        (ref.body_ang_vel_w - omega_w).square().sum(-1).mean(-1),
    )
    reward = sum(w * torch.exp(-e / sigma**2)
                 for w, e, sigma in zip(tracking_weights, errors_sq, sigmas, strict=True))

    # Action rate uses raw actions. Joint limits use the resulting joint positions.
    q = next_frame.state[..., 13:13 + NUM_JOINTS]
    lower, upper = joint_limits
    violation = (lower - q).clamp_min(0.) + (q - upper).clamp_min(0.)
    reward = reward + action_rate_weight * (frame.previous_action - action).square().sum(-1)
    reward = reward + joint_limit_weight * violation.sum(-1)
    reward = reward + standing_weight * leg_error(q, ref)

    # Soft PHP bad-tracking termination uses the largest threshold-normalized error.
    gravity = torch.zeros_like(anchor_error)
    gravity[..., 2] = -1.
    gravity_ref = quat_rotate_inverse(ref_quat, gravity)
    gravity_body = quat_rotate_inverse(anchor_quat, gravity)
    tilt = (gravity_ref[..., 2] - gravity_body[..., 2]).abs()
    reach = body_error.index_select(-2, end_effector_ids).norm(dim=-1).amax(-1)
    pos_max, tilt_max, reach_max = thresholds
    errors_norm = torch.stack((anchor_error.norm(dim=-1) / pos_max, tilt / tilt_max, reach / reach_max), -1)
    soft_done = torch.sigmoid((errors_norm.amax(-1) - 1.) / .05)
    return reward * dt, soft_done
