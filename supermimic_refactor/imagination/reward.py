"""Differentiable rewards and analytic termination over imagined trajectories."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from .. import NUM_JOINTS
from ..world_model.geometry import (
    ForwardKinematics,
    align_reference,
    quat_error_magnitude,
    quat_rotate_inverse,
)

if TYPE_CHECKING:
    from .rollout import ImaginedTrace


REFERENCE_REWARD_TERMS = (
    "motion_global_ref_position_error_exp",
    "motion_global_ref_orientation_error_exp",
    "motion_relative_body_position_error_exp",
    "motion_relative_body_orientation_error_exp",
    "motion_global_body_lin_vel",
    "motion_global_body_ang_vel",
    "action_rate_l2",
    "limits_dof_pos",
)


class ReferenceReward(nn.Module):
    """PHP 参考跟踪奖励；输入必须已经包含 FK 和参考对齐结果。"""

    def __init__(self, *, dt: float, joint_limits: torch.Tensor, body_ids: torch.Tensor,
                 anchor_id: int, weights: Mapping[str, float], sigmas: Mapping[str, float],
                 soft_joint_limit: float = .95) -> None:
        super().__init__()
        if set(weights) != set(REFERENCE_REWARD_TERMS):
            raise ValueError(f"Reference reward weights must contain {REFERENCE_REWARD_TERMS}")
        self.dt, self.anchor_id = float(dt), anchor_id
        self.weights = {name: float(weights[name]) for name in REFERENCE_REWARD_TERMS}
        self.sigmas = {name: float(sigmas[name]) for name in REFERENCE_REWARD_TERMS[:6]}
        self.soft_joint_limit = float(soft_joint_limit)
        self.register_buffer("joint_limits", joint_limits)
        self.register_buffer("body_ids", body_ids.long())
        self.max_step_reward = self.dt * sum(max(weight, 0.) for weight in self.weights.values())

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        reference: dict[str, torch.Tensor],
        body_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        aligned_reference: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        p_w, quat_wb, v_w, omega_w = body_states
        body_ids, anchor_id = self.body_ids, self.anchor_id

        # 计算锚点、相对身体位姿以及世界坐标身体速度的跟踪误差。
        e_p_sq = (reference["ref_pos_w"] - p_w[:, anchor_id]).square().sum(-1)
        e_R_sq = quat_error_magnitude(reference["ref_quat_w"], quat_wb[:, anchor_id]).square()
        e_body_p_sq = (aligned_reference[0] - p_w[:, body_ids]).square().sum(-1).mean(-1)
        e_body_R_sq = quat_error_magnitude(aligned_reference[1], quat_wb[:, body_ids]).square().mean(-1)
        e_v_sq = (reference["body_lin_vel_w"] - v_w[:, body_ids]).square().sum(-1).mean(-1)
        e_omega_sq = (reference["body_ang_vel_w"] - omega_w[:, body_ids]).square().sum(-1).mean(-1)

        # 动作变化和软关节限位与 PHP 奖励保持同一物理定义。
        e_delta_a_sq = (previous_action - action).square().sum(-1)
        q_mid = self.joint_limits.mean(-1)
        q_half = .5 * self.soft_joint_limit * (self.joint_limits[:, 1] - self.joint_limits[:, 0])
        q = state[..., 13:13 + NUM_JOINTS]
        e_q_limit = ((q_mid - q_half - q).clamp_min(0.) + (q - q_mid - q_half).clamp_min(0.)).sum(-1)

        terms = {
            "motion_global_ref_position_error_exp": torch.exp(-e_p_sq / self.sigmas[REFERENCE_REWARD_TERMS[0]]**2),
            "motion_global_ref_orientation_error_exp": torch.exp(-e_R_sq / self.sigmas[REFERENCE_REWARD_TERMS[1]]**2),
            "motion_relative_body_position_error_exp": torch.exp(-e_body_p_sq / self.sigmas[REFERENCE_REWARD_TERMS[2]]**2),
            "motion_relative_body_orientation_error_exp": torch.exp(-e_body_R_sq / self.sigmas[REFERENCE_REWARD_TERMS[3]]**2),
            "motion_global_body_lin_vel": torch.exp(-e_v_sq / self.sigmas[REFERENCE_REWARD_TERMS[4]]**2),
            "motion_global_body_ang_vel": torch.exp(-e_omega_sq / self.sigmas[REFERENCE_REWARD_TERMS[5]]**2),
            "action_rate_l2": e_delta_a_sq,
            "limits_dof_pos": e_q_limit,
        }
        r = sum(terms[name] * self.weights[name] for name in REFERENCE_REWARD_TERMS) * self.dt
        return r, {name: value.detach() for name, value in terms.items()}


class ReferenceTermination(nn.Module):
    """PHP 三项跟踪终止条件及其可微概率近似。"""

    def __init__(self, *, anchor_id: int, body_ids: torch.Tensor, gravity: torch.Tensor,
                 end_effector_indices: torch.Tensor, thresholds: tuple[float, float, float]) -> None:
        super().__init__()
        self.anchor_id = anchor_id
        self.register_buffer("body_ids", body_ids.long())
        self.register_buffer("end_effector_indices", end_effector_indices.long())
        self.register_buffer("thresholds", torch.tensor(thresholds))
        self.register_buffer("gravity_w", gravity.reshape(1, 3))

    def forward(
        self,
        reference: dict[str, torch.Tensor],
        body_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        aligned_reference: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_w, quat_wb = body_states[:2]
        e_pos = (reference["ref_pos_w"] - p_w[:, self.anchor_id]).norm(dim=-1)
        gravity_w = self.gravity_w.expand(len(p_w), -1)
        gravity_ref_b = quat_rotate_inverse(reference["ref_quat_w"], gravity_w)
        gravity_b = quat_rotate_inverse(quat_wb[:, self.anchor_id], gravity_w)
        e_tilt = (gravity_ref_b[:, 2] - gravity_b[:, 2]).abs()
        e_ee = (aligned_reference[0][:, self.end_effector_indices]
                - p_w[:, self.body_ids][:, self.end_effector_indices]).norm(dim=-1).amax(-1)
        e_track = torch.stack((e_pos, e_tilt, e_ee), -1)

        thresholds = self.thresholds.to(e_track)
        e_track_norm = e_track / thresholds
        prob_done = torch.sigmoid((e_track_norm.amax(-1) - 1.) / .05)
        terminated = (e_track > thresholds).any(-1)
        return e_track, prob_done, terminated


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def reference_feedback(
    trace: ImaginedTrace,
    batch: Mapping[str, Any],
    kinematics: ForwardKinematics,
    reward: ReferenceReward,
    termination: ReferenceTermination,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score the post-step state against the pre-step full-body reference."""
    horizon, batch_size = trace.actions.shape[:2]
    # 展平顺序为 [时间, 环境]，平移一个 batch 即可取下一步连杆状态。
    com = batch["com_offsets"].expand(horizon + 1, *batch["com_offsets"].shape)
    bodies = kinematics(trace.states.flatten(0, 1), com.flatten(0, 1))
    current_bodies = tuple(value[:-batch_size] for value in bodies[:2])
    next_bodies = tuple(value[batch_size:] for value in bodies)
    reference = {
        name: value[:horizon].flatten(0, 1)
        for name, value in batch["reference"].items()
    }
    aligned = align_reference(reference, current_bodies, anchor_id=reward.anchor_id)
    previous = torch.cat((batch["previous_action"][None], trace.actions[:-1]), 0).flatten(0, 1)

    # 所有时间步展平成一个大 batch，统一计算参考奖励和软终止概率。
    rewards, _ = reward(
        trace.states[1:].flatten(0, 1), trace.actions.flatten(0, 1), previous,
        reference, next_bodies, aligned,
    )
    _, probability, _ = termination(reference, next_bodies, aligned)
    return rewards.reshape(horizon, batch_size), probability.reshape(horizon, batch_size)
