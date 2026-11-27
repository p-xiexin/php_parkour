"""PHP 可微跟踪反馈与新增速度任务奖励。"""
from typing import NamedTuple

import torch
from holosoma.utils.rotations import quat_apply, quat_rotate_inverse, yaw_quat, quat_error_magnitude


class TaskTransition(NamedTuple):
    reward: torch.Tensor
    reward_terms: dict[str, torch.Tensor]


def velocity_terms(state, action, previous, command, joint_limits, dt, ground_height,
                   torso_quaternion, torso_angular_velocity, *, default_joint_pos,
                   upper_body_indices, foot_position, foot_velocity, reward_config,
                   min_height=.25, max_tilt=1.5):
    """速度任务；脚部高度仅作为可微近地门控，不是接触力预测。"""
    cfg = reward_config
    quat_wh = yaw_quat(state[:, 3:7], w_last=True)
    v_h = quat_rotate_inverse(quat_wh, state[:, 7:10], w_last=True)
    omega_h = quat_rotate_inverse(quat_wh, torso_angular_velocity, w_last=True)
    up = torch.zeros_like(v_h)
    up[:, 2] = 1.
    torso_up_h = quat_rotate_inverse(quat_wh,
        quat_apply(torso_quaternion, up, w_last=True), w_last=True)
    root_up_w = quat_apply(state[:, 3:7], up, w_last=True)
    q_mid = joint_limits.mean(-1)
    q_half = .475 * (joint_limits[:, 1] - joint_limits[:, 0])
    q = state[:, 13:42]
    limit = ((q_mid-q_half-q).clamp_min(0) + (q-q_mid-q_half).clamp_min(0)).sum(-1)
    height = state[:, 2]-ground_height
    stand = ((command[:, :2].square().sum(-1) < cfg['standing_linear_threshold']**2)
             & (command[:, 2].abs() < cfg['standing_yaw_threshold'])).to(state.dtype)
    e_q_sq = (q-default_joint_pos).square()
    # 静止约束全身姿态；运动时只轻约束上体，腿部由速度目标和动作先验决定。
    e_pose = (cfg['standing_pose']*stand*e_q_sq.sum(-1)
              + cfg['moving_upper_pose']*(1-stand)*e_q_sq[:, upper_body_indices].sum(-1))
    h_foot = foot_position[..., 2]-ground_height[:, None]
    near_ground = torch.sigmoid((cfg['contact_height']-h_foot)/cfg['contact_width'])
    e_slip = (near_ground*foot_velocity[..., :2].square().sum(-1)).sum(-1)
    reward = dt * (
        cfg['tracking_linear']*torch.exp(
            -(v_h[:, :2]-command[:, :2]).square().sum(-1)/cfg['tracking_linear_variance'])
        + cfg['tracking_yaw']*torch.exp(
            -(state[:, 12]-command[:, 2]).square()/cfg['tracking_yaw_variance'])
        - cfg['action_rate']*(action-previous).square().sum(-1)
        - cfg['joint_limits']*limit
        - cfg['torso_rate']*omega_h[:, :2].square().sum(-1)
        - cfg['upright']*torso_up_h[:, :2].square().sum(-1)
        - e_pose - cfg['standing_joint_velocity']*stand*state[:, 42:71].square().sum(-1)
        - cfg['foot_slip']*e_slip
    )
    tilt = 1-root_up_w[:, 2]
    error = torch.maximum((min_height-height)/min_height, (tilt-max_tilt)/max_tilt)
    return reward, torch.sigmoid(error/.05), (height < min_height) | (tilt > max_tilt)


def transition_terms(task, state, action, previous, default, reference, com, relative=None, bodies=None):
    if bodies is None:
        bodies = task.kinematics(state,com)
    if relative is None:
        relative = task.aligned_reference(reference,bodies)
    body_ids, anchor_id = task.body_ids, task.anchor_id
    # 跟踪误差：锚点位姿、相对身体位姿、世界坐标速度。
    e_p_sq = (reference["ref_pos_w"]-bodies[0][:,anchor_id]).square().sum(-1)
    e_rot_sq = quat_error_magnitude(reference["ref_quat_w"],bodies[1][:,anchor_id]).square()
    e_body_p_sq = (relative[0]-bodies[0][:,body_ids]).square().sum(-1).mean(-1)
    e_body_rot_sq = quat_error_magnitude(relative[1],bodies[1][:,body_ids]).square().mean(-1)
    e_v_sq = (reference["body_lin_vel_w"]-bodies[2][:,body_ids]).square().sum(-1).mean(-1)
    e_omega_sq = (reference["body_ang_vel_w"]-bodies[3][:,body_ids]).square().sum(-1).mean(-1)

    # 正则惩罚：动作变化、软关节限位。
    e_delta_a_sq = (previous-action).square().sum(1)
    q_limits = task.joint_limits
    q_mid, q_span = (q_limits[:,0]+q_limits[:,1])/2, q_limits[:,1]-q_limits[:,0]
    cfg = task.reward_cfg
    scale_q_limit = cfg["limits_dof_pos"].params.get("soft_dof_pos_limit",.95)
    q_lo,q_hi = q_mid-.5*q_span*scale_q_limit,q_mid+.5*q_span*scale_q_limit
    e_q_limit = (
        -(state[:, 13:42] - q_lo).clip(max=0.)
        + (state[:, 13:42] - q_hi).clip(min=0.)
    ).sum(1)

    # 跟踪奖励：按各自 sigma 把误差转换为指数奖励。
    r_terms = {
        "motion_global_ref_position_error_exp": torch.exp(-e_p_sq/cfg["motion_global_ref_position_error_exp"].params["sigma"]**2),
        "motion_global_ref_orientation_error_exp": torch.exp(-e_rot_sq/cfg["motion_global_ref_orientation_error_exp"].params["sigma"]**2),
        "motion_relative_body_position_error_exp": torch.exp(-e_body_p_sq/cfg["motion_relative_body_position_error_exp"].params["sigma"]**2),
        "motion_relative_body_orientation_error_exp": torch.exp(-e_body_rot_sq/cfg["motion_relative_body_orientation_error_exp"].params["sigma"]**2),
        "motion_global_body_lin_vel": torch.exp(-e_v_sq/cfg["motion_global_body_lin_vel"].params["sigma"]**2),
        "motion_global_body_ang_vel": torch.exp(-e_omega_sq/cfg["motion_global_body_ang_vel"].params["sigma"]**2),
        "action_rate_l2": e_delta_a_sq, "limits_dof_pos": e_q_limit}

    # 总奖励：保留 PHP 配置顺序和 dt 缩放。
    r = torch.zeros(len(state),device=state.device)
    for name,cfg_term in cfg.items():
        r = r+r_terms[name]*cfg_term.weight*task.dt
    return TaskTransition(r,r_terms)


def tracking_errors(task, state, reference, com, bodies=None, relative=None):
    """输出 [B,3]：锚点位置误差、竖直轴倾角指标、最大末端位置误差。"""
    if bodies is None:
        bodies = task.kinematics(state,com)
    if relative is None:
        relative = task.aligned_reference(reference,bodies)
    anchor_id = task.anchor_id
    body_ids = task.body_ids
    e_pos = (reference["ref_pos_w"]-bodies[0][:,anchor_id]).norm(dim=-1)
    gravity_w = task.gravity.expand(len(state),-1)
    gravity_ref_b = quat_rotate_inverse(reference["ref_quat_w"],gravity_w,w_last=True)
    gravity_b = quat_rotate_inverse(bodies[1][:,anchor_id],gravity_w,w_last=True)
    e_tilt = (gravity_ref_b[:,2]-gravity_b[:,2]).abs()
    e_ee = (relative[0][:,task.tracking_ee_indices]-bodies[0][:,body_ids][:,task.tracking_ee_indices]).norm(dim=-1).amax(-1)
    return torch.stack((e_pos,e_tilt,e_ee),-1)


def termination_probability(task, tracking_errors):
    """PHP 三项真实终止阈值的平滑版本；0.05 是阈值附近的过渡宽度。"""
    e_max = torch.as_tensor(task.termination_thresholds, device=tracking_errors.device,
                           dtype=tracking_errors.dtype)
    e_norm = (tracking_errors / e_max).amax(-1)
    return torch.sigmoid((e_norm - 1.) / .05)


def velocity_feedback(task, state, action, previous, command, origins, frames, com, bodies=None):
    terrain = task.world_geometry(state, origins, frames)
    # 最低可见支撑面避免前方箱顶把尚未抬起的根部误判为跌倒。
    relative = terrain[:, 0].masked_fill(terrain[:, 1] == 0, float('inf')).flatten(1).amin(-1)
    ground = state[:, 2] + torch.where(torch.isfinite(relative), relative, -state[:, 2]+origins[:, 2])
    if bodies is None:
        bodies = task.kinematics(state, com)
    return velocity_terms(state, action, previous, command, task.joint_limits,
        task.dt, ground, bodies[1][:, task.torso_index], bodies[3][:, task.torso_index],
        default_joint_pos=task.default_joint_pos, upper_body_indices=task.upper_body_indices,
        foot_position=bodies[0][:, task.foot_indices], foot_velocity=bodies[2][:, task.foot_indices],
        reward_config=task.reward, min_height=task.min_height, max_tilt=task.max_tilt)
