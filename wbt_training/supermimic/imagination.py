"""想象计算：参考序列、观测、奖励与终止误差。"""
from __future__ import annotations

from typing import NamedTuple

import torch
from holosoma.utils.rotations import (
    quat_apply,
    quat_error_magnitude,
    quat_inverse,
    quat_mul,
    quat_rotate_inverse,
    quaternion_to_matrix,
    subtract_frame_transforms,
    yaw_quat,
)


class TaskObservation(NamedTuple):
    actor: torch.Tensor
    critic: torch.Tensor
    actor_noisy: torch.Tensor
    relative_position: torch.Tensor
    relative_orientation: torch.Tensor


class TaskTransition(NamedTuple):
    reward: torch.Tensor
    reward_terms: dict[str, torch.Tensor]


class TensorTask:
    def __init__(self, env, kinematics, scanner, world_geometry=None):
        # 纯张量计算不需要加载 PHP 环境类；构造任务时再加载。
        from holosoma.managers.observation.terms.wbt import gravity_vector
        # 机器人与控制：几何模型、时间步、动作范围和关节限位。
        self.kinematics, self.scanner, self.world_geometry = kinematics, scanner, world_geometry
        self.gravity = gravity_vector(env)[:1].clone()
        self.device, self.dt = env.device, env.dt
        self.max_episode_steps = int(env.max_episode_length)
        self.clip_actions = env.robot_config.control.clip_actions
        self.action_clip = env.robot_config.control.action_clip_value
        self.action_scales = env.action_scales
        self.joint_limits = env.simulator.hard_dof_pos_limits

        # 参考数据：动作数组、机器人身体索引、动作文件身体索引。
        cmd = env.command_manager.get_state("motion_command")
        self.motion = cmd.motion
        self.motion_ends = cmd.motion.motion_ends
        self.motion_end_counts = torch.cat((self.motion_ends.new_zeros(1, dtype=torch.long),
                                           self.motion_ends.long().cumsum(0)))
        self.motion_end_counts_cpu = self.motion_end_counts.cpu()
        self.body_ids, self.anchor_id = cmd.tracked_body_indexes, cmd.ref_body_index
        self.motion_body_ids = cmd._tracked_body_indexes_in_motion
        self.motion_anchor_id = cmd._ref_body_index_in_motion

        # 观测配置：保留 PHP 排序、噪声、缩放和裁剪。
        obs_cfg = env.observation_manager.cfg
        actor_cfg, critic_cfg = obs_cfg.groups["actor_obs"], obs_cfg.groups["critic_obs"]
        self.actor_terms = tuple(term for _,term in sorted(actor_cfg.terms.items()))
        self.critic_terms = tuple(term for _,term in sorted(critic_cfg.terms.items()))
        self.actor_noise = actor_cfg.enable_noise
        self.observation_bound = obs_cfg.clip_observations
        self.height_offset = actor_cfg.terms["height_scan"].params.get("offset",.5)
        # 高程之前是动作、基座角/线速度、关节位置/速度。
        i_scan = 3*env.default_dof_pos.shape[-1]+6
        self.height_slice = slice(i_scan,i_scan+len(scanner.ray_starts))

        # 任务反馈：跟踪阈值与原奖励配置。
        tracking_cfg = env.termination_manager.cfg.terms["bad_tracking"].params
        self.tracking_ee_indices = [tracking_cfg["body_names_to_track"].index(name)
            for name in tracking_cfg["bad_motion_body_pos_body_names"]]
        self.termination_thresholds = tuple(float(tracking_cfg[name]) for name in
            ("bad_ref_pos_threshold","bad_ref_ori_threshold","bad_motion_body_pos_threshold"))
        self.reward_cfg = dict(zip(env.reward_manager._term_names,env.reward_manager._term_cfgs))
        self.max_step_reward = self.dt * sum(term.weight for term in self.reward_cfg.values() if term.weight > 0.)

    @torch.no_grad()
    def reference_sequence(self, frames, origins, horizon):
        motion = self.motion
        f = frames[None]+torch.arange(horizon+1, device=frames.device)[:, None]
        body_ids = self.motion_body_ids
        anchor_id = self.motion_anchor_id
        return {"joint_pos": motion.get_joint_pos(f.flatten()).reshape(horizon+1,len(frames),-1),
            "joint_vel": motion.get_joint_vel(f.flatten()).reshape(horizon+1,len(frames),-1),
            "body_pos_w": motion._body_pos_w[f][:,:,body_ids]+origins[None,:,None,:],
            "body_quat_w": motion._body_quat_w[f][:,:,body_ids],
            "body_lin_vel_w": motion._body_lin_vel_w[f][:,:,body_ids],
            "body_ang_vel_w": motion._body_ang_vel_w[f][:,:,body_ids],
            "ref_pos_w": motion._body_pos_w[f,anchor_id]+origins[None],
            "ref_quat_w": motion._body_quat_w[f,anchor_id],
            "frame": f, "env_origin": origins.unsqueeze(0).expand(horizon+1,-1,-1)}

    def aligned_reference(self, reference, bodies):
        # 对齐参考航向和水平位置，保留参考动作的世界高度。
        anchor_id = self.anchor_id
        p_ref_w = reference["ref_pos_w"][:,None]
        p_anchor_w = bodies[0][:,anchor_id,None]
        quat_align_w = yaw_quat(
            quat_mul(
                bodies[1][:, anchor_id],
                quat_inverse(reference["ref_quat_w"], w_last=True),
                w_last=True,
            ),
            w_last=True,
        )
        quat_align_w = quat_align_w[:,None].expand(-1,reference["body_pos_w"].shape[1],-1)
        dp_z_w = torch.cat((torch.zeros_like(p_ref_w[...,:2]),p_ref_w[...,2:]-p_anchor_w[...,2:]),-1)
        return (
            p_anchor_w + dp_z_w + quat_apply(
                quat_align_w, reference["body_pos_w"] - p_ref_w, w_last=True
            ),
            quat_mul(quat_align_w, reference["body_quat_w"], w_last=True),
        )

    def observe(self, state, action, default, reference, com, bodies=None, noisy=True):
        """state: [B,71], xyzw；位置/速度为世界坐标。观测使用基座或锚点局部坐标。"""
        if bodies is None:
            bodies = self.kinematics(state,com)
        # 坐标转换：参考和跟踪身体都表达在机器人锚点坐标系。
        body_ids, anchor_id = self.body_ids, self.anchor_id
        p_anchor_w, quat_anchor_wb = bodies[0][:,anchor_id], bodies[1][:,anchor_id]
        p_ref_b, quat_ref_b = subtract_frame_transforms(
            p_anchor_w, quat_anchor_wb, reference["ref_pos_w"], reference["ref_quat_w"]
        )
        p_body_b, quat_body_b = subtract_frame_transforms(
            p_anchor_w[:, None].repeat(1, len(body_ids), 1),
            quat_anchor_wb[:, None].repeat(1, len(body_ids), 1),
            bodies[0][:, body_ids], bodies[1][:, body_ids],
        )
        p_scan_w, p_hit_w = self.scanner(state)

        # 原始观测：基座速度、关节量、地形高度与参考动作。
        omega_b = quat_rotate_inverse(state[:,3:7],state[:,10:13],w_last=True)
        v_b = quat_rotate_inverse(state[:,3:7],state[:,7:10],w_last=True)
        q_rel, qd = state[:,13:42]-default, state[:,42:71]
        h_scan = p_scan_w[:,2,None]-p_hit_w[...,2]-self.height_offset
        z_ref = torch.cat((reference["joint_pos"],reference["joint_vel"]),1)
        p_ref_b = p_ref_b.reshape(len(state),-1)
        rot6d_ref_b = quaternion_to_matrix(quat_ref_b,w_last=True)[...,:2].reshape(len(state),-1)
        p_body_b = p_body_b.reshape(len(state),-1)
        rot6d_body_b = quaternion_to_matrix(quat_body_b,w_last=True)[...,:2].reshape(len(state),-1)

        # 拼接布局：与 PHP 字母排序及现有权重一致。
        obs_pi_terms = (
            action, omega_b, v_b, q_rel, qd, h_scan, z_ref, rot6d_ref_b, p_ref_b,
        )
        obs_v_terms = (*obs_pi_terms, rot6d_body_b, p_body_b)

        # 逐项加噪声，再缩放、裁剪和拼接；保留原随机数调用顺序。
        obs_groups = []
        obs_pi_noisy_terms = []
        for i, (obs_values, term_cfgs) in enumerate((
            (obs_pi_terms, self.actor_terms),
            (obs_v_terms, self.critic_terms),
        )):
            obs_terms = []
            for obs_term,cfg_term in zip(obs_values,term_cfgs):
                obs_term_noisy = obs_term
                if i == 0 and noisy and self.actor_noise and cfg_term.noise > 0:
                    obs_term_noisy = obs_term+(2*torch.rand_like(obs_term)-1)*cfg_term.noise
                scale_obs = torch.as_tensor(cfg_term.scale,device=obs_term.device)
                obs_term, obs_term_noisy = obs_term*scale_obs, obs_term_noisy*scale_obs
                if cfg_term.clip is not None:
                    obs_term, obs_term_noisy = obs_term.clamp(*cfg_term.clip), obs_term_noisy.clamp(*cfg_term.clip)
                obs_terms.append(obs_term)
                if i == 0:
                    obs_pi_noisy_terms.append(obs_term_noisy)
            obs_groups.append(torch.cat(obs_terms,-1).clamp(-self.observation_bound,self.observation_bound))
        obs_pi_noisy = torch.cat(obs_pi_noisy_terms,-1).clamp(-self.observation_bound,self.observation_bound)
        p_rel_w, quat_rel_wb = self.aligned_reference(reference,bodies)
        return TaskObservation(
            obs_groups[0], obs_groups[1], obs_pi_noisy, p_rel_w, quat_rel_wb
        )

    def transition_terms(self, state, action, previous, default, reference, com, relative=None, bodies=None):
        if bodies is None:
            bodies = self.kinematics(state,com)
        if relative is None:
            relative = self.aligned_reference(reference,bodies)
        body_ids, anchor_id = self.body_ids, self.anchor_id
        # 跟踪误差：锚点位姿、相对身体位姿、世界坐标速度。
        e_p_sq = (reference["ref_pos_w"]-bodies[0][:,anchor_id]).square().sum(-1)
        e_rot_sq = quat_error_magnitude(reference["ref_quat_w"],bodies[1][:,anchor_id]).square()
        e_body_p_sq = (relative[0]-bodies[0][:,body_ids]).square().sum(-1).mean(-1)
        e_body_rot_sq = quat_error_magnitude(relative[1],bodies[1][:,body_ids]).square().mean(-1)
        e_v_sq = (reference["body_lin_vel_w"]-bodies[2][:,body_ids]).square().sum(-1).mean(-1)
        e_omega_sq = (reference["body_ang_vel_w"]-bodies[3][:,body_ids]).square().sum(-1).mean(-1)

        # 正则惩罚：动作变化、软关节限位。
        e_delta_a_sq = (previous-action).square().sum(1)
        q_limits = self.joint_limits
        q_mid, q_span = (q_limits[:,0]+q_limits[:,1])/2, q_limits[:,1]-q_limits[:,0]
        cfg = self.reward_cfg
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
            r = r+r_terms[name]*cfg_term.weight*self.dt
        return TaskTransition(r,r_terms)

    def tracking_errors(self, state, reference, com, bodies=None, relative=None):
        """输出 [B,3]：锚点位置误差、竖直轴倾角指标、最大末端位置误差。"""
        if bodies is None:
            bodies = self.kinematics(state,com)
        if relative is None:
            relative = self.aligned_reference(reference,bodies)
        anchor_id = self.anchor_id
        body_ids = self.body_ids
        e_pos = (reference["ref_pos_w"]-bodies[0][:,anchor_id]).norm(dim=-1)
        gravity_w = self.gravity.expand(len(state),-1)
        gravity_ref_b = quat_rotate_inverse(reference["ref_quat_w"],gravity_w,w_last=True)
        gravity_b = quat_rotate_inverse(bodies[1][:,anchor_id],gravity_w,w_last=True)
        e_tilt = (gravity_ref_b[:,2]-gravity_b[:,2]).abs()
        e_ee = (relative[0][:,self.tracking_ee_indices]-bodies[0][:,body_ids][:,self.tracking_ee_indices]).norm(dim=-1).amax(-1)
        return torch.stack((e_pos,e_tilt,e_ee),-1)

    def termination_probability(self, tracking_errors):
        """PHP 三项真实终止阈值的平滑版本；0.05 是阈值附近的过渡宽度。"""
        e_max = torch.as_tensor(self.termination_thresholds, device=tracking_errors.device,
                               dtype=tracking_errors.dtype)
        e_norm = (tracking_errors / e_max).amax(-1)
        return torch.sigmoid((e_norm - 1.) / .05)

    def valid_imagination_start(self, frames, horizon):
        # [frame, frame+horizon] 内不能有片尾；静态前缀表避免逐步扫描回放。
        counts = self.motion_end_counts_cpu if frames.device.type == "cpu" else self.motion_end_counts
        end = frames + horizon + 1
        n_frames = len(self.motion_ends)
        return (end <= n_frames) & (counts[end.clamp_max(n_frames)] == counts[frames.clamp_max(n_frames)])


class ImaginedRollout:
    """策略与世界模型展开轨迹；保留跨步梯度，不更新网络参数。"""

    def __init__(self, actor, model, task, horizon):
        self.actor, self.model, self.task = actor, model, task
        self.horizon = horizon

    # 想象轨迹：动作 → 下一状态 → 奖励与失败概率。
    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def imagine_step(self, state, previous, default, context, com, reference, relative, bodies):
        task = self.task
        obs = task.observe(state, previous, default, reference, com, bodies)
        if relative is None:
            relative = (obs.relative_position, obs.relative_orientation)
        a = self.actor.act_inference({"actor_obs": obs.actor_noisy})
        a_clip = a.clamp(-task.action_clip,task.action_clip) if task.clip_actions else a
        u = default+a_clip*task.action_scales
        s_hat = self.model(state, u,
            task.world_geometry(state,reference["env_origin"],reference["frame"]), context)

        # 用预测状态计算任务反馈。
        body_state = task.kinematics(s_hat, com)
        r, _ = task.transition_terms(s_hat, a, previous, default,
            reference, com, relative, body_state)
        e_track = task.tracking_errors(s_hat,reference,com,bodies=body_state,relative=relative)
        prob_done = task.termination_probability(e_track)
        # 中间 critic 特征仅用于拟合，可 detach；状态、动作和奖励仍保留梯度。
        return s_hat, a, body_state, obs.critic.detach(), r, prob_done

    def imagine(self, batch):
        task = self.task
        s_hat, a_prev = batch["state"], batch["previous_action"]
        q_def, xi, com_b = (batch[k] for k in ("default_dof_pos", "context", "com_offsets"))
        ref_seq = task.reference_sequence(batch["frame"], batch["origins"], self.horizon)
        body_state = task.kinematics(s_hat, com_b)
        ref_rel = (batch["relative_target_pos"], batch["relative_target_quat"])
        obs_v_seq, r_seq, prob_done_seq = [], [], []

        # 连续展开；Actor 回报中的软存活权重处理终止，轨迹本身不重置。
        for t in range(self.horizon):
            ref = {name: value[t] for name, value in ref_seq.items()}
            s_hat, a_prev, body_state, obs_v, r, prob_done = self.imagine_step(
                s_hat, a_prev, q_def, xi, com_b, ref, ref_rel, body_state)
            ref_rel = None
            obs_v_seq.append(obs_v)
            r_seq.append(r)
            prob_done_seq.append(prob_done)

        # 末端价值参与策略目标，这里的观测保留梯度。
        ref = {name: value[-1] for name, value in ref_seq.items()}
        obs_v_seq.append(self.terminal_critic_inputs(s_hat,a_prev,q_def,ref,com_b,body_state))
        return obs_v_seq, r_seq, prob_done_seq


    # 末端观测：关闭噪声，按批分块以限制地形查询的显存。
    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def terminal_observation(self, state, previous, default, reference, com, bodies):
        obs = self.task.observe(state, previous, default, reference, com, bodies, noisy=False)
        return obs.critic

    def terminal_critic_inputs(self, state, previous, default, reference, com, bodies):
        """Bound ray-query temporary memory without changing the rollout batch.

        These noise-free features are independent across environments. Keep
        every sample and its autograd graph; only query them in smaller groups.
        """
        B_chunk = 256
        if len(state) <= B_chunk:
            return self.terminal_observation(state,previous,default,reference,com,bodies)
        obs_v_chunks = []
        for i_start in range(0,len(state),B_chunk):
            ids = slice(i_start,i_start+B_chunk)
            obs_v_chunks.append(self.terminal_observation(state[ids],previous[ids],
                default[ids],{name:value[ids] for name,value in reference.items()},com[ids],
                tuple(value[ids] for value in bodies)))
        return torch.cat(obs_v_chunks,0)


    def sample_starts(self, replay, batch_size):
        task, horizon = self.task, self.horizon
        # 任务决定参考长度、剩余回合长度和观测同步是否合法；回放只负责抽样。
        frames = replay.fields["frame"][:replay.size]
        allowed = task.valid_imagination_start(frames.flatten(), horizon).reshape_as(frames)
        allowed &= replay.fields["observation_valid"][:replay.size]
        allowed &= replay.fields["episode_step"][:replay.size]+horizon < task.max_episode_steps
        sampled = replay.sample_starts(batch_size, allowed, device=task.device, fields=(
            "state", "frame", "action", "env_origin", "context", "default_dof_pos", "com_offsets",
            "relative_body_target_pos", "relative_body_target_quat"))
        return {
            "state": sampled["state"], "frame": sampled["frame"],
            "previous_action": sampled["action"], "origins": sampled["env_origin"],
            "context": sampled["context"], "default_dof_pos": sampled["default_dof_pos"],
            "com_offsets": sampled["com_offsets"],
            "relative_target_pos": sampled["relative_body_target_pos"],
            "relative_target_quat": sampled["relative_body_target_quat"],
        }
