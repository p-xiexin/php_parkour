"""参考数据、指令采样与任务边界；批次计算不读取真实环境的当前状态。"""
import torch
from holosoma.utils.rotations import quat_apply, quat_inverse, quat_mul, quat_rotate_inverse, yaw_quat

from .reward import tracking_errors


class TensorTask:
    def __init__(self, env, kinematics, world_geometry, *, reward, reference_fraction,
                 command_interval, standing_probability, command_ranges, min_height, max_tilt):
        # 纯张量计算不需要加载 PHP 环境类；构造任务时再加载。
        from holosoma.managers.observation.terms.wbt import gravity_vector
        # 机器人与控制：几何模型、时间步、动作范围和关节限位。
        self.kinematics, self.world_geometry = kinematics, world_geometry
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

        # 任务反馈：跟踪阈值与原奖励配置。
        tracking_cfg = env.termination_manager.cfg.terms["bad_tracking"].params
        self.tracking_ee_indices = [tracking_cfg["body_names_to_track"].index(name)
            for name in tracking_cfg["bad_motion_body_pos_body_names"]]
        self.termination_thresholds = tuple(float(tracking_cfg[name]) for name in
            ("bad_ref_pos_threshold","bad_ref_ori_threshold","bad_motion_body_pos_threshold"))
        self.reward_cfg = dict(zip(env.reward_manager._term_names,env.reward_manager._term_cfgs))
        self.max_step_reward = self.dt * sum(term.weight for term in self.reward_cfg.values() if term.weight > 0.)

        n_ref = int(env.num_envs * reference_fraction)
        self.branch = (torch.arange(env.num_envs, device=env.device) >= n_ref).long()
        self.reference_mask, self.velocity_mask = self.branch == 0, self.branch == 1
        self.reference_count = n_ref
        self.command_interval, self.standing_probability = command_interval, standing_probability
        self.command_ranges = torch.tensor(command_ranges, device=env.device)
        self.command = torch.zeros(env.num_envs, 3, device=env.device)
        self.command_from_reference = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.command_age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.birth_step = env.episode_length_buf.clone()
        self.birth_frame = cmd.time_steps.clone()
        self.goal_frame = self.birth_frame.clone()
        motion = cmd.motion
        self.clip_ends = motion.motion_ends.nonzero().flatten()
        root = cmd._root_body_index_in_motion
        quat_wh = yaw_quat(motion._body_quat_w[:, root], w_last=True)
        v_h = quat_rotate_inverse(quat_wh, motion._body_lin_vel_w[:, root], w_last=True)
        commands = torch.cat((v_h[:, :2], motion._body_ang_vel_w[:, root, 2:3]), -1)
        # Centered reference commands never average across adjacent source clips.
        frames = torch.arange(len(commands), device=env.device)
        clip = torch.searchsorted(self.clip_ends, frames)
        lower = torch.where(clip > 0, self.clip_ends[(clip - 1).clamp_min(0)] + 1, 0)
        lo = torch.maximum(frames - 12, lower)
        hi = torch.minimum(frames + 13, self.clip_ends[clip] + 1)
        prefix = torch.cat((commands.new_zeros(1, 3, dtype=torch.float64), commands.double().cumsum(0)))
        self.reference_commands = ((prefix[hi] - prefix[lo]) / (hi - lo)[:, None]).float()
        self.reference_commands.clamp_(*self.command_ranges.unbind(1))
        self.goal_end = (self.clip_ends[torch.searchsorted(self.clip_ends, self.birth_frame)] - 1).clamp_min(0)

        joint_names = list(env.dof_names)
        default_joint_pos = [[env.robot_config.init_state.default_joint_angles[n] for n in joint_names]]
        self.min_height, self.max_tilt = min_height, max_tilt
        self.reward = dict(reward)
        self.default_joint_pos = torch.as_tensor(default_joint_pos, device=self.device, dtype=torch.float32)
        self.upper_body_indices = [i for i, name in enumerate(joint_names)
                                   if any(part in name for part in ('waist', 'shoulder', 'elbow', 'wrist'))]
        names = [self.kinematics.names[int(i)] for i in self.kinematics.output_link_ids.cpu()]
        self.torso_index = names.index('torso_link')
        self.foot_indices = [names.index(name) for name in ('left_ankle_roll_link', 'right_ankle_roll_link')]
        self.value_max = (self.max_step_reward,
            max(self.max_step_reward, (self.reward['tracking_linear']+self.reward['tracking_yaw'])*self.dt))

    @torch.no_grad()
    def reference_sequence(self, frames, origins, horizon, ends=None):
        motion = self.motion
        f = frames[None]+torch.arange(horizon+1, device=frames.device)[:, None]
        if ends is not None:
            f = torch.minimum(f, ends[None])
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

    def valid_imagination_start(self, frames, horizon):
        # [frame, frame+horizon] 内不能有片尾；静态前缀表避免逐步扫描回放。
        counts = self.motion_end_counts_cpu if frames.device.type == "cpu" else self.motion_end_counts
        end = frames + horizon + 1
        n_frames = len(self.motion_ends)
        return (end <= n_frames) & (counts[end.clamp_max(n_frames)] == counts[frames.clamp_max(n_frames)])

    def resample_commands(self, env_ids, *, reset=True):
        if not len(env_ids):
            return
        # 奖励类型固定一整个回合；随机速度回合可以按原周期更新指令。
        if reset:
            self.command_from_reference[env_ids] = torch.rand(len(env_ids), device=self.device) < .5
        low, high = self.command_ranges.unbind(1)
        sampled = low + torch.rand(len(env_ids), 3, device=self.device) * (high - low)
        standing = torch.rand(len(env_ids), device=self.device) < self.standing_probability
        sampled[standing] = 0.
        self.command[env_ids] = sampled
        self.command_age[env_ids] = 0

    def update_commands(self, frames, episode_steps):
        elapsed = episode_steps - self.birth_step
        self.goal_frame = torch.where(self.reference_mask, frames,
            torch.minimum(self.birth_frame + elapsed, self.goal_end))
        reference = self.reference_commands[self.goal_frame]
        self.command = torch.where(self.command_from_reference[:, None], reference, self.command)

    def reset_commands(self, ids, frames, episode_steps):
        self.birth_frame[ids] = frames[ids]
        self.birth_step[ids] = episode_steps[ids]
        self.goal_end[ids] = (self.clip_ends[
            torch.searchsorted(self.clip_ends, self.birth_frame[ids])] - 1).clamp_min(0)
        self.resample_commands(ids[self.velocity_mask[ids]])
        self.update_commands(frames, episode_steps)

    def step_commands(self, frames, episode_steps):
        self.command_age[self.velocity_mask] += 1
        ids = (self.velocity_mask & ~self.command_from_reference
               & (self.command_age >= self.command_interval)).nonzero().flatten()
        self.resample_commands(ids, reset=False)
        self.update_commands(frames, episode_steps)

    def start_mask(self, fields, horizon, branch):
        frames = fields['frame']
        allowed = (fields['branch'] == branch) & fields['observation_valid']
        allowed &= fields['episode_step']+horizon < self.max_episode_steps
        if branch == 0:
            allowed &= self.valid_imagination_start(frames.flatten(), horizon).reshape_as(frames)
        else:
            paired = fields['command_from_reference']
            complete = fields['goal_frame']+horizon <= fields['goal_end']
            allowed &= ~paired | (fields['reference_active'] & complete)
        return allowed

    @torch.no_grad()
    def alignment_targets(self, batch, observations):
        sequence = self.reference_sequence(batch['goal_frame'], batch['env_origin'], 0)
        ref = {name: value[0] for name, value in sequence.items()}
        bodies = self.kinematics(batch['state'], batch['com_offsets'])
        goal = observations.goal(ref, bodies[0][:, self.anchor_id], bodies[1][:, self.anchor_id], noisy=False)
        errors = tracking_errors(self, batch['state'], ref, batch['com_offsets'], bodies=bodies)
        limits = errors.new_tensor(self.termination_thresholds)
        valid = batch['command_from_reference'] & batch['reference_active'] & (errors <= limits).all(-1)
        return goal, valid
