"""策略、世界模型和任务反馈的可微闭环展开。"""
from typing import NamedTuple

import torch

from ..world_model.model import to_reference_state
from ..env.reward import transition_terms, tracking_errors, termination_probability, velocity_feedback


class ImaginedTrajectory(NamedTuple):
    observations: torch.Tensor
    rewards: torch.Tensor
    termination_probability: torch.Tensor


class ImaginedRollout:
    """参考轨迹与视觉指令轨迹；视觉特征随世界模型递推。"""

    def __init__(self, actor, model, task, observations, *, horizon=32):
        self.actor, self.model, self.task = actor, model, task
        self.horizon, self.observations = horizon, observations
        self.reference_commands = task.reference_commands
        self.value_max = task.value_max

    def goal(self, bodies, reference, noisy=False):
        i = self.task.anchor_id
        return self.observations.goal(reference, bodies[0][:, i], bodies[1][:, i], noisy=noisy)

    def step_inputs(self, state, applied_targets, origins, frames, context, goal):
        terrain = self.task.world_geometry(state, origins, frames)
        s_wm, s, z = self.model.encode_inputs(state, applied_targets, terrain, context)
        # Critic 始终使用 FP32；只有动力学也是 FP32 时才共用地形编码。
        if self.model.use_bf16 and state.is_cuda:
            z_terrain = self.model.terrain_encoder(terrain).float()
        else:
            z_terrain = z[..., -self.model.terrain_dim:].float()
        obs_v = torch.cat((s, context, z_terrain, goal), -1)
        return s_wm, z, obs_v

    def terminal_value(self, state, origins, frames, context, goal):
        terrain = self.task.world_geometry(state, origins, frames)
        z = self.model.terrain_encoder(terrain).float()
        return torch.cat((self.model.canonical(to_reference_state(state)), context, z, goal), -1)

    @torch.compile(fullgraph=True, dynamic=False, options={'triton.cudagraphs': False})
    def reference_step(self, state, previous, history, default, context, com, reference, relative):
        bodies = self.task.kinematics(state, com)
        goal = self.goal(bodies, reference)
        action = self.actor.reference(history, self.goal(bodies, reference, noisy=True))
        clipped = action.clamp(-self.task.action_clip, self.task.action_clip)
        s_wm, z, obs_v = self.step_inputs(state, default+clipped*self.task.action_scales,
                                         reference['env_origin'], reference['frame'], context, goal)
        next_state = self.model(s_wm, z)
        next_bodies = self.task.kinematics(next_state, com)
        if relative is None:
            relative = self.task.aligned_reference(reference, bodies)
        reward, _ = transition_terms(self.task, next_state, action, previous, default,
                                             reference, com, relative, next_bodies)
        errors = tracking_errors(self.task, next_state, reference, com, next_bodies, relative)
        done = termination_probability(self.task, errors)
        prop = self.observations.proprio(next_state, action, default, next_bodies[1][:, self.task.anchor_id])
        history = torch.cat((history[:, 1:], prop[:, None]), 1)
        return next_state, action, history, obs_v.detach(), reward, done

    # PyTorch 2.7 的混合反馈反传触发 inplace buffer 调度错误；保留 fullgraph，仅关闭该优化。
    @torch.compile(fullgraph=True, dynamic=False,
                   options={'triton.cudagraphs': False, 'inplace_buffers': False})
    def command_step(self, state, previous, history, depth_latent, default, context, com,
                     command, origins, frames, reference, reference_mode, relative):
        # 想象目标只更新指令编码器；CNN 的梯度来自真实状态潜变量对齐。
        z_depth = depth_latent.detach()
        a = self.actor.command_from_latent(history, command, z_depth)
        bodies = self.task.kinematics(state, com)
        g_ref = self.goal(bodies, reference)
        g_v = torch.cat((command, reference_mode[:, None].to(command.dtype),
                        torch.where(reference_mode[:, None], g_ref, 0.)), -1)
        a_clip = a.clamp(-self.task.action_clip, self.task.action_clip)
        u = default+a_clip*self.task.action_scales
        s_wm, z, obs_v = self.step_inputs(state, u, origins, frames, context, g_v)
        s_next = self.model(s_wm, z)
        z_depth_next = self.model.predict_depth(z, depth_latent)
        next_bodies = self.task.kinematics(s_next, com)
        r_vel, prob_vel, _ = velocity_feedback(self.task, s_next, a, previous, command, origins, frames, com, next_bodies)
        if relative is None:
            relative = self.task.aligned_reference(reference, bodies)
        r_ref, _ = transition_terms(self.task, s_next, a, previous, default, reference, com, relative, next_bodies)
        e_track = tracking_errors(self.task, s_next, reference, com, next_bodies, relative)
        prob_ref = termination_probability(self.task, e_track)
        r = torch.where(reference_mode, r_ref, r_vel)
        prob_done = torch.where(reference_mode, prob_ref, prob_vel)
        o = self.observations.proprio(s_next, a, default, next_bodies[1][:, self.task.anchor_id])
        h_prop = torch.cat((history[:, 1:], o[:, None]), 1)
        return s_next, a, h_prop, obs_v.detach(), r, prob_done, z_depth_next

    def imagine_command(self, batch, references, depth_latent):
        """复用已编译的单步，跨步保留 BPTT；不渲染、不读取相机历史、不运行 CNN。"""
        s, a_prev, h_prop = batch['state'], batch['action'], batch['history']
        q_def, xi, com_b = batch['default_dof_pos'], batch['context'], batch['com_offsets']
        p_origin_w, f = batch['env_origin'], batch['frame']
        z_depth = depth_latent
        mode = batch['command_from_reference']
        relative = (batch['relative_body_target_pos'], batch['relative_body_target_quat'])
        obs_v_seq, r_seq, prob_done_seq = [], [], []
        for t in range(self.horizon):
            ref = {name: value[t] for name, value in references.items()}
            c_cmd = torch.where(mode[:, None],
                self.reference_commands[ref['frame']], batch['command'])
            s, a_prev, h_prop, obs_v, r, prob_done, z_depth = self.command_step(
                s, a_prev, h_prop, z_depth, q_def, xi, com_b,
                c_cmd, p_origin_w, f, ref, mode, relative)
            relative = None
            obs_v_seq.append(obs_v)
            r_seq.append(r)
            prob_done_seq.append(prob_done)
        c_cmd = torch.where(mode[:, None],
            self.reference_commands[references['frame'][-1]], batch['command'])
        ref = {name: value[-1] for name, value in references.items()}
        g_ref = self.goal(self.task.kinematics(s, com_b), ref)
        g_v = torch.cat((c_cmd, mode[:, None].to(c_cmd.dtype), torch.where(mode[:, None], g_ref, 0.)), -1)
        obs_v_end = self.terminal_value(s, p_origin_w, f, xi, g_v)
        obs_v_seq.append(obs_v_end)
        return ImaginedTrajectory(torch.stack(obs_v_seq), torch.stack(r_seq), torch.stack(prob_done_seq))

    def imagine(self, batch, branch):
        refs = self.task.reference_sequence(batch['goal_frame'], batch['env_origin'], self.horizon,
                                             batch['goal_end'] if branch else None)
        if branch:
            # 起点使用当时实际送给策略的含噪、延迟图像，不再重建历史曝光。
            with torch.no_grad():
                z_depth = self.actor.encode_depth(batch['depth'].float())
            return self.imagine_command(batch, refs, z_depth)

        state, previous, history = batch['state'], batch['action'], batch['history']
        default, context, com = batch['default_dof_pos'], batch['context'], batch['com_offsets']
        origins, frames = batch['env_origin'], batch['frame']
        relative = (batch['relative_body_target_pos'], batch['relative_body_target_quat'])
        values, rewards, dones = [], [], []
        for t in range(self.horizon):
            ref = {name: value[t] for name, value in refs.items()}
            state, previous, history, value, reward, done = self.reference_step(
                state, previous, history, default, context, com, ref, relative)
            relative = None
            values.append(value)
            rewards.append(reward)
            dones.append(done)
        ref = {name: value[-1] for name, value in refs.items()}
        goal = self.goal(self.task.kinematics(state, com), ref)
        frames = ref['frame']
        terminal = self.terminal_value(state, origins, frames, context, goal)
        values.append(terminal)
        return ImaginedTrajectory(torch.stack(values), torch.stack(rewards), torch.stack(dones))
