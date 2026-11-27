"""PHP 转移采集、域随机化设置与物理参数读取。"""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any, NamedTuple

import torch
from holosoma.config_values.logger import disabled

from wbt_training.config_values.depth_distillation import wbt_distill_depth_obs
from wbt_training.utils.isaacsim_clock import use_php_isaacsim
from wbt_training.utils.registry import RegistryResolver

from .data import build_reference_scene, prepare_reference_box_terrain
from .observations import observation_groups
from .reward import transition_terms, tracking_errors, velocity_feedback


class PolicyInput(NamedTuple):
    history: torch.Tensor
    goal: torch.Tensor
    command: torch.Tensor
    depth: torch.Tensor


class TransitionCapture:
    """采集重置前物理目标，并维护真实观测历史。"""

    def __init__(self, env, task, frame_clip, frame_layout, *, history_length, proprio_dim):
        self.env, self.task = env, task
        self.frame_clip, self.frame_layout = frame_clip, frame_layout
        self.motion_command = env.command_manager.get_state("motion_command")
        self.sampler = self.motion_command.adaptive_timesteps_sampler
        self.sampler.reference_envs = task.reference_mask
        self.previous = None
        self.history = torch.zeros(env.num_envs, history_length, proprio_dim, device=env.device)
        self.previous_episode = torch.full_like(env.episode_length_buf, -1)
        self.original = env._compute_reward
        self.native_check = env._check_termination
        self.native_motion_step = self.motion_command.step
        self.native_motion_reset = self.motion_command.reset
        self.native_motion_config = self.motion_command.motion_cfg
        self.motion_command.motion_cfg = dataclasses.replace(
            self.native_motion_config, freeze_at_timestep_zero_prob=0.)
        env._compute_reward = self._after_reward
        env._check_termination = self._check_termination
        self.motion_command.step = self._step_motion
        self.motion_command.reset = self._reset_motion
        task.resample_commands(task.velocity_mask.nonzero().flatten())
        task.update_commands(self.motion_command.time_steps, env.episode_length_buf)

    @torch.no_grad()
    def inputs(self, observations):
        # PHP manager 已加噪和裁剪，每个真实控制帧只写一次历史。
        env, task = self.env, self.task
        self.proprio = observations['dual_proprio']
        episode = env.dr_episode_count.to(env.device)
        self.history_reset = (episode != self.previous_episode) | self.motion_command.motion_end_reset
        self.history = torch.cat((self.history[:, 1:], self.proprio[:, None]), 1)
        self.history[self.history_reset] = self.proprio[self.history_reset, None].expand(-1, self.history.shape[1], -1)
        self.previous_episode = episode.clone()
        n_ref = task.reference_count
        # 相机曝光、增强、延迟和重置由 PHP ObservationManager 管理。
        self.depth = observations['depth_camera']['depth_cam'][n_ref:, None]
        return PolicyInput(self.history, observations['dual_goal'][:n_ref], task.command[n_ref:], self.depth)

    def step(self, action):
        env = self.env
        sim = env.simulator
        cmd = self.motion_command
        n_ref = self.task.reference_count
        goals = {name: getattr(self.task, name).clone() for name in
                 ("branch", "command", "goal_frame", "goal_end", "command_from_reference")}
        goals["reference_active"] = (
            self.task.birth_frame + self.env.episode_length_buf - self.task.birth_step <= self.task.goal_end)
        # 指令参考按实际相位推进；固定 PHP frame 只用于选择当前地形。
        ref_seq = self.task.reference_sequence(self.task.goal_frame[n_ref:], sim.scene.env_origins[n_ref:], 0)
        self.control_reference = {name: value[0] for name, value in ref_seq.items()}
        # PHP 已按机器人配置排序：连杆位姿为 xyzw，速度为世界坐标质心速度。
        bodies = (sim._rigid_body_pos[n_ref:], sim._rigid_body_rot[n_ref:],
                  sim._rigid_body_vel[n_ref:], sim._rigid_body_ang_vel[n_ref:])
        self.control_relative = self.task.aligned_reference(self.control_reference, bodies)
        s = physical_state(env)
        quat_wb = s[:, 3:7]
        # 本体观测使用 env.base_quat；参考切换后仍需核对其与当前根姿态同步。
        observation_valid = torch.minimum(
            (env.base_quat-quat_wb).abs().amax(-1), (env.base_quat+quat_wb).abs().amax(-1),
        ) < 1e-5
        episode = env.dr_episode_count.to(env.device).clone()
        # action 是观测中的上一动作；target_q 是本步实际施加的 PD 目标。
        current = {
            "state": s,
            "action": env.action_manager.action.detach().clone(),
            "frame": cmd.time_steps.detach().clone(),
            "episode_step": env.episode_length_buf.detach().clone(),
            "relative_body_target_pos": cmd.body_pos_relative_w.detach().clone(),
            "relative_body_target_quat": cmd.body_quat_relative_w.detach().clone(),
            "observation_valid": observation_valid,
        }
        # 接续要求：同一回合/动作/地形、参考帧递增，且物理状态未在两步间跳变。
        continuous = torch.zeros_like(observation_valid)
        if self.previous is not None:
            previous = self.previous
            continuous = ~previous["terminated"] & ~previous["truncated"]
            continuous &= episode == previous["episode"]
            continuous &= current["frame"] == previous["frame"]+self.task.reference_mask.long()
            continuous &= self.frame_clip[current["frame"]] == self.frame_clip[previous["frame"]]
            continuous &= self.frame_layout[current["frame"]] == self.frame_layout[previous["frame"]]
            continuous &= physical_state_continuity(s, previous["next_state"])
        current["continuous"] = continuous
        current.update(proprio=self.proprio, history_reset=self.history_reset, depth=self.depth)
        output = self.env.step({"actions": action})

        # 物理目标来自奖励回调；失败、超时和参考结束步也保留状态监督。
        # 后续重置或推扰造成的跳变，由下一次采集的 continuous 标记断开。
        control = dict(self.env.action_manager.iter_terms())["joint_control"]
        terminal = {
            "next_state": self.next_state,
            "target_q": control._applied_position_targets.detach().clone(),
            "terminated": self.terminated,
            "truncated": self.truncated,
        }
        current.update(terminal)
        self.previous = {name: current[name].clone() for name in
                         ("terminated", "truncated", "frame", "next_state")}
        self.previous["episode"] = episode
        # PHP 已完成本步重置；新课程分布从下一次重置开始生效。
        # 官方 motion_end 属于 timeout；PHP 单独重置参考帧，须在这里统一语义。
        self.sampler.record(
            current["frame"], output[1], self.terminated & ~(self.truncated | self.clip_end),
            self.clip_end, self.truncated & ~self.clip_end,
        )
        transition, result = current, output
        transition.update(goals)
        paired = goals["command_from_reference"][n_ref:]
        for name, value in zip(("relative_body_target_pos", "relative_body_target_quat"), self.control_relative):
            transition[name][n_ref:] = torch.where(paired[:, None, None], value, transition[name][n_ref:])
        # PHP reward rows belong to completed environments, tracking rows to all environments.
        # Keep its aggregation unchanged, but exclude velocity episodes from reference metrics.
        info = dict(result[3])
        reference_done = self.task.reference_mask[result[2].bool()]
        for name in ("episode", "raw_episode"):
            info[name] = {key: value[reference_done] for key, value in info.get(name, {}).items()}
        for name in ("episode_all", "raw_episode_all"):
            info[name] = {key: value[self.task.reference_mask] for key, value in info.get(name, {}).items()}
        info["to_log"] = {
            key: value[self.task.reference_mask] if key.startswith("motion/error_") else value
            for key, value in info.get("to_log", {}).items()
        }
        result = (*result[:3], info)
        return transition, result

    def _check_termination(self):
        self.native_check()
        env = self.env
        sim = env.simulator
        n_ref = self.task.reference_count
        # Mimic 使用 PHP 原反馈；新增任务反馈只计算固定的 Command 半批次。
        s = physical_state(env)[n_ref:]
        a, a_prev = env.action_manager.action[n_ref:], env.action_manager.prev_action[n_ref:]
        bodies = (sim._rigid_body_pos[n_ref:], sim._rigid_body_rot[n_ref:],
                  sim._rigid_body_vel[n_ref:], sim._rigid_body_ang_vel[n_ref:])
        r, _, failed = velocity_feedback(self.task,
            s, a, a_prev, self.task.command[n_ref:], sim.scene.env_origins[n_ref:],
            self.motion_command.time_steps[n_ref:],
            None, bodies)
        r_ref, _ = transition_terms(self.task, s, a, a_prev,
            env.default_dof_pos[n_ref:], self.control_reference, None, self.control_relative, bodies)
        e_track = tracking_errors(self.task, s, self.control_reference, None,
                                          bodies, self.control_relative)
        limits = s.new_tensor(self.task.termination_thresholds)
        paired = self.task.command_from_reference[n_ref:]
        failed = torch.where(paired, (e_track > limits).any(-1), failed)
        self.velocity_reward = torch.where(paired, r_ref, r)
        self.command_clip_end = paired & (self.task.goal_frame[n_ref:] >= self.task.goal_end[n_ref:])
        env.time_out_buf[n_ref:] |= self.command_clip_end
        env.termination_manager.terminated[n_ref:] = failed
        # 匹配参考的回合持续受跟踪目标约束；偏离时失败，不切回速度任务。
        env.reset_buf[n_ref:] = (failed | env.time_out_buf[n_ref:]).to(env.reset_buf.dtype)

    def _after_reward(self):
        env = self.env
        cmd = self.motion_command
        n_ref = self.task.reference_count
        # 在 PHP 重置前保留物理目标和结束标记。
        self.original()
        self.next_state = physical_state(env)
        self.terminated = env.termination_manager.terminated.detach().clone()
        self.truncated = env.time_out_buf.detach().clone()
        f_next = (cmd.time_steps + 1).clamp_max(cmd.motion.time_step_total - 1)
        self.clip_end = cmd.motion.motion_ends[f_next].detach().clone()
        self.clip_end[n_ref:] = self.command_clip_end
        self.env.rew_buf[n_ref:] = self.velocity_reward
        # Native tracking terms describe only the reference half of this experiment.
        for sums in (self.env.reward_manager.episode_sums, self.env.reward_manager.episode_sums_raw):
            for values in sums.values():
                values[self.task.velocity_mask] = 0.

    def _reset_motion(self, env_ids=None):
        ids = self.motion_command._ensure_index_tensor(env_ids)
        ref_ids, vel_ids = ids[self.task.reference_mask[ids]], ids[self.task.velocity_mask[ids]]
        self.native_motion_reset(ref_ids)
        self.sampler.uniform_reset = True
        try:
            self.native_motion_reset(vel_ids)
        finally:
            self.sampler.uniform_reset = False
        self.task.reset_commands(ids, self.motion_command.time_steps, self.env.episode_length_buf)

    def _step_motion(self):
        # 指令环境固定场景帧；目标帧由任务按真实控制步推进。
        self.motion_command.time_steps[self.task.velocity_mask] -= 1
        self.native_motion_step()
        self.task.step_commands(self.motion_command.time_steps, self.env.episode_length_buf)

    def close(self):
        self.env._compute_reward = self.original
        self.env._check_termination = self.native_check
        self.motion_command.step = self.native_motion_step
        self.motion_command.reset = self.native_motion_reset
        self.motion_command.motion_cfg = self.native_motion_config
        self.sampler.reference_envs = None


def physical_state_continuity(current: torch.Tensor, previous_terminal: torch.Tensor,
                              atol: float = 1e-5) -> torch.Tensor:
    """Compare logged states across callbacks outside the controlled transition.

    Root pose is xyzw and all other fields are physical scalar/vector values.
    Quaternion sign is immaterial. In particular, a post-reward velocity push
    is a boundary for deterministic model fitting, not a failure termination.
    """
    if current.shape != previous_terminal.shape or current.shape[-1] < 7:
        raise ValueError("Physical states must have matching pose/state shapes")
    e_linear = torch.cat((current[..., :3]-previous_terminal[..., :3],
                        current[..., 7:]-previous_terminal[..., 7:]), -1)
    quat_wb = current[..., 3:7]
    quat_prev_wb = previous_terminal[..., 3:7]
    e_quat = torch.minimum((quat_wb-quat_prev_wb).abs().amax(-1), (quat_wb+quat_prev_wb).abs().amax(-1))
    return (e_linear.abs().amax(-1) <= atol) & (e_quat <= atol)


def physical_state(env: Any) -> torch.Tensor:
    """状态 71 维：根位姿和速度 13 维、关节角 29 维、关节速度 29 维。"""
    sim = env.simulator
    return torch.cat((sim.robot_root_states[:, :], sim.dof_pos, sim.dof_vel), -1).detach().clone()


def action_targets(env, action, default_dof_pos):
    control = env.robot_config.control
    if control.clip_actions:
        action = action.clamp(-control.action_clip_value, control.action_clip_value)
    return default_dof_pos + action * env.action_scales


# 域随机化：读取实际参数，并提供摩擦随机化回调。
# 关节标定偏移和躯干质心偏移由 PHP 原有随机化回调设置。


def physical_context33(env, context=None):
    """读取域随机化结果：摩擦 1 维、关节标定偏移 29 维、躯干质心偏移 3 维。"""
    sim = env.simulator
    if context is None:
        view = sim._robot.root_physx_view
        context = {
            "com": view.get_coms().to(env.device),
            "material": view.get_material_properties().to(env.device),
        }

    # 质量、惯量、增益和延迟由配置固定；只读取模型使用的随机量。
    mu = context["material"][:, 0, 0:1]
    torso = list(sim._robot.body_names).index(env.robot_config.torso_name)
    com_nom_b = sim.default_coms.to(env.device)
    com_offset_b = context["com"][:, torso, :3] - com_nom_b[:, torso, :3]

    q_nom = torch.tensor(
        [env.robot_config.init_state.default_joint_angles[name] for name in env.dof_names],
        device=env.device, dtype=env.default_dof_pos.dtype,
    )
    b_q = env.default_dof_pos - q_nom
    return torch.cat((mu, b_q, com_offset_b), -1)


def compact_friction_startup(env, env_ids=None, *, sampler, friction_range=(.3,1.2), enabled=True, **_):
    """启动时随机化摩擦：每个机器人各接触部位共用一个静/动摩擦系数，恢复系数为 0。"""
    if not enabled:
        return
    view = env.simulator._robot.root_physx_view
    ids = (
        torch.arange(env.num_envs, dtype=torch.long)
        if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long).cpu()
    )
    if not len(ids):
        return

    material = view.get_material_properties().clone()
    mu = sampler.draw(friction_range, env_ids=ids, device="cpu").to(material.device)
    material[ids, :, 0] = mu[:, None]
    material[ids, :, 1] = mu[:, None]
    material[ids, :, 2] = 0.
    view.set_material_properties(material, ids.to(dtype=torch.int32))


def kinematic_com(env, kinematics):
    """读取随机化后的实际质心并按运动学顺序排列；未映射连杆保留 URDF 值。"""
    com_b = kinematics.com[None].expand(env.num_envs, -1, -1).clone()
    com_phys_b = env.simulator._robot.root_physx_view.get_coms().to(env.device)
    for i, name in enumerate(env.simulator._robot.body_names):
        if name in kinematics.names:
            com_b[:, kinematics.names.index(name)] = com_phys_b[:, i, :3]
    return com_b


def compact_context_config(cfg):
    """Restrict the SM-only physics draws to the reference Table A.3 space.

    Other PHP presets are untouched. A single robot friction, 29 calibration
    offsets and torso COM xyz are exactly the 33 varying physical parameters.
    """
    setup = dict(cfg.randomization.setup_terms)
    material = setup.pop("randomize_robot_rigid_body_material_startup")
    setup["compact_friction_startup"] = dataclasses.replace(material,
        func="wbt_training.supermimic.env.environment:compact_friction_startup",
        params={"friction_range":[.3,1.2],"enabled":True})
    calibration = setup["setup_dof_pos_bias"]
    setup["setup_dof_pos_bias"] = dataclasses.replace(calibration,
        params={"dof_pos_bias_range":[-.01,.01],"dof_pos_bias_additive_overrides":{},"enabled":True})
    # PD、动作延迟、推扰及 reset 直接沿用 PHP；只约束既定的 33 维物理上下文。
    allowed = {"compact_friction_startup","randomize_base_com_startup","setup_dof_pos_bias",
               "actuator_randomizer_state","setup_action_delay_buffers","push_randomizer_state"}
    if set(setup)-allowed:
        raise ValueError(f"Unrepresented setup randomization in context33: {sorted(set(setup)-allowed)}")
    return dataclasses.replace(cfg,randomization=dataclasses.replace(cfg.randomization,
        setup_terms=setup))


def make_environment_config(skill, num_envs, seed, output, *, registry, variants,
                            headless=True):
    # 仅构造真实环境时加载 PHP 实验配置与预处理依赖。
    registries = [registry] if isinstance(registry, (str, Path)) else registry
    registries = [Path.home()/".cache/php-parkour"/name for name in registries]
    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale
    # 配置副本只调整当前训练，不修改 PHP 的原预设。
    cfg = copy.deepcopy(g1_wbt_terrain_ref_noscale)
    cfg = compact_context_config(cfg)
    cfg = dataclasses.replace(cfg, observation=dataclasses.replace(cfg.observation,
        groups={**observation_groups(), "depth_camera": wbt_distill_depth_obs}))
    # The reference dynamics has no contact prediction branch. Its active
    # SuperMimic reward is state/action based, including on real transitions.
    cfg = dataclasses.replace(cfg,reward=dataclasses.replace(cfg.reward,
        terms={name:term for name,term in cfg.reward.terms.items() if name != "undesired_contacts"}))
    cfg = dataclasses.replace(cfg,
        training=dataclasses.replace(cfg.training, num_envs=num_envs, headless=headless,
            seed=seed, name=f"supermimic-{skill}-seed{seed}", registry_name=",".join(path.as_uri() for path in registries),
            preprocess_hook="wbt_training.supermimic.env.data:prepare_reference_box_terrain",
            preprocess_hook_kwargs=json.dumps({"num_variants": variants})),
        logger=dataclasses.replace(disabled, base_dir=str(output / "runtime"),
            video=dataclasses.replace(disabled.video, enabled=False)))
    cfg = copy.deepcopy(use_php_isaacsim(cfg))
    sources = RegistryResolver().resolve(cfg.training.registry_name)
    scene = build_reference_scene([source.directory for source in sources], variants)
    cfg = prepare_reference_box_terrain(cfg, num_variants=variants, scene=scene)
    _, _, case_ids, clip_ids, variant_ids = scene
    return cfg, case_ids, clip_ids, variant_ids
