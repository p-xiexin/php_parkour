"""PHP 转移采集、域随机化设置与物理参数读取。"""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import torch
from holosoma.config_values.logger import disabled

from wbt_training.utils.isaacsim_clock import use_php_isaacsim
from wbt_training.utils.registry import RegistryResolver

from .data import build_reference_scene, prepare_reference_box_terrain


# 真实环境交互：采集动作前后的状态与终止标签。

class TransitionCapture:
    """在重置和推扰前保存真实下一状态与结束标记。"""

    def step(self, action: torch.Tensor):
        env = self.env
        sim = env.simulator
        cmd = self.command
        sensor = sim.scene.sensors["height_scanner"]
        s = physical_state(env)
        quat_wb = s[:, 3:7]
        quat_scan_wb = sensor.data.quat_w[:, [1, 2, 3, 0]]
        # 只保存同步判定；三个原始位姿张量不进入回放。
        observation_valid = torch.minimum(
            (env.base_quat-quat_wb).abs().amax(-1), (env.base_quat+quat_wb).abs().amax(-1),
        ) < 1e-5
        observation_valid &= (sensor.data.pos_w-s[:, :3]).abs().amax(-1) < 1e-4
        observation_valid &= torch.minimum(
            (quat_scan_wb-quat_wb).abs().amax(-1), (quat_scan_wb+quat_wb).abs().amax(-1),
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
            continuous = previous["state_valid"] & ~previous["terminated"] & ~previous["truncated"]
            continuous &= episode == previous["episode"]
            continuous &= current["frame"] == previous["frame"]+1
            continuous &= self.frame_clip[current["frame"]] == self.frame_clip[previous["frame"]]
            continuous &= self.frame_layout[current["frame"]] == self.frame_layout[previous["frame"]]
            continuous &= physical_state_continuity(s, previous["next_state"])
        current["continuous"] = continuous
        current.update({k: v.detach().clone() for k, v in env.obs_buf_dict.items()})
        output = self.env.step({"actions": action})

        # 物理目标来自奖励回调；失败、超时和参考结束步也保留状态监督。
        # 后续重置或推扰造成的跳变，由下一次采集的 continuous 标记断开。
        control = dict(self.env.action_manager.iter_terms())["joint_control"]
        terminal = {
            "next_state": self.next_state,
            "target_q": control._applied_position_targets.detach().clone(),
            "terminated": self.terminated,
            "truncated": self.truncated,
            "state_valid": torch.ones_like(self.terminated, dtype=torch.bool),
        }
        current.update(terminal)
        self.previous = {name: current[name].clone() for name in
                         ("state_valid", "terminated", "truncated", "frame", "next_state")}
        self.previous["episode"] = episode
        # PHP 已完成本步重置；新课程分布从下一次重置开始生效。
        # 官方 motion_end 属于 timeout；PHP 单独重置参考帧，须在这里统一语义。
        self.sampler.record(
            current["frame"], output[1], self.terminated & ~(self.truncated | self.clip_end),
            self.clip_end, self.truncated & ~self.clip_end,
        )
        return current, output

    def __init__(self, env: Any, frame_clip, frame_layout):
        self.frame_clip, self.frame_layout = frame_clip, frame_layout
        self.previous = None
        self.env = env
        self.original = env._compute_reward
        self.terminated: torch.Tensor | None = None
        self.command = env.command_manager.get_state("motion_command")
        self.sampler = self.command.adaptive_timesteps_sampler
        env._compute_reward = self._after_reward

    def _after_reward(self) -> None:
        env = self.env
        cmd = self.command
        # 在 PHP 重置前保留物理目标和结束标记。
        self.original()
        self.next_state = physical_state(env)
        self.terminated = env.termination_manager.terminated.detach().clone()
        self.truncated = env.time_out_buf.detach().clone()
        f_next = (cmd.time_steps + 1).clamp_max(cmd.motion.time_step_total - 1)
        self.clip_end = cmd.motion.motion_ends[f_next].detach().clone()

    def close(self) -> None:
        self.env._compute_reward = self.original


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

def physical_parameters(env):
    """读取当前质量、惯量、质心和材料参数，供训练侧计算物理配置指纹。"""
    view = env.simulator._robot.root_physx_view
    return {
        name: getattr(view, method)().to(env.device).clone()
        for name, method in (("mass", "get_masses"), ("inertia", "get_inertias"),
                             ("com", "get_coms"), ("material", "get_material_properties"))
    }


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
        func="wbt_training.supermimic.environment:compact_friction_startup",
        params={"friction_range":[.3,1.2],"enabled":True})
    calibration = setup["setup_dof_pos_bias"]
    setup["setup_dof_pos_bias"] = dataclasses.replace(calibration,
        params={"dof_pos_bias_range":[-.01,.01],"dof_pos_bias_additive_overrides":{},"enabled":True})
    actuator = setup["actuator_randomizer_state"]
    setup["actuator_randomizer_state"] = dataclasses.replace(actuator,
        params={**actuator.params,"enable_pd_gain":False,"enable_rfi_lim":False,
                "kp_range":[1.,1.],"kd_range":[1.,1.],"rfi_lim_range":[1.,1.]})
    delay = setup["setup_action_delay_buffers"]
    setup["setup_action_delay_buffers"] = dataclasses.replace(delay,
        params={"enabled":False,"ctrl_delay_step_range":[0,0]})
    reset = dict(cfg.randomization.reset_terms)
    if "randomize_dof_state" in reset:
        term = reset["randomize_dof_state"]
        reset["randomize_dof_state"] = dataclasses.replace(term,params={**term.params,
            "joint_pos_scale_range":[1.,1.],"joint_pos_bias_range":[0.,0.],
            "joint_vel_range":[0.,0.],"randomize_dof_pos_bias":False})
    allowed = {"compact_friction_startup","randomize_base_com_startup","setup_dof_pos_bias",
               "actuator_randomizer_state","setup_action_delay_buffers","push_randomizer_state"}
    if set(setup)-allowed:
        raise ValueError(f"Unrepresented setup randomization in context33: {sorted(set(setup)-allowed)}")
    return dataclasses.replace(cfg,randomization=dataclasses.replace(cfg.randomization,
        setup_terms=setup,reset_terms=reset))


def make_environment_config(skill, num_envs, seed, output, *, registry, variants, max_boxes, headless=True):
    # 仅构造真实环境时加载 PHP 实验配置与预处理依赖。
    registry = Path.home()/".cache/php-parkour"/registry
    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale
    # The existing network factory resolves symbolic sizes in place.
    cfg = copy.deepcopy(g1_wbt_terrain_ref_noscale)
    cfg = compact_context_config(cfg)
    # The reference dynamics has no contact prediction branch. Its active
    # SuperMimic reward is state/action based, including on real transitions.
    cfg = dataclasses.replace(cfg,reward=dataclasses.replace(cfg.reward,
        terms={name:term for name,term in cfg.reward.terms.items() if name != "undesired_contacts"}))
    cfg = dataclasses.replace(cfg,
        training=dataclasses.replace(cfg.training, num_envs=num_envs, headless=headless,
            seed=seed, name=f"supermimic-{skill}-seed{seed}", registry_name=registry.as_uri(),
            preprocess_hook="wbt_training.supermimic.data:prepare_reference_box_terrain",
            preprocess_hook_kwargs=json.dumps({"num_variants": variants,
                "max_boxes": max_boxes})),
        logger=dataclasses.replace(disabled, base_dir=str(output / "runtime"),
            video=dataclasses.replace(disabled.video, enabled=False)))
    cfg = copy.deepcopy(use_php_isaacsim(cfg))
    source, = RegistryResolver().resolve(cfg.training.registry_name)
    scene = build_reference_scene(source.directory, variants, max_boxes)
    cfg = prepare_reference_box_terrain(cfg, num_variants=variants, max_boxes=max_boxes, scene=scene)
    _, _, boxes, case_ids, clip_ids, variant_ids = scene
    return cfg, boxes, case_ids, clip_ids, variant_ids
