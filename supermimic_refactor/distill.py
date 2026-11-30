"""Distill a frozen SuperMimic teacher with PHP's depth DAgger and PPO."""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import hydra
import torch
from holosoma.agents.distillation_ppo.distillation_ppo import DistillationPPO
from holosoma.agents.distillation_ppo.rollout_storage import RolloutStorageDistillation
from holosoma.config_types.observation import ObsGroupCfg, ObsTermCfg
from holosoma.config_values.logger import disabled
from holosoma.managers.observation.base import ObservationTermBase
from holosoma.managers.observation.terms import wbt as proprio
from holosoma.managers.termination.terms.wbt import BadTracking
from holosoma.train_agent import train
from holosoma.utils.sim_utils import setup_simulator_imports
from omegaconf import DictConfig, OmegaConf
from torch import nn
from wbt_training.config_values import experiment as presets
from wbt_training.config_values.terrain import g1_29dof_wbt_terrain_termination
from wbt_training.supermimic.env.data import build_reference_scene, prepare_reference_box_terrain
from wbt_training.utils.isaacsim_clock import use_php_isaacsim
from wbt_training.utils.registry import RegistryResolver
from wbt_training.utils.student_teacher import PhpDistillationPPO

from .imagination.rollout import reference_goal
from .policy import HISTORY_LENGTH, PROPRIO_DIM, REFERENCE_DIM, Policy
from .utils.checkpoint import load_checkpoint


class MimicTeacherObservation(ObservationTermBase):
    """Pack the frozen teacher's history, current motion target and tracking validity."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self.history = torch.zeros(env.num_envs, HISTORY_LENGTH, PROPRIO_DIM, device=env.device)
        self.reset_pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.tracking = BadTracking(g1_29dof_wbt_terrain_termination.terms["bad_tracking"], env)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.reset_pending[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env, *, modify_history: bool = True) -> torch.Tensor:
        # 与 Mimic 采集一致的五个无噪声观测，按 ObservationManager 的字母顺序拼接。
        frame = torch.cat((proprio.actions(env), proprio.base_ang_vel(env), proprio.dof_pos(env),
                           proprio.dof_vel(env), proprio.robot_anchor_projected_gravity(env)), -1)
        clip = env.observation_manager.cfg.clip_observations
        frame = frame.clamp(-clip, clip)
        motion = env.command_manager.get_state("motion_command")
        reset = self.reset_pending | motion.motion_end_reset
        history = torch.cat((self.history[:, 1:], frame[:, None]), 1)
        history = torch.where(reset[:, None, None], frame[:, None], history)
        if modify_history:
            self.history.copy_(history)
            self.reset_pending.zero_()

        # 参考目标使用当前动作帧；保留 PHP 蒸馏固定的脱轨阈值。
        goal = reference_goal(
            {"joint_pos": motion.joint_pos, "joint_vel": motion.joint_vel,
             "ref_pos_w": motion.ref_pos_w, "ref_quat_w": motion.ref_quat_w},
            motion.robot_ref_pos_w, motion.robot_ref_quat_w, noisy=False,
        )
        lost = (self.tracking.bad_ref_pos(motion) | self.tracking.bad_ref_ori(motion)
                | self.tracking.bad_motion_body_pos(motion))
        return torch.cat((history.flatten(1), goal, (~lost)[:, None]), -1)


class MimicDepthObservation(ObservationTermBase):
    """Use Holosoma depth with a latency reset on reference clip switches."""

    def __init__(self, cfg, env) -> None:
        # Holosoma 此时已启动 Isaac Sim，可以加载 Warp 相机。
        from holosoma.managers.observation.terms.depth import WarpDepthImageObsTerm

        super().__init__(cfg, env)
        self.depth = WarpDepthImageObsTerm(cfg, env)
        self.command_name = cfg.params["command_name"]

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.depth.reset(env_ids)

    def __call__(self, env, *, modify_history: bool = True, **kwargs) -> torch.Tensor:
        if modify_history:
            # 合并参考片段切换和真实回合重置的标记。
            motion = env.command_manager.get_state(self.command_name)
            self.depth.reset_episodes |= motion.motion_end_reset
        return self.depth(env, modify_history=modify_history, **kwargs)


class FrozenMimicTeacher(nn.Module):
    """Map the packed observations to the existing PHP action space."""

    def __init__(self) -> None:
        super().__init__()
        self.policy = Policy().eval().requires_grad_(False)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        history, goal, valid = observations.split((HISTORY_LENGTH * PROPRIO_DIM, REFERENCE_DIM, 1), -1)
        actions = self.policy(history.unflatten(-1, (HISTORY_LENGTH, PROPRIO_DIM)), goal.contiguous())
        # PHP 已在 DAgger loss 和 PPO gate 中屏蔽脱轨样本的零动作。
        return torch.where(valid.bool(), actions, 0.)


class MimicRolloutStorage(RolloutStorageDistillation):
    """Stop GAE at reference resets of the underlying WBT environment."""

    def __init__(self, motion, **kwargs) -> None:
        super().__init__(**kwargs)
        self.motion = motion

    def add(self, *, dones: torch.Tensor, **data: torch.Tensor) -> None:
        # 合并到回报边界。真实 episode 的统计和 timeout bootstrap 仍使用原生 dones。
        clip_end = self.motion.motion_end_reset[:, None]
        super().add(dones=dones.bool() | clip_end, **data)


class MimicDistillationPPO(PhpDistillationPPO):
    """Keep PHP's DAgger/PPO update and replace its teacher input and loader."""

    def _build_policy(self) -> None:
        if self.num_teachers != 1:
            raise ValueError("SuperMimic distillation requires one Mimic teacher")
        DistillationPPO._build_policy(self)
        self.policy.teachers[0] = FrozenMimicTeacher().to(self.device).eval()

    def _build_storage(self) -> None:
        self.storage = MimicRolloutStorage(
            self.env.command_manager.get_state("motion_command"),
            num_envs=self.env.num_envs, num_transitions_per_env=self.config.num_steps_per_env,
            actor_obs_dim=self.actor_obs_dim, teacher_obs_dim=self.teacher_obs_dim,
            critic_obs_dim=self.critic_obs_dim, depth_shape=self.depth_shape, num_actions=self.num_act,
            device=self.device,
        )

    def load_teacher(self, paths: str | list[str]) -> None:
        paths = [paths] if isinstance(paths, str) else paths
        if len(paths) != 1:
            raise ValueError("SuperMimic distillation requires one teacher checkpoint")
        self.policy.teachers[0].policy.load_state_dict(_teacher_checkpoint(paths[0])["policy"])
        self.policy.set_loaded_teachers((True,))


def _teacher_checkpoint(path: str | Path) -> dict:
    state = load_checkpoint(path)
    if state.get("format") != "supermimic-teacher-v1":
        raise ValueError(f"Expected a SuperMimic teacher artifact: {path}")
    return state


def build_experiment(cfg: DictConfig):
    """Build the PHP student experiment on the teacher's motion and terrain layout."""
    teacher_path = Path(cfg.teacher).expanduser().resolve()
    teacher_cfg = _teacher_checkpoint(teacher_path)["config"]
    host = teacher_cfg["holosoma"]
    teacher_preset = getattr(presets, host["preset"])
    preset = copy.deepcopy(presets.g1_wbt_terrain_warp_distill_finetune)
    training = replace(
        preset.training, name="supermimic-student", project=cfg.log.wandb.project,
        num_envs=cfg.holosoma.num_envs if cfg.holosoma.num_envs is not None else preset.training.num_envs,
        headless=cfg.holosoma.headless, seed=teacher_cfg["train"]["seed"],
        registry_name=host["registry"], teacher_checkpoint=str(teacher_path),
        checkpoint=cfg.train.resume, preprocess_hook=None,
    )
    overrides = {
        key: cfg.train[source] for key, source in (
            ("num_learning_iterations", "iterations"), ("num_steps_per_env", "num_steps_per_env"),
            ("num_mini_batches", "num_mini_batches"), ("num_learning_epochs", "num_learning_epochs"),
            ("save_interval", "save_interval"), ("distillation_warmup_steps", "distillation_warmup_steps"),
            ("ppo_start_epoch", "ppo_start_epoch"), ("dagger_end_epoch", "dagger_end_epoch"),
        ) if cfg.train[source] is not None
    }
    algo = replace(preset.algo, _target_="supermimic_refactor.distill.MimicDistillationPPO",
                   config=replace(preset.algo.config, **overrides))
    groups = dict(preset.observation.groups)
    groups["teacher_obs"] = ObsGroupCfg(concatenate=True, enable_noise=False, terms={
        "mimic_teacher": ObsTermCfg(func="supermimic_refactor.distill:MimicTeacherObservation"),
    })
    depth = groups["depth_camera"]
    terms = dict(depth.terms)
    terms["depth_cam"] = replace(terms["depth_cam"], func="supermimic_refactor.distill:MimicDepthObservation")
    groups["depth_camera"] = replace(depth, terms=terms)
    command = preset.command.setup_terms["motion_command"]
    motion_cfg = command.params["motion_config"]
    teacher_motion = teacher_preset.command.setup_terms["motion_command"].params["motion_config"]
    motion_cfg = replace(motion_cfg, body_name_ref=teacher_motion.body_name_ref)
    command = replace(command, params={**command.params, "motion_config": motion_cfg})
    logger = replace(preset.logger if cfg.log.wandb.enabled else disabled, base_dir=str(Path(cfg.output).resolve()))
    if cfg.log.wandb.enabled:
        logger = replace(logger, project=cfg.log.wandb.project, video=replace(logger.video, enabled=False))
    experiment = use_php_isaacsim(replace(
        preset, training=training, algo=algo, robot=teacher_preset.robot, action=teacher_preset.action,
        simulator=teacher_preset.simulator, logger=logger, observation=replace(preset.observation, groups=groups),
        command=replace(preset.command, setup_terms={**preset.command.setup_terms, "motion_command": command}),
    ))

    # 保留场景布局和帧边界，合并的动作库由唯一教师标注。
    sources = RegistryResolver().resolve(host["registry"])
    scene = build_reference_scene([source.directory for source in sources], int(host["num_variants"]))
    motion, _, frame_scenes, _, _ = scene
    if "vel_cmd" not in motion or motion["vel_cmd"].shape != (len(frame_scenes), 15):
        raise ValueError(f"PHP distillation requires a 15-D vel_cmd label for every motion frame in {host['registry']}")
    motion["motion_idxs"].fill(0)
    return prepare_reference_box_terrain(experiment, num_variants=int(host["num_variants"]), scene=scene)


@hydra.main(version_base="1.3", config_path="configs", config_name="distill")
def main(cfg: DictConfig) -> None:
    OmegaConf.resolve(cfg)
    experiment = build_experiment(cfg)
    setup_simulator_imports(experiment)
    train(experiment)


if __name__ == "__main__":
    main()
