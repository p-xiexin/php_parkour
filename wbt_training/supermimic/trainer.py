"""单教师训练生命周期：环境、采集、更新与保存。"""

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import trimesh
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch._dynamo.utils import counters as compile_counters
from holosoma.agents.modules.logging_utils import LoggingHelper

from .checkpoint import (
    export_world_model,
    initialize_world_model,
    TRAINING_FORMAT,
    load_training,
    load_world_model,
    restore_rng,
    rng_state,
    save_training,
    teacher_checkpoint,
    world_model_config,
)
from .data import prepare_heightmap, prepare_kinematics
from .environment import TransitionCapture, kinematic_com, physical_context33
from .geometry import HeightMap, Kinematics, TerrainScanner
from .imagination import TensorTask
from .logger import MetricLogger
from .reset_sampler import ReturnQualitySampler
from .timer import PhaseTimer


class Trainer:
    def __init__(self, config, env, env_config, boxes, case_ids, clip_ids, variant_ids, *, started, run=None):
        self.cfg = config
        self.env = env
        self.env_config = env_config
        self.device = env.device
        self.output = Path(config.output)
        self.started = started
        self.run = run
        resume = Path(config.checkpoint.resume).resolve() if config.checkpoint.resume else None
        world_model_init = (
            Path(config.checkpoint.world_model_init).resolve() if config.checkpoint.world_model_init else None
        )

        # 先读取观测规格，再按原 PPO 时序重置并构造 actor、critic。
        from holosoma.agents.modules.module_utils import setup_ppo_actor_module, setup_ppo_critic_module

        obs_dims = self.env.observation_manager.get_obs_dims()
        history = {
            name: self.env.observation_manager.cfg.groups[name].history_length
            for name in ("actor_obs", "critic_obs")
        }
        self.env.reset_all()
        actor_config = instantiate(self.cfg.model.actor, _convert_="object")
        critic_config = instantiate(self.cfg.model.critic, _convert_="object")
        self.actor = setup_ppo_actor_module(
            obs_dims,
            actor_config,
            self.env.robot_config.actions_dim,
            self.cfg.model.init_noise_std,
            self.device,
            history,
        )
        self.critic = setup_ppo_critic_module(obs_dims, critic_config, self.device, history)
        with torch.no_grad():
            head = [m for m in self.actor.modules() if isinstance(m, torch.nn.Linear)][-1]
            head.weight.mul_(0.01)
            head.bias.zero_()
        # PHP 教师加载器仍需要网络描述；以本次 Hydra 构造结果为准。
        module_config = replace(
            self.env_config.algo.config.module_dict, actor=actor_config, critic=critic_config
        )
        self.env_config = replace(
            self.env_config,
            algo=replace(
                self.env_config.algo,
                config=replace(
                    self.env_config.algo.config,
                    module_dict=module_config,
                    init_noise_std=self.cfg.model.init_noise_std,
                ),
            ),
        )
        self.cmd = self.env.command_manager.get_state("motion_command")
        xi = physical_context33(self.env)
        self.sampler = ReturnQualitySampler(
            self.env, self.cfg["reset_sampling"], self.cfg["learner"]["gamma"]
        )
        self.cmd.adaptive_timesteps_sampler = self.sampler
        self.obs = self.env.obs_buf_dict
        for _ in range(4):
            with torch.no_grad():
                self.obs = self.env.step(
                    {"actions": self.actor.act_inference({"actor_obs": self.obs["actor_obs"]})}
                )[0]
        # 任务与世界模型。
        from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config

        _, urdf = get_urdf_text_from_robot_config(self.env.robot_config)
        body_state_real = [self.env.simulator._robot.body_names[int(i)] for i in self.env.simulator.body_ids]
        fk = Kinematics(**prepare_kinematics(urdf, list(self.env.dof_names), body_state_real)).to(
            self.env.device
        )
        mesh = self.env.terrain_manager.get_state("locomotion_terrain").mesh
        sensor = self.env.simulator.scene.sensors["height_scanner"]
        scanner = TerrainScanner(
            torch.as_tensor(mesh.vertices.copy(), dtype=torch.float32, device=self.env.device),
            torch.as_tensor(mesh.faces.copy(), device=self.env.device),
            sensor.ray_starts[0].clone(),
        ).to(self.env.device)
        # 旧的重复网格构造会为旋转障碍物抽取随机点；只保留其 NumPy 消耗顺序。
        for box in boxes.reshape(-1, 10).numpy():
            if (box[7:] > 0).all():
                rotation = trimesh.transformations.quaternion_matrix(box[[6, 3, 4, 5]])[:3, :3]
                if not trimesh.util.allclose(rotation, np.eye(3), atol=1e-6):
                    np.random.random((9, 3))
        # 静态地形只栅格化一次；模型展开时按预测位姿查询局部高程图。
        heights, valid, origins = prepare_heightmap(
            mesh, self.cmd.motion._body_pos_w[:, self.cmd._root_body_index_in_motion], case_ids,
            resolution=self.cfg.data.heightmap_resolution, margin=self.cfg.data.heightmap_margin,
        )
        world_geometry = HeightMap(
            heights, valid, origins, case_ids, resolution=self.cfg.data.heightmap_resolution,
            shape=tuple(self.cfg.model.world.heightmap_shape),
        ).to(self.env.device)
        self.task = TensorTask(self.env, fk, scanner, world_geometry)
        com_b = kinematic_com(self.env, self.task.kinematics)
        # 动力学输入真实 PD 目标；积分系数取自 Isaac 控制子步数。
        self.model = instantiate(
            self.cfg.model.world,
            _convert_="all",
            dt=float(self.env.dt),
            decimation=self.env_config.simulator.config.sim.control_decimation_steps,
        ).to(self.env.device)
        # 策略、价值函数和优化器。
        with torch.no_grad():
            self.actor.std.fill_(self.cfg.exploration_std)
        self.actor.std.requires_grad_(False)
        self.rollout = instantiate(self.cfg.rollout, actor=self.actor, model=self.model, task=self.task)
        self.actor_optimizers = instantiate(
            self.cfg.optimizer.actor, modules=[self.actor], device=self.device, _convert_="all"
        )
        self.critic_optimizers = instantiate(
            self.cfg.optimizer.critic, modules=[self.critic], device=self.device, _convert_="all"
        )
        self.learner = instantiate(
            self.cfg.learner,
            rollout=self.rollout,
            critic=self.critic,
            actor_optimizers=self.actor_optimizers,
            critic_optimizers=self.critic_optimizers,
        )
        self.world_optimizers = instantiate(
            self.cfg.optimizer.world, modules=[self.model], device=self.device, _convert_="all"
        )
        # 真实转移数据。
        self.replay = instantiate(
            self.cfg.replay,
            state_dim=13 + 2 * len(self.env.dof_names),
            action_dim=len(self.env.dof_names),
            body_count=len(self.cmd.tracked_body_indexes),
            link_count=len(self.task.kinematics.names),
            actor_dim=self.env.obs_buf_dict["actor_obs"].shape[-1],
            critic_dim=self.env.obs_buf_dict["critic_obs"].shape[-1],
        )

        # 损失与调度先绑定模块；首次更新时才执行编译后的计算。
        self.model.use_bf16 = self.cfg.model.world_bf16
        self.world_loss = instantiate(self.cfg.loss, model=self.model, task=self.task)
        self.schedule = instantiate(self.cfg.schedule)

        # 恢复学习状态，随后登记当前环境的物理参数。
        self.counters = {
            "iteration": 0,
            "real_env_steps": int(self.env.common_step_counter) * self.cfg.env.num_envs,
            "world_updates": 0,
            "policy_updates": 0,
            "training_wall_seconds": 0.0,
            "seed": self.cfg.train.seed,
            "teacher": self.cfg.teacher,
        }
        transfer = None
        if resume:
            self.load_state_dict(load_training(resume))
            self.obs = self.env.reset_all()
            xi = physical_context33(self.env)
            com_b = kinematic_com(self.env, self.task.kinematics)
        if world_model_init:
            source_iteration, source_teacher = initialize_world_model(world_model_init, self.model)
            transfer = {
                "source": str(world_model_init),
                "source_iteration": source_iteration,
                "source_teacher": source_teacher,
            }
            self.counters["world_model_transfer"] = transfer

        # 恢复后登记物理参数，再建立新采集边界。
        self.parameter_ids = self.replay.add_parameters(
            env_origin=self.env.simulator.scene.env_origins,
            default_dof_pos=self.env.default_dof_pos,
            context=xi,
            com_offsets=com_b,
        )
        recipe = {
            "configuration": OmegaConf.to_container(self.cfg, resolve=True),
            "world_model": world_model_config(self.model),
            "resume": str(resume) if resume else None,
            "world_model_transfer": transfer,
        }
        (self.output / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
        self.capture = TransitionCapture(self.env, clip_ids.to(self.device), variant_ids.to(self.device))
        self.timer = PhaseTimer()
        self.logger = MetricLogger(
            self.output / "metrics.jsonl", run=self.run, teacher=self.cfg.teacher,
            control_dt=self.env.dt, gpu_device=self.device, resume=bool(resume),
        )
        self.logging_helper = LoggingHelper(
            writer=self.logger, log_dir=self.output, num_envs=self.env.num_envs,
            num_steps_per_env=0, num_learning_iterations=self.cfg.train.iterations,
            device=self.device, title="SuperMimic",
        )

    def collect(self, steps):
        # 真实环境采集；探索噪声和回合边界由原接口处理。
        for _ in range(steps):
            with torch.no_grad():
                a_mean = self.actor.act_inference({"actor_obs": self.obs["actor_obs"]})
                a = a_mean + torch.randn_like(a_mean) * self.actor.std
                torch._assert_async(torch.isfinite(a).all(), "Non-finite simulator action")
                transition, result = self.capture.step(a)
                self.model.update_normalization(transition["state"], transition["target_q"])
                self.replay.append(transition, self.parameter_ids)
            self.obs = result[0]
            self.counters["real_env_steps"] += self.env.num_envs
            self.logging_helper.update_episode_stats(
                rewards=result[1], dones=result[2],
                infos={
                    "episode": result[3]["episode"],
                    "to_log": {k: v for k, v in result[3]["to_log"].items()
                               if k.startswith("motion/error_")},
                },
            )

    def train(self):
        # 所有模块与 checkpoint 已准备好；只补齐真实数据并进入更新循环。
        if self.replay.size < self.cfg.train.prefill_steps:
            self.collect(self.cfg.train.prefill_steps - self.replay.size)
            self.logging_helper.ep_infos.clear()
            self.logging_helper.raw_ep_infos.clear()
            self.logging_helper.episode_env_tensors.mean_and_clear()
        torch.cuda.synchronize()
        previous_wall = self.counters["training_wall_seconds"] + time.monotonic() - self.started
        record_start = time.monotonic()
        previous_training = self.counters.get("training_seconds", 0.0)
        self.training_started = record_start - previous_training
        self.initialization_seconds = (
            self.counters.get("initialization_seconds", 0.0) + record_start - self.started
        )
        self.training_step_offset = (
            self.counters["real_env_steps"] - self.counters.get("training_environment_steps", 0)
        )
        print(
            "DIRECT_TRAINING_STARTED",
            self.cfg.teacher,
            self.counters["iteration"],
            str(self.output),
            flush=True,
        )
        first_iteration = self.counters["iteration"]
        with self.logger:
            for it in range(first_iteration, self.cfg.train.iterations):
                metrics = self.train_step(it)
                self.counters["training_wall_seconds"] = previous_wall + time.monotonic() - record_start
                self.log(it, metrics)
                if (it + 1) % self.cfg.checkpoint.every == 0 or it + 1 == self.cfg.train.iterations:
                    diagnostic = self.world_loss.validate(self.replay)
                    (self.output / "world-diagnostic.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
                    self.save()
        # 已完成预算的恢复仍可重新导出；正常训练的最后一次 save 已导出教师。
        if first_iteration >= self.cfg.train.iterations:
            teacher_checkpoint(
                self.output / "teacher.pt",
                actor=self.actor,
                critic=self.critic,
                value_scale=self.learner.state_dict(),
                config=self.env_config,
                iteration=self.counters["iteration"],
                infos=self.counters,
            )
        export_world_model(self.output / "world_model.pt", self.model, self.counters)
        print("DIRECT_TRAINING_COMPLETE", json.dumps(self.counters), flush=True)

    def train_step(self, it):
        iteration_start = time.monotonic()
        timer = self.timer
        timer.reset()
        collected_steps = self.schedule.step(it)
        self.logging_helper.num_steps_per_env = collected_steps
        with self.logging_helper.record_collection_time():
            timer.start("sample")
            self.collect(collected_steps)
            timer.stop("sample")
        with self.logging_helper.record_learn_time():
            # 世界模型更新。
            timer.start("world")
            loss_wm_seq = []
            for _ in range(self.cfg.train.world_batches):
                window = self.replay.sample_sequences(
                    self.cfg.train.model_batch,
                    self.cfg.train.world_horizon,
                    device=self.device,
                    fields=("state", "next_state", "state_valid", "target_q", "context", "env_origin", "frame"),
                )
                loss_wm = self.world_loss(window)
                for optimizer in self.world_optimizers:
                    optimizer.zero_grad(set_to_none=True)
                loss_wm.backward()
                grad_l2_wm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                torch._assert_async(
                    torch.isfinite(grad_l2_wm) & torch.isfinite(loss_wm), "Non-finite world-model update"
                )
                for optimizer in self.world_optimizers:
                    optimizer.step()
                loss_wm_seq.append(torch.stack((
                    loss_wm.detach(), grad_l2_wm.detach(), *self.world_loss.fit_metrics.values(),
                )))
                self.counters["world_updates"] += 1
            timer.stop("world")
            # 预热结束后更新策略与价值函数。
            metrics = {}
            if it >= self.cfg.train.wm_only_iterations:
                timer.start("policy")
                seeds = self.rollout.sample_starts(self.replay, self.cfg.train.policy_batch)
                metrics = self.learner.update(seeds)
                timer.stop("policy")
                self.counters["policy_updates"] += 1
            # 汇总本轮指标与更新计数。
            world_keys = ("world_loss", "world_grad_norm", *self.world_loss.fit_metrics)
            metrics.update(zip(world_keys, torch.stack(loss_wm_seq).mean(0).tolist()))
        metrics.update(timer.compute())
        self.counters["iteration"] = it + 1
        metrics.update(
            collection_steps=collected_steps,
            iteration_seconds=time.monotonic() - iteration_start,
        )
        return metrics

    def log(self, iteration, metrics):
        training_seconds = time.monotonic() - self.training_started
        training_steps = self.counters["real_env_steps"] - self.training_step_offset
        self.counters.update(
            training_seconds=training_seconds,
            training_environment_steps=training_steps,
            initialization_seconds=self.initialization_seconds,
        )
        joint = iteration >= self.cfg.train.wm_only_iterations
        policy_samples = self.counters["policy_updates"] * self.cfg.train.policy_batch
        record = {
            "teacher": self.cfg.teacher,
            "iteration": iteration,
            "environment_steps": self.counters["real_env_steps"],
            "policy_samples": policy_samples,
            "imagined_steps": policy_samples * self.cfg.rollout.horizon,
            "phase": "joint" if joint else "world_model",
            "phase_iteration": iteration - self.cfg.train.wm_only_iterations if joint else iteration,
            "training_seconds": training_seconds,
            "elapsed_seconds": self.counters["training_wall_seconds"],
            "initialization_seconds": self.initialization_seconds,
            "training_environment_steps": training_steps,
            "environment_steps_per_second": training_steps / training_seconds,
            "compiled_graphs": compile_counters["stats"]["unique_graphs"],
            "graph_breaks": sum(compile_counters["graph_break"].values()),
            "learning_rate": self.cfg.optimizer.world.lr,
            "actor_learning_rate": self.cfg.optimizer.actor.lr,
            "critic_learning_rate": self.cfg.optimizer.critic.lr,
            "world_learning_rate": self.cfg.optimizer.world.lr,
            **metrics,
        }
        world_metrics = {
            "world_loss": "loss",
            "imagined_termination_mean": "analytic_termination_probability",
            "imagined_reward_mean": "imagined_trajectory_reward_mean",
            "world_root_position_rmse": "root_position_rmse_m",
            "world_root_orientation_rmse": "root_orientation_rmse_rad",
            "world_joint_position_rmse": "joint_position_rmse_rad",
            "world_root_linear_velocity_rmse": "root_linear_velocity_rmse_m_per_s",
            "world_root_angular_velocity_rmse": "root_angular_velocity_rmse_rad_per_s",
            "world_joint_velocity_rmse": "joint_velocity_rmse_rad_per_s",
        }
        self.logging_helper.post_epoch_logging(
            iteration,
            loss_dict={k: metrics[k] for k in ("actor_loss", "critic_loss") if k in metrics},
            extra_log_dicts={"WorldModel": {label: metrics[key] for key, label in world_metrics.items()
                                            if key in metrics}},
        )
        self.logger.log(record)

    def state_dict(self):
        # 只保存学习状态；回放留在内存，重启后由 collect 重新填充。
        return {
            "format": TRAINING_FORMAT,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "world_model": self.model.state_dict(),
            "value_scale": self.learner.state_dict(),
            "model_config": world_model_config(self.model),
            "actor_optimizers": [optimizer.state_dict() for optimizer in self.actor_optimizers],
            "critic_optimizers": [optimizer.state_dict() for optimizer in self.critic_optimizers],
            "world_optimizers": [optimizer.state_dict() for optimizer in self.world_optimizers],
            "rng": rng_state(),
            "sampler": self.sampler.state_dict(),
            "schedule": self.schedule.state_dict(),
            "counters": self.counters,
            "training_config": OmegaConf.to_container(self.cfg, resolve=True),
            "experiment_config": self.env_config.to_serializable_dict(),
        }

    def load_state_dict(self, state):
        load_world_model(state, self.model)
        self.learner.load_state_dict(state["value_scale"])
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        for name in ("actor_optimizers", "critic_optimizers", "world_optimizers"):
            for optimizer, saved in zip(getattr(self, name), state[name], strict=True):
                optimizer.load_state_dict(saved)
        # TODO: 仅用于接续当前旧完整快照，新 checkpoint 不恢复回放。
        if "replay" in state:
            self.replay.load_state_dict(state["replay"])
        self.sampler.load_state_dict(state["sampler"])
        self.schedule.load_state_dict(state["schedule"])
        self.counters = state["counters"]
        # 所有状态装载后再恢复 RNG；环境仍由调用方重置到新回合。
        restore_rng(state["rng"])

    def save(self):
        iteration = self.counters["iteration"]
        save_training(self.output / "last.pt", self.state_dict())
        teacher_checkpoint(
            self.output / "teacher.pt",
            actor=self.actor,
            critic=self.critic,
            value_scale=self.learner.state_dict(),
            config=self.env_config,
            iteration=iteration,
            infos=self.counters,
        )
        print("DIRECT_CHECKPOINT", iteration, flush=True)
