"""训练模块构造、采集/更新调度与学习状态保存。"""
import json
import time
from pathlib import Path

import torch
from torch import nn
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch._dynamo.utils import counters as compile_counters
from holosoma.agents.modules.logging_utils import LoggingHelper
from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config

from ..world_model.model import WorldModel
from ..env.data import prepare_heightmap, prepare_kinematics
from ..env.environment import TransitionCapture, kinematic_com, physical_context33
from ..env.geometry import HeightMap, Kinematics
from ..env.observations import PolicyObservations
from ..utils.checkpoint import load_training, save_training, command_checkpoint
from ..utils.rng import rng_state, restore_rng
from ..utils.logger import MetricLogger
from ..utils.timer import PhaseTimer
from ..env.reset_sampler import ReturnQualitySampler


class Trainer:
    def __init__(self, config, env, env_config, case_ids, clip_ids, variant_ids, *, started, run=None):
        self.cfg, self.env, self.env_config = config, env, env_config
        self.device, self.output = env.device, Path(config.output)
        self.started, self.run = started, run
        resume = Path(config.checkpoint.resume).resolve() if config.checkpoint.resume else None
        resume_state = load_training(resume) if resume else None

        # PHP 已构造观测管理器及相机；reset 返回第一份完整观测。
        env.reset_all()
        self.actor = instantiate(config.model.policy, _convert_="all").to(self.device)
        value_state_dim = WorldModel.canonical_dim + WorldModel.context_dim + config.model.world.terrain_dim
        self.critic = nn.ModuleList([
            instantiate(config.model.value, input_dim=value_state_dim+goal_dim).to(self.device)
            for goal_dim in (self.actor.reference_dim, self.actor.reference_dim+3+1)
        ])
        self.cmd = env.command_manager.get_state("motion_command")
        xi = physical_context33(env)
        self.sampler = ReturnQualitySampler(env, config.reset_sampling, config.learner.gamma)
        self.cmd.adaptive_timesteps_sampler = self.sampler
        self.obs = env.obs_buf_dict

        # 静态数据只准备一次；任务共享 FK、局部高程查询和参考指令表。
        _, urdf = get_urdf_text_from_robot_config(env.robot_config)
        body_names = [env.simulator._robot.body_names[int(i)] for i in env.simulator.body_ids]
        fk = Kinematics(**prepare_kinematics(urdf, list(env.dof_names), body_names)).to(self.device)
        mesh = env.terrain_manager.get_state("locomotion_terrain").mesh
        heights, valid, origins = prepare_heightmap(
            mesh, self.cmd.motion._body_pos_w[:, self.cmd._root_body_index_in_motion], case_ids,
            resolution=config.data.heightmap_resolution, margin=config.data.heightmap_margin,
        )
        geometry = HeightMap(heights, valid, origins, case_ids,
            resolution=config.data.heightmap_resolution,
            shape=tuple(config.model.world.heightmap_shape)).to(self.device)
        self.task = instantiate(config.env.task, env=env, kinematics=fk, world_geometry=geometry, _convert_="all")
        com_b = kinematic_com(env, fk)
        self.policy_observations = PolicyObservations(env.observation_manager.cfg)
        self.model = instantiate(config.model.world, _convert_="all", dt=float(env.dt),
            decimation=env_config.simulator.config.sim.control_decimation_steps).to(self.device)
        self.model.use_bf16 = config.model.world_bf16
        self.rollout = instantiate(config.rollout, actor=self.actor, model=self.model,
            task=self.task, observations=self.policy_observations)
        self.capture = TransitionCapture(env, self.task, clip_ids.to(self.device), variant_ids.to(self.device),
            history_length=self.actor.history_length, proprio_dim=self.actor.proprio_dim)

        # 参数分组由网络定义；训练层只决定学习率和更新次序。
        self.actor_optimizers = [instantiate(config.optimizer.actor,
            parameter_groups=self.actor.parameter_groups(branch), device=self.device, _convert_="all")
            for branch in range(2)]
        self.critic_optimizers = [instantiate(config.optimizer.critic,
            parameter_groups=critic.parameter_groups(), device=self.device, _convert_="all")
            for critic in self.critic]
        self.learner = instantiate(config.learner, actor=self.actor, model=self.model, rollout=self.rollout,
            critics=self.critic, actor_optimizers=self.actor_optimizers, critic_optimizers=self.critic_optimizers)
        self.world_parameters = list(self.model.parameters())
        self.world_optimizers = instantiate(config.optimizer.world,
            parameter_groups=self.model.parameter_groups(), device=self.device, _convert_="all")
        self.replay = instantiate(config.replay,
            state_dim=13+2*len(env.dof_names), action_dim=len(env.dof_names),
            body_count=len(self.cmd.tracked_body_indexes), link_count=len(fk.names),
            depth_start=self.task.reference_count, proprio_dim=self.actor.proprio_dim)
        self.world_loss = instantiate(config.loss, model=self.model, geometry=geometry,
            depth_encoder=self.actor.depth_encoder)
        self.schedule = instantiate(config.schedule)

        # 只恢复学习状态；真实环境与回放从新回合开始。
        self.counters = dict(iteration=0, real_env_steps=int(env.common_step_counter)*env.num_envs,
            world_updates=0, policy_updates=0, training_wall_seconds=0.,
            seed=config.train.seed, teacher=config.teacher)
        if resume:
            self.load_state_dict(resume_state)
            self.obs = env.reset_all()
            xi, com_b = physical_context33(env), kinematic_com(env, fk)
        self.parameter_ids = self.replay.add_parameters(env_origin=env.simulator.scene.env_origins,
            default_dof_pos=env.default_dof_pos, context=xi, com_offsets=com_b)
        recipe = dict(configuration=OmegaConf.to_container(config, resolve=True),
            world_model=self.model.config, resume=str(resume) if resume else None)
        (self.output / "recipe.json").write_text(json.dumps(recipe, indent=2)+"\n")
        self.timer = PhaseTimer()
        self.logger = MetricLogger(self.output / "metrics.jsonl", run=run, teacher=config.teacher,
            control_dt=env.dt, gpu_device=self.device, resume=bool(resume))
        self.logging_helper = LoggingHelper(writer=self.logger, log_dir=self.output, num_envs=env.num_envs,
            num_steps_per_env=0, num_learning_iterations=config.train.iterations,
            device=self.device, title="SuperMimic")

    @torch.no_grad()
    def collect(self, steps):
        n_ref = self.task.reference_count
        for _ in range(steps):
            inputs = self.capture.inputs(self.obs)
            mean = torch.cat((self.actor.reference(inputs.history[:n_ref], inputs.goal),
                self.actor.command(inputs.history[n_ref:], inputs.command, inputs.depth)), 0)
            action = mean + torch.randn_like(mean)*self.cfg.exploration_std
            torch._assert_async(torch.isfinite(action).all(), "Non-finite simulator action")
            transition, result = self.capture.step(action)
            self.model.update_normalization(transition['state'], transition['target_q'])
            self.replay.append(transition, self.parameter_ids)
            self.obs = result[0]
            self.counters['real_env_steps'] += self.env.num_envs
            self.logging_helper.update_episode_stats(rewards=result[1], dones=result[2],
                infos={'episode': result[3]['episode'], 'to_log': {
                    key: value for key, value in result[3]['to_log'].items()
                    if key.startswith('motion/error_')}})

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
                    sampled = self.replay.sample_sequences(128, 8, device=self.device,
                        fields=("state", "next_state", "target_q", "context", "env_origin", "frame"))
                    diagnostic = self.world_loss.validate(sampled)
                    (self.output / "world-diagnostic.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
                    self.save()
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
                    fields=("state", "next_state", "target_q", "context", "env_origin", "frame"),
                )
                loss_wm = self.world_loss(window)
                images = self.replay.sample_sequences(
                    self.cfg.train.depth_batch, self.cfg.train.world_horizon, device=self.device, mode="prefix",
                    fields=("state", "next_state", "target_q", "context",
                            "env_origin", "frame", "depth", "next_depth"),
                )
                if images is not None:
                    loss_wm = loss_wm + self.world_loss.depth_loss(images)
                    self.world_loss.fit_metrics.update(self.world_loss.depth_metrics)
                else:
                    # 没有真实后继图像时只更新动力学；缺失视觉监督不记作零误差。
                    self.world_loss.fit_metrics['world_depth_loss'] = loss_wm.new_full((), float('nan'))
                for optimizer in self.world_optimizers:
                    optimizer.zero_grad(set_to_none=True)
                loss_wm.backward()
                grad_l2_wm = torch.nn.utils.clip_grad_norm_(self.world_parameters, 1.0)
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
                n_ref = int(self.cfg.train.policy_batch * self.cfg.env.task.reference_fraction)
                seeds = (self.sample_policy(n_ref, 0),
                         self.sample_policy(self.cfg.train.policy_batch-n_ref, 1))
                # 真实潜变量对齐不受想象 horizon 或下一状态是否终止的限制。
                allowed = (self.replay.fields['branch'] == 1) & self.replay.fields['observation_valid']
                examples = self.replay.sample_starts(self.cfg.train.alignment_batch, allowed,
                    device=self.device, history_length=self.actor.history_length,
                    fields=('state', 'command', 'depth', 'goal_frame', 'env_origin', 'com_offsets',
                            'command_from_reference', 'reference_active'))
                examples['goal'], examples['reference_valid'] = self.task.alignment_targets(
                    examples, self.policy_observations)
                metrics = self.learner.update(seeds, examples)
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

    def sample_policy(self, batch_size, branch):
        replay = self.replay
        metadata = {name: value[:replay.size] for name, value in replay.fields.items()}
        allowed = self.task.start_mask(metadata, self.rollout.horizon, branch)
        paired = metadata['command_from_reference']
        fields = ('state','action','frame','goal_frame','goal_end','env_origin',
                  'default_dof_pos','context','com_offsets','command','command_from_reference','reference_active',
                  'relative_body_target_pos','relative_body_target_quat')
        if branch:
            fields += ('depth',)
            # 按任务各抽一半，避免短跟踪回合被长速度回合稀释；奇数时参考多一个。
            masks = (allowed & paired, allowed & ~paired)
            if masks[0].any() and masks[1].any():
                counts = ((batch_size+1)//2, batch_size//2)
                batches = [replay.sample_starts(count, mask, device=self.device,
                    history_length=self.actor.history_length, fields=fields)
                    for count, mask in zip(counts, masks) if count]
                return {name: torch.cat([batch[name] for batch in batches], 0) for name in batches[0]}
            # 启动阶段某个任务尚无合法记录时，全部从另一个任务采样。
        return replay.sample_starts(batch_size, allowed, device=self.device,
            history_length=self.actor.history_length,
            fields=fields)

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
            "world_depth_loss": "depth_latent_loss",
        }
        loss_keys = ("reference_actor_loss", "command_actor_loss", "reference_critic_loss",
                     "command_critic_loss", "command_latent_alignment_loss", "reference_valid_fraction")
        for branch in ("reference", "command"):
            world_metrics[f"{branch}_imagined_reward"] = f"{branch}_imagined_trajectory_reward_mean"
            world_metrics[f"{branch}_termination_probability"] = f"{branch}_analytic_termination_probability"
        self.logging_helper.post_epoch_logging(
            iteration,
            loss_dict={k: metrics[k] for k in loss_keys if k in metrics},
            extra_log_dicts={"WorldModel": {label: metrics[key] for key, label in world_metrics.items()
                                            if key in metrics}},
        )
        self.logger.log(record)

    def state_dict(self):
        # 只保存学习状态；回放留在内存，重启后由 collect 重新填充。
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "world_model": self.model.state_dict(),
            "policy_config": self.actor.config,
            "model_config": self.model.config,
            "actor_optimizers": [[o.state_dict() for o in group] for group in self.actor_optimizers],
            "critic_optimizers": [[o.state_dict() for o in group] for group in self.critic_optimizers],
            "world_optimizers": [optimizer.state_dict() for optimizer in self.world_optimizers],
            "rng": rng_state(),
            "sampler": self.sampler.state_dict(),
            "schedule": self.schedule.state_dict(),
            "counters": self.counters,
            "training_config": OmegaConf.to_container(self.cfg, resolve=True),
            "experiment_config": self.env_config.to_serializable_dict(),
        }

    def load_state_dict(self, state):
        self.actor.load_state_dict(state['actor'])
        self.critic.load_state_dict(state['critic'])
        self.model.load_state_dict(state['world_model'])
        self.model.dt = state['model_config']['dt']
        self.model.decimation = state['model_config']['decimation']
        for name in ('actor_optimizers', 'critic_optimizers'):
            for group, saved_group in zip(getattr(self, name), state[name], strict=True):
                for optimizer, saved in zip(group, saved_group, strict=True):
                    optimizer.load_state_dict(saved)
        for optimizer, saved in zip(self.world_optimizers, state['world_optimizers'], strict=True):
            optimizer.load_state_dict(saved)
        self.sampler.load_state_dict(state['sampler'])
        self.schedule.load_state_dict(state['schedule'])
        self.counters = state['counters']
        restore_rng(state['rng'])

    def save(self):
        iteration = self.counters["iteration"]
        save_training(self.output / "last.pt", self.state_dict())
        depth = self.env_config.observation.groups['depth_camera'].terms['depth_cam'].params
        command_checkpoint(self.output / "command.pt", self.actor, self.env_config,
            {"camera_hz": 1/self.env.dt, "control_hz": 1/self.env.dt,
             "latency_frame": depth['latency_frame'], "buffer_len": depth['buffer_len']}, iteration)
        print("DIRECT_CHECKPOINT", iteration, flush=True)
