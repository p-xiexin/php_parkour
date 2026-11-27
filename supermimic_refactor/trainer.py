"""Train SuperMimic on the standard Holosoma WBT environment."""
from __future__ import annotations

import logging
import subprocess
import time
from functools import partial
from pathlib import Path

import hydra
import torch
from holosoma.agents.modules.logging_utils import LoggingHelper
from holosoma.managers.action.terms.joint_control import JointPositionActionTerm, JointPositionTargetActionTerm
from holosoma.simulator.base_simulator.hooks import Phase
from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config
from omegaconf import OmegaConf
from rsl_rl.modules import EmpiricalNormalization
from wbt_training.supermimic.env.data import prepare_heightmap
from wbt_training.supermimic.env.environment import kinematic_com, physical_context33
from wbt_training.supermimic.utils.metric_names import _SCALARS
from wbt_training.supermimic.utils.rng import restore_rng, rng_state

from .imagination.learner import PolicyLearner, PolicyUpdate, command_alignment_loss
from .imagination.reward import (
    REFERENCE_REWARD_TERMS, CommandReward, ReferenceReward, ReferenceTermination,
    command_feedback, reference_feedback,
)
from .imagination.rollout import ControlSpec, ImaginedRollout, reference_goal
from .optimizer import critic_optimizers, policy_optimizers, world_optimizers
from .policy import COMMAND_DIM, HISTORY_LENGTH, PROPRIO_DIM, REFERENCE_DIM
from .replay import Replay, Transition, decode_depth
from .utils.checkpoint import load_checkpoint, save_checkpoint
from .utils.logging import MetricLogger
from .world_model import CANONICAL_STATE_DIM, NUM_JOINTS, PHP_STATE_DIM, PHYSICAL_CONTEXT_DIM, integrate_state
from .world_model.geometry import (
    HeightMap, align_reference, build_forward_kinematics, canonical_state, normalize_context,
    planar_velocity, yaw_quat,
)
from .world_model.loss import depth_prediction_loss, world_model_rmse


class Trainer:
    """Own learning state and consume real transitions from the WBT host."""

    def __init__(self, cfg, env) -> None:
        self.env, self.device = env, torch.device(env.device)
        train, world, policy = cfg.train, cfg.world_model, cfg.policy
        self.config = OmegaConf.to_container(cfg, resolve=True)
        self.iterations = train.iterations
        self.prefill_steps = train.prefill_steps
        self.wm_only_iterations = train.wm_only_iterations
        self.world_updates_per_iteration = train.world_updates_per_iteration
        self.utd = train.utd
        self.collection_action_std = train.collection_action_std
        self.save_every, self.resume_path = train.save_every, train.resume

        self.world_batch_size, self.world_horizon = world.batch_size, world.horizon
        self.world_grad_clip = world.grad_clip
        self.depth_batch_size = world.depth.batch_size
        self.depth_weight, self.depth_stat_rate = world.depth.weight, world.depth.stat_rate
        self.use_bf16 = bool(world.bf16) and self.device.type == "cuda"
        self.policy_batch_size, self.policy_horizon = policy.batch_size, policy.horizon
        self.policy_update_cfg = policy["update"]
        self.command_interval = policy.command.interval
        self.standing_probability = policy.command.standing_probability
        self.command_ranges = torch.tensor(policy.command.ranges, device=self.device)
        self.command_reward_cfg = policy.command.reward

        self.motion_command = env.command_manager.get_state("motion_command")
        if self.motion_command is None:
            raise RuntimeError("SuperMimic requires Holosoma's motion_command")
        self.motion = self.motion_command.motion
        self.num_mimic_envs = int(env.num_envs * train.mimic_env_fraction)
        camera_envs = torch.arange(self.num_mimic_envs, env.num_envs)
        self.replay = Replay(
            train.replay_capacity, env.num_envs, seed=train.seed, device="cpu",
            depth_env_ids=camera_envs if len(camera_envs) else None,
        )
        self.world_model = hydra.utils.instantiate(world.model).to(self.device)
        self.world_loss = hydra.utils.instantiate(world.loss).to(self.device)
        self.policy = hydra.utils.instantiate(policy.actor).to(self.device)
        value_dim = CANONICAL_STATE_DIM + PHYSICAL_CONTEXT_DIM + self.world_model.terrain_latent_dim
        self.critics = tuple(hydra.utils.instantiate(policy.critic, input_dim=value_dim + goal_dim).to(self.device)
                             for goal_dim in (REFERENCE_DIM, COMMAND_DIM))
        lr = train.optimizer.lr
        self.world_optimizers = world_optimizers(self.world_model, lr=lr)
        self.actor_optimizers = tuple(policy_optimizers(self.policy, branch, lr=lr) for branch in range(2))
        self.critic_optimizers = tuple(critic_optimizers(critic, lr=lr) for critic in self.critics)
        output = Path(cfg.output)
        self.checkpoint_path = output / "last.pt"
        self.logger = MetricLogger(output / "metrics.jsonl")
        self.logging_helper = None
        self.next_gpu_sample = 0.

        self.normalizers = {name: EmpiricalNormalization(dim).to(self.device)
                            for name, dim in (("state", CANONICAL_STATE_DIM), ("target", NUM_JOINTS))}
        self.statistics = {f"{name}_{stat}": torch.full((dim,), initial, device=self.device)
                           for name, dim in (("state", CANONICAL_STATE_DIM), ("target", NUM_JOINTS),
                                             ("depth", self.world_model.depth_latent_dim))
                           for stat, initial in (("mean", 0.), ("std", 1.))}
        self.statistics["depth_delta_std"] = torch.ones_like(self.statistics["depth_std"])
        self.depth_updates = 0
        self.counters = dict(next_iteration=0, real_env_steps=0, world_updates=0, mimic_updates=0, command_updates=0)
        self.collection_remainder = 0.

        self._previous_step = None
        self._frame_end_snapshot = None
        self._physics_hook = env.simulator.hooks.add(
            Phase.FRAME_END, self._capture_frame_end, name="supermimic.physics_snapshot",
        )
        self._physics_hook.disable()

    def train(self, frame_scene_ids: torch.Tensor) -> None:
        if self.utd <= 0 or self.world_updates_per_iteration < 1 or self.save_every < 1:
            raise ValueError("UTD, world batch count and checkpoint interval must be positive")
        if self.replay.capacity < self.world_horizon or self.policy_batch_size < 2:
            raise ValueError("Replay capacity must fit the world horizon and policy batch must have at least two rows")

        resume_rng = self.restore(self.resume_path) if self.resume_path else None
        self.setup(frame_scene_ids)
        self.logging_helper = LoggingHelper(
            writer=self.logger, log_dir=self.checkpoint_path.parent, num_envs=self.env.num_envs,
            num_steps_per_env=0, num_learning_iterations=self.iterations, device=self.device, title="SuperMimic",
        )
        if resume_rng is not None:
            restore_rng(resume_rng)
        for _ in range(self.prefill_steps):
            self.record_transition()
        self.logging_helper.ep_infos.clear()
        self.logging_helper.episode_env_tensors.clear()

        for iteration in range(self.counters["next_iteration"], self.iterations):
            self.collection_remainder += 1 / self.utd
            steps = int(self.collection_remainder)
            self.collection_remainder -= steps
            with self.logging_helper.record_collection_time():
                collected = [self.record_transition() for _ in range(steps)]
            joint = iteration >= self.wm_only_iterations
            with self.logging_helper.record_learn_time():
                world_metrics = []
                for _ in range(self.world_updates_per_iteration):
                    update = self.update_world_model()
                    if update is None:
                        break
                    world_metrics.append(update)
                terms = self.update_policy() if joint else {}
                terms.setdefault("WorldModel", {}).update(_mean_metrics(world_metrics))
                if self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()

            completed = iteration + 1
            self.counters["next_iteration"] = completed
            if completed % self.save_every == 0 or completed == self.iterations:
                self.save()
            try:
                self._log_iteration(iteration, steps, joint, terms, _mean_metrics(collected))
            except OSError:
                logging.getLogger(__name__).exception("Could not write training metrics")

    def _log_iteration(self, iteration, steps, joint, terms, collected) -> None:
        helper = self.logging_helper
        helper.num_steps_per_env = steps
        elapsed = helper.collection_time + helper.learn_time
        helper.post_epoch_logging(iteration, loss_dict=terms.pop("Loss", {}), extra_log_dicts=terms)

        # Holosoma 的 PPO 面板使用步数，SuperMimic 的历史面板使用秒。
        episode_steps = self.logger.scalars.get("Train/mean_episode_length")
        if episode_steps is not None:
            collected["Train/mean_episode_length_seconds"] = episode_steps * self.control.dt
        self.logger.log(collected | self.counters | self._gpu_metrics() | {
            "iteration": iteration, "environment_steps": self.counters["real_env_steps"],
            "phase": "joint" if joint else "world_model",
            "phase_iteration": iteration - self.wm_only_iterations if joint else iteration,
            "collection_steps": steps, "iteration_seconds": elapsed, "replay/size": len(self.replay),
        })

    def _gpu_metrics(self) -> dict:
        now = time.monotonic()
        if self.device.type != "cuda" or now < self.next_gpu_sample:
            return {}
        self.next_gpu_sample = now + 10.
        uuid = torch.cuda.get_device_properties(self.device).uuid
        try:
            value = subprocess.check_output([
                "nvidia-smi", f"--id=GPU-{uuid}", "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ], text=True, timeout=1.)
            utilization, memory_mib = map(float, value.strip().split(","))
        except (OSError, subprocess.SubprocessError, ValueError):
            self.next_gpu_sample = float("inf")
            logging.getLogger(__name__).warning("GPU telemetry unavailable", exc_info=True)
            return {}
        return {"Runtime/gpu_utilization_percent": utilization, "Runtime/gpu_memory_used_gib": memory_mib / 1024}

    @torch.no_grad()
    def setup(self, frame_scene_ids: torch.Tensor) -> None:
        """Initialize static scene data and seed collection from the native reset."""
        env, command = self.env, self.motion_command
        self.observations = env.reset_all()
        group, proprio = self.observations["supermimic"], self.observations["supermimic_proprio"]
        if group["state"].shape != (env.num_envs, PHP_STATE_DIM) or group["applied_targets"].shape != (env.num_envs, NUM_JOINTS):
            raise RuntimeError("Holosoma state/action dimensions do not match the G1 SuperMimic contract")
        if proprio.shape != (env.num_envs, PROPRIO_DIM):
            raise RuntimeError(f"supermimic_proprio must have shape [num_envs, {PROPRIO_DIM}]")

        _, urdf = get_urdf_text_from_robot_config(env.robot_config)
        motion_bodies = list(env.simulator._body_list)
        tracked = list(command.motion_cfg.body_names_to_track)
        anchor = command.motion_cfg.body_name_ref[0]
        torso = env.robot_config.torso_name
        feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
        fk_bodies = list(dict.fromkeys([*tracked, anchor, torso, *feet]))
        self.kinematics = build_forward_kinematics(urdf, list(env.dof_names), fk_bodies).to(self.device)
        self.anchor_id = fk_bodies.index(anchor)
        self.ref_anchor = motion_bodies.index(anchor)
        self.ref_bodies = torch.tensor([motion_bodies.index(name) for name in tracked], device=self.device)

        # 场景索引来自构造仿真网格时的同一份动作布局。
        if len(frame_scene_ids) != self.motion.time_step_total:
            raise ValueError("MotionLoader frames do not match the prepared terrain layout")
        self.frame_scene_ids = frame_scene_ids.to(self.device)
        mesh = env.terrain_manager.get_state("locomotion_terrain").mesh
        frames = torch.arange(len(self.frame_scene_ids), device=self.device)
        pelvis = motion_bodies.index("pelvis")
        root_positions = torch.cat([self.motion.get_body_pos_w(f)[:, pelvis] for f in frames.split(32768)])
        self.height_map = HeightMap(
            *prepare_heightmap(mesh, root_positions, self.frame_scene_ids), patch_shape=self.world_model.heightmap_shape,
        ).to(self.device)
        self.clip_ends = self.motion.motion_ends.nonzero().flatten()
        self.reference_commands = self._reference_velocity(frames, pelvis)
        self.origins = env.simulator.scene.env_origins.clone()
        self.default_joint_pos = env.default_dof_pos.expand(env.num_envs, -1).clone()
        self.context = physical_context33(env)
        self.com_offsets = kinematic_com(env, self.kinematics)

        robot_control = env.robot_config.control
        self.control = ControlSpec(
            dt=float(env.dt), physics_substeps=int(env.simulator.simulator_config.sim.control_decimation_steps),
            action_scale=env.action_scales, action_clip=robot_control.action_clip_value if robot_control.clip_actions else float("inf"),
        )
        self.rollout = ImaginedRollout(
            policy=self.policy, model=self.world_model, kinematics=self.kinematics,
            height_map=self.height_map, statistics=self.statistics, control=self.control,
            anchor_id=self.anchor_id, horizon=self.policy_horizon, use_bf16=self.use_bf16,
        )
        self._setup_rewards(fk_bodies, tracked, torso, feet)
        self.policy_learner = self._setup_policy_updates()

        self.history = proprio[:, None].expand(-1, HISTORY_LENGTH, -1).clone()
        camera_count = env.num_envs - self.num_mimic_envs
        self.camera_wait = torch.zeros(camera_count, device=self.device, dtype=torch.long)
        camera = env.observation_manager.cfg.groups.get("depth_camera")
        self.camera_latency = max(camera.terms["depth_cam"].params["latency_frame"]) if camera else 0
        self.real_commands = torch.zeros(camera_count, COMMAND_DIM, device=self.device)
        self.real_reference_command = torch.zeros_like(self.camera_wait, dtype=torch.bool)
        self.command_age = torch.zeros_like(self.camera_wait)

    def _setup_rewards(self, fk_bodies, tracked, torso, feet) -> None:
        env, dt = self.env, self.control.dt
        limits = env.simulator.hard_dof_pos_limits
        body_ids = torch.tensor([fk_bodies.index(name) for name in tracked], device=self.device)
        terms = {name: env.reward_manager.get_term_cfg(name) for name in REFERENCE_REWARD_TERMS}
        self.reference_reward = ReferenceReward(
            dt=dt, joint_limits=limits, body_ids=body_ids, anchor_id=self.anchor_id,
            weights={name: term.weight for name, term in terms.items()},
            sigmas={name: terms[name].params["sigma"] for name in REFERENCE_REWARD_TERMS[:6]},
            soft_joint_limit=terms["limits_dof_pos"].params["soft_dof_pos_limit"],
        )
        tracking = env.termination_manager.cfg.terms["bad_tracking"].params
        self.reference_termination = ReferenceTermination(
            anchor_id=self.anchor_id, body_ids=body_ids, gravity=torch.tensor([0., 0., -1.], device=self.device),
            end_effector_indices=torch.tensor([tracked.index(name) for name in tracking["bad_motion_body_pos_body_names"]]),
            thresholds=tuple(tracking[name] for name in
                             ("bad_ref_pos_threshold", "bad_ref_ori_threshold", "bad_motion_body_pos_threshold")),
        ).to(self.device)
        upper_body = [i for i, name in enumerate(env.dof_names)
                      if any(part in name for part in ("waist", "shoulder", "elbow", "wrist"))]
        self.command_reward = CommandReward(
            self.command_reward_cfg, dt=dt, joint_limits=limits, torso_index=fk_bodies.index(torso),
            default_joint_pos=torch.tensor([env.robot_config.init_state.default_joint_angles[name]
                                            for name in env.dof_names], device=self.device),
            upper_body_indices=torch.tensor(upper_body, device=self.device),
            foot_indices=torch.tensor([fk_bodies.index(name) for name in feet], device=self.device),
        )

    def _setup_policy_updates(self) -> PolicyLearner:
        reference_feedback_fn = partial(
            reference_feedback, kinematics=self.kinematics, reward=self.reference_reward,
            termination=self.reference_termination,
        )
        command_feedback_fn = partial(
            command_feedback, kinematics=self.kinematics, height_map=self.height_map, command_reward=self.command_reward,
        )
        actor, world = self.policy, self.world_model
        reference_critic, command_critic = self.critics
        reference_max_reward = self.reference_reward.max_step_reward

        # 参考分支训练共享控制器；指令分支的梯度经控制器回到指令编码器。
        reference = PolicyUpdate(
            self.policy_update_cfg, rollout=self.rollout.reference, feedback=reference_feedback_fn,
            critic=reference_critic, actor_modules=(actor.reference_encoder, actor.controller),
            frozen=(world, reference_critic), optimizers=(self.actor_optimizers[0], self.critic_optimizers[0]),
            max_step_reward=reference_max_reward,
        )
        command = PolicyUpdate(
            self.policy_update_cfg, rollout=self.rollout.command, feedback=command_feedback_fn, critic=command_critic,
            actor_modules=(actor.depth_encoder, actor.command_features, actor.command_head),
            frozen=(world, command_critic, actor.reference_encoder, actor.controller),
            optimizers=(self.actor_optimizers[1], self.critic_optimizers[1]),
            max_step_reward=max(reference_max_reward, self.command_reward.max_step_reward),
            alignment_loss=partial(command_alignment_loss, actor),
        )
        return PolicyLearner(reference, command, modules=(actor, *self.critics),
                             cuda_graph=self.policy_update_cfg.cuda_graph)

    def _reference_velocity(self, frames: torch.Tensor, pelvis: int) -> torch.Tensor:
        chunks = []
        for f in frames.split(32768):
            quat = self.motion.get_body_quat_w(f)[:, pelvis]
            v_w = self.motion.get_body_lin_vel_w(f)[:, pelvis]
            omega_w = self.motion.get_body_ang_vel_w(f)[:, pelvis]
            chunks.append(planar_velocity(v_w, omega_w, yaw_quat(quat)))
        velocities = torch.cat(chunks)
        clip = torch.searchsorted(self.clip_ends, frames)
        lower = torch.where(clip > 0, self.clip_ends[(clip - 1).clamp_min(0)] + 1, 0)
        lo, hi = torch.maximum(frames - 12, lower), torch.minimum(frames + 13, self.clip_ends[clip] + 1)
        # 参考速度沿用 25 帧平滑，窗口裁剪到同一个动作片段内。
        prefix = torch.cat((velocities.new_zeros(1, 3, dtype=torch.float64), velocities.double().cumsum(0)))
        return ((prefix[hi] - prefix[lo]) / (hi - lo)[:, None]).float().clamp(*self.command_ranges.unbind(1))

    def _reference(self, frames: torch.Tensor, origins: torch.Tensor) -> dict[str, torch.Tensor]:
        f = frames.flatten()
        p_w = self.motion.get_body_pos_w(f).reshape(*frames.shape, -1, 3) + origins[..., None, :]
        quat_wb = self.motion.get_body_quat_w(f).reshape(*frames.shape, -1, 4)
        v_w = self.motion.get_body_lin_vel_w(f).reshape(*frames.shape, -1, 3)
        omega_w = self.motion.get_body_ang_vel_w(f).reshape(*frames.shape, -1, 3)
        return {
            "joint_pos": self.motion.get_joint_pos(f).reshape(*frames.shape, -1),
            "joint_vel": self.motion.get_joint_vel(f).reshape(*frames.shape, -1),
            "ref_pos_w": p_w[..., self.ref_anchor, :], "ref_quat_w": quat_wb[..., self.ref_anchor, :],
            "body_pos_w": p_w[..., self.ref_bodies, :], "body_quat_w": quat_wb[..., self.ref_bodies, :],
            "body_lin_vel_w": v_w[..., self.ref_bodies, :], "body_ang_vel_w": omega_w[..., self.ref_bodies, :],
        }

    def _external_commands(self, count: int) -> torch.Tensor:
        lo, hi = self.command_ranges.unbind(1)
        speed = lo + (hi - lo) * torch.rand(count, COMMAND_DIM, device=self.device)
        standing = torch.rand(count, 1, device=self.device) < self.standing_probability
        return torch.where(standing, 0., speed)

    def _real_actions(self, frame, reset_start, depth, depth_valid) -> torch.Tensor:
        cmd = self.motion_command
        # 当前目标由参考状态提供，机器人一侧输入全部来自当前真实观测。
        goal = reference_goal(
            {"joint_pos": cmd.joint_pos, "joint_vel": cmd.joint_vel, "ref_pos_w": cmd.ref_pos_w,
             "ref_quat_w": cmd.ref_quat_w}, cmd.robot_ref_pos_w, cmd.robot_ref_quat_w, noisy=False,
        )
        action = self.policy.reference(self.history, goal)
        if depth is not None:
            start = self.num_mimic_envs
            reset = reset_start[start:]
            sample = reset | (~self.real_reference_command & (self.command_age >= self.command_interval))
            self.real_reference_command[reset] = torch.rand(int(reset.sum()), device=self.device) < .5
            self.real_commands[sample] = self._external_commands(int(sample.sum()))
            self.command_age[sample] = 0
            self.command_age += 1
            command = torch.where(self.real_reference_command[:, None], self.reference_commands[frame[start:]],
                                  self.real_commands)
            valid = depth_valid.nonzero().flatten()
            if len(valid):
                action[start + valid] = self.policy.command(self.history[start + valid], command[valid], depth[valid])
        if self.collection_action_std:
            action.add_(torch.randn_like(action), alpha=self.collection_action_std)
        torch._assert_async(torch.isfinite(action).all(), "non-finite SuperMimic action")
        return action

    def _capture_frame_end(self) -> None:
        self._frame_end_snapshot = physical_state(self.env), applied_targets(self.env)

    def _record_environment_terms(self, rewards, done, extras) -> None:
        if self.logging_helper is None:
            return
        count = self.num_mimic_envs
        reference_done = done.flatten().nonzero().flatten() < count
        # 历史面板只用 Mimic 的跟踪误差和奖励项，完整回合回报仍覆盖全部环境。
        episode = {k: v[reference_done] for k, v in extras["episode"].items() if f"Episode/{k}" in _SCALARS}
        tracking = {k: v[:count] for k, v in extras["to_log"].items() if count and f"Env/{k}" in _SCALARS}
        self.logging_helper.update_episode_stats(rewards.flatten(), done.flatten(),
                                                 {"episode": episode, "to_log": tracking})

    @torch.no_grad()
    def collect(self) -> tuple[Transition, dict[str, torch.Tensor]]:
        # 普通观测会裁剪到 ±100，场景在世界坐标中可能远超这个范围。
        # 物理监督直接取仿真张量，策略仍使用原生本体观测。
        state = physical_state(self.env)
        proprio = self.observations["supermimic_proprio"].clone()
        frame = self.motion_command.time_steps.clone()
        episode_id = self.env.dr_episode_count.to(self.device, copy=True)
        episode_step = self.env.episode_length_buf.clone()

        # 当前帧的断点包括首次采集、回合或参考片段重置，以及采集跳步。
        reset_start = episode_step == 0
        if self._previous_step is None:
            segment_start = reset_start = torch.ones_like(reset_start)
        else:
            last_id, last_step, last_reset = self._previous_step
            consecutive = (episode_id == last_id) & (episode_step == last_step + 1)
            segment_start = last_reset | ~consecutive | reset_start
            reset_start = reset_start | (last_reset & consecutive)
        self.history = torch.cat((self.history[:, 1:], proprio[:, None]), 1)
        self.history = torch.where(segment_start[:, None, None], proprio[:, None], self.history)

        depth = depth_valid = None
        if "depth_camera" in self.observations and len(self.camera_wait):
            depth = self.observations["depth_camera"]["depth_cam"][self.num_mimic_envs:].unsqueeze(1).clone()
            depth_valid = (self.camera_wait == 0) & torch.isfinite(depth.flatten(1)).all(1)
            self.camera_wait.sub_(1).clamp_min_(0)
        action = self._real_actions(frame, segment_start, depth, depth_valid)

        # FRAME_END 在物理状态刷新后触发，此时机器人尚未因参考片段结束而重置。
        self._physics_hook.enable()
        try:
            observations, reward, done_raw, extras = self.env.step({"actions": action})
            frame_end = self._frame_end_snapshot
        finally:
            self._frame_end_snapshot = None
            self._physics_hook.disable()

        done = done_raw.bool()
        motion_reset = self.motion_command.motion_end_reset
        next_state, targets = physical_state(self.env), applied_targets(self.env)
        if done.any():
            final = extras["final_observations"]["supermimic"]
            next_state[done] = final["state"][done]
            targets[done] = final["applied_targets"][done]

        # 仅参考片段切换的环境使用 FRAME_END，保留该步真实物理监督。
        clip_reset = motion_reset & ~done
        if clip_reset.any():
            if frame_end is None:
                raise RuntimeError("Missing FRAME_END physics snapshot before reference reset")
            state_end, targets_end = frame_end
            next_state[clip_reset] = state_end[clip_reset]
            targets[clip_reset] = targets_end[clip_reset]
        # 原生相机对向前跳转的片段重置可能保留旧帧，等延迟缓冲被新帧填满。
        first = self.num_mimic_envs
        self.camera_wait[done[first:]] = 0
        self.camera_wait[clip_reset[first:]] = self.camera_latency

        transition = Transition(
            state=state, applied_targets=targets, next_state=next_state, segment_start=segment_start,
            scene_id=self.frame_scene_ids[frame], proprio=proprio, reference_frame=frame,
            reset_start=reset_start, depth=depth, depth_valid=depth_valid,
        )
        self.observations = observations
        self._previous_step = (episode_id, episode_step, done | motion_reset)
        self._record_environment_terms(reward, done, extras)
        return transition, {"collect/reward_mean": reward.mean(), "collect/done_count": done.sum()}

    @torch.no_grad()
    def record_transition(self) -> dict[str, torch.Tensor]:
        transition, metrics = self.collect()
        self.normalizers["state"].update(canonical_state(transition.state))
        self.normalizers["target"].update(transition.applied_targets)
        self._refresh_normalization()
        self.replay.append(transition)
        self.counters["real_env_steps"] += self.env.num_envs
        return metrics

    def _refresh_normalization(self) -> None:
        for name, normalizer in self.normalizers.items():
            self.statistics[f"{name}_mean"].copy_(normalizer.mean)
            self.statistics[f"{name}_std"].copy_(normalizer.std + normalizer.eps)

    def update_world_model(self) -> dict[str, torch.Tensor | int] | None:
        windows = self.replay.sample_sequences(
            self.world_batch_size, self.world_horizon, max_depth_rows=self.depth_batch_size,
        )
        if windows is None:
            return None
        env_ids = windows["env_ids"].to(self.device)
        origins, context_norm = self.origins[env_ids], normalize_context(self.context[env_ids])
        initial = windows["state"][:, 0].to(self.device)
        scenes = windows["scene_id"].to(self.device)
        targets = windows["applied_targets"].to(self.device)
        targets_norm = (targets - self.statistics["target_mean"]) / self.statistics["target_std"]

        for optimizer in self.world_optimizers:
            optimizer.zero_grad(set_to_none=True)
        pred_seq = self._world_rollout(initial, targets_norm, origins, scenes, context_norm)
        target_seq = windows["next_state"].to(self.device)
        loss, parts = self.world_loss(pred_seq, target_seq)
        diagnostics = world_model_rmse(pred_seq, target_seq)

        # 视觉监督只用物理批次中具备完整实拍序列的行。
        rows = windows.get("depth_rows")
        depth_count = 0 if rows is None else len(rows)
        if depth_count:
            with torch.no_grad():
                depth = decode_depth(windows["depth_uint8"].to(self.device), windows["depth_bounds"].to(self.device))
                latent = self.policy.encode_depth(depth.flatten(0, 1)).float().reshape(*depth.shape[:2], -1)
                z0, z_ref = latent[:, 0], latent[:, 1:]
                delta = latent.diff(dim=1)
                rate = self.depth_stat_rate
                self.statistics["depth_mean"].lerp_(z_ref.mean((0, 1)), rate)
                self.statistics["depth_std"].lerp_(
                    z_ref.std((0, 1), unbiased=False).clamp_min(1e-3), rate,
                )
                self.statistics["depth_delta_std"].lerp_(
                    delta.square().mean((0, 1)).sqrt().clamp_min(1e-3), rate,
                )
            # 固定视觉编译尺寸。补齐行不参与统计和损失。
            index = rows.to(self.device)
            pad = self.depth_batch_size - depth_count
            index = torch.cat((index, index[:1].expand(pad)))
            z0 = torch.cat((z0, z0[:1].expand(pad, -1)))
            z_pred = self._world_rollout(initial[index], targets_norm[index], origins[index],
                                        scenes[index], context_norm[index], z0)
            vision, vision_parts = depth_prediction_loss(z_pred[:depth_count], z_ref)
            loss = loss + self.depth_weight * vision
            parts["depth_latent_loss"] = vision_parts["loss_depth"]
            self.depth_updates += 1

        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.world_grad_clip)
        torch._assert_async(torch.isfinite(loss) & torch.isfinite(grad), "non-finite world model update")
        for optimizer in self.world_optimizers:
            optimizer.step()
        self.counters["world_updates"] += 1
        return {"loss": loss.detach(), "grad_l2": grad, "depth_rows": depth_count, **diagnostics, **parts}

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def _world_rollout(self, initial, targets_norm, origins, scenes, context_norm, depth_latent=None):
        """Predict H successors, or H depth features with the physical trajectory stopped."""
        state, predictions = initial, []
        stats = self.statistics
        visual = depth_latent is not None
        for t in range(targets_norm.shape[1]):
            state_norm = (canonical_state(state) - stats["state_mean"]) / stats["state_std"]
            terrain = self.height_map(state, origins, scenes[:, t])
            z_depth_norm = (depth_latent - stats["depth_mean"]) / stats["depth_std"] if visual else None
            with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                state_dot, dz_depth_norm = self.world_model(
                    state_norm, targets_norm[:, t], terrain, context_norm, z_depth_norm,
                )
            if visual:
                # 视觉损失更新视觉网络和地形编码器，物理轨迹只作为条件。
                state_dot = state_dot.detach()
                depth_latent = depth_latent + dz_depth_norm.float() * stats["depth_delta_std"]
            state = integrate_state(state, state_dot.float(), dt=self.control.dt,
                                    physics_substeps=self.control.physics_substeps)
            predictions.append(depth_latent if visual else state)
        return torch.stack(predictions, dim=1)

    @torch.no_grad()
    def _policy_batches(self, starts: dict[str, torch.Tensor]) -> tuple[dict | None, dict | None]:
        batch = {name: value.to(self.device) for name, value in starts.items()}
        frame = batch["reference_frame"]
        clip_end = self.clip_ends[torch.searchsorted(self.clip_ends, frame)]
        horizon = self.policy_horizon
        offsets = torch.arange(horizon + 1, device=self.device)[:, None]
        complete = frame + horizon < clip_end

        def select(rows: torch.Tensor, limit: int) -> torch.Tensor:
            if len(rows) >= limit or not len(rows):
                return rows[:limit]
            # 从同一批共享起点的合格行中补抽，保持正式更新的批量稳定。
            return torch.cat((rows, rows[torch.randint(len(rows), (limit - len(rows),), device=self.device)]))

        def physical(rows: torch.Tensor) -> dict[str, torch.Tensor]:
            ids = batch["env_ids"][rows]
            history = batch["history"][rows]
            return {"state": batch["state"][rows], "history": history, "scene_id": batch["scene_id"][rows],
                    "previous_action": history[:, -1, :NUM_JOINTS], "env_origin": self.origins[ids],
                    "context": self.context[ids], "default_joint_pos": self.default_joint_pos[ids],
                    "com_offsets": self.com_offsets[ids]}

        batch_size = self.policy_batch_size
        mimic_count = batch_size // 2
        mimic_rows = select(complete.nonzero().flatten(), mimic_count)
        mimic = command = None
        if len(mimic_rows):
            mimic = physical(mimic_rows)
            mimic["reference"] = self._reference(frame[mimic_rows] + offsets, mimic["env_origin"])
        if self.depth_updates and "depth_rows" in batch and len(batch["depth_rows"]):
            selected = select(torch.arange(len(batch["depth_rows"]), device=self.device), batch_size - mimic_count)
            rows = batch["depth_rows"][selected]
            command = physical(rows)
            command["depth"] = decode_depth(batch["depth_uint8"][selected], batch["depth_bounds"][selected])
            frames = (frame[rows] + offsets).minimum(clip_end[rows] - 1).clamp_min(frame[rows])
            use_reference = complete[rows] & (torch.rand(len(rows), device=self.device) < .5)
            random = self._external_commands(len(rows))
            command["command_seq"] = torch.where(use_reference[:, None], self.reference_commands[frames], random)
            reference = self._reference(frame[rows], command["env_origin"])
            bodies = self.kinematics(command["state"], command["com_offsets"])
            aligned = align_reference(reference, bodies[:2], anchor_id=self.anchor_id)
            _, _, failed = self.reference_termination(reference, bodies, aligned)
            command["alignment_valid"] = use_reference & ~failed
            command["alignment_goal"] = reference_goal(
                reference, bodies[0][:, self.anchor_id], bodies[1][:, self.anchor_id], noisy=False,
            )
        return mimic, command

    def update_policy(self) -> dict[str, dict[str, torch.Tensor | int]]:
        starts = self.replay.sample_starts(self.policy_batch_size, HISTORY_LENGTH)
        if starts is None:
            return {}
        updates = self.policy_learner(self._policy_batches(starts))
        loss, imagined, policy = {}, {}, {}
        for label, parts in zip(("mimic", "command"), updates, strict=True):
            if parts is None:
                continue
            self.counters[f"{label}_updates"] += 1
            branch = "reference" if label == "mimic" else label
            loss.update({f"{branch}_{name}": parts[name] for name in ("actor_loss", "critic_loss")})
            imagined[f"{branch}_imagined_trajectory_reward_mean"] = parts["imagined_reward"]
            imagined[f"{branch}_analytic_termination_probability"] = parts["termination_probability"]
            policy.update({f"{branch}_{name}": parts[name] for name in ("rows", "actor_grad_norm")})
            if "alignment_rows" in parts:
                loss["command_latent_alignment_loss"] = parts["alignment_loss"]
                loss["reference_valid_fraction"] = parts["alignment_rows"] / parts["rows"]
                policy["command_alignment_rows"] = parts["alignment_rows"]
        return {"Loss": loss, "WorldModel": imagined, "Policy": policy}

    def save(self) -> None:
        save_checkpoint(self.checkpoint_path, {
            "format": "supermimic-refactor-v1",
            "policy": self.policy.state_dict(), "critics": [module.state_dict() for module in self.critics],
            "world_model": self.world_model.state_dict(),
            "optimizers": [[opt.state_dict() for opt in group] for group in self._optimizer_groups()],
            "normalizers": {name: module.state_dict() for name, module in self.normalizers.items()},
            "depth_statistics": {name: value for name, value in self.statistics.items() if name.startswith("depth_")},
            "depth_updates": self.depth_updates, "counters": self.counters,
            "collection_remainder": self.collection_remainder, "rng": rng_state(),
            "replay_rng": self.replay.get_rng_state(), "config": self.config,
        })

    def restore(self, path: str) -> dict:
        state = load_checkpoint(path)
        if state.get("format") != "supermimic-refactor-v1":
            raise ValueError(f"Unsupported SuperMimic training checkpoint: {path}")
        self.policy.load_state_dict(state["policy"])
        self.world_model.load_state_dict(state["world_model"])
        for module, weights in zip(self.critics, state["critics"], strict=True):
            module.load_state_dict(weights)
        for group, saved in zip(self._optimizer_groups(), state["optimizers"], strict=True):
            for optimizer, params in zip(group, saved, strict=True):
                optimizer.load_state_dict(params)
                for param_group in optimizer.param_groups:
                    if isinstance(param_group["lr"], torch.Tensor):
                        param_group["lr"] = param_group["lr"].to(self.device)
        for name, module in self.normalizers.items():
            module.load_state_dict(state["normalizers"][name])
        self._refresh_normalization()
        for name, value in state["depth_statistics"].items():
            self.statistics[name].copy_(value)
        self.depth_updates, self.counters = state["depth_updates"], state["counters"]
        self.collection_remainder = state["collection_remainder"]
        self.replay.set_rng_state(state["replay_rng"])
        return state["rng"]

    def _optimizer_groups(self):
        return self.world_optimizers, *self.actor_optimizers, *self.critic_optimizers


def physical_state(env) -> torch.Tensor:
    """PHP state [p_w, quat_wb(xyzw), v_w, omega_w, q, qd]."""
    sim = env.simulator
    # IsaacSim 的根状态是代理，切片取出实际张量。
    return torch.cat((sim.robot_root_states[:, :], sim.dof_pos, sim.dof_vel), -1)


def applied_targets(env) -> torch.Tensor:
    """Concatenate the PD position targets actually used by the simulator."""
    targets = []
    for _, term in env.action_manager.iter_terms():
        if isinstance(term, JointPositionTargetActionTerm):
            targets.append(term._applied_position_targets)
        elif isinstance(term, JointPositionActionTerm):
            if env.robot_config.control.control_type != "P":
                raise RuntimeError("SuperMimic requires explicit PD position control")
            targets.append(env.default_dof_pos + term._actions_after_delay * term.action_scales)
    if not targets:
        raise RuntimeError("SuperMimic requires a position-control action term")
    return torch.cat(targets, -1)


def _mean_metrics(records: list[dict]) -> dict:
    keys = {key for record in records for key in record}
    if "collect/done_count" in keys:
        return {"collect/done_count": torch.stack([entry["collect/done_count"] for entry in records]).sum(),
                "collect/reward_mean": torch.stack([entry["collect/reward_mean"] for entry in records]).mean()}
    return {key: sum(values) / len(values) for key in sorted(keys)
            if (values := [record[key] for record in records if key in record])}
