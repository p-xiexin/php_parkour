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

from .imagination.learner import PolicyLearner
from .imagination.reward import (
    REFERENCE_REWARD_TERMS, ReferenceReward, ReferenceTermination, reference_feedback,
)
from .imagination.rollout import ControlSpec, ImaginedRollout, reference_goal
from .optimizer import critic_optimizers, policy_optimizers, world_optimizers
from .policy import HISTORY_LENGTH, PROPRIO_DIM, REFERENCE_DIM
from .replay import Replay, Transition
from .utils.checkpoint import load_checkpoint, save_checkpoint
from .utils.logging import MetricLogger
from .world_model import CANONICAL_STATE_DIM, NUM_JOINTS, PHP_STATE_DIM, PHYSICAL_CONTEXT_DIM, integrate_state
from .world_model.geometry import (
    HeightMap, build_forward_kinematics, canonical_state, normalize_context,
)
from .world_model.loss import world_model_rmse


class Trainer:
    """Own learning state and consume real transitions from the WBT host."""

    def __init__(self, cfg, env) -> None:
        self.cfg = cfg
        self.env, self.device = env, torch.device(env.device)
        self.use_bf16 = bool(cfg.world_model.bf16) and self.device.type == "cuda"

        self.replay = Replay(cfg.train.replay_capacity, env.num_envs, seed=cfg.train.seed, device="cpu")
        self.world_model = hydra.utils.instantiate(cfg.world_model.model).to(self.device)
        self.world_loss = hydra.utils.instantiate(cfg.world_model.loss).to(self.device)
        self.policy = hydra.utils.instantiate(cfg.policy.actor).to(self.device)
        value_dim = CANONICAL_STATE_DIM + PHYSICAL_CONTEXT_DIM + self.world_model.terrain_latent_dim + REFERENCE_DIM
        self.critic = hydra.utils.instantiate(cfg.policy.critic, input_dim=value_dim).to(self.device)
        lr = cfg.train.optimizer.lr
        self.world_optimizers = world_optimizers(self.world_model, lr=lr)
        self.actor_optimizers = policy_optimizers(self.policy, lr=lr)
        self.critic_optimizers = critic_optimizers(self.critic, lr=lr)
        output = Path(cfg.output)
        self.checkpoint_path = output / "last.pt"
        self.logger = MetricLogger(output / "metrics.jsonl")
        self.logging_helper = None
        self.next_gpu_sample = 0.

        self.normalizers = {name: EmpiricalNormalization(dim).to(self.device)
                            for name, dim in (("state", CANONICAL_STATE_DIM), ("target", NUM_JOINTS))}
        self.statistics = {f"{name}_{stat}": torch.full_like(normalizer.mean, initial)
                           for name, normalizer in self.normalizers.items()
                           for stat, initial in (("mean", 0.), ("std", 1.))}
        self.counters = dict(next_iteration=0, real_env_steps=0, world_updates=0, mimic_updates=0)
        self.collection_remainder = 0.
        self._physics_hook = None

    def train(self, frame_scene_ids: torch.Tensor) -> None:
        train = self.cfg.train
        if train.utd <= 0 or train.world_updates_per_iteration < 1 or train.save_every < 1:
            raise ValueError("UTD, world batch count and checkpoint interval must be positive")
        if self.replay.capacity < self.cfg.world_model.horizon or self.cfg.policy.batch_size < 1:
            raise ValueError("Replay capacity must fit the world horizon and policy batch size must be positive")

        resume_rng = self.restore(train.resume) if train.resume else None
        self.setup(frame_scene_ids)
        self.logging_helper = LoggingHelper(
            writer=self.logger, log_dir=self.checkpoint_path.parent, num_envs=self.env.num_envs,
            num_steps_per_env=0, num_learning_iterations=train.iterations, device=self.device, title="SuperMimic",
        )
        if resume_rng is not None:
            restore_rng(resume_rng)
        self.record_transitions(train.prefill_steps)
        self.logging_helper.ep_infos.clear()
        self.logging_helper.episode_env_tensors.clear()

        for iteration in range(self.counters["next_iteration"], train.iterations):
            self.collection_remainder += 1 / train.utd
            steps = int(self.collection_remainder)
            self.collection_remainder -= steps
            with self.logging_helper.record_collection_time():
                collected = self.record_transitions(steps)
            joint = iteration >= train.wm_only_iterations
            with self.logging_helper.record_learn_time():
                world_metrics = []
                for _ in range(train.world_updates_per_iteration):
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
            if completed % train.save_every == 0 or completed == train.iterations:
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
            "phase_iteration": iteration - self.cfg.train.wm_only_iterations if joint else iteration,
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
        env, device = self.env, self.device
        sim = env.simulator
        command = env.command_manager.get_state("motion_command")
        if command is None:
            raise RuntimeError("SuperMimic requires Holosoma's motion_command")
        self.motion_command = command
        motion = command.motion

        # 参考动作和场景索引来自构造仿真网格时的同一份布局。
        if len(frame_scene_ids) != motion.time_step_total:
            raise ValueError("MotionLoader frames do not match the prepared terrain layout")
        self.frame_scene_ids = frame_scene_ids.to(device)
        self.clip_ends = motion.motion_ends.nonzero().flatten()

        # FK 按跟踪连杆顺序输出，需要时在末尾追加锚点。
        tracked = list(command.motion_cfg.body_names_to_track)
        anchor = command.motion_cfg.body_name_ref[0]
        fk_bodies = list(dict.fromkeys([*tracked, anchor]))
        fk_anchor = fk_bodies.index(anchor)
        _, urdf = get_urdf_text_from_robot_config(env.robot_config)
        kinematics = build_forward_kinematics(urdf, list(env.dof_names), fk_bodies).to(device)

        # 每个场景用参考 pelvis 轨迹确定栅格范围，再对原生地形网格做射线采样。
        mesh = env.terrain_manager.get_state("locomotion_terrain").mesh
        pelvis = sim._body_list.index("pelvis")
        frames = torch.arange(motion.time_step_total, device=device)
        pelvis_pos_w = torch.cat([
            motion.get_body_pos_w(chunk)[:, pelvis].contiguous() for chunk in frames.split(32768)
        ])
        heights, valid, map_origins = prepare_heightmap(mesh, pelvis_pos_w, self.frame_scene_ids)
        self.height_map = HeightMap(
            heights, valid, map_origins, patch_shape=self.world_model.heightmap_shape,
        ).to(device)

        # 原生 reset 后读取实际生效的机器人参数。
        obs = env.reset_all()
        physics, proprio = obs["supermimic"], obs["supermimic_proprio"]
        n = env.num_envs
        if (physics["state"].shape != (n, PHP_STATE_DIM)
                or physics["applied_targets"].shape != (n, NUM_JOINTS)):
            raise RuntimeError("Holosoma state/action dimensions do not match the G1 SuperMimic contract")
        if proprio.shape != (n, PROPRIO_DIM):
            raise RuntimeError(f"supermimic_proprio must have shape [num_envs, {PROPRIO_DIM}]")
        self.proprio = proprio
        self.origins = sim.scene.env_origins.clone()
        self.default_joint_pos = env.default_dof_pos.expand(n, -1).clone()
        self.context = physical_context33(env)
        self.com_offsets = kinematic_com(env, kinematics)

        robot_control = env.robot_config.control
        self.control = ControlSpec(
            dt=float(env.dt),
            physics_substeps=int(sim.simulator_config.sim.control_decimation_steps),
            action_scale=env.action_scales,
            action_clip=robot_control.action_clip_value if robot_control.clip_actions else float("inf"),
        )
        rollout = ImaginedRollout(
            self.policy, self.world_model, kinematics, self.height_map, self.statistics, self.control,
            anchor_id=fk_anchor, horizon=self.cfg.policy.horizon, use_bf16=self.use_bf16,
        )
        reward, termination = self._setup_rewards(fk_bodies, tracked, fk_anchor)
        feedback = partial(reference_feedback, kinematics=kinematics, reward=reward, termination=termination)
        self.policy_learner = PolicyLearner(
            self.cfg.policy["update"], rollout=rollout, feedback=feedback, critic=self.critic,
            actor=self.policy, world=self.world_model, optimizers=(self.actor_optimizers, self.critic_optimizers),
            max_step_reward=reward.max_step_reward,
        )

        self._previous_step = self._frame_end_snapshot = None
        if self._physics_hook is None:
            self._physics_hook = sim.hooks.add(
                Phase.FRAME_END, self._capture_frame_end, name="supermimic.physics_snapshot",
            )
            self._physics_hook.disable()

    def _setup_rewards(self, fk_bodies, tracked, fk_anchor: int) -> tuple[ReferenceReward, ReferenceTermination]:
        env, dt = self.env, self.control.dt
        limits = env.simulator.hard_dof_pos_limits
        body_ids = torch.tensor([fk_bodies.index(name) for name in tracked], device=self.device)
        terms = {name: env.reward_manager.get_term_cfg(name) for name in REFERENCE_REWARD_TERMS}
        reward = ReferenceReward(
            dt=dt, joint_limits=limits, body_ids=body_ids, anchor_id=fk_anchor,
            weights={name: term.weight for name, term in terms.items()},
            sigmas={name: terms[name].params["sigma"] for name in REFERENCE_REWARD_TERMS[:6]},
            soft_joint_limit=terms["limits_dof_pos"].params["soft_dof_pos_limit"],
        )
        tracking = env.termination_manager.cfg.terms["bad_tracking"].params
        termination = ReferenceTermination(
            anchor_id=fk_anchor, body_ids=body_ids, gravity=torch.tensor([0., 0., -1.], device=self.device),
            end_effector_indices=torch.tensor([tracked.index(name) for name in tracking["bad_motion_body_pos_body_names"]]),
            thresholds=tuple(tracking[name] for name in
                             ("bad_ref_pos_threshold", "bad_ref_ori_threshold", "bad_motion_body_pos_threshold")),
        ).to(self.device)
        return reward, termination

    def _reference(self, frames: torch.Tensor, origins: torch.Tensor) -> dict[str, torch.Tensor]:
        command = self.motion_command
        motion, anchor, bodies = command.motion, command.ref_body_index, command.tracked_body_indexes
        f = frames.flatten()
        p_w = motion.get_body_pos_w(f).reshape(*frames.shape, -1, 3) + origins[..., None, :]
        quat_wb = motion.get_body_quat_w(f).reshape(*frames.shape, -1, 4)
        v_w = motion.get_body_lin_vel_w(f).reshape(*frames.shape, -1, 3)
        omega_w = motion.get_body_ang_vel_w(f).reshape(*frames.shape, -1, 3)
        return {
            "joint_pos": motion.get_joint_pos(f).reshape(*frames.shape, -1),
            "joint_vel": motion.get_joint_vel(f).reshape(*frames.shape, -1),
            "ref_pos_w": p_w[..., anchor, :], "ref_quat_w": quat_wb[..., anchor, :],
            "body_pos_w": p_w[..., bodies, :], "body_quat_w": quat_wb[..., bodies, :],
            "body_lin_vel_w": v_w[..., bodies, :], "body_ang_vel_w": omega_w[..., bodies, :],
        }

    def _real_actions(self) -> torch.Tensor:
        motion = self.motion_command
        goal = reference_goal(
            {"joint_pos": motion.joint_pos, "joint_vel": motion.joint_vel,
             "ref_pos_w": motion.ref_pos_w, "ref_quat_w": motion.ref_quat_w},
            motion.robot_ref_pos_w, motion.robot_ref_quat_w, noisy=False,
        )
        action = self.policy(self.history, goal)
        noise = self.cfg.train.collection_action_std
        if noise:
            action.add_(torch.randn_like(action), alpha=noise)
        torch._assert_async(torch.isfinite(action).all(), "non-finite SuperMimic action")
        return action

    def _capture_frame_end(self) -> None:
        self._frame_end_snapshot = physical_state(self.env), applied_targets(self.env)

    def _record_environment_terms(self, rewards, done, extras) -> None:
        if self.logging_helper is None:
            return
        episode = {k: v for k, v in extras["episode"].items() if f"Episode/{k}" in _SCALARS}
        tracking = {k: v for k, v in extras["to_log"].items() if f"Env/{k}" in _SCALARS}
        self.logging_helper.update_episode_stats(rewards.flatten(), done.flatten(),
                                                 {"episode": episode, "to_log": tracking})

    @torch.no_grad()
    def collect(self) -> tuple[Transition, dict[str, torch.Tensor]]:
        env, motion = self.env, self.motion_command
        # 普通观测会裁剪到 ±100，场景在世界坐标中可能远超这个范围。
        # 物理监督直接取仿真张量，策略仍使用原生本体观测。
        state, proprio = physical_state(env), self.proprio.clone()
        frame = motion.time_steps.clone()
        episode_id = env.dr_episode_count.to(self.device, copy=True)
        episode_step = env.episode_length_buf.clone()

        # 真实重置允许用首帧补足历史。采集跳步也切段，但 Replay 要等历史积满。
        if self._previous_step is None:
            reset_start = segment_start = torch.ones_like(episode_step, dtype=torch.bool)
            self.history = proprio[:, None].expand(-1, HISTORY_LENGTH, -1).clone()
        else:
            last_id, last_step, last_reset = self._previous_step
            consecutive = (episode_id == last_id) & (episode_step == last_step + 1)
            reset_start = (episode_step == 0) | (consecutive & last_reset)
            segment_start = reset_start | ~consecutive
            history = torch.cat((self.history[:, 1:], proprio[:, None]), dim=1)
            self.history = torch.where(segment_start[:, None, None], proprio[:, None], history)

        action = self._real_actions()

        # FRAME_END 在物理状态刷新后触发，此时机器人尚未因参考片段结束而重置。
        self._physics_hook.enable()
        try:
            obs, reward, done, extras = env.step({"actions": action})
            frame_end = self._frame_end_snapshot
        finally:
            self._frame_end_snapshot = None
            self._physics_hook.disable()

        done = done.bool()
        motion_reset = motion.motion_end_reset
        next_state, targets = physical_state(env), applied_targets(env)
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

        transition = Transition(
            state=state, applied_targets=targets, next_state=next_state, segment_start=segment_start,
            scene_id=self.frame_scene_ids[frame], proprio=proprio, reference_frame=frame,
            reset_start=reset_start,
        )
        self.proprio = obs["supermimic_proprio"]
        self._previous_step = (episode_id, episode_step, done | motion_reset)
        self._record_environment_terms(reward, done, extras)
        return transition, {"collect/reward_mean": reward.mean(), "collect/done_count": done.sum()}

    @torch.no_grad()
    def record_transitions(self, steps: int) -> list[dict[str, torch.Tensor]]:
        records = []
        for _ in range(steps):
            transition, metrics = self.collect()
            self.normalizers["state"].update(canonical_state(transition.state))
            self.normalizers["target"].update(transition.applied_targets)
            self.replay.append(transition)
            self.counters["real_env_steps"] += self.env.num_envs
            records.append(metrics)
        if records:
            self._refresh_normalization()
        return records

    def _refresh_normalization(self) -> None:
        for name, normalizer in self.normalizers.items():
            self.statistics[f"{name}_mean"].copy_(normalizer.mean)
            self.statistics[f"{name}_std"].copy_(normalizer.std + normalizer.eps)

    def update_world_model(self) -> dict[str, torch.Tensor | int] | None:
        world = self.cfg.world_model
        windows = self.replay.sample_sequences(world.batch_size, world.horizon)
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

        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), world.grad_clip)
        torch._assert_async(torch.isfinite(loss) & torch.isfinite(grad), "non-finite world model update")
        for optimizer in self.world_optimizers:
            optimizer.step()
        self.counters["world_updates"] += 1
        return {"loss": loss.detach(), "grad_l2": grad, **diagnostics, **parts}

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def _world_rollout(self, initial, targets_norm, origins, scenes, context_norm):
        """Predict H physical successors under the actual PD targets."""
        state, predictions = initial, []
        stats = self.statistics
        for t in range(targets_norm.shape[1]):
            state_norm = (canonical_state(state) - stats["state_mean"]) / stats["state_std"]
            terrain = self.height_map(state, origins, scenes[:, t])
            with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                state_dot = self.world_model(state_norm, targets_norm[:, t], terrain, context_norm)
            state = integrate_state(state, state_dot.float(), dt=self.control.dt,
                                    physics_substeps=self.control.physics_substeps)
            predictions.append(state)
        return torch.stack(predictions, dim=1)

    @torch.no_grad()
    def _policy_batch(self, starts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | dict] | None:
        policy = self.cfg.policy
        batch = {name: value.to(self.device) for name, value in starts.items()}
        frames = batch["reference_frame"]
        clip_end = self.clip_ends[torch.searchsorted(self.clip_ends, frames)]
        rows = (frames + policy.horizon < clip_end).nonzero().flatten()[:policy.batch_size]
        if not len(rows):
            return None
        # 只从参考窗口完整的行补抽，保持策略和 CUDA Graph 的批量固定。
        missing = policy.batch_size - len(rows)
        if missing:
            rows = torch.cat((rows, rows[torch.randint(len(rows), (missing,), device=self.device)]))

        env_ids = batch["env_ids"][rows]
        history = batch["history"][rows]
        origins = self.origins[env_ids]
        offsets = torch.arange(policy.horizon + 1, device=self.device)[:, None]
        reference = self._reference(frames[rows] + offsets, origins)
        if not reference or any(value.shape[:2] != (len(offsets), len(rows)) for value in reference.values()):
            raise ValueError("each reference tensor must have shape [horizon + 1, batch_size, ...]")
        return {"state": batch["state"][rows], "history": history, "scene_id": batch["scene_id"][rows],
                "previous_action": history[:, -1, :NUM_JOINTS], "env_origin": origins,
                "context": self.context[env_ids], "default_joint_pos": self.default_joint_pos[env_ids],
                "com_offsets": self.com_offsets[env_ids], "reference": reference}

    def update_policy(self) -> dict[str, dict[str, torch.Tensor | int]]:
        starts = self.replay.sample_starts(self.cfg.policy.batch_size, HISTORY_LENGTH)
        batch = self._policy_batch(starts) if starts is not None else None
        if batch is None:
            return {}
        parts = self.policy_learner(batch)
        self.counters["mimic_updates"] += 1
        return {
            "Loss": {f"reference_{name}": parts[name] for name in ("actor_loss", "critic_loss")},
            "WorldModel": {"reference_imagined_trajectory_reward_mean": parts["imagined_reward"],
                           "reference_analytic_termination_probability": parts["termination_probability"]},
            "Policy": {f"reference_{name}": parts[name] for name in ("rows", "actor_grad_norm")},
        }

    def save(self) -> None:
        config = OmegaConf.to_container(self.cfg, resolve=True)
        save_checkpoint(self.checkpoint_path, {
            "format": "supermimic-teacher-training-v1",
            "policy": self.policy.state_dict(), "critic": self.critic.state_dict(),
            "world_model": self.world_model.state_dict(),
            "optimizers": [[opt.state_dict() for opt in group] for group in self._optimizer_groups()],
            "normalizers": {name: module.state_dict() for name, module in self.normalizers.items()},
            "counters": self.counters,
            "collection_remainder": self.collection_remainder, "rng": rng_state(),
            "replay_rng": self.replay.get_rng_state(), "config": config,
        })
        save_checkpoint(self.checkpoint_path.with_name("teacher.pt"), {
            "format": "supermimic-teacher-v1", "policy": self.policy.state_dict(),
            "iteration": self.counters["next_iteration"], "config": config,
        })

    def restore(self, path: str) -> dict:
        state = load_checkpoint(path)
        if state.get("format") != "supermimic-teacher-training-v1":
            raise ValueError(f"Unsupported SuperMimic training checkpoint: {path}")
        self.policy.load_state_dict(state["policy"])
        self.world_model.load_state_dict(state["world_model"])
        self.critic.load_state_dict(state["critic"])
        for group, saved in zip(self._optimizer_groups(), state["optimizers"], strict=True):
            for optimizer, params in zip(group, saved, strict=True):
                optimizer.load_state_dict(params)
                for param_group in optimizer.param_groups:
                    if isinstance(param_group["lr"], torch.Tensor):
                        param_group["lr"] = param_group["lr"].to(self.device)
        for name, module in self.normalizers.items():
            module.load_state_dict(state["normalizers"][name])
        self._refresh_normalization()
        self.counters = state["counters"]
        self.collection_remainder = state["collection_remainder"]
        self.replay.set_rng_state(state["replay_rng"])
        return state["rng"]

    def _optimizer_groups(self):
        return self.world_optimizers, self.actor_optimizers, self.critic_optimizers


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
    metrics = {}
    for key in sorted({key for record in records for key in record}):
        values = [record[key] for record in records if key in record]
        metrics[key] = sum(values) if key == "collect/done_count" else sum(values) / len(values)
    return metrics
