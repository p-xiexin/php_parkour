"""Schedule real collection, supervised dynamics and imagined policy updates."""

from copy import deepcopy
from time import perf_counter

import torch
from holosoma.utils.average_meters import TensorAverageMeterDict
from hydra.utils import instantiate

from thirdparty.supermimic import CapturedUpdate, SuperMimic
from thirdparty.supermimic.replay_buffer import ReplayBuffer

from .g1.env import TaskStats, real_steps
from .g1.model import G1Model
from .g1.reset import ReturnSampler
from .g1.reward import bind_reward
from .g1.sampler import (
    FEATURES, SamplingData, insert_transition, policy_batch, sample_starts, sample_windows, world_model_batch,
)
from .geom import HeightMap
from .optimizer import build_optimizers, cosine_lr
from .utils.checkpoint import load_checkpoint, save_checkpoint


class Trainer:
    """Own the replay and learning schedule. LoNG owns prediction, imagination and optimization."""

    def __init__(self, cfg, env, scene_ids, bounds, task_names):
        self.cfg, self.env = cfg, env
        train, policy = cfg.train, cfg.train.policy
        if min(train.utd, train.world_updates_per_iteration, cfg.log.every, train.save_every) <= 0:
            raise ValueError("UTD, world model updates and logging and save intervals must be positive")
        if not 0 <= policy.ema_decay < 1:
            raise ValueError("train.policy.ema_decay must be in [0, 1)")

        mesh = env.terrain_manager.get_state("locomotion_terrain").warp_mesh
        self.model = G1Model(cfg.model, env, HeightMap(mesh, bounds))
        self.actor_ema = deepcopy(self.model.actor).requires_grad_(False).eval()
        reward, v_max = bind_reward(env, policy.gamma)
        self.reset_sampler = ReturnSampler(env, train.reset_sampling, gamma=policy.gamma, v_max=v_max,
                                           num_variants=cfg.holosoma.num_variants)
        env.command_manager.get_state("motion_command").adaptive_timesteps_sampler = self.reset_sampler
        optimizers, self.actor_lr = build_optimizers(self.model, train)
        self.algo = SuperMimic(
            self.model, reward, optimizers,
            wm_loss=instantiate(cfg.wm_loss), horizon=policy.horizon, gamma=policy.gamma, lam=policy.lam,
            v_max=v_max, critic_epochs=policy.critic_epochs, critic_mini_batches=policy.critic_mini_batches,
            compile=train.compile,
        )
        self.progress = load_checkpoint(cfg, self.algo, self.reset_sampler, actor_ema=self.actor_ema)

        # The initial WBT reset uses the restored distribution.
        self.actor_obs = env.reset_all()["actor_obs"]
        self.data = SamplingData(train, env, scene_ids, self.model.tree)
        self.replay = ReplayBuffer(train.replay_capacity, env.num_envs, FEATURES)
        self.metrics = TensorAverageMeterDict()
        self.task_stats = TaskStats(task_names, self.data.motion.motion_idxs, env.max_episode_length_s)

        # Capture only fixed-shape device work. Both updates run serially in one workspace.
        def update_world(window):
            return self.algo.update_world_model(world_model_batch(window, self.data))

        def update_policy(starts):
            return self.algo.update_policy(policy_batch(starts, self.data))

        self.update_world, self.update_policy = update_world, update_policy
        if train.cuda_graph and self.data.device.type == "cuda":
            stream, pool = torch.cuda.Stream(device=env.device), torch.cuda.graph_pool_handle()
            self.update_world = CapturedUpdate(update_world, stream=stream, pool=pool)
            self.update_policy = CapturedUpdate(update_policy, stream=stream, pool=pool)

    @torch.no_grad()
    def collect(self, step_env, steps, *, prefill=False):
        for _ in range(steps):
            action = self.model.actor(self.actor_obs)
            torch._assert_async(torch.isfinite(action).all(), "Non-finite G1 action")
            self.actor_obs, step, done, extras = step_env(action)
            insert_transition(self.replay, self.data, step)
            self.model.update_stats(step["state"], step["control"])
            self.task_stats.collect(step, done, extras, prefill=prefill)
            self.progress.num_samples += self.env.num_envs

    def learn(self):
        train = self.cfg.train
        windows = sample_windows(self.replay, self.data, train.world_updates_per_iteration)
        if windows is None:
            return
        for window in windows.unbind(0):
            self._record_update(self.update_world(window))
            self.progress.world_updates += 1

        if self.progress.iteration < train.wm_only_iterations:
            return
        starts = sample_starts(self.replay, self.data)
        if starts is None:
            return

        policy = train.policy
        rate = cosine_lr(self.progress.policy_updates, train.lr, policy.lr_min, policy.lr_decay_steps)
        self.actor_lr.fill_(rate)
        self._record_update(self.update_policy(starts))
        self.task_stats.imagine(starts)
        # Average once per completed Actor update, outside CUDA graph capture.
        with torch.no_grad():
            torch._foreach_lerp_(list(self.actor_ema.parameters()), list(self.model.actor.parameters()),
                                 1 - policy.ema_decay)
        self.progress.policy_updates += 1

    def _record_update(self, terms):
        # Graph outputs share storage with later replays. Retain only a packed scalar copy.
        values = torch.stack(tuple(terms.values()))
        torch._assert_async(torch.isfinite(values).all(), "Non-finite SuperMimic update")
        self.metrics.add(dict(zip(terms, values.unbind(), strict=True)))

    def train(self, write):
        train, progress = self.cfg.train, self.progress
        if progress.iteration >= train.iterations:
            return
        with real_steps(self.env) as step_env:
            self.collect(step_env, train.prefill_steps, prefill=True)
            collection_time = learning_time = 0.
            first_iteration, first_sample = progress.iteration, progress.num_samples
            while progress.iteration < train.iterations:
                # Fractional collection rates alternate integer lengths, including across resumes.
                progress.collection_remainder += 1 / train.utd
                steps = int(progress.collection_remainder)
                progress.collection_remainder -= steps
                start = perf_counter()
                self.collect(step_env, steps)
                collected = perf_counter()
                self.learn()
                if self.data.device.type == "cuda":
                    torch.cuda.current_stream(self.data.device).synchronize()
                collection_time += collected - start
                learning_time += perf_counter() - collected

                progress.iteration += 1
                final = progress.iteration == train.iterations
                if final or progress.iteration % train.save_every == 0:
                    save_checkpoint(self.cfg, self.algo, self.reset_sampler, progress, actor_ema=self.actor_ema)
                if final or progress.iteration % self.cfg.log.every == 0:
                    elapsed = collection_time + learning_time
                    iterations = progress.iteration - first_iteration
                    terms = self.metrics.mean_and_clear()
                    terms.update(self.task_stats.flush())
                    terms.update({
                        "Train/num_samples": progress.num_samples, "Train/world_updates": progress.world_updates,
                        "Train/policy_updates": progress.policy_updates,
                        "Perf/collection_time": collection_time / iterations,
                        "Perf/learning_time": learning_time / iterations,
                        "Perf/iteration_time": elapsed / iterations,
                        "Perf/total_fps": (progress.num_samples - first_sample) / elapsed,
                    })
                    write(progress.iteration, terms)
                    first_iteration, first_sample = progress.iteration, progress.num_samples
                    collection_time = learning_time = 0.
