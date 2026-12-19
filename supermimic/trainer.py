"""Schedule real collection, supervised dynamics and imagined policy updates."""

from time import perf_counter

import torch
from holosoma.utils.average_meters import TensorAverageMeterDict
from hydra.utils import instantiate

from thirdparty.supermimic import CapturedUpdate, SuperMimic
from thirdparty.supermimic.replay_buffer import ReplayBuffer

from .g1.env import episode_metrics, physical_parameters, real_steps
from .g1.model import G1Model
from .g1.reset import ResetSampler
from .g1.reward import bind_reward
from .g1.sampler import (
    FEATURES, SamplingData, insert_transition, policy_batch, sample_starts, sample_windows, world_model_batch,
)
from .geom import HeightMap
from .optimizer import build_optimizers
from .utils.checkpoint import Progress, load_checkpoint, save_checkpoint


class Trainer:
    """Own the replay and learning schedule. LoNG owns prediction, imagination and optimization."""

    def __init__(self, cfg, env, scene_ids, bounds):
        self.cfg, self.env = cfg, env
        train, policy = cfg.train, cfg.train.policy
        if train.resume and train.init_from:
            raise ValueError("Choose either train.resume or train.init_from")
        if train.utd <= 0 or min(train.world_updates_per_iteration, cfg.log.every, train.save_every) < 1:
            raise ValueError("UTD, world model updates and logging and save intervals must be positive")

        mesh = env.terrain_manager.get_state("locomotion_terrain").warp_mesh
        self.model = G1Model(cfg.model, env, HeightMap(mesh, bounds))
        self.reset_sampler = ResetSampler(env, train.reset_sampling, policy.gamma)
        self.algo = SuperMimic(
            self.model, bind_reward(env), build_optimizers(self.model, train.lr),
            wm_loss=instantiate(cfg.wm_loss), horizon=policy.horizon, gamma=policy.gamma, lam=policy.lam,
            v_max=self.reset_sampler.v_max, critic_epochs=policy.critic_epochs,
            critic_mini_batches=policy.critic_mini_batches, compile=train.compile,
        )
        self.progress = Progress()
        if train.resume or train.init_from:
            self.progress = load_checkpoint(train.resume or train.init_from, self.algo, self.reset_sampler,
                                            init_only=bool(train.init_from))

        self.actor_obs = self._reset()
        physics_norm, com_b = physical_parameters(env, self.model.tree)
        self.data = SamplingData(train, env, scene_ids, physics_norm=physics_norm, com_b=com_b)
        self.replay = ReplayBuffer(train.replay_capacity, env.num_envs, FEATURES)
        self.metrics = TensorAverageMeterDict()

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
    def _reset(self):
        # Fresh runs use WBT's initial draw. A resume uses the restored curriculum immediately.
        command = self.env.command_manager.get_state("motion_command")
        if self.cfg.train.resume:
            command.adaptive_timesteps_sampler = self.reset_sampler
        obs = self.env.reset_all()
        if not self.cfg.train.resume:
            command.adaptive_timesteps_sampler = self.reset_sampler
            # Let the scanner and controller settle before collecting exploratory actions.
            for _ in range(4):
                obs, *_ = self.env.step({"actions": self.model.actor(obs["actor_obs"])})
        return obs["actor_obs"]

    @torch.no_grad()
    def collect(self, step_env, steps, *, prefill=False):
        completed = 0
        std = self.cfg.train.collection_action_std
        for _ in range(steps):
            # The native PHP observation already contains sensor noise.
            action = self.model.actor(self.actor_obs)
            if std:
                action = action + torch.randn_like(action) * std
            torch._assert_async(torch.isfinite(action).all(), "Non-finite G1 action")
            self.actor_obs, step, reward, done, extras = step_env(action)
            insert_transition(self.replay, self.data, step)
            self.model.update_stats(step["state"], step["control"])
            self.reset_sampler.record(step, reward, self.env.time_out_buf)
            self.progress.num_samples += self.env.num_envs
            if not prefill:
                terms, count = episode_metrics(self.env, step, done, extras)
                self.metrics.add(terms)
                completed += count
        return completed

    def learn(self):
        train = self.cfg.train
        windows = sample_windows(self.replay, self.data, train.world_updates_per_iteration)
        if windows is None:
            return
        for window in windows.unbind(0):
            self._record_update(self.update_world(window))
            self.progress.world_updates += 1

        if self.progress.iteration >= train.wm_only_iterations:
            starts = sample_starts(self.replay, self.data)
            if starts is not None:
                self._record_update(self.update_policy(starts))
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
            completed = 0
            collection_time = learning_time = 0.
            first_iteration, first_sample = progress.iteration, progress.num_samples
            while progress.iteration < train.iterations:
                # Fractional collection rates alternate integer lengths, including across resumes.
                progress.collection_remainder += 1 / train.utd
                steps = int(progress.collection_remainder)
                progress.collection_remainder -= steps
                start = perf_counter()
                completed += self.collect(step_env, steps)
                collected = perf_counter()
                self.learn()
                if self.data.device.type == "cuda":
                    torch.cuda.current_stream(self.data.device).synchronize()
                collection_time += collected - start
                learning_time += perf_counter() - collected

                progress.iteration += 1
                final = progress.iteration == train.iterations
                if final or progress.iteration % train.save_every == 0:
                    save_checkpoint(self.cfg, self.algo, self.reset_sampler, progress)
                if final or progress.iteration % self.cfg.log.every == 0:
                    elapsed = collection_time + learning_time
                    iterations = progress.iteration - first_iteration
                    terms = self.metrics.mean_and_clear()
                    terms.update({
                        "Train/num_samples": progress.num_samples, "Train/world_updates": progress.world_updates,
                        "Train/policy_updates": progress.policy_updates, "Episode/completed": completed,
                        "Perf/collection_time": collection_time / iterations,
                        "Perf/learning_time": learning_time / iterations,
                        "Perf/iteration_time": elapsed / iterations,
                        "Perf/total_fps": (progress.num_samples - first_sample) / elapsed,
                    })
                    write(progress.iteration, terms)
                    first_iteration, first_sample = progress.iteration, progress.num_samples
                    completed = 0
                    collection_time = learning_time = 0.
