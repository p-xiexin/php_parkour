"""Shared G1 training loop, learning state and reporting."""

from time import perf_counter

import torch
from holosoma.utils.average_meters import TensorAverageMeterDict
from hydra.utils import instantiate

from thirdparty.supermimic import CapturedUpdate, SuperMimic
from thirdparty.supermimic.losses import policy_loss
from thirdparty.supermimic.replay_buffer import ReplayBuffer

from ..g1.env import TaskStats
from ..g1.sampler import world_model_batch
from ..optimizer import build_optimizers
from ..utils.checkpoint import load_checkpoint, save_checkpoint


class BaseTrainer:
    """Each trainer defines what to collect and which updates to run in one iteration."""

    step_offset = 1  # Public step labels. Progress always counts completed iterations.
    actor_ema = None

    def __init__(self, cfg, env, scene, features):
        if cfg.train.resume and cfg.train.init_from:
            raise ValueError("Choose either train.resume or train.init_from")
        self.cfg, self.env = cfg, env
        self.device = torch.device(env.device)
        self.command = env.command_manager.get_state("motion_command")
        self.replay = ReplayBuffer(cfg.train.replay_capacity, env.num_envs, features)
        self.task_stats = TaskStats(scene.task_names, self.command.motion.motion_idxs, env.max_episode_length_s)
        self.metrics = TensorAverageMeterDict()

    def setup_learning(self, bind_reward, reset_sampler, actor_mlps, *, wm_muon_dtype=torch.bfloat16,
                       actor_loss=policy_loss, reshuffle_critic=True):
        """Restore the reset distribution and learning state before the first WBT reset."""
        train, policy = self.cfg.train, self.cfg.train.policy
        reward, v_max = bind_reward(self.env, policy.gamma)
        self.reset_sampler = reset_sampler(self.env, train.reset_sampling, gamma=policy.gamma, v_max=v_max,
                                           num_variants=self.cfg.holosoma.num_variants)
        self.command.adaptive_timesteps_sampler = self.reset_sampler
        optimizers, self.actor_lr = build_optimizers(self.model, train.lr, actor_mlps, wm_muon_dtype=wm_muon_dtype)
        self.algo = SuperMimic(
            self.model, reward, optimizers, wm_loss=instantiate(self.cfg.wm_loss), actor_loss=actor_loss,
            horizon=policy.horizon, gamma=policy.gamma, lam=policy.lam, v_max=v_max,
            critic_epochs=policy.critic_epochs, critic_mini_batches=policy.critic_mini_batches,
            reshuffle_critic=reshuffle_critic, compile=train.compile,
        )
        self.progress = load_checkpoint(self.cfg, self.algo, self.reset_sampler, actor_ema=self.actor_ema)

        # Capture starts on the first real updates, after the model and replay data are ready.
        if train.cuda_graph and self.device.type == "cuda":
            stream, pool = torch.cuda.Stream(device=self.device), torch.cuda.graph_pool_handle()
            self.update_world = CapturedUpdate(self.update_world, stream=stream, pool=pool)
            self.update_policy = CapturedUpdate(self.update_policy, stream=stream, pool=pool)

    def train(self, write):
        train, progress = self.cfg.train, self.progress
        self.start_interval()
        for i in range(progress.iteration, train.iterations):
            start = perf_counter()
            self.collect()
            collected = perf_counter()
            self.learn()
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            self.collection_time += collected - start
            self.learning_time += perf_counter() - collected

            progress.iteration = i + 1
            step = i + self.step_offset
            final = progress.iteration == train.iterations
            self.save(step, final)
            if final or step % self.cfg.log.every == 0:
                self.log(write, step)

    def save(self, step, final):
        if final or step % self.cfg.train.save_every == 0:
            save_checkpoint(self.cfg, self.algo, self.reset_sampler, self.progress, actor_ema=self.actor_ema)

    def record_transition(self, step, done, extras, *, prefill=False):
        self.model.update_stats(step["state"], step["control"])
        self.task_stats.collect(step, done, extras, prefill=prefill)
        self.progress.num_samples += self.env.num_envs

    def update_world(self, window):
        return self.algo.update_world_model(world_model_batch(window, self.data))

    def train_policy(self, starts):
        """Keep counters and episode statistics outside the captured update."""
        self.record_update(self.update_policy(starts))
        self.task_stats.imagine(starts)
        self.progress.policy_updates += 1

    def record_update(self, terms):
        # The next CUDA graph may reuse these buffers. Pack a copy before its replay.
        values = torch.stack(tuple(terms.values()))
        torch._assert_async(torch.isfinite(values).all(), "Non-finite SuperMimic update")
        self.metrics.add(dict(zip(terms, values.unbind(), strict=True)))

    def start_interval(self):
        """Measure from completed work, independent of the step label used by each trainer."""
        self.first_iteration = self.progress.iteration
        self.first_sample = self.progress.num_samples
        self.collection_time = self.learning_time = 0.

    def log(self, write, step):
        elapsed = self.collection_time + self.learning_time
        iterations = self.progress.iteration - self.first_iteration
        samples = self.progress.num_samples - self.first_sample
        terms = self.metrics.mean_and_clear()
        terms.update(self.task_stats.flush())
        terms.update({
            "Train/num_samples": self.progress.num_samples, "Train/world_updates": self.progress.world_updates,
            "Train/policy_updates": self.progress.policy_updates,
            "Perf/collection_time": self.collection_time / iterations,
            "Perf/learning_time": self.learning_time / iterations,
            "Perf/iteration_time": elapsed / iterations,
            "Perf/total_fps": samples / elapsed,
        })
        write(step, terms)
        self.start_interval()
