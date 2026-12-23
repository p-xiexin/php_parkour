"""Schedule real collection, supervised dynamics and imagined policy updates."""

from copy import deepcopy

import torch

from ..g1.body import load_tree
from ..g1.env import real_steps
from ..g1.reset import ReturnSampler
from ..g1.scene import Scene
from ..models.mimic.data_sampler import (
    FEATURES, SamplingData, insert_transition, policy_batch, sample_starts, sample_windows,
)
from ..models.mimic.model import G1Model
from ..models.mimic.reward import bind_reward
from ..optimizer import cosine_lr
from .base import BaseTrainer


class MimicTrainer(BaseTrainer):
    """Warm up dynamics, then alternate replay windows and teacher updates."""

    def __init__(self, cfg, env, scene: Scene):
        train, policy = cfg.train, cfg.train.policy
        if min(train.utd, train.world_updates_per_iteration, cfg.log.every, train.save_every) <= 0:
            raise ValueError("UTD, world model updates and logging and save intervals must be positive")
        if not 0 <= policy.ema_decay < 1:
            raise ValueError("train.policy.ema_decay must be in [0, 1)")
        if policy.lr_decay_steps <= 0 or not 0 <= policy.lr_min <= train.lr:
            raise ValueError("Actor decay needs positive lr_decay_steps and 0 <= lr_min <= train.lr")

        torch.set_float32_matmul_precision("high" if cfg.model.bf16 else "highest")
        torch.backends.cudnn.allow_tf32 = cfg.model.bf16
        super().__init__(cfg, env, scene, FEATURES)
        tree = load_tree(env)
        self.model = G1Model(cfg.model, env, scene, tree)
        if train.init_from:
            # A teacher warm start deliberately keeps the freshly initialized critic.
            saved = torch.load(train.init_from, map_location="cpu", weights_only=True)["model"]
            weights = self.model.state_dict()
            for name in weights:
                if not name.startswith("critic."):
                    weights[name] = saved[name]
            self.model.load_state_dict(weights)
        self.actor_ema = deepcopy(self.model.actor).requires_grad_(False).eval()
        self.setup_learning(
            bind_reward, ReturnSampler, (self.model.actor.network,),
            wm_muon_dtype=torch.bfloat16 if self.model.bf16 else torch.float32,
        )
        self.actor_obs = env.reset_all()["actor_obs"]
        self.data = SamplingData(train, env, scene.scene_ids, tree)

    def train(self, write):
        if self.progress.iteration >= self.cfg.train.iterations:
            return
        with real_steps(self.env) as self.step_env:
            self.collect(prefill=True)
            super().train(write)

    @torch.no_grad()
    def collect(self, *, prefill=False):
        train, progress = self.cfg.train, self.progress
        if prefill:
            steps = train.prefill_steps
        else:
            # Preserve fractional collection rates across iterations and resumes.
            progress.collection_remainder += 1 / train.utd
            steps = int(progress.collection_remainder)
            progress.collection_remainder -= steps

        for _ in range(steps):
            action = self.model.actor(self.actor_obs)
            self.actor_obs, step, done, extras = self.step_env(action)
            insert_transition(self.replay, self.data, step)
            self.record_transition(step, done, extras, prefill=prefill)

    def update_policy(self, starts):
        return self.algo.update_policy(policy_batch(starts, self.data))

    def learn(self):
        train = self.cfg.train
        windows = sample_windows(self.replay, self.data, train.world_updates_per_iteration)
        if windows is None:
            return
        for window in windows.unbind(0):
            self.record_update(self.update_world(window))
            self.progress.world_updates += 1

        if self.progress.iteration < train.wm_only_iterations:
            return
        starts = sample_starts(self.replay, self.data)
        if starts is None:
            return

        policy = train.policy
        rate = cosine_lr(self.progress.policy_updates, train.lr, policy.lr_min, policy.lr_decay_steps)
        self.actor_lr.fill_(rate)
        self.train_policy(starts)
        # Average once per completed Actor update, outside CUDA graph capture.
        with torch.no_grad():
            torch._foreach_lerp_(list(self.actor_ema.parameters()), list(self.model.actor.parameters()),
                                 1 - policy.ema_decay)
