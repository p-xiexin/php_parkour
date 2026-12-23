"""SuperVisualMimic's joint tracker and depth policy on real G1 transitions."""

from math import floor

import torch
from hydra.utils import instantiate

from ..g1.php5 import physical_state, reset_env, step_env
from ..g1.reset import PHP5ReturnSampler
from ..g1.sampler import append_frame
from ..g1.scene import PHP5Scene
from ..models.visual import data_sampler as sampler
from ..models.visual.model import G1VisualModel
from ..models.visual.reward import bind_reward
from ..utils.checkpoint import save_snapshot
from .base import BaseTrainer


def update_groups(step: int, num_envs: int, train) -> int:
    """Match the runner's fractional replay ratio without accumulating float drift."""
    wm = train.world_model
    collected = num_envs * train.replay_ratio
    replayed = wm.num_batches * wm.batch_size * wm.horizon
    if step == 0:
        return 1
    return floor(step * collected / replayed) - floor((step - 1) * collected / replayed)


class VisualMimicTrainer(BaseTrainer):
    """One iteration advances all robots once. Only real actions receive exploration noise."""

    step_offset = 0  # Evaluation snapshots follow the real-step index.

    def __init__(self, cfg, env, scene: PHP5Scene):
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        super().__init__(cfg, env, scene, sampler.FEATURES)
        train, policy = cfg.train, cfg.train.policy
        self.model = G1VisualModel(cfg.model, env, scene)
        if train.init_from:
            self.model.load_state_dict(torch.load(train.init_from, map_location="cpu", weights_only=True)["model"])
        for size in (env.num_envs, policy.batch_size):
            if not 0 < self.model.vision.split(size) < size:
                raise ValueError("SuperVisualMimic needs tracker and vision rows in each batch")

        actor = self.model.actor
        self.setup_learning(
            bind_reward, PHP5ReturnSampler, (actor.tracker, actor.vision_head, actor.decoder),
            actor_loss=instantiate(cfg.actor_loss), reshuffle_critic=False,
        )
        reset_env(env)
        self.history = None
        self.data = sampler.SamplingData(train, env, scene.scene_ids)

    @torch.no_grad()
    def collect(self):
        state = physical_state(self.env)
        context = self.data.real_context(self.command.time_steps)
        previous = self.env.action_manager.action
        sensor = self.model.vision.proprioception(state, previous, self.env.default_dof_pos)
        action, history, _ = self.model.vision.act(
            self.model.actor, state, sensor, context, self.history, collect=True,
        )
        action = action + torch.randn_like(action) * self.cfg.train.policy.noise
        step, done, extras = step_env(self.env, action, state)
        step["actor_obs"] = sensor
        self.history = history._replace(restart=step["history_end"])
        append_frame(self.replay, self.data, step)
        self.record_transition(step, done, extras)

    def update_world(self, windows):
        # Capture the full group of sequential optimizer steps together.
        update = super().update_world
        batches = [update(window) for window in windows.unbind(0)]
        return {key: torch.stack([terms[key] for terms in batches]).mean() for key in batches[0]}

    def update_policy(self, starts):
        history = self.model.vision.warm_start(starts)
        return self.algo.update_policy(sampler.policy_batch(starts, self.data, history))

    def learn(self):
        train = self.cfg.train
        if self.replay.step < train.world_model.horizon:
            return
        # SuperVisualMimic, Algorithm 1. One fresh rollout follows each group of supervised updates.
        for _ in range(update_groups(self.progress.iteration, self.env.num_envs, train)):
            windows = sampler.sample_windows(self.replay, self.data, train.world_model.num_batches)
            if windows is None:
                return
            self.record_update(self.update_world(windows))
            self.progress.world_updates += train.world_model.num_batches
            self.train_policy(sampler.sample_starts(self.replay, self.data))

    def save(self, step, final):
        interval = self.cfg.train.snapshot_interval
        if interval and step % interval == 0:
            save_snapshot(self.cfg, self.model, step)
        super().save(step, final)
