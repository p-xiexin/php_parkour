"""Differentiate imagined Mimic returns and fit the critic."""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial

import torch
from torch import nn
from wbt_training.supermimic.utils.cuda_graph import CapturedUpdate

from ..policy.loss import critic_loss, imagined_actor_loss, lambda_value_targets


@contextmanager
def _frozen(parameters: tuple[nn.Parameter, ...]):
    # 冻结参数，保留对状态和动作的导数。
    required = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, enabled in zip(parameters, required, strict=True):
            parameter.requires_grad_(enabled)


class PolicyLearner:
    """Update the Mimic actor and critic from a fixed-size batch of starts."""

    def __init__(self, cfg, *, rollout, feedback, critic, actor, world, optimizers,
                 max_step_reward: float) -> None:
        self.rollout, self.feedback, self.critic = rollout, feedback, critic
        self.actor_optimizers, self.critic_optimizers = optimizers
        self.actor_parameters = tuple(actor.parameters())
        self.critic_parameters = tuple(critic.parameters())
        self.frozen_parameters = (*world.parameters(), *self.critic_parameters)

        self.microbatch = cfg.microbatch
        self.critic_epochs = cfg.critic_epochs
        self.critic_minibatches = cfg.critic_minibatches
        self.max_value = max_step_reward / (1 - cfg.gamma)
        self.actor_loss = partial(imagined_actor_loss, gamma=cfg.gamma)
        self.value_targets = partial(lambda_value_targets, gamma=cfg.gamma, lam=cfg.lam)

        self.graph = None
        self._graph_batch_size = None
        if cfg.cuda_graph:
            if not self.actor_parameters[0].is_cuda:
                raise ValueError("CUDA Graph policy updates require a CUDA environment")
            self.graph = CapturedUpdate(
                self._update,
                (actor, critic), (*self.actor_optimizers, *self.critic_optimizers),
            )

    def __call__(self, batch: dict) -> dict[str, torch.Tensor | int]:
        if self.graph is None:
            return self._update(batch)

        batch_size = len(batch["state"])
        if self._graph_batch_size is not None and batch_size != self._graph_batch_size:
            raise ValueError("CUDA Graph policy updates require a fixed batch size")
        metrics = self.graph.update(batch)
        self._graph_batch_size = batch_size
        return metrics

    def _update(self, batch: dict) -> dict[str, torch.Tensor | int]:
        """Take one actor step through the model and fit the critic to detached targets."""
        for optimizer in self.actor_optimizers:
            optimizer.zero_grad(set_to_none=True)

        n = len(batch["state"])
        device = batch["state"].device
        critic_inputs, critic_targets = [], []
        totals = torch.zeros(3, device=device)
        with _frozen(self.frozen_parameters):
            for start in range(0, n, self.microbatch):
                end = min(start + self.microbatch, n)
                selected = torch.arange(start, end, device=device)
                count = end - start
                selected = torch.cat((selected, selected[:1].expand(self.microbatch - count)))
                chunk = {key: value[selected] for key, value in batch.items() if key != "reference"}
                chunk["reference"] = {key: value[:, selected] for key, value in batch["reference"].items()}

                # Actor 通过预测状态、奖励、存活概率和末帧价值反传。
                trace = self.rollout(chunk)
                reward, done = self.feedback(trace, chunk)
                obs_v = trace.value_observations[:, :count]
                terminal = self.critic(obs_v[-1]).squeeze(-1)
                actor, _ = self.actor_loss(reward[:, :count], done[:, :count], terminal.clamp(max=self.max_value))
                (actor * (count / n)).backward()

                # 中间帧价值只用于构造 Critic 目标，补齐的行不进入更新。
                obs_v = obs_v[:-1].detach()
                with torch.no_grad():
                    values = torch.cat((self.critic(obs_v).squeeze(-1), terminal[None]), dim=0)
                    ref_v = self.value_targets(reward[:, :count], done[:, :count], values)
                critic_inputs.append(obs_v.flatten(0, 1))
                critic_targets.append(ref_v.clamp(max=self.max_value).flatten())
                totals += torch.stack((actor.detach(), reward[:, :count].detach().mean(),
                                       done[:, :count].detach().mean())) * (count / n)

        grad = nn.utils.clip_grad_norm_(self.actor_parameters, 1.)
        nn.utils.clip_grad_value_([parameter for parameter in self.actor_parameters if parameter.grad is not None], .1)
        torch._assert_async(torch.isfinite(totals).all() & torch.isfinite(grad), "non-finite policy update")
        for optimizer in self.actor_optimizers:
            optimizer.step()

        # 按固定的更新轮数和小批次拟合已停止梯度的价值目标。
        obs_v, target = torch.cat(critic_inputs), torch.cat(critic_targets)
        losses = []
        for _ in range(self.critic_epochs):
            order = torch.randperm(len(target), device=device)
            for ids in order.chunk(self.critic_minibatches):
                for optimizer in self.critic_optimizers:
                    optimizer.zero_grad(set_to_none=True)
                loss, _ = critic_loss(self.critic(obs_v[ids]).squeeze(-1), target[ids])
                loss.backward()
                value_grad = nn.utils.clip_grad_norm_(self.critic_parameters, 1.)
                torch._assert_async(torch.isfinite(loss) & torch.isfinite(value_grad), "non-finite critic update")
                for optimizer in self.critic_optimizers:
                    optimizer.step()
                losses.append(loss.detach())

        return {"actor_loss": totals[0], "critic_loss": torch.stack(losses).mean(),
                "actor_grad_norm": grad, "imagined_reward": totals[1],
                "termination_probability": totals[2], "rows": n}
