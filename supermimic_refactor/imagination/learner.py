"""Differentiate imagined returns and fit the critic for one policy branch."""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial

import torch
from torch import nn
from wbt_training.supermimic.utils.cuda_graph import CapturedUpdate

from ..policy.loss import critic_loss, imagined_actor_loss, lambda_value_targets, latent_alignment_loss
from ..policy.model import Policy


@contextmanager
def _frozen(parameters: tuple[nn.Parameter, ...]):
    # 保留对状态和动作的导数，只冻结参数。
    required = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, enabled in zip(parameters, required, strict=True):
            parameter.requires_grad_(enabled)


def command_alignment_loss(policy: Policy, batch: dict, mask: torch.Tensor):
    with torch.no_grad():
        z_ref = policy.encode_reference(batch["alignment_goal"])
    z_depth = policy.encode_depth(batch["depth"])
    z_cmd = policy.encode_command(batch["history"], batch["command_seq"][0], z_depth)
    return latent_alignment_loss(z_cmd, z_ref, mask)


class PolicyUpdate:
    """Bind one branch's rollout, objectives and optimizers once."""

    def __init__(self, cfg, *, rollout, feedback, critic, actor_modules, frozen, optimizers,
                 max_step_reward: float, alignment_loss=None) -> None:
        self.rollout, self.feedback, self.critic = rollout, feedback, critic
        self.actor_optimizers, self.critic_optimizers = optimizers
        self.actor_parameters = tuple(parameter for module in actor_modules for parameter in module.parameters())
        self.critic_parameters = tuple(critic.parameters())
        self.frozen_parameters = tuple(parameter for module in frozen for parameter in module.parameters())

        self.microbatch = cfg.microbatch
        self.critic_epochs = cfg.critic_epochs
        self.critic_minibatches = cfg.critic_minibatches
        self.alignment_weight = cfg.alignment_weight
        self.max_value = max_step_reward / (1 - cfg.gamma)
        self.actor_loss = partial(imagined_actor_loss, gamma=cfg.gamma)
        self.value_targets = partial(lambda_value_targets, gamma=cfg.gamma, lam=cfg.lam)
        self.alignment_loss = alignment_loss

    @property
    def alignment_enabled(self) -> bool:
        return self.alignment_loss is not None and self.alignment_weight != 0

    def has_alignment(self, batch: dict) -> bool:
        return self.alignment_enabled and bool(batch["alignment_valid"].any())

    def __call__(self, batch: dict) -> dict[str, torch.Tensor | int]:
        return self._update(batch, use_alignment=self.has_alignment(batch))

    def _update(self, batch: dict, *, use_alignment: bool) -> dict[str, torch.Tensor | int]:
        """One actor step through the model and several critic steps on detached returns."""
        for optimizer in self.actor_optimizers:
            optimizer.zero_grad(set_to_none=True)

        n = len(batch["state"])
        device = batch["state"].device
        critic_inputs, critic_targets = [], []
        totals = torch.zeros(4, device=device)
        with _frozen(self.frozen_parameters):
            for start in range(0, n, self.microbatch):
                end = min(start + self.microbatch, n)
                selected = torch.arange(start, end, device=device)
                count = end - start
                selected = torch.cat((selected, selected[:1].expand(self.microbatch - count)))
                chunk = {key: value[selected] for key, value in batch.items()
                         if key not in ("reference", "command_seq")}
                if "reference" in batch:
                    chunk["reference"] = {key: value[:, selected] for key, value in batch["reference"].items()}
                if "command_seq" in batch:
                    chunk["command_seq"] = batch["command_seq"][:, selected]

                # Actor 通过预测状态、奖励、存活概率和 bootstrap 价值反传。
                trace = self.rollout(chunk)
                reward, done = self.feedback(trace, chunk)
                obs_v = trace.value_observations[:, :count]
                terminal = self.critic(obs_v[-1]).squeeze(-1)
                actor, _ = self.actor_loss(reward[:, :count], done[:, :count], terminal.clamp(max=self.max_value))
                (actor * (count / n)).backward()

                # 仅末帧价值参与 Actor 反传；中间帧价值用于构造 Critic 目标。
                obs_v = obs_v[:-1].detach()
                with torch.no_grad():
                    values = torch.cat((self.critic(obs_v).squeeze(-1), terminal[None]), dim=0)
                    ref_v = self.value_targets(reward[:, :count], done[:, :count], values)
                critic_inputs.append(obs_v.flatten(0, 1))
                critic_targets.append(ref_v.clamp(max=self.max_value).flatten())
                totals[:3] += torch.stack((actor.detach(), reward[:, :count].detach().mean(),
                                           done[:, :count].detach().mean())) * (count / n)

                if use_alignment:
                    mask = chunk["alignment_valid"] & (torch.arange(self.microbatch, device=device) < count)
                    alignment, _ = self.alignment_loss(chunk, mask)
                    weight = mask.sum() / batch["alignment_valid"].sum()
                    (self.alignment_weight * alignment * weight).backward()
                    totals[3] += alignment.detach() * weight

        grad = nn.utils.clip_grad_norm_(self.actor_parameters, 1.)
        nn.utils.clip_grad_value_([parameter for parameter in self.actor_parameters if parameter.grad is not None], .1)
        torch._assert_async(torch.isfinite(totals).all() & torch.isfinite(grad), "non-finite policy update")
        for optimizer in self.actor_optimizers:
            optimizer.step()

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

        metrics = {"actor_loss": totals[0] + self.alignment_weight * totals[3],
                   "critic_loss": torch.stack(losses).mean(), "actor_grad_norm": grad,
                   "imagined_reward": totals[1], "termination_probability": totals[2], "rows": n}
        if "alignment_valid" in batch:
            metrics.update(alignment_rows=batch["alignment_valid"].sum(), alignment_loss=totals[3])
        return metrics


class PolicyLearner:
    """Run Mimic and Command in order, optionally in one CUDA Graph."""

    def __init__(self, mimic: PolicyUpdate, command: PolicyUpdate, *, modules, cuda_graph: bool) -> None:
        self.mimic, self.command = mimic, command
        self.graph = None
        if cuda_graph:
            if not next(modules[0].parameters()).is_cuda:
                raise ValueError("CUDA Graph policy updates require a CUDA environment")
            optimizers = (*mimic.actor_optimizers, *mimic.critic_optimizers,
                          *command.actor_optimizers, *command.critic_optimizers)
            self.graph = CapturedUpdate(
                lambda batches, _, use_alignment: self._update(batches, use_alignment=use_alignment),
                modules, optimizers,
            )

    def __call__(self, batches):
        mimic, command = batches
        use_alignment = command is not None and self.command.has_alignment(command)
        # 固定图只覆盖配置开启的对齐路径。缺失分支或有效标签时走普通更新，
        # 保留未收到梯度的视觉参数及其动量，同时避免常驻另一套图。
        if (self.graph is not None and mimic is not None and command is not None
                and use_alignment == self.command.alignment_enabled):
            return self.graph.update(batches, use_alignment=use_alignment)
        return self._update(batches, use_alignment=use_alignment)

    def _update(self, batches, *, use_alignment: bool):
        mimic, command = batches
        return (
            self.mimic._update(mimic, use_alignment=False) if mimic is not None else None,
            self.command._update(command, use_alignment=use_alignment) if command is not None else None,
        )
