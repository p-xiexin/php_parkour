"""想象轨迹的 BPTT、microbatch 与分支优化器更新。"""
from contextlib import contextmanager

import torch
from torch import nn

from ..policy.loss import imagined_objective, lambda_value_targets, latent_alignment_loss, critic_loss
from ..utils.cuda_graph import CapturedUpdate


@contextmanager
def frozen_parameters(*modules):
    """Freeze weights while retaining derivatives wrt states and actions."""
    states = [(p, p.requires_grad) for module in modules for p in module.parameters()]
    try:
        for parameter, _ in states:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, required in states:
            parameter.requires_grad_(required)


class ImaginedLearner:
    """参考跟踪更新控制器；潜变量对齐训练视觉，想象回报训练指令编码器。"""

    def __init__(self, actor, model, rollout, critics, actor_optimizers, critic_optimizers, *, gamma=.99,
                 lam=.95, critic_epochs=5, critic_minibatches=4, microbatch=256,
                 alignment_weight=.1):
        self.actor, self.model = actor, model
        self.rollout, self.critics = rollout, critics
        self.branch_modules = tuple(actor.training_modules(i) for i in range(2))
        self.branch_parameters = tuple([p for module in modules for p in module.parameters()]
                                       for modules in self.branch_modules)
        self.actor_optimizers, self.critic_optimizers = actor_optimizers, critic_optimizers
        self.gamma, self.lam = gamma, lam
        self.critic_epochs, self.critic_minibatches = critic_epochs, critic_minibatches
        self.microbatch = microbatch
        self.alignment_weight = alignment_weight
        self.value_max = tuple(r/(1-gamma) for r in rollout.value_max)
        self.captured = CapturedUpdate(
            self._update, (actor, model, critics),
            [o for groups in (actor_optimizers, critic_optimizers) for group in groups for o in group],
        ) if next(actor.parameters()).is_cuda else None

    def update(self, batches, alignment_batch=None):
        # 唯一的主机判定放在捕获之外；无有效标签时跳过 CNN 的梯度与优化器动量。
        use_alignment = bool(self.alignment_weight and alignment_batch is not None
                               and alignment_batch['reference_valid'].any())
        update = self._update if self.captured is None else self.captured.update
        metrics = update(batches, alignment_batch, use_alignment=use_alignment)
        return {name: float(value) for name, value in metrics.items()}

    def _update(self, batches, alignment_batch=None, *, use_alignment):
        # 两分支想象、BPTT 和优化器全部留在 GPU；整轮完成后才回读日志标量。
        metrics = {}
        for branch, batch in enumerate(batches):
            metrics.update(self.update_branch(batch, branch, alignment_batch if branch else None,
                                              use_alignment=bool(branch and use_alignment)))
        metrics['actor_loss'] = (metrics['reference_actor_loss']+metrics['command_actor_loss'])/2
        metrics['critic_loss'] = (metrics['reference_critic_loss']+metrics['command_critic_loss'])/2
        metrics['imagined_reward_mean'] = metrics['reference_imagined_reward']
        metrics['imagined_termination_mean'] = metrics['reference_termination_probability']
        return metrics

    def update_branch(self, batch, branch, alignment_batch=None, *, use_alignment=None):
        if use_alignment is None:
            use_alignment = bool(self.alignment_weight and alignment_batch is not None
                                   and alignment_batch['reference_valid'].any())
        actor, model = self.actor, self.model
        critic = self.critics[branch]
        optimizers = self.actor_optimizers[branch]
        params = self.branch_parameters[branch]
        actor.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        self.critics.zero_grad(set_to_none=True)
        n = len(batch['state'])
        # 末块补齐，仅有效样本贡献 loss 和 critic。
        totals = torch.zeros(3, device=batch['state'].device)
        loss_align = totals.new_zeros(())
        valid_fraction = totals.new_zeros(())
        critic_inputs, critic_targets = [], []
        frozen = (model, self.critics, *self.branch_modules[0]) if branch else (model, self.critics)
        with frozen_parameters(*frozen):
            ids = torch.arange(n, device=batch['state'].device)
            for begin in range(0, len(ids), self.microbatch):
                selected = ids[begin:begin+self.microbatch]
                count = len(selected)
                if count < self.microbatch:
                    selected = torch.cat((selected, selected[:1].expand(self.microbatch-count)))
                chunk = {name: tensor[selected] for name, tensor in batch.items()}
                obs, rewards, dones = self.rollout.imagine(chunk, branch)
                V_last = critic(obs[-1]).squeeze(-1).clamp(max=self.value_max[branch])
                objective = imagined_objective(rewards, dones, V_last, self.gamma)
                loss = -objective[:count].sum()/n
                loss.backward()
                with torch.no_grad():
                    # 编译边界始终保持microbatch尺寸，取回报后再去掉补齐样本。
                    obs_detached = obs.detach()
                    values = critic(obs_detached).squeeze(-1)
                    targets = lambda_value_targets(rewards, dones,
                        values, self.gamma, self.lam).clamp(max=self.value_max[branch])
                    critic_inputs.append(obs_detached[:-1, :count].flatten(0, 1))
                    critic_targets.append(targets[:, :count].flatten())
                    totals += torch.stack((loss.detach(), rewards[:, :count].mean()*count/n,
                                          dones[:, :count].mean()*count/n))
            # 真实潜变量对齐与想象梯度合并；共享控制器只由参考分支更新。
            if branch and alignment_batch is not None:
                valid = alignment_batch['reference_valid']
                n_valid = valid.sum()
                valid_fraction = n_valid/len(valid)
                # 全无有效参考时不构造 CNN 梯度，已有 Adam/Muon 动量也不能移动视觉权重。
                if use_alignment:
                    ids_align = torch.arange(len(valid), device=valid.device)
                    for begin in range(0, len(ids_align), self.microbatch):
                        selected = ids_align[begin:begin+self.microbatch]
                        count = len(selected)
                        if count < self.microbatch:
                            selected = torch.cat((selected, selected[:1].expand(self.microbatch-count)))
                        chunk = {name: tensor[selected] for name, tensor in alignment_batch.items()}
                        loss_align_chunk = latent_alignment_loss(actor, chunk)[:count].sum()/n_valid
                        (self.alignment_weight*loss_align_chunk).backward()
                        loss_align += loss_align_chunk.detach()
                    totals[0] += self.alignment_weight*loss_align
        grad = nn.utils.clip_grad_norm_(params, 1.)
        nn.utils.clip_grad_value_(params, .1)
        torch._assert_async(torch.isfinite(totals).all() & torch.isfinite(grad),
                            'Non-finite dual-interface policy update')
        for optimizer in optimizers:
            optimizer.step()
        # Critic只拟合对应分支；bootstrap上限依据该分支自己的最大单步奖励。
        obs_v, target = torch.cat(critic_inputs), torch.cat(critic_targets)
        losses = []
        for _ in range(self.critic_epochs):
            for ids in torch.randperm(len(target), device=target.device).chunk(self.critic_minibatches):
                loss = critic_loss(critic, obs_v[ids], target[ids])
                for optimizer in self.critic_optimizers[branch]:
                    optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_v = nn.utils.clip_grad_norm_(critic.parameters(), 1.)
                torch._assert_async(torch.isfinite(loss) & torch.isfinite(grad_v), 'Non-finite branch critic')
                for optimizer in self.critic_optimizers[branch]:
                    optimizer.step()
                losses.append(loss.detach())
        label = 'command' if branch else 'reference'
        metrics = {f'{label}_actor_loss': totals[0].detach(), f'{label}_critic_loss': torch.stack(losses).mean().detach(),
                f'{label}_imagined_reward': totals[1].detach(), f'{label}_termination_probability': totals[2].detach(),
                f'{label}_actor_grad_norm': grad.detach()}
        if branch:
            metrics.update(command_latent_alignment_loss=loss_align.detach(), reference_valid_fraction=valid_fraction.detach())
        return metrics
