"""CUDA Graph 接入前的双分支更新；数值对照基准。"""
import torch
from torch import nn
from wbt_training.supermimic.policy.loss import latent_alignment_loss, critic_loss

from wbt_training.supermimic.training.learner import frozen_parameters
from wbt_training.supermimic.policy.loss import imagined_objective, lambda_value_targets


def update(self, batches, alignment_batch=None):
    metrics = {}
    for branch, batch in enumerate(batches):
        metrics.update(update_branch(self, batch, branch, alignment_batch if branch else None))
    metrics['actor_loss'] = (metrics['reference_actor_loss']+metrics['command_actor_loss'])/2
    metrics['critic_loss'] = (metrics['reference_critic_loss']+metrics['command_critic_loss'])/2
    metrics['imagined_reward_mean'] = metrics['reference_imagined_reward']
    metrics['imagined_termination_mean'] = metrics['reference_termination_probability']
    return metrics


def update_branch(self, batch, branch, alignment_batch=None):
    actor, model = self.rollout.actor, self.rollout.model
    critic = self.critics[branch]
    optimizers = self.actor_optimizers[branch]
    params = list([p for module in actor.training_modules(1) for p in module.parameters()] if branch else [p for module in actor.training_modules(0) for p in module.parameters()])
    actor.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    self.critics.zero_grad(set_to_none=True)
    n = len(batch['state'])
    # 末块补齐，仅有效样本贡献 loss 和 critic。
    totals = torch.zeros(3, device=batch['state'].device)
    loss_align = totals.new_zeros(())
    valid_fraction = totals.new_zeros(())
    critic_inputs, critic_targets = [], []
    frozen = (model, self.critics, actor.decoder, actor.reference_encoder) if branch else (model, self.critics)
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
        # 真实状态的动作一致性与想象梯度合并后只更新一次；控制器冻结权重但保留输入梯度。
        if branch and alignment_batch is not None:
            valid = alignment_batch['reference_valid']
            n_valid = valid.sum()
            valid_fraction = n_valid/len(valid)
            # 全无有效参考时不构造 CNN 梯度，已有 Adam/Muon 动量也不能移动视觉权重。
            if self.alignment_weight and n_valid > 0:
                ids_align = torch.arange(len(valid), device=valid.device)
                for begin in range(0, len(ids_align), self.microbatch):
                    selected = ids_align[begin:begin+self.microbatch]
                    count = len(selected)
                    if count < self.microbatch:
                        selected = torch.cat((selected, selected[:1].expand(self.microbatch-count)))
                    chunk = {name: tensor[selected] for name, tensor in alignment_batch.items()}
                    loss_align_chunk = latent_alignment_loss(self.actor, chunk)[:count].sum()/n_valid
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
            loss = critic_loss(self.critics[branch], obs_v[ids], target[ids])
            for optimizer in self.critic_optimizers[branch]:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_v = nn.utils.clip_grad_norm_(critic.parameters(), 1.)
            torch._assert_async(torch.isfinite(loss) & torch.isfinite(grad_v), 'Non-finite branch critic')
            for optimizer in self.critic_optimizers[branch]:
                optimizer.step()
            losses.append(loss.detach())
    label = 'command' if branch else 'reference'
    metrics = {f'{label}_actor_loss': float(totals[0]), f'{label}_critic_loss': float(torch.stack(losses).mean()),
            f'{label}_imagined_reward': float(totals[1]), f'{label}_termination_probability': float(totals[2]),
            f'{label}_actor_grad_norm': float(grad)}
    if branch:
        metrics.update(command_latent_alignment_loss=float(loss_align), reference_valid_fraction=float(valid_fraction))
    return metrics
