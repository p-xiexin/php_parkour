"""Analytic imagined policy/value updates with frozen dynamics."""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


# 梯度边界与回报公式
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


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def imagined_objective(rewards, soft_dones, terminal_value, gamma):
    """Reference discounted reward + surviving H-step value, [H,batch]."""
    # 累乘存活概率；显式递推保留零点梯度，避免 cumprod 反向时的同步。
    surv = torch.ones_like(terminal_value)
    J_pi = torch.zeros_like(terminal_value)
    for t in range(len(rewards)):
        J_pi = J_pi+gamma**t*surv*rewards[t]
        surv = surv*(1-soft_dones[t])
    return J_pi+gamma**len(rewards)*surv*terminal_value


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
@torch.no_grad()
def lambda_value_targets(rewards, soft_dones, values, gamma, lam):
    """Detached imagined-trajectory lambda targets, exactly H+1 values.

    Input dones must distinguish failure from horizon/timeout/clip truncation:
    failing transitions suppress bootstrap; valid truncated horizons keep it.
    Callers must never substitute the real env's OR-ed reset flag here.
    """
    if values.shape[0] != rewards.shape[0]+1 or rewards.shape != soft_dones.shape:
        raise ValueError("Expected H rewards/dones and H+1 values")
    G = values[-1]
    G_seq = []
    for t in range(len(rewards)-1, -1, -1):
        G = rewards[t]+gamma*(1-soft_dones[t])*((1-lam)*values[t+1]+lam*G)
        G_seq.append(G)
    return torch.stack(G_seq[::-1])


class ImaginedLearner:
    def __init__(self, rollout, critic, actor_optimizers, critic_optimizers, *, gamma, lam,
                 critic_epochs, critic_minibatches, value_ema, normalize_values):
        self.rollout, self.critic = rollout, critic
        self.actor_optimizers, self.critic_optimizers = actor_optimizers, critic_optimizers
        self.gamma, self.lam = gamma, lam
        self.critic_epochs, self.critic_minibatches = critic_epochs, critic_minibatches
        self.value_ema, self.normalize_values = value_ema, normalize_values
        # 正奖励的解析回报上界；只限制价值高估，不裁剪负奖励。
        self.value_max = rollout.task.max_step_reward / (1 - gamma)

        # 回报尺度：未启用归一化时保持均值 0、标准差 1。
        device = next(critic.parameters()).device
        self.value_mean = torch.tensor(0., device=device)
        self.value_std = torch.tensor(1., device=device)
        self.value_initialized = torch.tensor(False, device=device)

    def state_dict(self):
        """模型与优化器由 Trainer 保存；这里仅管理价值归一化状态。"""
        return {"mean": self.value_mean, "std": self.value_std, "initialized": self.value_initialized}

    def load_state_dict(self, state):
        self.value_mean.copy_(state["mean"])
        self.value_std.copy_(state["std"])
        self.value_initialized.copy_(state["initialized"])

    # 训练主线：想象轨迹 → BPTT 更新策略 → 拟合价值函数。
    def update(self, batch):
        self.rollout.model.zero_grad(set_to_none=True)
        self.critic.zero_grad(set_to_none=True)
        # 冻结模型和 critic 的参数，但保留它们对状态、动作的梯度。
        with frozen_parameters(self.rollout.model, self.critic):
            trajectory = self.rollout.imagine(batch)
            loss_pi, grad_l2_pi = self.update_actor(trajectory)
        self.update_critic(trajectory)

        # 日志统计集中在这里，不参与梯度计算。
        with torch.no_grad():
            return {"actor_loss": float(loss_pi), "actor_grad_norm": float(grad_l2_pi),
                    **{name: float(value) for name, value in self.critic_metrics.items()}}

    def update_actor(self, trajectory):
        """BPTT through rewards and terminal value; dynamics/critic stay frozen."""
        obs_v_seq, r_seq, prob_done_seq = trajectory
        r_seq, prob_done_seq = torch.stack(r_seq), torch.stack(prob_done_seq)

        # 最大化折扣奖励与末端价值，再沿整段轨迹反传。
        V_last = self.value(obs_v_seq[-1]).clamp(max=self.value_max)
        loss_pi = -imagined_objective(r_seq, prob_done_seq, V_last, self.gamma).mean()
        for optimizer in self.actor_optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss_pi.backward()
        grad_l2_pi = nn.utils.clip_grad_norm_(self.rollout.actor.parameters(), 1.)
        nn.utils.clip_grad_value_(self.rollout.actor.parameters(), .1)
        torch._assert_async(torch.isfinite(loss_pi) & torch.isfinite(grad_l2_pi), "Non-finite imagined actor gradient")
        for optimizer in self.actor_optimizers:
            optimizer.step()
        return loss_pi.detach(), grad_l2_pi

    def update_critic(self, trajectory):
        """Fit the critic to detached lambda returns from the same trajectory."""
        obs_v_seq, r_seq, prob_done_seq = trajectory
        r_seq, prob_done_seq = torch.stack(r_seq), torch.stack(prob_done_seq)

        # 价值目标不反传到策略或世界模型。
        obs_v = torch.stack(obs_v_seq).detach()
        with torch.no_grad():
            V = self.value(obs_v.flatten(0, 1)).view(obs_v.shape[:2])
            V_tgt = lambda_value_targets(r_seq, prob_done_seq, V, self.gamma, self.lam).clamp(max=self.value_max)
            # 所有时间步等权；统计使用价值上限之后、归一化之前的回报。
            var_tgt = V_tgt.flatten().var(unbiased=False)
            self.critic_metrics = {
                "imagined_reward_mean": r_seq.mean(),
                "imagined_termination_mean": prob_done_seq.mean(),
                "imagined_value_mean": V.mean(),
                "critic_target_mean": V_tgt.mean(),
                "critic_explained_variance": torch.where(
                    var_tgt > 0,
                    1 - (V_tgt - V[:-1]).flatten().var(unbiased=False) / var_tgt,
                    torch.full_like(var_tgt, float("nan")),
                ),
            }

            # 可选：更新回报统计，将目标变换到 critic 的输出尺度。
            if self.normalize_values:
                mu_v, sigma_v = V_tgt.mean(), V_tgt.std().clamp_min(1e-2)
                if not self.value_initialized:
                    self.value_mean.copy_(mu_v)
                    self.value_std.copy_(sigma_v)
                    self.value_initialized.fill_(True)
                else:
                    self.value_mean.lerp_(mu_v, self.value_ema)
                    self.value_std.copy_(((1-self.value_ema)*self.value_std.square()
                        +self.value_ema*sigma_v.square()).sqrt().clamp_min(1e-2))
                V_tgt_norm = ((V_tgt-self.value_mean)/self.value_std).clamp(-20, 20)
                V_tgt = V_tgt_norm
            V_tgt = V_tgt.flatten()

        # 末端观测只用于 bootstrap，其余观测用于多轮小批量拟合。
        obs_v = obs_v[:-1].flatten(0, 1)
        loss_v_seq, grad_l2_v_seq = [], []
        batches = [ids for _ in range(self.critic_epochs)
            for ids in torch.randperm(len(obs_v), device=obs_v.device).chunk(self.critic_minibatches)]
        for ids in batches:
            loss_v = self.critic_loss(obs_v[ids], V_tgt[ids])
            for optimizer in self.critic_optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss_v.backward()
            grad_l2_v = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.)
            torch._assert_async(torch.isfinite(grad_l2_v) & torch.isfinite(loss_v),
                "Non-finite imagined critic gradient")
            for optimizer in self.critic_optimizers:
                optimizer.step()
            loss_v_seq.append(loss_v.detach())
            grad_l2_v_seq.append(grad_l2_v.detach())
        grad_l2_v = torch.stack(grad_l2_v_seq)
        self.critic_metrics.update(
            critic_loss=torch.stack(loss_v_seq).mean(),
            critic_grad_norm=grad_l2_v.mean(),
            critic_grad_norm_max=grad_l2_v.max(),
        )
        return loss_v.detach()

    # 价值计算：策略目标使用真实回报尺度，critic 拟合使用目标尺度。
    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def value(self, obs):
        """Critic prediction in reward units, including return-scale restoration."""
        V_norm = self.critic.evaluate({"critic_obs": obs}).squeeze(-1)
        return V_norm*self.value_std+self.value_mean

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def critic_loss(self, obs, targets):
        V_norm = self.critic.evaluate({"critic_obs": obs}).squeeze(-1)
        return (V_norm-targets).square().mean()

