"""想象回报、λ 价值目标与真实状态潜变量对齐。"""
import torch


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


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def latent_alignment_loss(actor, batch):
    valid = batch['reference_valid'].bool()
    with torch.no_grad():
        goal = torch.where(valid[:, None], batch['goal'], 0.)
        z_ref = actor.reference_latent(goal)
    z_depth = actor.encode_depth(batch['depth'].float())
    z_cmd = actor.command_latent(batch['history'], batch['command'], z_depth)
    e_z = torch.where(valid[:, None], z_cmd-z_ref, 0.)
    return e_z.square().mean(-1)


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def critic_loss(critic, observations, targets):
    return (critic(observations).squeeze(-1)-targets).square().mean()
