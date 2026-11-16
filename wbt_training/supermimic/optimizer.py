"""MLP 中间层矩阵用 Muon，其余参数用 Adam。"""
import math

import torch
from torch import nn


class Muon(torch.optim.Optimizer):
    """PyTorch 2.10 的二维矩阵更新；供尚无 Muon 的 PyTorch 2.7 使用。"""

    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95,
                 nesterov=True, ns_coefficients=(3.4445, -4.7750, 2.0315),
                 eps=1e-7, ns_steps=5, adjust_lr_fn=None):
        super().__init__(params, dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum,
            nesterov=nesterov, ns_coefficients=ns_coefficients,
            eps=eps, ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn,
        ))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            a, b, c = group["ns_coefficients"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(
                        p.grad, memory_format=torch.preserve_format
                    )

                # 动量先做 EMA，再取 Nesterov 方向。
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - momentum)
                u = p.grad.lerp(buf, momentum) if group["nesterov"] else buf

                # BF16 Newton–Schulz：转置长矩阵，缩小 Gram 矩阵。
                u = u.bfloat16()
                if p.shape[0] > p.shape[1]:
                    u = u.T
                u.div_(u.norm().clamp(min=group["eps"]))
                for _ in range(group["ns_steps"]):
                    gram = u @ u.T
                    update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
                    u = torch.addmm(u, update, u, beta=a)
                if p.shape[0] > p.shape[1]:
                    u = u.T

                # match_rms_adamw 与 Adam 共用基础 LR，衰减仍用基础 LR。
                if group["adjust_lr_fn"] == "match_rms_adamw":
                    scale = 0.2 * math.sqrt(max(p.shape))
                else:
                    scale = math.sqrt(max(1, p.shape[0] / p.shape[1]))
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(u, alpha=-lr * scale)
        return loss


def mlp_optimizers(modules, lr, betas=(0.9, 0.999), device="cpu"):
    hidden = [
        linear.weight
        for module in modules
        for seq in module.modules()
        if isinstance(seq, nn.Sequential)
        for linear in [layer for layer in seq if isinstance(layer, nn.Linear)][1:-1]
    ]
    hidden_ids = {id(p) for p in hidden}
    rest = [p for module in modules for p in module.parameters() if id(p) not in hidden_ids]
    adam = torch.optim.Adam(
        rest, lr=torch.tensor(lr, device=device), betas=betas, fused=True,
        capturable=torch.device(device).type == "cuda",
    )
    if not hidden:
        return [adam]
    return [adam, Muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw")]
