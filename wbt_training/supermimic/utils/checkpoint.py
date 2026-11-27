"""当前训练状态与部署包的原子读写。"""
import os
from pathlib import Path

import torch


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_training(path, state):
    """保存模型及轻量续训状态，不归档回放。"""
    atomic_save(state, path)


def load_training(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def command_checkpoint(path, policy, config, depth_config, iteration):
    """独立指令部署包；不携带参考动作、地形或世界模型。"""
    atomic_save({"format": "php-supermimic-command-v1", "policy_config": policy.config,
        "policy": policy.state_dict(), "experiment_config": config.to_serializable_dict(),
        "depth_config": dict(depth_config), "iteration": iteration}, path)
