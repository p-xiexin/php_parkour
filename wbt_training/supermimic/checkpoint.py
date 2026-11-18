"""训练状态读写、随机数恢复与模型格式导出。"""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import numpy as np
import torch

from .world_model import WorldModel


TRAINING_FORMAT = "php-supermimic-training-v8"
WORLD_FORMAT = "php-supermimic-world-v8"


def world_model_config(model):
    """Serialize the model's physical and network construction parameters."""
    return {
        "terrain_dim": model.terrain_dim,
        "heightmap_shape": list(model.heightmap_shape),
        "hidden": list(model.hidden), "dt": model.dt,
        "decimation": model.decimation,
    }


def load_world_model(payload, model=None):
    """按 checkpoint 恢复模型；结构不匹配由 strict 加载报错。"""
    config = payload["model_config"]
    state = payload["world_model"]
    if model is None:
        model = WorldModel(**config)
    model.load_state_dict(state, strict=True)
    # 非张量计算参数也以 checkpoint 为准；保留原对象及优化器参数引用。
    model.dt = float(config["dt"])
    model.decimation = int(config["decimation"])
    return model


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_training(path, state):
    """保存模型及轻量续训状态，不归档回放。"""
    atomic_save(state, path)


def export_world_model(path, model, counters):
    atomic_save({"format": WORLD_FORMAT, "world_model": model.state_dict(),
        "model_config": world_model_config(model),
        "counters": dict(counters)}, path)


def initialize_world_model(path, model):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["format"] != WORLD_FORMAT:
        raise ValueError("World-model transfer requires the heightmap/CNN architecture")
    load_world_model(payload, model)
    return payload["counters"]["iteration"], payload["counters"]["teacher"]


def load_training(path):
    # 在 CPU 读取；各优化器按参数设备恢复动量及 step。
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["format"] != TRAINING_FORMAT:
        raise ValueError("Not a complete SuperMimic training checkpoint")
    # TODO: 当前完整快照迁移后移除此分支；新 checkpoint 不再包含回放。
    if "replay_snapshot" in state:
        replay_path = Path(state.pop("replay_snapshot"))
        if not replay_path.is_absolute():
            replay_path = Path(path).parent/replay_path
        state["replay"] = torch.load(replay_path, map_location="cpu", weights_only=False)
    return state


def teacher_checkpoint(path, *, actor, critic,
                       value_scale, config, iteration, infos):
    # The training critic predicts normalized values. Bake its return scale
    # into a COPY of the last linear layer for standard PPO evaluation readers.
    critic = copy.deepcopy(critic)
    last = [m for m in critic.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.mul_(value_scale["std"])
        last.bias.mul_(value_scale["std"]).add_(value_scale["mean"])
    payload = {"actor_model_state_dict": actor.state_dict(),
        "critic_model_state_dict": critic.state_dict(),
        "actor_obs_normalizer_state_dict": None, "critic_obs_normalizer_state_dict": None,
        "iter": iteration, "iteration": iteration, "infos": infos,
        "experiment_config": config.to_serializable_dict(),
        "training_method": "PHP SuperMimic; no PPO surrogate updates"}
    atomic_save(payload, path)
