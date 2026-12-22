"""Persist learning state. Restart simulation and refill real replay on resume."""

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from wbt_training.utils.registry import entries


@dataclass
class Progress:
    iteration: int = 0  # Fully completed iterations.
    num_samples: int = 0
    world_updates: int = 0
    policy_updates: int = 0
    collection_remainder: float = 0.


def rng_state():
    # Store NumPy's MT19937 array as plain integers for weights_only loading.
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (name, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def _save(path: Path, payload):
    # Keep the last complete file if a write fails, including a full disk.
    temp = path.with_suffix(".pt.tmp")
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_checkpoint(cfg, algo, sampler, progress: Progress, *, actor_ema):
    output = Path(cfg.output)
    config = OmegaConf.to_container(cfg, resolve=True)
    policy = actor_ema.state_dict()
    _save(output / "last.pt", {
        "model": algo.model.state_dict(), "actor_ema": policy, "progress": asdict(progress), "config": config,
        "optimizers": {name: [opt.state_dict() for opt in group] for name, group in algo.optimizers.items()},
        "sampler": sampler.state_dict(), "rng": rng_state(),
    })
    _save(output / "teacher.pt", {
        "policy": policy, "iteration": progress.iteration, "config": config,
    })


def load_checkpoint(cfg, algo, sampler, *, actor_ema) -> Progress:
    """Resume learning, initialize from live weights, or start with the freshly constructed modules."""
    train = cfg.train
    if train.resume and train.init_from:
        raise ValueError("Choose either train.resume or train.init_from")
    if not (train.resume or train.init_from):
        return Progress()
    state = torch.load(train.resume or train.init_from, map_location="cpu", weights_only=True)
    if train.init_from:
        weights = algo.model.state_dict()
        for key in weights:
            if not key.startswith("critic."):
                weights[key] = state["model"][key]
        algo.model.load_state_dict(weights)
        actor_ema.load_state_dict(algo.model.actor.state_dict())
        return Progress()

    # A reordered registry can keep exactly the same number of bins while changing every bin's meaning.
    saved_cfg = OmegaConf.create(state["config"])
    if (entries(saved_cfg.holosoma.registry, "registry") != entries(cfg.holosoma.registry, "registry")
            or saved_cfg.holosoma.num_variants != cfg.holosoma.num_variants
            or saved_cfg.train.reset_sampling.bin_seconds != train.reset_sampling.bin_seconds):
        raise ValueError("Resume requires the same registry order, num_variants and bin_seconds. "
                         "Use train.init_from to start with a different motion timeline.")

    algo.model.load_state_dict(state["model"])
    actor_ema.load_state_dict(state["actor_ema"])
    for name, group in algo.optimizers.items():
        for opt, saved in zip(group, state["optimizers"][name], strict=True):
            # Keep configured fixed rates and the shared Actor tensor. The next policy step schedules it.
            groups = opt.param_groups
            opt.load_state_dict(saved)
            for live, restored in zip(groups, opt.param_groups, strict=True):
                if torch.is_tensor(live["lr"]):
                    live["lr"].fill_(restored["lr"])
                restored["lr"] = live["lr"]
    sampler.load_state_dict(state["sampler"])
    restore_rng(state["rng"])
    return Progress(**state["progress"])
