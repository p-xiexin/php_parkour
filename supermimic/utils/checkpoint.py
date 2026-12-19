"""Persist learning state. Restart simulation and refill real replay on resume."""

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf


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


def save_checkpoint(cfg, algo, sampler, progress: Progress):
    output = Path(cfg.output)
    config = OmegaConf.to_container(cfg, resolve=True)
    _save(output / "last.pt", {
        "model": algo.model.state_dict(), "progress": asdict(progress), "config": config,
        "optimizers": {name: [opt.state_dict() for opt in group] for name, group in algo.optimizers.items()},
        "sampler": sampler.state_dict(), "rng": rng_state(),
    })
    _save(output / "teacher.pt", {
        "policy": algo.model.actor.state_dict(), "iteration": progress.iteration, "config": config,
    })


def load_checkpoint(path, algo, sampler, *, init_only=False) -> Progress:
    """Restore before reset_all. Initialization reuses the actor, dynamics and their normalizers only."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if init_only:
        weights = algo.model.state_dict()
        for key in weights:
            if not key.startswith("critic."):
                weights[key] = state["model"][key]
        algo.model.load_state_dict(weights)
        return Progress()

    algo.model.load_state_dict(state["model"])
    for name, group in algo.optimizers.items():
        for opt, saved in zip(group, state["optimizers"][name], strict=True):
            opt.load_state_dict(saved)
    sampler.load_state_dict(state["sampler"])
    restore_rng(state["rng"])
    return Progress(**state["progress"])
