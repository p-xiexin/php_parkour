"""Persist learning state. Restart simulation and refill real replay on resume."""

import os
import random
import warnings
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


def atomic_save(path: Path, payload):
    # Keep the last complete file if a write fails, including a full disk.
    temp = path.with_suffix(".pt.tmp")
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_snapshot(cfg, model, step: int):
    """Save the live networks for evaluation at the step shown in the training log."""
    folder = Path(cfg.output) / "snapshots" / str(step)
    folder.mkdir(parents=True, exist_ok=True)
    atomic_save(folder / "model.pt", {
        "model": model.state_dict(), "iteration": step, "config": OmegaConf.to_container(cfg, resolve=True),
    })


def save_checkpoint(cfg, algo, sampler, progress: Progress, *, actor_ema=None):
    output = Path(cfg.output)
    config = OmegaConf.to_container(cfg, resolve=True)
    state = {
        "model": algo.model.state_dict(), "progress": asdict(progress), "config": config,
        "optimizers": {name: [opt.state_dict() for opt in group] for name, group in algo.optimizers.items()},
        "sampler": sampler.state_dict(), "rng": rng_state(),
    }
    if actor_ema is not None:
        state["actor_ema"] = actor_ema.state_dict()
    atomic_save(output / "last.pt", state)
    if actor_ema is not None:
        atomic_save(output / "teacher.pt", {
            "policy": state["actor_ema"], "iteration": progress.iteration, "config": config,
        })


def prepare_resume(cfg):
    """Recover the exact scene timeline before constructing the simulator."""
    train = cfg.train
    path = Path(train.resume).expanduser().resolve()
    # Map tensor storage without reading the model or optimizer weights at this stage.
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    # A reordered registry can keep exactly the same number of bins while changing every bin's meaning.
    saved_cfg = OmegaConf.create(state["config"])
    if (entries(saved_cfg.holosoma.registry, "registry") != entries(cfg.holosoma.registry, "registry")
            or saved_cfg.holosoma.num_variants != cfg.holosoma.num_variants
            or saved_cfg.train.reset_sampling.bin_seconds != train.reset_sampling.bin_seconds):
        raise ValueError("Resume requires the same registry order, num_variants and bin_seconds. "
                         "Use train.init_from to start with a different motion timeline.")

    train.resume = str(path)
    OmegaConf.update(train, "resume_iteration", state["progress"]["iteration"], force_add=True)
    cfg.holosoma.split = saved_cfg.holosoma.get("split")
    if cfg.holosoma.split is None:
        warnings.warn("No saved motion split. Using the current registry order for resume.", stacklevel=2)


def load_checkpoint(cfg, algo, sampler, *, actor_ema=None) -> Progress:
    """Restore the complete training state after the simulation and optimizers are ready."""
    if not cfg.train.resume:
        return Progress()
    state = torch.load(cfg.train.resume, map_location="cpu", weights_only=True)
    algo.model.load_state_dict(state["model"])
    if actor_ema is not None:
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
