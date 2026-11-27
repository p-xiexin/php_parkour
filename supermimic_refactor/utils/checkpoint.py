"""Atomic training-state persistence."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    state = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(state, dict):
        raise TypeError("training checkpoint must contain a dictionary")
    return state


def save_command_policy(path: str | Path, policy: torch.nn.Module, *, iteration: int,
                        metadata: dict[str, Any] | None = None) -> None:
    save_checkpoint(path, {
        "format": "php-supermimic-command-v2", "iteration": int(iteration),
        "policy": policy.state_dict(), "metadata": {} if metadata is None else metadata,
    })
