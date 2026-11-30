"""Persist training scalars locally and optionally upload dashboard metrics."""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from wbt_training.supermimic.utils.metric_names import _GPU_SCALARS, _SCALARS
from wbt_training.supermimic.utils.rng import restore_rng, rng_state

_DASHBOARD_PREFIXES = (
    "Train/", "Episode/", "Env/", "Perf/", "WorldModel/root_", "WorldModel/joint_",
    "WorldModel/reference_", "Loss/reference_actor_", "Loss/reference_critic_",
)
_DASHBOARD_KEYS = tuple(alias for name, alias in _SCALARS.items()
                        if name == "WorldModel/loss" or name.startswith(_DASHBOARD_PREFIXES)) + _GPU_SCALARS
_PPO_ALIASES = tuple(name for name in _SCALARS
                     if name.startswith(("Episode/", "Env/", "Perf/")) or name == "Train/mean_episode_length")


class MetricLogger:
    """Accept scalars from Holosoma's writer interface and flush one row."""

    def __init__(self, path: str | Path,
                 remote_sink: Callable[[Mapping[str, Any]], None] | None = None) -> None:
        self.path, self.remote_sink = Path(path), remote_sink
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.scalars = {}

    def add_scalar(self, tag: str, scalar_value: Any, global_step: int) -> None:
        self.scalars[tag] = scalar_value

    @contextmanager
    def wandb_upload(self, cfg):
        run = _remote_call("W&B initialization", _start_wandb, self.path.parent, cfg.project) if cfg.enabled else None
        if run is None:
            yield
            return

        _remote_call("W&B metric definitions", _define_metrics, run)
        previous_sink = self.remote_sink
        self.remote_sink = lambda record: self._upload(run, record)
        try:
            yield
        finally:
            self.remote_sink = previous_sink
            _remote_call("W&B finish", run.finish)

    def _upload(self, run, record: dict) -> None:
        row = {k: record[k] for k in ("iteration", "environment_steps", *_DASHBOARD_KEYS, *_PPO_ALIASES) if k in record}
        if "phase" in record:
            run.summary.update({"training_iteration": record["next_iteration"], "training_phase": record["phase"]})
        run.log(row, step=row["iteration"], commit=True)

    def log(self, values: Mapping[str, Any]) -> None:
        record = {name: _plain(value) for name, value in (self.scalars | values).items()}
        self.scalars.clear()
        # PPO 使用 Holosoma 原名，旧 SuperMimic 面板使用同一标量的别名。
        record.update({_SCALARS[key]: record[key] for key in _PPO_ALIASES
                       if key != "Train/mean_episode_length" and key in record})
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        if self.remote_sink is not None:
            _remote_call("Remote metric logging", self.remote_sink, record)


def _start_wandb(output: Path, project: str):
    import wandb

    return wandb.init(
        project=project, name=output.name, dir=str(output), mode="online", job_type="train", reinit="create_new",
        settings=wandb.Settings(disable_git=True, disable_code=True, console="off",
                                x_disable_stats=True, x_disable_meta=True),
    )


def _define_metrics(run) -> None:
    run.define_metric("*", hidden=True, summary="none", overwrite=True)
    for name in ("iteration", "environment_steps"):
        run.define_metric(name, hidden=True, summary="none", overwrite=True)
    for name in (*_DASHBOARD_KEYS, *_PPO_ALIASES):
        run.define_metric(name, step_metric="iteration", summary="copy",
                          hidden=name in _PPO_ALIASES, overwrite=True)


def _remote_call(operation: str, call: Callable, *args) -> Any:
    # W&B 的初始化、写入和收尾都独立于训练随机流。
    random_state = rng_state()
    try:
        return call(*args)
    except Exception:
        logging.getLogger(__name__).exception("%s failed. Local training continues.", operation)
    finally:
        restore_rng(random_state)


def _plain(value: Any) -> Any:
    if hasattr(value, "detach") and getattr(value, "numel", lambda: 0)() == 1:
        return float(value.detach().cpu())
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value
