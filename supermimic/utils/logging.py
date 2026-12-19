"""Write the same scalar record to JSONL and SwanLab at each completed iteration."""

import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .checkpoint import restore_rng, rng_state


def _swanlab_call(call, *args, **kwargs):
    # Backend initialization, upload and shutdown must not advance training RNGs.
    state = rng_state()
    try:
        return call(*args, **kwargs)
    except Exception:
        logging.exception("SwanLab operation failed, continuing with local JSONL")
    finally:
        restore_rng(state)


def _start_run(cfg):
    import swanlab

    # Never block a training job on an interactive login prompt.
    online = cfg.log.online
    if online and not (os.getenv("SWANLAB_API_KEY") or swanlab.package.has_api_key()):
        logging.warning("SwanLab is not logged in. Recording locally only.")
        online = False
    return swanlab.init(
        project=cfg.log.project, experiment_name=cfg.run_name, logdir=str(Path(cfg.output) / "swanlog"),
        mode="cloud" if online else "local",
        config=OmegaConf.to_container(cfg, resolve=True),
        settings=swanlab.Settings(metadata_collect=False, requirements_collect=False,
                                  hardware_monitor=False, log_proxy_type="none"),
    )


@contextmanager
def metric_writer(cfg):
    """Keep upload optional and isolate I/O failures from the checkpoint schedule."""
    path = Path(cfg.output) / "metrics.jsonl"
    run = _swanlab_call(_start_run, cfg)

    def write(iteration, metrics):
        # Transfer the already reduced device scalars in one copy.
        row = {"iteration": iteration}
        tensors = {k: v for k, v in metrics.items() if torch.is_tensor(v)}
        if tensors:
            values = torch.stack([v.detach().reshape(()) for v in tensors.values()]).cpu().tolist()
            row.update(zip(tensors, values, strict=True))
        row.update({k: v for k, v in metrics.items() if k not in tensors})
        try:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"[{iteration}/{cfg.train.iterations}] {row['Perf/iteration_time']:.3f} s  "
                  f"{row['Perf/total_fps']:.0f} steps/s  WM {row.get('Loss/Dynamics', '-')}  "
                  f"Actor {row.get('Loss/Actor', '-')}", flush=True)
        except (OSError, ValueError):
            logging.exception("Failed to write training metrics")
        if run is not None:
            _swanlab_call(run.log, row, step=iteration)

    try:
        yield write
    finally:
        if run is not None:
            _swanlab_call(run.finish)
