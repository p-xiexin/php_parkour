"""PHP LoggingHelper 的 W&B 输出与 SuperMimic 指标。"""

import json
import logging
import time
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path

import pynvml
import torch
import wandb
from omegaconf import OmegaConf

# PHP owns all episode aggregation. Here only select groups and label units.
_SCALARS = {
    "Train/mean_reward": "Train/mean_reward",
    "Train/mean_episode_length": "Train/mean_episode_length_seconds",
    **{f"Episode/rew_{name}": f"Reward/rew_{name}" for name in (
        "motion_relative_body_position_error_exp", "motion_relative_body_orientation_error_exp",
        "motion_global_body_lin_vel", "motion_global_body_ang_vel",
        "motion_global_ref_position_error_exp", "motion_global_ref_orientation_error_exp",
        "action_rate_l2", "limits_dof_pos",
    )},
    **{f"Env/motion/error_{name}": f"Tracking/error_{name}_{unit}" for name, unit in (
        ("ref_pos", "m"), ("ref_rot", "rad"), ("ref_lin_vel", "m_per_s"), ("ref_ang_vel", "rad_per_s"),
        ("body_pos", "m"), ("body_rot", "rad"), ("body_lin_vel", "m_per_s"), ("body_ang_vel", "rad_per_s"),
        ("joint_pos", "rad"), ("joint_vel", "rad_per_s"),
    )},
    "Loss/actor_loss": "Loss/actor_loss",
    "Loss/critic_loss": "Loss/critic_loss",
    **{f"WorldModel/{name}": f"WorldModel/{name}" for name in (
        "loss", "analytic_termination_probability", "imagined_trajectory_reward_mean",
        "root_position_rmse_m", "root_orientation_rmse_rad", "joint_position_rmse_rad",
        "root_linear_velocity_rmse_m_per_s", "root_angular_velocity_rmse_rad_per_s",
        "joint_velocity_rmse_rad_per_s",
    )},
    "Perf/total_fps": "Runtime/total_fps",
    "Perf/collection_time": "Runtime/collection_time_seconds",
    "Perf/learning_time": "Runtime/learning_time_seconds",
}
_GPU_SCALARS = ("Runtime/gpu_utilization_percent", "Runtime/gpu_memory_used_gib")


class MetricLogger:
    """Writer consumed directly by PHP LoggingHelper; one W&B batch per iteration."""

    def __init__(self, path, *, teacher, control_dt, run=None, gpu_device=None, resume=False):
        self.file = Path(path).open("a" if resume else "w")
        self.run, self.teacher, self.control_dt = run, teacher, control_dt
        self.scalars = {}
        self.gpu_handle = None
        self.nvml_initialized = False
        self.next_gpu_sample = 0.
        if gpu_device is not None and torch.device(gpu_device).type == "cuda":
            # CUDA resolves visible-device ordering; NVML addresses the same UUID.
            uuid = str(torch.cuda.get_device_properties(gpu_device).uuid)
            try:
                pynvml.nvmlInit()
                self.nvml_initialized = True
                self.gpu_handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid)
            except pynvml.NVMLError as error:
                logging.getLogger("train").warning("GPU telemetry unavailable: %s", error)
        if run is not None:
            run.define_metric("*", hidden=True, summary="none", overwrite=True)
            for axis in ("iteration", "environment_steps"):
                run.define_metric(axis, hidden=True, summary="none", overwrite=True)
            for metric in (*_SCALARS.values(), *_GPU_SCALARS):
                run.define_metric(metric, step_metric="iteration", hidden=False,
                                  summary="last", overwrite=True)

    def add_scalar(self, tag, scalar_value, global_step):
        """Retain PHP names/statistics; convert episode duration from steps to seconds."""
        if tag in _SCALARS:
            value = float(scalar_value)
            if tag == "Train/mean_episode_length":
                value *= self.control_dt
            self.scalars[_SCALARS[tag]] = value

    def log(self, record):
        now = time.monotonic()
        if self.gpu_handle is not None and now >= self.next_gpu_sample:
            try:
                utilization = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle).gpu
                memory = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle).used
            except pynvml.NVMLError as error:
                logging.getLogger("train").warning("GPU telemetry stopped: %s", error)
                self.gpu_handle = None
            else:
                self.scalars.update({"Runtime/gpu_utilization_percent": utilization,
                                     "Runtime/gpu_memory_used_gib": memory / 2**30})
            self.next_gpu_sample = now + 10.
        self.file.write(json.dumps({**record, **self.scalars}) + "\n")
        self.file.flush()
        if self.run is not None:
            self.run.update_summary({"teacher": self.teacher,
                                     "training_iteration": record["iteration"] + 1,
                                     "training_phase": record["phase"]})
            self.run.log({"iteration": record["iteration"],
                          "environment_steps": record["environment_steps"],
                          **self.scalars}, step=record["iteration"], commit=True)
        self.scalars.clear()

    def close(self):
        self.file.close()
        if self.nvml_initialized:
            pynvml.nvmlShutdown()
            self.nvml_initialized = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class OptionalWandbRun:
    """可选 W&B 输出；网络重试和待上传记录由 SDK 管理。"""

    def __init__(self, output, mode):
        self._run = None
        self._url = None
        self._path = Path(output) / "reports" / "wandb-status.json"
        self.status = {"enabled": False, "requested_mode": mode, "stage": "init"}

    @classmethod
    def create(cls, output, init_kwargs):
        tracker = cls(output, init_kwargs["mode"])
        if init_kwargs["mode"] == "disabled":
            tracker.status["stage"] = "disabled"
            tracker._write_status()
            return tracker
        tracker._run = wandb.init(**init_kwargs)
        tracker.status.update(enabled=True, stage="active")
        tracker._write_status()
        return tracker

    def _write_status(self):
        # Local I/O failures are not telemetry failures and must remain visible.
        self.status["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self.status, indent=2) + "\n")

    def _call(self, method, *args, **kwargs):
        if self._run is not None:
            return getattr(self._run, method)(*args, **kwargs)

    @property
    def url(self):
        if self._run is not None and self._url is None:
            self._url = self._run.url
        return self._url

    def save(self, *args, **kwargs):
        return self._call("save", *args, **kwargs)

    def define_metric(self, *args, **kwargs):
        return self._call("define_metric", *args, **kwargs)

    def log(self, *args, **kwargs):
        return self._call("log", *args, **kwargs)

    def update_summary(self, values):
        if self._run is not None:
            self._run.summary.update(values)

    def finish(self, *args, **kwargs):
        if self._run is None:
            return
        self._call("finish", *args, **kwargs)
        self._run = None
        self.status.update(enabled=False, stage="closed")
        self._write_status()


def _numeric_hyperparameters(value):
    """Keep nested numerical settings, without uploading paths or account names."""
    if isinstance(value, dict):
        selected = {
            key: result
            for key, item in value.items()
            if (result := _numeric_hyperparameters(item)) is not None
        }
        return selected or None
    if isinstance(value, (list, tuple)):
        selected = [
            result
            for item in value
            if (result := _numeric_hyperparameters(item)) is not None
        ]
        return selected or None
    if isinstance(value, bool):
        return value
    if isinstance(value, Real):
        return int(value) if isinstance(value, int) else float(value)
    return None


def create_training_run(cfg, runtime, algorithm="supermimic"):
    """Return run and complete configuration.

    The resolved Hydra file has a distinct name from W&B's own config.yaml.
    Only that file, numeric hyperparameters, metrics and console are uploaded;
    model checkpoints and source code remain local.
    """
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if "algorithm" in resolved and resolved["algorithm"] != algorithm:
        raise ValueError("Algorithm metadata differs from the resolved configuration")
    config_path = output / "training-config.yaml"
    OmegaConf.save(cfg, config_path, resolve=True)
    configuration = resolved | {"runtime": dict(runtime), "algorithm": algorithm}
    tracking_config = _numeric_hyperparameters(resolved) or {}
    tracking_config.update(_numeric_hyperparameters(runtime) or {})
    tracking_config["policy_mlp_fp32"] = runtime["policy_mlp_dtype"] == "float32"
    tracking_config["critic_mlp_fp32"] = runtime["critic_mlp_dtype"] == "float32"
    tracking_config["world_mlp_bf16"] = runtime["world_mlp_dtype"] == "bfloat16"
    if "float32_matmul_precision" in runtime:
        tracking_config["float32_matmul_precision_high"] = (
            runtime["float32_matmul_precision"] == "high"
        )
    init_kwargs = dict(
        project=cfg.log.wandb.project,
        entity=cfg.log.wandb.entity,
        name=cfg.log.wandb.name,
        id=cfg.log.wandb.run_id,
        resume="allow" if cfg.log.wandb.run_id else None,
        mode=cfg.log.wandb.mode,
        # Keep wandb.run unset: PHP writes to our writer, which uploads one filtered batch.
        reinit="create_new",
        config=tracking_config,
        dir=str(output),
        job_type="train",
        tags=["php", cfg.teacher, algorithm],
        settings=wandb.Settings(
            disable_git=True,
            disable_code=True,
            console="wrap",
            x_disable_stats=True,
            x_disable_meta=True,
        ),
        save_code=False,
        allow_val_change=True,
    )
    run = OptionalWandbRun.create(output, init_kwargs)
    run.save(str(config_path), base_path=str(output), policy="now")
    return run, configuration
