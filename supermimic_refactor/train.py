"""Hydra entry point for the Holosoma host and SuperMimic trainer."""
from __future__ import annotations

import copy
import traceback
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from .trainer import Trainer

if TYPE_CHECKING:
    from holosoma.config_types.experiment import ExperimentConfig


def build_experiment(cfg: DictConfig) -> tuple[ExperimentConfig, torch.Tensor]:
    """Prepare the paired motion and terrain once, before starting the standard WBT host."""
    from holosoma.config_types.observation import ObsGroupCfg, ObsTermCfg
    from holosoma.config_values.logger import disabled
    from wbt_training.config_values import experiment as presets
    from wbt_training.config_values.depth_distillation import wbt_distill_actor_obs, wbt_distill_depth_obs
    from wbt_training.supermimic.env.data import build_reference_scene, prepare_reference_box_terrain
    from wbt_training.supermimic.env.environment import compact_context_config
    from wbt_training.utils.isaacsim_clock import use_php_isaacsim
    from wbt_training.utils.registry import RegistryResolver

    host = cfg.holosoma
    if not hasattr(presets, host.preset):
        raise ValueError(f"Unknown PHP experiment preset: {host.preset}")
    experiment = compact_context_config(copy.deepcopy(getattr(presets, host.preset)))
    training = replace(
        experiment.training, name="supermimic", num_envs=int(host.num_envs),
        seed=int(cfg.train.seed), headless=bool(host.headless), registry_name=str(host.registry),
        preprocess_hook=None,
    )

    # 物理监督随 final_observations 一起在重置前取值。
    physics = ObsGroupCfg(concatenate=False, terms={
        "state": ObsTermCfg(func="supermimic_refactor.trainer:physical_state"),
        "applied_targets": ObsTermCfg(func="supermimic_refactor.trainer:applied_targets"),
    })
    # 从 PHP student 取五个本体观测项，由 ObservationManager 拼成 93 维。
    proprio_terms = ("actions", "base_ang_vel", "dof_pos", "dof_vel", "robot_anchor_projected_gravity")
    proprio = replace(wbt_distill_actor_obs, enable_noise=False, terms={
        name: wbt_distill_actor_obs.terms[name] for name in proprio_terms
    })
    # 训练只消费这两组观测和可选的 Command 深度。
    groups = {"supermimic": physics, "supermimic_proprio": proprio}
    if host.depth_camera:
        groups["depth_camera"] = wbt_distill_depth_obs
    experiment = use_php_isaacsim(replace(
        experiment, training=training, observation=replace(experiment.observation, groups=groups),
        logger=replace(disabled, base_dir=str(Path(cfg.output) / "holosoma")),
    ))
    sources = RegistryResolver().resolve(training.registry_name)
    scene = build_reference_scene([source.directory for source in sources], int(host.num_variants))
    return prepare_reference_box_terrain(experiment, num_variants=int(host.num_variants), scene=scene), scene[2]


@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def main(cfg: DictConfig) -> None:
    OmegaConf.resolve(cfg)
    Path(cfg.output).mkdir(parents=True, exist_ok=True)
    app = None
    try:
        experiment, frame_scene_ids = build_experiment(cfg)
        from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment

        env, _, app = setup_simulation_environment(experiment)
        trainer = Trainer(cfg, env)
        with trainer.logger.wandb_upload(cfg.log.wandb):
            trainer.train(frame_scene_ids)
    except BaseException:
        # Isaac's shutdown may terminate the process; preserve the actionable error first.
        traceback.print_exc()
        raise
    finally:
        if app is not None:
            close_simulation_app(app)


if __name__ == "__main__":
    main()
