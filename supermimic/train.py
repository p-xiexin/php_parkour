"""Train one G1 policy with the task and trainer selected by Hydra."""

from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from .g1.env import simulation
from .utils.checkpoint import prepare_resume
from .utils.logging import metric_writer


@hydra.main(version_base="1.3", config_path="configs", config_name="g1")
def main(cfg: DictConfig):
    OmegaConf.resolve(cfg)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    if cfg.train.resume:
        prepare_resume(cfg)
    torch.set_num_threads(4)

    with simulation(cfg) as (env, scene):
        cfg.holosoma.split = scene.split
        # Trainer imports resolve the model and its Warp kernels.
        trainer = instantiate(cfg.trainer, cfg, env, scene)
        OmegaConf.save(cfg, output / "config.yaml")
        with metric_writer(cfg) as write:
            trainer.train(write)


if __name__ == "__main__":
    main()
