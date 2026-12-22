"""Hydra entry point for the single G1 Mimic teacher."""

import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import torch
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment
from omegaconf import DictConfig, OmegaConf

from .g1.env import build_experiment
from .utils.logging import metric_writer


@hydra.main(version_base="1.3", config_path="configs", config_name="g1")
def main(cfg: DictConfig):
    OmegaConf.resolve(cfg)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml")
    torch.set_num_threads(4)
    app = None
    try:
        # MotionLoader and the terrain manager read these files once during setup.
        with TemporaryDirectory(prefix="g1-wbt-") as folder:
            experiment, scene_ids, bounds, task_names = build_experiment(cfg, Path(folder))
            env, _, app = setup_simulation_environment(experiment)

        # IsaacSim must load its bundled Warp before the terrain kernels are imported.
        from .trainer import Trainer

        torch.set_float32_matmul_precision("high" if cfg.model.bf16 else "highest")
        torch.backends.cudnn.allow_tf32 = cfg.model.bf16
        trainer = Trainer(cfg, env, scene_ids, bounds, task_names)
        with metric_writer(cfg) as write:
            trainer.train(write)
    except BaseException:
        # Isaac shutdown can terminate the interpreter before Hydra prints the traceback.
        traceback.print_exc()
        raise
    finally:
        if app is not None:
            close_simulation_app(app)


if __name__ == "__main__":
    main()
