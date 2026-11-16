"""Hydra 入口与 Isaac 生命周期。"""
import random
import time
import traceback
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from .environment import make_environment_config
from .logger import create_training_run
from .trainer import Trainer


@hydra.main(version_base="1.3", config_path="configs", config_name="teachers")
def main(config: DictConfig):
    OmegaConf.resolve(config)
    output = (
        Path(config.output)
        if config.output
        else Path(__file__).parent / config.output_root / config.teacher
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config.output = str(output)
    started = time.monotonic()
    if not 0 < config.schedule.utd <= 1:
        raise ValueError("UTD must be in (0,1]")
    if config.checkpoint.world_model_init and config.checkpoint.resume:
        raise ValueError("World-only transfer cannot be combined with full resume")
    if (output / "last.pt").exists() and not config.checkpoint.resume:
        raise ValueError("Existing run: specify checkpoint.resume= rather than overwriting it")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    selected = next((teacher for teacher in config.curriculum.teachers if teacher.name == config.teacher))
    # W&B 在训练随机种子设置前初始化，训练过程中只接收日志。
    run, _ = create_training_run(config, {
        "policy_mlp_dtype": "float32",
        "critic_mlp_dtype": "float32",
        "world_mlp_dtype": "bfloat16" if config.model.world_bf16 else "float32",
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    })
    app = None
    try:
        random.seed(config.train.seed)
        np.random.seed(config.train.seed)
        torch.manual_seed(config.train.seed)
        env_config, boxes, case_ids, clip_ids, variant_ids = make_environment_config(
            config.teacher,
            config.env.num_envs,
            config.train.seed,
            output,
            registry=selected.registry,
            variants=config.data.num_variants,
            max_boxes=config.data.max_boxes,
            headless=config.env.headless,
        )
        env_config.save_config(str(output / "resolved-config.yaml"))
        random.seed(config.train.seed)
        np.random.seed(config.train.seed)
        torch.manual_seed(config.train.seed)
        # Hydra 配置解析结束后，再加载仿真启动依赖。
        from holosoma.utils.sim_utils import setup_simulation_environment, close_simulation_app
        env, _, app = setup_simulation_environment(env_config)
        trainer = Trainer(
            config, env, env_config, boxes, case_ids, clip_ids, variant_ids,
            started=started, run=run,
        )
        trainer.train()
    except BaseException:
        # Isaac 的 close 可能直接退出进程，先保留原始异常。
        traceback.print_exc()
        run.finish(exit_code=1)
        raise
    else:
        run.finish()
    finally:
        if app is not None:
            close_simulation_app(app)


if __name__ == "__main__":
    main()
