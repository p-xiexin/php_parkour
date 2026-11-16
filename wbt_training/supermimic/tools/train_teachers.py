"""按顺序训练教师，并传递前一个教师的世界模型。"""
import json
import subprocess
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf


def validate_completed_teacher(run, teacher, minimum_iteration, *, last=None):
    run = Path(run)
    if last is None:
        last = torch.load(run/"last.pt", map_location="cpu", weights_only=False, mmap=True)
    world = torch.load(run/"world_model.pt", map_location="cpu", weights_only=False, mmap=True)
    actor = torch.load(run/"teacher.pt", map_location="cpu", weights_only=False, mmap=True)
    iterations = [last["counters"]["iteration"], world["counters"]["iteration"], actor["iteration"]]
    if any(c["teacher"] != teacher for c in (last["counters"], world["counters"], actor["infos"])) or len(set(iterations)) != 1 or iterations[0] < minimum_iteration:
        raise ValueError("Teacher exports do not match the requested teacher and completed budget")
    return iterations[0]


def run_curriculum(config):
    """Separate Isaac processes; each teacher gets its complete configured budget."""
    if config.checkpoint.resume or config.checkpoint.world_model_init:
        raise ValueError("Curriculum manages its own resume/transfer")
    root = Path(config.output).resolve() if config.output else (Path(__file__).resolve().parents[1]/config.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    child_config = root/"curriculum-config.yaml"
    # 保存调用方已组合的配置；子进程只覆盖当前教师、输出与恢复来源。
    child = OmegaConf.masked_copy(config, [key for key in config if key != "hydra"])
    OmegaConf.save(child, child_config, resolve=False)
    status = {"configuration": str(child_config),
        "order": [teacher.name for teacher in config.curriculum.teachers], "completed": [], "current": None}
    previous = None
    for teacher in config.curriculum.teachers:
        name = teacher["name"]
        output = root/name
        last, dynamics = output/"last.pt", output/"world_model.pt"
        complete = False
        if last.exists() and dynamics.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False)
            complete = saved["counters"]["iteration"] >= config.train.iterations
            if saved["counters"]["teacher"] != name:
                raise ValueError(f"Curriculum checkpoint belongs to another teacher: {last}")
            if complete:
                validate_completed_teacher(output,name,config.train.iterations,last=saved)
            del saved
        status["current"] = name
        (root/"curriculum.json").write_text(json.dumps(status,indent=2)+"\n")
        if not complete:
            command = [sys.executable, "-u", "-m", "wbt_training.supermimic.train",
                "--config-dir", str(root), "--config-name", child_config.stem,
                "teacher="+name, "output="+json.dumps(str(output)),
                "hydra.run.dir="+json.dumps(str(root/"hydra"/"${now:%Y-%m-%d_%H-%M-%S}"))]
            if last.exists():
                command.append("checkpoint.resume="+json.dumps(str(last)))
            elif previous is not None and config.curriculum.reuse_previous_world_model:
                command.append("checkpoint.world_model_init="+json.dumps(str(previous)))
            print("CURRICULUM_TEACHER_START",name,flush=True)
            subprocess.run(command,check=True)
            validate_completed_teacher(output,name,config.train.iterations)
        previous = dynamics
        status["completed"].append(name)
        (root/"curriculum.json").write_text(json.dumps(status,indent=2)+"\n")
    status["current"] = None
    status["all_training_budgets_complete"] = True
    (root/"curriculum.json").write_text(json.dumps(status,indent=2)+"\n")
    print("CURRICULUM_COMPLETE",json.dumps(status),flush=True)


@hydra.main(version_base="1.3", config_path="../configs", config_name="teachers")
def main(config: DictConfig):
    run_curriculum(config)


if __name__ == "__main__":
    main()
