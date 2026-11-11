"""Single formal SuperMimic training entry; no PPO updates or policy assistance."""
from __future__ import annotations

from dataclasses import dataclass
import math
import argparse
import dataclasses
import hashlib
import json
import os
import statistics
from pathlib import Path
import sys
import time
import torch
from .checkpoint import save_training, restore_training, teacher_checkpoint, initialize_world_model, export_world_model, validate_world_payload, validate_completed_teacher, TRAINING_FORMAT
from .learner import ImaginedLearner, LearnerOptions
from .world_model import WorldModel
from .replay import OnlineReplay
from .environment import make_config, attach_context, model_context, kinematic_com
from .acceleration import StageTimer
from .acceleration import require_finite
from .acceleration import compile_training, compilation_stats
from .environment import TransitionCapture, snapshot
from .world_model import WORLD_KEYS, masked_world_loss, prepare_world_batch, validate_world
from .replay import imagination_batch


@dataclass
class TrainingSchedule:
    utd: float
    prefill_steps: int
    wm_only_iterations: int
    lr_decay_iterations: int
    base_lr: float
    min_fraction: float
    collection_remainder: float = 0.

    @classmethod
    def from_config(cls, config, **state):
        values = config if isinstance(config, dict) else vars(config)
        return cls(utd=values["utd"], prefill_steps=values["prefill_steps"],
            wm_only_iterations=values["wm_only_iterations"], lr_decay_iterations=values["lr_decay_iterations"],
            base_lr=values["learning_rate"], min_fraction=values["lr_min_fraction"], **state)

    def next_collection_steps(self):
        self.collection_remainder += 1/self.utd
        steps = int(self.collection_remainder)
        self.collection_remainder -= steps
        return steps

    def learning_rate(self, iteration):
        fraction = min(iteration/self.lr_decay_iterations, 1.)
        return self.base_lr*(self.min_fraction+(1-self.min_fraction)*.5*(1+math.cos(math.pi*fraction)))


def read_config(path=None):
    path = Path(path) if path else Path(__file__).parent/"configs/teachers.json"
    data = json.loads(path.read_text())
    if not data.get("training") or not data.get("teachers"):
        raise ValueError("Configuration must define training parameters and ordered teachers")
    names = [teacher["name"] for teacher in data["teachers"]]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate teacher name in curriculum")
    return data


def parse_arguments():
    initial = argparse.ArgumentParser(add_help=False)
    initial.add_argument("--config", type=Path, default=Path(__file__).parent/"configs/teachers.json")
    selected, _ = initial.parse_known_args()
    config = read_config(selected.config)
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=selected.config)
    p.add_argument("--teacher", choices=[teacher["name"] for teacher in config["teachers"]], default=config["teachers"][0]["name"])
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--dump-config", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--world-model-init", type=Path)
    for key, value in config["training"].items():
        flag = "--"+key.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        elif isinstance(value, list):
            p.add_argument(flag, nargs="+", type=type(value[0]), default=argparse.SUPPRESS)
        else:
            p.add_argument(flag, type=type(value), default=argparse.SUPPRESS)
    p.add_argument("--probe-iterations", type=int, default=0,
        help="Engineering-only joint-update probe; never writes model/replay checkpoints")
    p.add_argument("--probe-warmup", type=int, default=2)
    p.add_argument("--probe-initialization", type=Path,
        help="SuperMimic network copies for a probe with different env/batch sizes; never formal initialization")
    p.add_argument("--probe-trace", type=Path, help="Trace the first measured engineering iteration")
    p.add_argument("--probe-memory-limit-gib", type=float,
        help="Cap probe PyTorch allocations; excludes Isaac/driver memory")
    args = p.parse_args()
    for key, value in config["training"].items():
        if not hasattr(args, key):
            setattr(args, key, value)
    teacher = next(teacher for teacher in config["teachers"] if teacher["name"] == args.teacher)
    args.registry = teacher["registry"]
    base = Path(__file__).parent
    if args.output is None:
        args.output = base/config["output_root"]
        if not args.curriculum:
            args.output = args.output/args.teacher
    args.config = args.config.resolve()
    return args, config, p


def run_curriculum(args, config):
    """Separate Isaac processes; each teacher gets its complete configured budget."""
    import subprocess
    if args.probe_iterations or args.resume or args.world_model_init or args.probe_initialization:
        raise ValueError("Curriculum manages its own resume/transfer; engineering probes are single-task only")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    status = {"configuration": str(args.config), "training": {key:getattr(args,key) for key in config["training"]},
        "order": [teacher["name"] for teacher in config["teachers"]], "completed": [], "current": None}
    previous = None
    for teacher in config["teachers"]:
        name = teacher["name"]
        output = root/name
        last, dynamics = output/"last.pt", output/"world_model.pt"
        complete = False
        if last.exists() and dynamics.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False)
            validate_world_payload(saved)
            complete = saved["counters"]["iteration"] >= args.iterations
            if saved["counters"].get("teacher") != name:
                raise ValueError(f"Curriculum checkpoint belongs to another teacher: {last}")
            del saved
            if complete:
                validate_completed_teacher(output,name,args.iterations)
        status["current"] = name
        (root/"curriculum.json").write_text(json.dumps(status,indent=2)+"\n")
        if not complete:
            command = [sys.executable, "-u", "-m", "wbt_training.supermimic.train",
                "--config", str(args.config), "--teacher", name, "--output", str(output)]
            for key in config["training"]:
                value = getattr(args,key)
                flag = "--"+key.replace("_","-")
                if isinstance(value,bool):
                    command.append(flag if value else "--no-"+key.replace("_","-"))
                elif isinstance(value,list):
                    command.extend([flag, *map(str,value)])
                else:
                    command.extend([flag,str(value)])
            if last.exists():
                command.extend(["--resume",str(last)])
            elif previous is not None and config["reuse_previous_world_model"]:
                command.extend(["--world-model-init",str(previous)])
            print("CURRICULUM_TEACHER_START",name,flush=True)
            subprocess.run(command,check=True)
            if not last.exists() or not dynamics.exists():
                raise RuntimeError(f"Teacher process exited without final checkpoints: {name}")
            saved = torch.load(last,map_location="cpu",weights_only=False)
            validate_world_payload(saved)
            if saved["counters"]["iteration"] < args.iterations:
                raise RuntimeError(f"Teacher did not finish its full budget: {name}")
            del saved
            validate_completed_teacher(output,name,args.iterations)
        previous = dynamics
        status["completed"].append(name)
        (root/"curriculum.json").write_text(json.dumps(status,indent=2)+"\n")
    status["current"] = None
    status["all_training_budgets_complete"] = True
    (root/"curriculum.json").write_text(json.dumps(status,indent=2)+"\n")
    print("CURRICULUM_COMPLETE",json.dumps(status),flush=True)


def main():
    args, config, p = parse_arguments()
    if args.dump_config:
        print(json.dumps({**config, "resolved": {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}}, indent=2))
        return
    if args.curriculum:
        run_curriculum(args, config)
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if not 0<args.utd<=1:
        p.error("UTD must be in (0,1]")
    if args.probe_iterations < 0 or args.probe_iterations and not 0 <= args.probe_warmup < args.probe_iterations:
        p.error("Probe needs a nonnegative warmup smaller than its iteration count")
    if (args.probe_initialization or args.probe_trace or args.probe_memory_limit_gib) and not args.probe_iterations:
        p.error("Probe initialization/trace cannot be used for formal training")
    if args.probe_initialization and args.resume:
        p.error("Choose probe network initialization or full resume, not both")
    if args.world_model_init and (args.resume or args.probe_initialization):
        p.error("World-only transfer cannot be combined with full resume or probe initialization")
    if args.probe_trace and args.probe_iterations <= args.probe_warmup+1:
        p.error("Tracing needs at least one further uninstrumented probe iteration")
    if args.probe_iterations and args.timing_every == 0:
        args.timing_every = 1
    if (args.output/"last.pt").exists() and args.resume is None:
        p.error("Existing run: specify --resume rather than overwriting it")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg, _ = make_config(args.teacher, args.num_envs, args.seed, args.output,
        layout_seed=args.layout_seed, registry=args.registry, variants=args.num_variants,
        model_settings=config["world_model"])
    from holosoma.utils.sim_utils import setup_simulation_environment, close_simulation_app
    from holosoma.agents.ppo.ppo import PPO
    from .environment import build_task
    env, device, app = setup_simulation_environment(cfg)
    if args.probe_memory_limit_gib:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(args.probe_memory_limit_gib*1024**3/total, device)
    capture = None
    try:
        # Existing factory/lifecycle only. PPO.learn/update/load is never called.
        networks = PPO(env, cfg.algo.config, log_dir=str(args.output/"runtime"), device=device)
        networks.setup()
        networks.attach_checkpoint_metadata(cfg)
        with torch.no_grad():
            head = [m for m in networks.actor.modules() if isinstance(m, torch.nn.Linear)][-1]
            head.weight.mul_(.01)
            head.bias.zero_()
        attach_context(env,args.num_variants,reset_sampling=config["reset_sampling"],gamma=cfg.algo.config.gamma,
            model_settings=config["world_model"])
        obs = env.obs_buf_dict
        for _ in range(4):
            with torch.no_grad():
                obs = env.step({"actions": networks.actor.act_inference({"actor_obs": obs["actor_obs"]})})[0]
        task, parity = build_task(env, args.output)
        if not parity["passed"]:
            raise RuntimeError("PHP interface parity failed before training")
        com = kinematic_com(env, task)
        current = snapshot(env)
        nominal = torch.tensor([env.robot_config.init_state.default_joint_angles[name] for name in env.dof_names],
            device=device,dtype=current["default_dof_pos"].dtype)
        recovered_nominal = current["default_dof_pos"]-model_context(current)[:,1:30]
        if not torch.allclose(recovered_nominal,nominal.expand_as(recovered_nominal),atol=1e-6,rtol=0):
            raise ValueError("Reference action conversion requires one fixed nominal pose plus context calibration")
        model = WorldModel(71,29,config["world_model"]["max_boxes"]*13,33,
            hidden=tuple(args.world_hidden),dt=float(env.dt),nominal_dof_pos=nominal.cpu().tolist(),
            action_scales=env.action_scales.detach().cpu().tolist(),backend=config["world_model"]["backend"],
            termination_thresholds=task.termination_thresholds).to(device)
        learner = ImaginedLearner(networks.actor, networks.critic, model, task,
            LearnerOptions(horizon=args.horizon, gamma=cfg.algo.config.gamma, lam=cfg.algo.config.lam,
                actor_lr=args.learning_rate, critic_lr=args.learning_rate, exploration_std=args.exploration_std,
                critic_epochs=args.critic_epochs, critic_minibatches=args.critic_minibatches,
                value_ema=args.value_ema, normalize_values=args.normalize_values))
        world_optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        replay = OnlineReplay(args.replay_ticks, args.num_envs, device=args.replay_device,
            immutable_fields=("current/context", "next/context"))
        schedule = TrainingSchedule.from_config(args)
        counters = {"iteration": 0, "real_env_steps": int(env.common_step_counter)*args.num_envs, "world_updates": 0,
            "policy_updates": 0, "training_wall_seconds": 0., "seed": args.seed,
            "teacher": args.teacher,
            "training_method": "direct SuperMimic; actor/critic/world model random initialization",
            "ppo_data_or_policy_used": False}
        if args.resume:
            counters, resume_info = restore_training(args.resume, networks, learner, world_optimizer, replay)
            schedule.collection_remainder = counters.get("collection_remainder", 0.)
            com = kinematic_com(env, task)
            obs = env.obs_buf_dict
            (args.output/"resume.json").write_text(json.dumps(resume_info, indent=2)+"\n")
        transfer = None
        if args.world_model_init:
            transfer = initialize_world_model(args.world_model_init, model, env._supermimic_world_interface)
            counters["world_model_transfer"] = transfer
            counters["training_method"] = "direct SuperMimic; fresh actor/critic, shared trained dynamics initialization"
        if args.probe_initialization:
            copied = torch.load(args.probe_initialization, map_location=device, weights_only=False)
            validate_world_payload(copied,env._supermimic_world_interface,model)
            if copied.get("format") != TRAINING_FORMAT or copied["counters"].get("ppo_data_or_policy_used") is not False:
                raise ValueError("Probe initialization must be a direct SuperMimic checkpoint without PPO assistance")
            for module, key in ((learner.actor, "actor"), (learner.critic, "critic"),
                                (model, "world_model"), (learner.values, "value_scale")):
                module.load_state_dict(copied[key])
            counters["training_method"] = "engineering probe on private SuperMimic copies; no deliverable weights"
            counters["probe_initialization_iteration"] = copied["counters"]["iteration"]
            del copied
        recipe = {"reference": "https://github.com/yhx1203/supermimic_parkour",
            "reference_commit": "f398519453a25b3f10722626b7356266d8b7f875",
            "public_world_weights_available": False,
            "dynamics_initialization": "random; public upstream checkpoint contains policy only",
            "args": {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            "options": dataclasses.asdict(learner.options), "schedule": dataclasses.asdict(schedule),
            "actor_critic": "original PHP 449/575 inputs, 512/256/128 MLPs, 29 actions; no new actor fields",
            "world_model": dict(model.model_config),
            "model_mlp_input_dim": model.network[0].in_features,
            "model_output_dim": model.network[-1].out_features,
            "model_input_features": "reference canonical71 + reconstructed raw action29 + context33 + heading-local exact boxes13*K; fixed scales and explicit velocity integration",
            "world_model_design": "Reference dynamics.mlp.net plus term_head.net; masked sum70 state error plus termination BCE, one optimizer and shared gradient clipping; no contact prediction or contact proxy",
            "changes_from_user_reference": "Full world-model design ported; PHP actor449/critic575, task clock/reference adapter and existing learner retained; other PHP reward weights retained; replay adapted to 24 GB GPU",
            "termination": "sigmoid of reference learned termination head; true PHP failure labels exclude timeout and clip end",
            "reward": "SM-only task removes undesired-contact penalty in both real and imagined rewards; no replacement proxy",
            "terrain": "original paired PHP box variants; no per-vertex noise, off-path obstacle mixing or terrain CNN in dynamics",
            "ppo_comparisons": False, "ppo_pretraining": False,
            "configuration": config, "world_model_transfer": transfer,
            "purpose": "engineering_probe_no_deliverable_weights" if args.probe_iterations else "formal_training",
            "source_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in Path(__file__).parent.glob("*.py")}}
        (args.output/"recipe.json").write_text(json.dumps(recipe, indent=2)+"\n")
        capture = TransitionCapture(env)

        def collect(steps):
            nonlocal obs
            rewards = []
            for _ in range(steps):
                with torch.no_grad():
                    mean = learner.actor.act_inference({"actor_obs": obs["actor_obs"]})
                    action = mean+torch.randn_like(mean)*learner.actor.std
                    require_finite(torch.isfinite(action).all(), "Non-finite simulator action")
                    now, following, _, actual, result = capture.step(action)
                    replay.append(now, following, actual["actor_obs"], actual["critic_obs"], action)
                obs = result[0]
                counters["real_env_steps"] += env.num_envs
                rewards.append(result[1].mean())
            return torch.stack(rewards).mean()

        if replay.size < args.prefill_steps:
            collect(args.prefill_steps-replay.size)
        model.enable_acceleration(compile_model=False, bf16=args.world_bf16)
        world_loss_fn = lambda window: masked_world_loss(model, task, window)
        if args.compile:
            world_loss_fn = compile_training(learner, masked_world_loss, bf16=args.world_bf16)
        previous_wall = counters["training_wall_seconds"]+time.monotonic()-started
        record_start = time.monotonic()
        print("DIRECT_TRAINING_STARTED", json.dumps(recipe), flush=True)
        first_iteration = counters["iteration"]
        last_iteration = first_iteration+args.probe_iterations if args.probe_iterations else args.iterations
        probe_records = []
        for iteration in range(first_iteration, last_iteration):
            iteration_start = time.monotonic()
            profiler = None
            if args.probe_trace and iteration == first_iteration+args.probe_warmup:
                profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA])
                profiler.start()
            timer = StageTimer(args.timing_every > 0 and (iteration+1)%args.timing_every == 0)
            collected_steps = schedule.next_collection_steps()
            with torch.profiler.record_function("SuperMimic/real_collection"):
                reward = collect(collected_steps)
            timer.mark("collection")
            rate = schedule.learning_rate(iteration)
            for optimizer in (world_optimizer, learner.actor_optimizer, learner.critic_optimizer):
                for group in optimizer.param_groups:
                    group["lr"] = rate
            losses = []
            with torch.profiler.record_function("SuperMimic/world_sampling_and_updates"):
                for _ in range(args.world_batches):
                    window = replay.sample_masked(args.model_batch, args.world_horizon,
                        partition="train", keys=WORLD_KEYS)
                    window = prepare_world_batch(task,com,window)
                    loss = world_loss_fn(window)
                    world_optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    require_finite(torch.isfinite(norm) & torch.isfinite(loss), "Non-finite world-model update")
                    world_optimizer.step()
                    losses.append(loss.detach())
                    counters["world_updates"] += 1
            timer.mark("world_updates_including_sampling")
            metrics = {}
            if args.probe_iterations or iteration >= args.wm_only_iterations:
                with torch.profiler.record_function("SuperMimic/imagination_sampling"):
                    seeds = imagination_batch(replay, task, com, args.policy_batch, args.horizon)
                timer.mark("imagination_sampling")
                with torch.profiler.record_function("SuperMimic/actor_critic_update"):
                    metrics = learner.update(seeds)
                timer.mark("actor_critic_update")
                counters["policy_updates"] += 1
            metrics.update(timer.finish())
            counters["iteration"] = iteration+1
            counters["collection_remainder"] = schedule.collection_remainder
            counters["training_wall_seconds"] = previous_wall+time.monotonic()-record_start
            record = {**counters, "phase": "engineering_probe_joint" if args.probe_iterations else "world_model" if iteration<args.wm_only_iterations else "joint",
                "control_steps_collected": collected_steps, "real_reward_per_step": float(reward),
                "world_loss": float(torch.stack(losses).mean()), "iteration_seconds": time.monotonic()-iteration_start,
                "replay_bytes": replay.bytes, "cuda_peak_bytes": torch.cuda.max_memory_allocated(), **metrics}
            with (args.output/"metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            if args.probe_iterations:
                probe_records.append(record)
            if profiler is not None:
                profiler.stop()
                args.probe_trace.parent.mkdir(parents=True, exist_ok=True)
                profiler.export_chrome_trace(str(args.probe_trace))
            if iteration % args.log_every == 0:
                print("DIRECT_TRAIN", json.dumps({**record, **compilation_stats()}), flush=True)
            # Validation is diagnostic. Early reward/model-score fluctuations do
            # not change the fixed 16k budget or trigger automatic restarts.
            if not args.probe_iterations and ((iteration+1)%args.checkpoint_every == 0 or iteration+1 == args.iterations):
                save_training(args.output/"last.pt", networks, learner, world_optimizer, replay, counters, cfg)
                teacher_checkpoint(args.output/"teacher.pt", networks, learner, cfg, iteration+1, counters)
                try:
                    diagnostic = validate_world(model, task, replay, com=com)
                except RuntimeError as error:
                    diagnostic = {"unavailable": str(error)}
                (args.output/"world-diagnostic.json").write_text(json.dumps(diagnostic, indent=2)+"\n")
                print("DIRECT_CHECKPOINT", iteration+1, flush=True)
        if args.probe_iterations:
            measured = probe_records[args.probe_warmup:]
            # The instrumented iteration is excluded from ordinary latency.
            if args.probe_trace:
                measured = measured[1:]
            keys = [key for key in measured[0] if key == "iteration_seconds" or key.startswith("timing/")] if measured else []
            summary = {"purpose": "engineering throughput only; no RL performance claim or final weights",
                "measured_iterations": len(measured), "warmup_iterations": args.probe_warmup,
                "medians": {key: statistics.median(record[key] for record in measured) for key in keys},
                "replay_bytes": replay.bytes, "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "cuda_reserved_bytes": torch.cuda.memory_reserved(), "cuda_free_total_bytes": torch.cuda.mem_get_info(),
                "compilation": compilation_stats(), "recipe": recipe}
            (args.output/"engineering-probe.json").write_text(json.dumps(summary, indent=2)+"\n")
            print("ENGINEERING_PROBE_COMPLETE", json.dumps(summary), flush=True)
        else:
            # Recreate the actor export even when resuming an already-complete
            # last.pt after an interrupted final export, without more RL steps.
            teacher_checkpoint(args.output/"teacher.pt",networks,learner,cfg,counters["iteration"],counters)
            export_world_model(args.output/"world_model.pt", model, env, counters)
            print("DIRECT_TRAINING_COMPLETE", json.dumps(counters), flush=True)
    except BaseException as error:
        import traceback
        traceback.print_exc()
        (args.output/"failure.json").write_text(json.dumps({"type":type(error).__name__,"error":str(error)},indent=2)+"\n")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # Isaac app.close may otherwise exit Python with status 0.
    finally:
        if capture is not None:
            capture.close()
        close_simulation_app(app)


if __name__ == "__main__":
    main()
