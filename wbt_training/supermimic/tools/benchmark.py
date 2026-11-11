"""Offline compiler and update profiling; never a learned-behavior evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from ..geometry import Kinematics
from ..learner import ImaginedLearner, LearnerOptions
from ..world_model import WorldModel
from ..environment import model_context
from ..environment import resolve
from .audit import TaskAdapter, facade_rollout
from ..environment import TensorTask, View
from ..geometry import TerrainScanner, BoxTerrain
from ..learner import frozen_parameters
from .audit import compare_term
from ..world_model import WORLD_KEYS, masked_world_loss, prepare_world_batch
from ..replay import OnlineReplay


def load_world_geometry(run, model_config, device):
    """Restore the archived box contract without deriving boxes from a mesh."""
    path = Path(run)/"world-terrain.pt"
    geometry = BoxTerrain.from_metadata(torch.load(path,map_location="cpu",weights_only=True)).to(device)
    if geometry.boxes.shape[1]*13 != model_config["terrain_dim"]:
        raise ValueError("Saved box terrain does not match the world-model construction schema")
    return geometry


def load_fixture(run, batch_size, horizon, device):
    import trimesh
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module, setup_ppo_critic_module
    from ..checkpoint import validate_world_payload
    from holosoma.managers.command.terms.wbt import MotionCommand, MotionLoader, FAKE_BODY_NAME_ALIASES
    from holosoma.utils.eval_utils import CheckpointConfig
    from wbt_training.utils.checkpoint import load_saved_experiment_config

    cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(run/"teacher.pt")))
    saved = torch.load(run/"last.pt", map_location=device, weights_only=False)
    validate_world_payload(saved)
    snapshot = saved["environment"]["snapshot"]
    if snapshot["context"].shape[-1] != 33 or snapshot["state"].shape[-1] != 71:
        raise ValueError("Offline tools require physical state71/context33 snapshots")
    robot = cfg.robot
    names = [FAKE_BODY_NAME_ALIASES.get(name, name) for name in robot.body_names]
    fk = Kinematics((run/"robot.urdf").read_text(), robot.dof_names, names).to(device)
    mesh = trimesh.load(run/"terrain.obj", force="mesh", process=False)
    scanner = TerrainScanner(torch.as_tensor(mesh.vertices.copy(), dtype=torch.float32, device=device),
        torch.as_tensor(mesh.faces.copy(), device=device),
        torch.load(run/"ray-starts.pt", map_location=device, weights_only=True)).to(device)
    world_geometry = load_world_geometry(run,saved["model_config"],device)
    params = cfg.command.setup_terms["motion_command"].params
    motion_cfg = params["motion_config"]
    if isinstance(motion_cfg, dict):
        motion_cfg = View(**motion_cfg)
    command = MotionCommand.__new__(MotionCommand)
    for name, value in saved["environment"]["command"].items():
        setattr(command, name, value)
    command.motion_cfg = motion_cfg
    from .check_teacher import resolve_teacher_motion
    command.motion = MotionLoader(str(resolve_teacher_motion(motion_cfg.motion_file,run)), names, robot.dof_names, str(device))
    n = len(snapshot["state"])
    com = fk.com[None].expand(n, -1, -1).clone()
    actual_com = saved["environment"]["physical_context"]["com"]
    for i,name in enumerate(saved["world_interface"]["physical_body_order"]):
        if name in fk.names:
            com[:,fk.names.index(name)] = actual_com[:,i,:3]
    bodies = fk(snapshot["state"], com)
    lower, upper = robot.dof_pos_lower_limit_list, robot.dof_pos_upper_limit_list
    sim = View(robot_root_states=snapshot["state"], dof_pos=snapshot["state"][:, 13:42],
        dof_vel=snapshot["state"][:, 42:71],
        hard_dof_pos_limits=torch.tensor([lower, upper], device=device).T,
        body_names=robot.body_names, _rigid_body_pos=bodies[0], _rigid_body_rot=bodies[1],
        _rigid_body_vel=bodies[2], _rigid_body_ang_vel=bodies[3],
        scene=View(env_origins=snapshot["env_origin"], sensors={"height_scanner": View(data=View(
            pos_w=snapshot["scan_pos"], ray_hits_w=snapshot["scan_hits"]))}))
    source = View(num_envs=n, device=device, simulator=sim, robot_config=robot,
        default_dof_pos=snapshot["default_dof_pos"], base_quat=snapshot["observation_base_quat"],
        action_manager=View(action=snapshot["action"], prev_action=snapshot["previous_action"]),
        command_manager=View(get_state=lambda name: command),
        observation_manager=View(cfg=cfg.observation), termination_manager=View(cfg=cfg.termination),
        dt=saved["model_config"]["dt"], max_episode_length=500, action_scales=robot.control.action_scale)
    if robot.control.action_scales_by_effort_limit_over_p_gain:
        raise ValueError("Fixture requires the frozen unit action scale configuration")
    command._env = source
    specs = cfg.reward.terms
    instances, funcs = {}, {}
    for name, spec in specs.items():
        func = resolve(spec.func)
        if isinstance(func, type):
            raise TypeError(f"Reference world fixture requires stateless task rewards: {name}")
        else:
            funcs[name] = func
    source.reward_manager = View(_term_names=list(specs), _term_cfgs=list(specs.values()),
        _term_instances=instances, _term_funcs=funcs)
    from ..environment import configure_world_model
    settings=saved.get("world_model_settings")
    if settings is None:
        raise ValueError("Fixture lacks its saved complete world-model settings")
    configure_world_model(source,settings)
    task = TensorTask(source, fk, scanner, world_geometry)
    task.saved_com_offsets = com
    dims = {name: value.shape[-1] for name, value in saved["environment"]["observations"].items()}
    actor = setup_ppo_actor_module(dims, cfg.algo.config.module_dict.actor, 29,
        cfg.algo.config.init_noise_std, device, {"actor_obs": 1})
    critic = setup_ppo_critic_module(dims, cfg.algo.config.module_dict.critic, device, {"critic_obs": 1})
    actor.load_state_dict(saved["actor"])
    critic.load_state_dict(saved["critic"])
    context = model_context(snapshot)
    if not saved.get("model_config"):
        raise ValueError("Compact fixture lacks its saved model construction schema")
    model = WorldModel(**saved["model_config"]).to(device)
    validate_world_payload(saved,model=model)
    if task.world_terrain(snapshot["state"],snapshot["env_origin"],snapshot["frame"]).shape[-1] != saved["model_config"]["terrain_dim"]:
        raise ValueError("Saved box terrain does not match the world-model construction schema")
    model.load_state_dict(saved["world_model"])
    learner = ImaginedLearner(actor, critic, model, task, LearnerOptions(**{**saved["options"], "horizon": horizon}))
    frame = snapshot["frame"]
    indices = frame[:, None]+torch.arange(horizon+1, device=device)
    valid = (indices < command.motion.time_step_total).all(-1)
    valid &= ~command.motion.motion_ends[indices.clamp_max(command.motion.time_step_total-1)].any(-1)
    ids = valid.nonzero().flatten()
    if not len(ids):
        raise RuntimeError("Checkpoint has no valid reference window")
    ids = ids[torch.arange(batch_size, device=device) % len(ids)]
    batch = {"state": snapshot["state"], "frame": frame, "previous_action": snapshot["action"],
        "origins": snapshot["env_origin"], "context": context, "default_dof_pos": snapshot["default_dof_pos"],
        "com_offsets": com,
        "relative_target_pos": snapshot["relative_body_target_pos"],
        "relative_target_quat": snapshot["relative_body_target_quat"]}
    return learner, {name: value[ids] for name, value in batch.items()}


def policy_main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--backend", default="inductor", choices=("eager", "inductor"))
    p.add_argument("--full-updates", type=int, default=0,
        help="Time BF16-world/FP32-policy actor+critic updates on private copies; no checkpoint writes")
    p.add_argument("--trace", type=Path, help="Optional Chrome profiler trace of one warmed private actor/critic update")
    p.add_argument("--level-fk", action=argparse.BooleanOptionalAction, default=True,
        help="Check and benchmark sibling-batched FK; --no-level-fk selects the serial reference")
    args = p.parse_args()
    if args.trace and not args.full_updates:
        p.error("--trace requires --full-updates")
    source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path(__file__).parents[1].glob("*.py")}
    torch.set_num_threads(4)
    # Disable TF32 for numerical equivalence; throughput measurements must
    # disclose this setting rather than mix precision policies between paths.
    torch.set_float32_matmul_precision("highest")
    learner, batch = load_fixture(args.run.resolve(), args.batch, args.horizon, torch.device("cuda"))
    learner.task.kinematics.level_batching = args.level_fk
    if args.level_fk:
        fk = learner.task.kinematics
        for a, b in zip(fk.forward_serial(batch["state"], batch["com_offsets"]),
                         fk.forward_batched(batch["state"], batch["com_offsets"])):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
        fk.level_batching = True
    learner.model.use_bf16 = False
    report = {"purpose": "engineering equivalence/throughput only; no RL performance claim",
        "batch": args.batch, "horizon": args.horizon, "backend": args.backend,
        "fixture_com": "actual saved per-environment physical COM, identical for both paths; live parity remains required",
        "precision": "FP32 without TF32", "level_batched_fk": args.level_fk, "source_sha256": source_hashes}
    with frozen_parameters(learner.model, learner.critic):
        task = learner.task
        adapter = TaskAdapter(task.source, task.kinematics, task.scanner)
        sequence = task.reference_sequence(batch["frame"], batch["origins"], args.horizon)
        reference = {name: value[0] for name, value in sequence.items()}
        relative = (batch["relative_target_pos"], batch["relative_target_quat"])
        old_env = adapter.facade(batch["state"], batch["previous_action"], batch["previous_action"],
            batch["frame"], batch["origins"], relative_targets=relative,
            default_dof_pos=batch["default_dof_pos"], com_offsets=batch["com_offsets"])
        new_env = task._view(batch["state"], batch["previous_action"], batch["previous_action"],
            batch["default_dof_pos"], reference, batch["com_offsets"], relative)
        old_obs, new_obs = adapter.observations(old_env), task.observations(new_env)
        for group in old_obs:
            torch.testing.assert_close(old_obs[group], new_obs[group], atol=1e-5, rtol=1e-4)
        old_reward, old_terms = adapter.rewards(old_env)
        new_reward, new_terms = task.rewards(new_env)
        for name in old_terms:
            torch.testing.assert_close(old_terms[name], new_terms[name], atol=1e-5, rtol=1e-4)
        report["same_state_task_observations_rewards_match"] = True
        parameters = tuple(p for p in learner.actor.parameters() if p.requires_grad)
        torch.manual_seed(31)
        original = facade_rollout(learner, batch, adapter)
        grad_a = torch.autograd.grad(torch.stack(original[1]).sum(), parameters, allow_unused=True)
        original = [[value.detach() for value in group] for group in original]
        torch.manual_seed(31)
        tensor = learner.tensor_rollout(batch)
        for name, a, b in zip(("critic_observations", "rewards", "learned_failure_probability"), original, tensor):
            a, b = torch.stack(a), torch.stack(b)
            if name == "critic_observations":
                offset = 0
                checks = {}
                for term_name, term in sorted(learner.task.groups["critic_obs"].terms.items()):
                    width = resolve(term.func)(learner.task.source, **term.params).shape[-1]
                    check = compare_term(term_name, a[..., offset:offset+width], b[..., offset:offset+width])
                    checks[term_name] = check
                    offset += width
                report["critic_observation_terms"] = checks
            report[name+"_max_abs"] = float((a-b).abs().max())
        grad_b = torch.autograd.grad(torch.stack(tensor[1]).sum(), parameters, allow_unused=True)
        diff = sum((a-b).square().sum() for a, b in zip(grad_a, grad_b) if a is not None)
        norm = sum(a.square().sum() for a in grad_a if a is not None)
        report["recursive_reward_gradient_relative_l2_difference"] = float((diff/norm.clamp_min(1e-20)).sqrt())
        report["recursive_diagnostics_are_not_same_input_parity_gates"] = True
        del original, tensor, grad_a, grad_b
        # Eliminate RNG differences between eager and compiled kernels for this
        # numerical gate. Noise ordering is checked independently in unit tests.
        for group in task.groups.values():
            group.enable_noise = False
        bodies = task.kinematics(batch["state"], batch["com_offsets"])
        step_args = (batch["state"], batch["previous_action"],
            batch["default_dof_pos"], batch["context"], batch["com_offsets"], reference, relative, bodies)
        eager_step = learner.imagine_step(*step_args)
        learner._imagine = torch.compile(learner.imagine_step, fullgraph=True, dynamic=False,
            backend=args.backend, options={"triton.cudagraphs": False} if args.backend == "inductor" else None)
        compiled_step = learner._imagine(*step_args)
        for name, a, b in zip(("state", "action", "bodies", "critic_obs", "reward", "done"),
                              eager_step, compiled_step):
            pairs = zip(a, b) if isinstance(a, tuple) else ((a, b),)
            for x, y in pairs:
                torch.testing.assert_close(x,y,atol=1e-4,rtol=1e-4,msg=name)
            if isinstance(a, torch.Tensor):
                report["compiled_step/"+name+"/max_abs"] = float((a-b).abs().max())
        report["fullgraph_step_same_input_forward_passed"] = True
        params = tuple(p for p in learner.actor.parameters() if p.requires_grad)
        eager_grad = torch.autograd.grad(eager_step[-2].sum(), params)
        compiled_grad = torch.autograd.grad(compiled_step[-2].sum(), params)
        for a, b in zip(eager_grad, compiled_grad):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
        report["fullgraph_step_same_input_backward_passed"] = True
        del eager_step, compiled_step, eager_grad, compiled_grad
        times = []
        for i in range(args.repeats+1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _, rewards, _ = learner.tensor_rollout(batch)
            learner.actor.zero_grad(set_to_none=True)
            torch.stack(rewards).sum().backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            print("OFFLINE_ROLLOUT", i, elapsed, flush=True)
            if i:
                times.append(elapsed)
        report["rollout_reward_backward_seconds"] = times
        from torch._dynamo.utils import counters
        report["unique_graphs"] = counters["stats"]["unique_graphs"]
        report["graph_breaks"] = sum(counters["graph_break"].values())
    if args.full_updates:
        if args.backend != "inductor":
            p.error("Full-update measurements require the Inductor backend")
        for name, group in learner.task.groups.items():
            group.enable_noise = learner.task.source.observation_manager.cfg.groups[name].enable_noise
        learner.model.use_bf16 = True
        learner.enable_acceleration(compile_paths=True)
        before = {name: value.detach().clone() for name, value in learner.model.state_dict().items()}
        times, metrics = [], []
        for i in range(args.full_updates+1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = learner.update(batch)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            print("OFFLINE_PRIVATE_ACTOR_CRITIC_UPDATE", i, elapsed, flush=True)
            if i:
                times.append(elapsed)
                metrics.append(result)
            else:
                torch.cuda.reset_peak_memory_stats()
        assert all(torch.equal(before[name], value) for name, value in learner.model.state_dict().items())
        assert all(parameter.grad is None for parameter in learner.model.parameters())
        report["full_private_actor_critic_update"] = {"seconds": times, "metrics": metrics,
            "precision": "BF16 world MLP, FP32 integration/actor/critic without TF32", "world_parameters_and_buffers_unchanged": True,
            "world_parameter_gradients_absent": True, "steady_cuda_peak_bytes": torch.cuda.max_memory_allocated(),
            "excludes": ["world_model_updates", "replay_sampling", "real_simulator_collection"]}
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as profiler:
                learner.update(batch)
                torch.cuda.synchronize()
            profiler.export_chrome_trace(str(args.trace))
            args.trace.with_suffix(".txt").write_text(profiler.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=40))
            report["private_update_profiler_trace"] = str(args.trace.resolve())
        from ..acceleration import compilation_stats
        report.update(compilation_stats())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


def gate_and_time(fn, args, parameters, repeats, name, bf16=False):
    compiled = torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    eager = fn(*args)
    grads = torch.autograd.grad(eager, parameters)
    result = compiled(*args)
    compiled_grads = torch.autograd.grad(result, parameters)
    difference = sum((a-b).square().sum() for a,b in zip(grads, compiled_grads))
    norm = sum(a.square().sum() for a in grads)
    relative_gradient_error = (difference/norm.clamp_min(1e-20)).sqrt()
    if bf16:
        # BF16 spacing near one is ~0.78%. Fusion can remove intermediate casts;
        # report aggregate differences explicitly, with a preset 2% L2 budget.
        torch.testing.assert_close(eager, result, atol=1e-3, rtol=.02)
        assert float(relative_gradient_error) <= .02, "BF16 gradient L2 difference exceeds 2%"
    else:
        torch.testing.assert_close(eager, result, atol=1e-5, rtol=1e-4)
        for a, b in zip(grads, compiled_grads):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    report = {"loss_abs_difference": float((eager-result).abs()),
        "gradient_relative_l2_difference": float(relative_gradient_error),
        "forward_backward_gate_passed": True, "precision": "BF16 MLP / FP32 integration" if bf16 else "FP32"}
    del eager, result, grads, compiled_grads
    times = []
    for i in range(repeats+1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = compiled(*args)
        torch.autograd.grad(loss, parameters)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        print("OFFLINE_COMPONENT", name, i, elapsed, flush=True)
        if i:
            times.append(elapsed)
    report["forward_backward_seconds"] = times
    return report


def updates_main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--world-batch", type=int, default=256)
    p.add_argument("--world-horizon", type=int, default=8)
    p.add_argument("--critic-batch", type=int, default=4096)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--bf16", action="store_true", help="Also check actual BF16 world-model training arithmetic")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    learner, batch = load_fixture(args.run.resolve(), 8, 4, torch.device("cuda"))
    learner.model.use_bf16 = args.bf16
    replay_state = torch.load(args.run/"replay.pt", map_location="cpu", weights_only=False)
    replay = OnlineReplay(replay_state["capacity"], replay_state["num_envs"])
    replay.load_state_dict(replay_state)
    window = replay.sample_masked(args.world_batch, args.world_horizon, partition="train",
        keys=WORLD_KEYS, device="cuda")
    window = prepare_world_batch(learner.task,learner.task.saved_com_offsets,window)
    del replay, replay_state
    report = {"purpose": "offline engineering gates/latency; no RL quality claim",
        "precision": "BF16 world MLP, FP32 integration/critic without TF32" if args.bf16 else "FP32 without TF32", "world_batch": args.world_batch,
        "world_horizon": args.world_horizon, "critic_batch": args.critic_batch,
        "timings_exclude": ["simulator", "replay_sampling", "optimizer_steps"]}
    report["world"] = gate_and_time(lambda data: masked_world_loss(learner.model, learner.task, data),
        (window,), tuple(learner.model.parameters()), args.repeats, "world_window", bf16=args.bf16)
    obs = torch.load(args.run/"last.pt", map_location="cpu", weights_only=False)["environment"]["observations"]["critic_obs"]
    obs = obs[torch.arange(args.critic_batch) % len(obs)].to("cuda")
    target = learner.critic_value(obs).detach()+.1
    report["critic"] = gate_and_time(learner.critic_loss, (obs, target),
        tuple(learner.critic.parameters()), args.repeats, "critic_loss")
    from ..acceleration import compilation_stats
    report.update(compilation_stats())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


def main():
    import sys
    if len(sys.argv)>1 and sys.argv[1] == "updates":
        sys.argv.pop(1)
        updates_main()
    else:
        policy_main()


if __name__ == "__main__":
    main()
