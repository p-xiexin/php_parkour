"""Full live task parity, acceptance gates and numerical reference paths."""
from __future__ import annotations

import torch
import copy
from types import SimpleNamespace
import dataclasses
import json
from pathlib import Path
from ..geometry import Kinematics, position_roundoff_bound
from ..environment import physical_state
from ..environment import PhpTaskTerms
from ..environment import TensorTask
from ..geometry import TerrainScanner
import argparse
import sys
from ..environment import make_config


GEOMETRY_ABSOLUTE = {
    "height_scan": 1e-3,
    "motion_ref_pos_b": 1e-4,
    "robot_body_pos_b": 1e-4,
}

def termination_error_metrics(logits,terminated):
    """Score learned failure probabilities against actual hard failure labels."""
    if logits.shape != terminated.shape or not logits.numel():
        raise ValueError("Expected nonempty aligned termination logits and labels")
    if not bool(torch.isfinite(logits).all()) or not bool(((terminated==0)|(terminated==1)).all()):
        raise ValueError("Termination logits must be finite and labels must be binary")
    labels=terminated.bool()
    probability=logits.sigmoid()
    predicted=probability>=.5
    return {"termination_bce":float(torch.nn.functional.binary_cross_entropy_with_logits(logits,labels.to(logits.dtype))),
        "termination_brier":float((probability-labels.to(logits.dtype)).square().mean()),
        "termination_accuracy":float((predicted==labels).float().mean()),
        "termination_samples":labels.numel(),"termination_positive_labels":int(labels.sum()),
        "termination_mean_probability":float(probability.mean())}


def compare_term(name, predicted, actual, roundoff_bound=None):
    result = {
        "max_abs": float((predicted-actual).abs().max()),
        "allclose": bool(torch.allclose(predicted, actual, atol=1e-5, rtol=1e-4)),
        "gate_atol": GEOMETRY_ABSOLUTE.get(name, 1e-5),
        "gate_rtol": 1e-4,
        "gate_passed": bool(torch.allclose(predicted, actual,
            atol=GEOMETRY_ABSOLUTE.get(name, 1e-5), rtol=1e-4)),
    }
    if roundoff_bound is not None:
        if name not in ("motion_ref_pos_b","robot_body_pos_b"):
            raise ValueError("World-position roundoff budgets apply only to position observations")
        unexplained = ((predicted-actual).abs()-roundoff_bound).clamp_min(0)
        passed = bool((unexplained <= result["gate_atol"]+result["gate_rtol"]*actual.abs()).all())
        result.update(fp32_position_roundoff_bound_max=float(roundoff_bound.max()),
            unexplained_max_abs=float(unexplained.max()),
            passed_only_after_position_roundoff_budget=passed and not result["gate_passed"],gate_passed=passed)
    return result


class TaskAdapter(PhpTaskTerms):
    def facade(self, state, action, previous_action, frames, origins,
               relative_targets=None, body_state=None, scan_data=None, com_offsets=None,
               default_dof_pos=None, observation_base_quat=None):
        """A fresh command instance retains exact PHP property implementations.

        Relative reward targets must be those cached at the preceding command
        step, matching real WBT reward-before-command-advance ordering.
        """
        env = copy.copy(self.source)
        env.num_envs = state.shape[0]
        env.device = state.device
        sim = copy.copy(self.source.simulator)
        sim.scene = SimpleNamespace(env_origins=origins, sensors={})
        sim.robot_root_states = state
        sim.dof_pos = state[:, 13:42]
        sim.dof_vel = state[:, 42:71]
        bodies = self.kinematics(state, com_offsets) if body_state is None else body_state
        sim._rigid_body_pos, sim._rigid_body_rot, sim._rigid_body_vel, sim._rigid_body_ang_vel = bodies
        env.simulator = sim
        # The real task caches base_quat before the command can reset a clip.
        # Retain that cache for replay parity at reset boundaries; normal model
        # rollout states have no clip reset and use their own root quaternion.
        env.base_quat = state[:, 3:7] if observation_base_quat is None else observation_base_quat
        if default_dof_pos is None:
            if len(self.source.default_dof_pos) != env.num_envs:
                raise ValueError("Replay must supply its actual randomized default joint positions")
            default_dof_pos = self.source.default_dof_pos
        env.default_dof_pos = default_dof_pos
        env.action_manager = SimpleNamespace(action=action, prev_action=previous_action)
        command = copy.copy(self.source.command_manager.get_state("motion_command"))
        command._env = env
        command.time_steps = frames
        if relative_targets is not None:
            command.body_pos_relative_w, command.body_quat_relative_w = relative_targets
        else:
            self.relative_targets(command)
        env.command_manager = SimpleNamespace(get_state=lambda name: command)
        if scan_data is None:
            scan_data = self.scanner(state)
        sim.scene.sensors["height_scanner"] = SimpleNamespace(data=SimpleNamespace(
            pos_w=scan_data[0], ray_hits_w=scan_data[1]))
        return env

    def rewards(self, env):
        manager = self.source.reward_manager
        terms = {}
        total = torch.zeros(env.num_envs, device=env.device)
        for name, cfg in zip(manager._term_names, manager._term_cfgs):
            if name in manager._term_instances:
                instance = copy.copy(manager._term_instances[name])
                instance.env = env
                raw = instance(env, **cfg.params)
            else:
                raw = manager._term_funcs[name](env, **cfg.params)
            terms[name] = raw
            total = total+raw*cfg.weight*self.source.dt
        return total, terms


def audit_task(env, output: Path):
    from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config
    from ..environment import configure_world_model
    from ..train import read_config
    import trimesh

    configure_world_model(env,read_config()["world_model"])
    _, urdf = get_urdf_text_from_robot_config(env.robot_config)
    output.joinpath("robot.urdf").write_text(urdf)
    actual_bodies = [env.simulator._robot.body_names[int(i)] for i in env.simulator.body_ids]
    fk = Kinematics(urdf, list(env.dof_names), actual_bodies).to(env.device)
    com_offsets = fk.com[None].expand(env.num_envs, -1, -1).clone()
    actual_com = env.simulator._robot.root_physx_view.get_coms().to(env.device)
    for i, name in enumerate(env.simulator._robot.body_names):
        if name in fk.names:
            com_offsets[:, fk.names.index(name)] = actual_com[:, i, :3]
    terrain = env.terrain_manager.get_state("locomotion_terrain")
    mesh = terrain.mesh
    mesh.export(output / "terrain.obj")
    sensor = env.simulator.scene.sensors["height_scanner"]
    torch.save(sensor.ray_starts[0].detach().cpu(), output / "ray-starts.pt")
    scanner = TerrainScanner(torch.as_tensor(mesh.vertices.copy(), dtype=torch.float32, device=env.device),
        torch.as_tensor(mesh.faces.copy(), device=env.device), sensor.ray_starts[0].clone()).to(env.device)
    adapter = TaskAdapter(env, fk, scanner)
    state = physical_state(env)
    cmd = env.command_manager.get_state("motion_command")
    sim = env.simulator
    predicted_scan = scanner(state)
    sensor_q = sensor.data.quat_w[:, [1, 2, 3, 0]]
    scan_fresh = (sensor.data.pos_w-state[:, :3]).abs().amax(-1)<1e-4
    scan_fresh &= torch.minimum((sensor_q-state[:, 3:7]).abs().amax(-1),
        (sensor_q+state[:, 3:7]).abs().amax(-1))<1e-5
    if not scan_fresh.any():
        raise RuntimeError("No fresh geometric query samples available for parity audit")
    # PHP intentionally exposes its cached ray data immediately after a reset.
    # Replay preserves that cache; imagination rejects such start states. Audit
    # the cache-preserving observation path AND the independent fresh query.
    actual_scan = (torch.where(scan_fresh[:, None], predicted_scan[0], sensor.data.pos_w),
        torch.where(scan_fresh[:, None, None], predicted_scan[1], sensor.data.ray_hits_w))
    facade = adapter.facade(state, env.action_manager.action, env.action_manager.prev_action,
        cmd.time_steps, sim.scene.env_origins,
        relative_targets=(cmd.body_pos_relative_w, cmd.body_quat_relative_w), com_offsets=com_offsets,
        observation_base_quat=env.base_quat, scan_data=actual_scan)
    report = {"base_quat_cache_max_abs": float((env.base_quat-state[:, 3:7]).abs().max()),
        "fresh_scan_envs": int(scan_fresh.sum()), "reset_cached_scan_envs": int((~scan_fresh).sum())}
    body = fk(state, com_offsets)
    real_body = (sim._rigid_body_pos, sim._rigid_body_rot, sim._rigid_body_vel, sim._rigid_body_ang_vel)
    for name, pred, real in zip(("body_position", "body_quaternion", "body_lin_vel", "body_ang_vel"), body, real_body):
        diff = (pred-real).abs()
        if name == "body_quaternion":
            diff = torch.minimum(diff.max(-1).values, (pred+real).abs().max(-1).values)
        report[name] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean())}
    world_bound = position_roundoff_bound(body[0],real_body[0])
    body_unexplained = ((body[0]-real_body[0]).abs()-world_bound).clamp_min(0)
    report["body_position"].update(fp32_roundoff_bound_max=float(world_bound.max()),
        unexplained_max_abs=float(body_unexplained.max()))
    from holosoma.utils.rotations import quaternion_to_matrix
    inverse_rotation = quaternion_to_matrix(cmd.robot_ref_quat_w,w_last=True).transpose(-1,-2).abs()
    anchor_bound = world_bound[:,cmd.ref_body_index].reshape(env.num_envs,3)
    anchor_local = (inverse_rotation@anchor_bound[...,None]).squeeze(-1)
    bodies_local = (inverse_rotation[:,None]@(world_bound[:,cmd.tracked_body_indexes]+anchor_bound[:,None])[...,None]).squeeze(-1)
    observation_roundoff = {"motion_ref_pos_b":anchor_local,"robot_body_pos_b":bodies_local.flatten(1)}
    pos, hits = scanner(state)
    report["height_query"] = {
        "max_abs": float((hits[scan_fresh, :, 2]-sensor.data.ray_hits_w[scan_fresh, :, 2]).abs().max()),
        "sensor_pos_max_abs": float((pos[scan_fresh]-sensor.data.pos_w[scan_fresh]).abs().max()),
        "reset_cache_position_difference_m": float((pos-sensor.data.pos_w).abs().max()),
    }
    if report["height_query"]["max_abs"] > 1e-3:
        torch.save({"state": state.detach().cpu(), "actual_hits": sensor.data.ray_hits_w.detach().cpu(),
            "predicted_hits": hits.detach().cpu(), "sensor_pos": sensor.data.pos_w.detach().cpu(),
            "sensor_quat_xyzw": sensor_q.detach().cpu(), "fresh": scan_fresh.detach().cpu()},
            output/"height-query-failure.pt")
    # Actual manager, noise disabled only for this check, history not advanced.
    manager = env.observation_manager
    saved = manager.cfg
    try:
        manager.cfg = dataclasses.replace(saved, groups={n: dataclasses.replace(c, enable_noise=False)
            for n, c in saved.groups.items()})
        real_obs = manager.compute(modify_history=False)
    finally:
        manager.cfg = saved
    pred_obs = adapter.observations(facade)
    for name in real_obs:
        real = real_obs[name].clamp(-saved.clip_observations, saved.clip_observations)
        report[name] = {"max_abs": float((pred_obs[name]-real).abs().max()),
            "allclose": bool(torch.allclose(pred_obs[name], real, atol=1e-5, rtol=1e-4))}
        # Per-term diagnostics identify geometric cancellation separately from
        # action, velocity or scaling mistakes. They do not relax the gate.
        start = 0
        for term_name, term_cfg in sorted(saved.groups[name].terms.items()):
            from ..environment import resolve
            width = resolve(term_cfg.func)(env, **term_cfg.params).shape[-1]
            a, b = pred_obs[name][:, start:start+width], real[:, start:start+width]
            bound = observation_roundoff.get(term_name)
            if bound is not None:
                bound = bound*torch.as_tensor(term_cfg.scale,device=bound.device).abs()
            report[f"{name}/{term_name}"] = compare_term(term_name, a, b, roundoff_bound=bound)
            start += width
    pred_reward, pred_terms = adapter.rewards(facade)
    real_reward = torch.zeros(env.num_envs, device=env.device)
    for name, cfg in zip(env.reward_manager._term_names, env.reward_manager._term_cfgs):
        func = env.reward_manager._term_instances.get(name, env.reward_manager._term_funcs.get(name))
        real = func(env, **cfg.params)
        report[f"reward/{name}"] = {"max_abs": float((pred_terms[name]-real).abs().max()),
            "allclose": bool(torch.allclose(pred_terms[name], real, atol=1e-5, rtol=1e-4))}
        real_reward += real*cfg.weight*env.dt
    report["reward_total"] = {"max_abs": float((pred_reward-real_reward).abs().max())}
    # Independently gate the new compile-friendly views on the SAME live state
    # and reset-time caches before allowing a future formal run to begin.
    tensor_task = TensorTask(env, fk, scanner)
    reference = {name: value[0] for name, value in tensor_task.reference_sequence(
        cmd.time_steps, sim.scene.env_origins, 0).items()}
    tensor_env = tensor_task._view(state, env.action_manager.action, env.action_manager.prev_action,
        env.default_dof_pos, reference, com_offsets,
        relative=(cmd.body_pos_relative_w, cmd.body_quat_relative_w), bodies=body, scan=actual_scan)
    tensor_env.base_quat = env.base_quat
    tensor_obs = tensor_task.observations(tensor_env)
    tensor_checks = []
    for group, cfg in saved.groups.items():
        start = 0
        for term_name, term_cfg in sorted(cfg.terms.items()):
            from ..environment import resolve
            width = resolve(term_cfg.func)(env, **term_cfg.params).shape[-1]
            check = compare_term(term_name, tensor_obs[group][:, start:start+width], pred_obs[group][:, start:start+width])
            report[f"tensor_view/{group}/{term_name}"] = check
            tensor_checks.append(check["gate_passed"])
            start += width
    _, tensor_terms = tensor_task.rewards(tensor_env)
    for name, value in tensor_terms.items():
        passed = bool(torch.allclose(value, pred_terms[name], atol=1e-5, rtol=1e-4))
        report[f"tensor_view/reward/{name}"] = {"max_abs": float((value-pred_terms[name]).abs().max()), "passed": passed}
        tensor_checks.append(passed)
    from holosoma.managers.termination.terms.wbt import BadTracking
    errors=tensor_task.tracking_errors(state,reference,com_offsets,bodies=body,
        relative=(cmd.body_pos_relative_w,cmd.body_quat_relative_w))
    native=BadTracking(env.termination_manager.cfg.terms["bad_tracking"],env)(env)
    thresholds=errors.new_tensor(tensor_task.termination_thresholds)
    hard=(errors>thresholds).any(-1)
    passed=bool(torch.equal(hard,native))
    report["tensor_view/hard_termination"]={"passed":passed,
        "mismatched_samples":int((hard!=native).sum()),"error_order":["anchor_position","anchor_tilt","maximum_end_effector_position"]}
    tensor_checks.append(passed)
    # Diagnose roundoff independently; this candidate does NOT relax the gate.
    # Large translated terrain tiles amplify fp32 kinematic cancellation.
    high_body = tuple(v.float() for v in fk.double()(state.double(), com_offsets.double()))
    high_scan = tuple(v.float() for v in scanner.double()(state.double()))
    high_scan = (torch.where(scan_fresh[:, None], high_scan[0], sensor.data.pos_w),
        torch.where(scan_fresh[:, None, None], high_scan[1], sensor.data.ray_hits_w))
    high_facade = adapter.facade(state, env.action_manager.action, env.action_manager.prev_action,
        cmd.time_steps, sim.scene.env_origins,
        relative_targets=(cmd.body_pos_relative_w, cmd.body_quat_relative_w),
        body_state=high_body, scan_data=high_scan, observation_base_quat=env.base_quat)
    high_obs = adapter.observations(high_facade)
    for name in real_obs:
        real = real_obs[name].clamp(-saved.clip_observations, saved.clip_observations)
        report[f"diagnostic_fp64/{name}"] = {"max_abs": float((high_obs[name]-real).abs().max()),
            "allclose": bool(torch.allclose(high_obs[name], real, atol=1e-5, rtol=1e-4))}
    fk.float()
    scanner.float()
    term_checks = [v["gate_passed"] for k, v in report.items()
        if k.startswith(("actor_obs/", "critic_obs/"))]
    reward_checks = [v["allclose"] for k, v in report.items() if k.startswith("reward/")]
    report["strict_fp32_allclose"] = all(v["allclose"] for k, v in report.items()
        if k.startswith(("actor_obs/", "critic_obs/", "reward/")))
    report["passed"] = all(term_checks+reward_checks+tensor_checks) and report["height_query"]["max_abs"] <= 1e-3 and report["body_position"]["unexplained_max_abs"] <= 1e-4
    (output / "task-parity.json").write_text(json.dumps(report, indent=2)+"\n")
    print("TASK_PARITY", json.dumps(report), flush=True)
    return adapter, report


def verify_checkpoint_lifecycle(env, networks, cfg, output):
    """Mutate and restore a private live scene; never a trained-teacher result."""
    from ..train import read_config
    from ..environment import attach_context, build_task, snapshot, kinematic_com, TransitionCapture
    from ..world_model import WorldModel, model_context, WORLD_KEYS, masked_world_loss, prepare_world_batch
    from ..learner import ImaginedLearner, LearnerOptions
    from ..replay import OnlineReplay, imagination_batch
    from ..checkpoint import save_training, restore_training, teacher_checkpoint, rng_state, export_world_model, tensor_attributes
    configuration = read_config()
    settings = configuration["training"]
    attach_context(env, settings["num_variants"])
    task, _ = build_task(env, output)
    networks.attach_checkpoint_metadata(cfg)
    now = snapshot(env)
    nominal = now["default_dof_pos"]-model_context(now)[:,1:30]
    torch.testing.assert_close(nominal,nominal[:1].expand_as(nominal),atol=1e-6,rtol=1e-5)
    terrain_dim = task.world_terrain(now["state"],now["env_origin"],now["frame"]).shape[-1]
    model = WorldModel(71,29,terrain_dim,33,hidden=tuple(settings["world_hidden"]),
        dt=float(env.dt),nominal_dof_pos=nominal[0].tolist(),
        action_scales=torch.as_tensor(env.action_scales).cpu().tolist(),
        termination_thresholds=task.termination_thresholds).to(env.device)
    options = LearnerOptions(horizon=settings["horizon"],gamma=cfg.algo.config.gamma,lam=cfg.algo.config.lam,
        actor_lr=settings["learning_rate"],critic_lr=settings["learning_rate"],exploration_std=settings["exploration_std"],
        critic_epochs=settings["critic_epochs"],critic_minibatches=settings["critic_minibatches"],
        value_ema=settings["value_ema"],normalize_values=settings["normalize_values"])
    learner = ImaginedLearner(networks.actor,networks.critic,model,task,options)
    optimizer = torch.optim.Adam(model.parameters(),lr=settings["learning_rate"])
    replay = OnlineReplay(8,env.num_envs,device=env.device,immutable_fields=("current/context","next/context"))
    capture = TransitionCapture(env)
    try:
        with torch.no_grad():
            for _ in range(8):
                obs = env.obs_buf_dict
                action = learner.actor.act_inference({"actor_obs":obs["actor_obs"]})
                current, following, _, actual, _ = capture.step(action)
                replay.append(current,following,actual["actor_obs"],actual["critic_obs"],action)
    finally:
        capture.close()
    # Initialize real optimizer moments so the device placement is verified.
    window = replay.sample_masked(8,8,keys=WORLD_KEYS)
    com = kinematic_com(env,task)
    window = prepare_world_batch(task,com,window)
    loss = masked_world_loss(model,task,window)
    loss.backward()
    optimizer.step()
    learner.update(imagination_batch(replay,task,com,8,options.horizon))
    counters = {"iteration":1,"ppo_data_or_policy_used":False,"teacher":"engineering-lifecycle-only"}
    path = output/"lifecycle.pt"
    expected = snapshot(env)
    expected_obs = {key:value.detach().clone() for key,value in env.obs_buf_dict.items()}
    expected_actor = {key:value.detach().clone() for key,value in learner.actor.state_dict().items()}
    expected_world = {key:value.detach().clone() for key,value in model.state_dict().items()}
    sampler = env.command_manager.get_state("motion_command").adaptive_timesteps_sampler
    expected_sampler = tensor_attributes(sampler)
    before_rng = rng_state()
    save_training(path,networks,learner,optimizer,replay,counters,cfg)
    teacher_checkpoint(output/"teacher.pt",networks,learner,cfg,1,counters)
    export_world_model(output/"world_model.pt",model,env,counters)
    with torch.no_grad():
        for parameter in learner.actor.parameters():
            parameter.zero_()
        next(model.parameters()).add_(1.)
        sampler.returns.add_(1.)
        sampler.history.mul_(2.)
        sampler.discounted_return.add_(3.)
        env.simulator.dof_pos[:] += .01
        env.command_manager.get_state("motion_command").time_steps.add_(1)
        env.simulator._robot.write_joint_stiffness_to_sim(expected["actuator/joint_stiffness"]*1.1)
        env.simulator._robot.write_joint_damping_to_sim(expected["actuator/joint_damping"]*1.1)
        env.simulator.scene.sensors["height_scanner"].data.ray_hits_w.add_(.01)
        torch.rand(7,device=env.device)
    restored, info = restore_training(path,networks,learner,optimizer,replay)
    actual = snapshot(env)
    for name in ("state","frame","episode","default_dof_pos","action","previous_action",
                 "actuator/joint_stiffness","actuator/joint_damping","scan_pos","scan_hits","scan_quat",
                 "contact_forces_history","context","observation_base_quat"):
        torch.testing.assert_close(actual[name],expected[name],atol=1e-6,rtol=1e-5,msg=name)
    for name,value in learner.actor.state_dict().items():
        torch.testing.assert_close(value,expected_actor[name],atol=0,rtol=0)
    for name,value in model.state_dict().items():
        torch.testing.assert_close(value,expected_world[name],atol=0,rtol=0)
    actual_sampler = tensor_attributes(sampler)
    for name,value in expected_sampler.items():
        if isinstance(value,torch.Tensor):
            torch.testing.assert_close(actual_sampler[name],value,atol=0,rtol=0,msg=f"sampler/{name}")
        else:
            assert actual_sampler[name] == value,name
    for name,value in env.obs_buf_dict.items():
        torch.testing.assert_close(value,expected_obs[name],atol=0,rtol=0)
    after_rng = rng_state()
    assert torch.equal(after_rng["torch"],before_rng["torch"])
    assert all(torch.equal(a,b) for a,b in zip(after_rng["cuda"],before_rng["cuda"]))
    for opt in (learner.actor_optimizer,learner.critic_optimizer,optimizer):
        assert opt.state
        assert all(value["step"].device.type=="cpu" for value in opt.state.values())
    assert restored==counters and info["replay_restored"]
    report = {"engineering_only":True,"logical_physics_state_restored":True,"pd_gains_restored":True,
        "ray_and_observation_caches_restored":True,"rng_restored":True,"optimizer_steps_on_cpu":True,
        "replay_restored":True,"return_sampler_restored":True,
        "solver_continuation":"logical; contact solver caches are rebuilt"}
    (output/"lifecycle-check.json").write_text(json.dumps(report,indent=2)+"\n")
    print("LIVE_CHECKPOINT_LIFECYCLE_PASSED",json.dumps(report),flush=True)


@torch.no_grad()
def audit_world_checkpoint(argv):
    """Independent physical state and learned-termination checks."""
    from ..replay import OnlineReplay,valid_sequence_starts,heldout_masks,CONTINUITY_FIELD
    from ..world_model import model_context,select_fields,state_delta,WORLD_KEYS,prepare_world_batch
    from .benchmark import load_fixture
    from ..train import read_config
    parser=argparse.ArgumentParser(description="Independent 1/4/8-step world-model audit")
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--seed",type=int,default=101)
    args=parser.parse_args(argv)
    torch.set_num_threads(4);torch.manual_seed(args.seed)
    run=args.run.resolve()
    signatures={name:(run/name).stat().st_mtime_ns for name in ("last.pt","teacher.pt","replay.pt","world-terrain.pt")}
    learner,_=load_fixture(run,1,8,torch.device(args.device))
    model,task=learner.model,learner.task
    saved=torch.load(run/"replay.pt",map_location="cpu",weights_only=True,mmap=True)
    replay=OnlineReplay(saved["capacity"],saved["num_envs"],device="cpu")
    replay.load_state_dict(saved)
    order=replay.order()
    get=lambda name:replay.fields[name][order]
    clip,layout=get("current/clip"),get("current/terrain")
    done=get("next/terminated").bool()|get("next/truncated").bool()
    starts=valid_sequence_starts(get("current/episode"),clip,get("current/frame"),layout,done,8,
        continuity=get(CONTINUITY_FIELD))
    _,heldout=heldout_masks(clip,layout)
    t,e=starts.unbind(1)
    starts=starts[heldout[t,e]]
    if not len(starts):
        raise RuntimeError("No complete independent held-out physical eight-step windows")
    selected=starts[torch.randint(len(starts),(args.batch_size,))]
    t,e=selected.unbind(1)
    times=order[t[:,None]+torch.arange(8)[None]]
    batch={name:replay.fields[name][times,e[:,None]].to(args.device) for name in WORLD_KEYS}
    batch["env_id"]=e.to(args.device)
    batch=prepare_world_batch(task,task.saved_com_offsets,batch)
    current,following=select_fields(batch,"current/"),select_fields(batch,"next/")
    initial=current["state"][:,0]
    prediction=initial.clone()
    context=model_context(current)
    logits,labels=[],[]
    records={}
    com=batch["com_offsets"]
    for step in range(8):
        reference={name:value[:,step] for name,value in batch["references"].items()}
        prediction=model(prediction,following["controller/joint_control/_applied_position_targets"][:,step],
            task.world_terrain(prediction,current["env_origin"][:,step],current["frame"][:,step]),context[:,step])
        relative=(current["relative_body_target_pos"][:,step],current["relative_body_target_quat"][:,step])
        errors=task.tracking_errors(prediction,reference,com,relative=relative)
        logits.append(model.termination_logits(errors))
        labels.append(following["terminated"][:,step])
        if step+1 in (1,4,8):
            target=following["state"][:,step]
            error=model.state_error(prediction,target).square().mean()
            zero=model.state_error(initial,target).square().mean()
            predicted_body=task.body_state(prediction,com)[0]
            actual_body=task.body_state(target,com)[0]
            records[str(step+1)]={"normalized_state_mse":float(error),"zero_delta_mse":float(zero),
                "improvement_over_zero_delta":float(1-error/zero.clamp_min(1e-8)),
                "root_rmse_m":float((prediction[:,:3]-target[:,:3]).square().mean().sqrt()),
                "body_position_rmse_m":float((predicted_body-actual_body).square().mean().sqrt()),
                "root_orientation_mean_rad":float(state_delta(target,prediction)[:,3:6].norm(dim=-1).mean())}
            records[str(step+1)].update(termination_error_metrics(torch.stack(logits),torch.stack(labels)))
    checkpoint=torch.load(run/"last.pt",map_location="cpu",weights_only=False,mmap=True)
    counters=checkpoint["counters"]
    if signatures!={name:(run/name).stat().st_mtime_ns for name in signatures}:
        raise RuntimeError("Checkpoint/replay/box assets changed during audit; repeat on stable snapshots")
    report={"teacher":counters["teacher"],"iteration":counters["iteration"],"seed":args.seed,
        "engineering_only":counters["iteration"]<read_config()["training"]["iterations"],
        "purpose":"held-out physical prediction and learned termination; no policy-performance claim",
        "partition":"clip AND layout held out from world training",
        "available_complete_eight_step_windows":len(starts),"sampled_windows":len(selected),
        "future_cached_observations_used":False,"horizons":records,
        "termination_labels":"actual pre-reset hard failures, excluding timeouts/truncations",
        "termination_reference":"same cursor and cached relative targets as actual PHP failure label",
        "frozen_eight_step_improvement_gate":.30,
        "gate_passed":records["8"]["improvement_over_zero_delta"]>=.30,
        "finite":bool(torch.isfinite(prediction).all()) and all(bool(torch.isfinite(value).all()) for value in logits)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print("WORLD_PHYSICAL_AUDIT",json.dumps(report),flush=True)
    return report


def main():
    if len(sys.argv)>1 and sys.argv[1]=="world":
        audit_world_checkpoint(sys.argv[2:])
        return
    from ..train import read_config
    teachers = read_config()["teachers"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", choices=[item["name"] for item in teachers], default=teachers[0]["name"])
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layout-seed", type=int, default=400)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lifecycle", action="store_true", help="Also check real save/restore in a private scene")
    parser.add_argument("--startup-only", action="store_true", help="Only run production construction/startup gates")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg, _ = make_config(args.teacher, args.num_envs, args.seed, args.output.resolve(),
        layout_seed=args.layout_seed, from_preset=True)
    from holosoma.utils.sim_utils import setup_simulation_environment, close_simulation_app
    from holosoma.agents.ppo.ppo import PPO

    env, device, app = setup_simulation_environment(cfg)
    failed = False
    try:
        networks = PPO(env, cfg.algo.config, log_dir=str(args.output/"runtime"), device=device)
        networks.setup()  # Network factory only. No checkpoint load or PPO update.
        with torch.no_grad():
            head = [m for m in networks.actor.modules() if isinstance(m, torch.nn.Linear)][-1]
            head.weight.mul_(.01)
            head.bias.zero_()
            obs = env.obs_buf_dict
            for _ in range(4):
                obs = env.step({"actions": networks.actor.act_inference({"actor_obs": obs["actor_obs"]})})[0]
            if args.startup_only:
                from ..environment import attach_context, build_task
                attach_context(env,read_config()["training"]["num_variants"])
                _, report = build_task(env,args.output.resolve())
            else:
                _, report = audit_task(env, args.output.resolve())
        if not report["passed"]:
            raise RuntimeError("Live task parity failed; formal training must stay stopped")
        if args.lifecycle:
            verify_checkpoint_lifecycle(env,networks,cfg,args.output.resolve())
        print("LIVE_AUDIT_COMPLETE_NO_LEARNING", flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        failed = True
    finally:
        if failed:
            # App.close can mask failure by terminating Python with exit 0.
            import os
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        close_simulation_app(app)





def facade_rollout(learner, batch, adapter):
    o = learner.options
    state, frame, previous_action = batch["state"], batch["frame"], batch["previous_action"]
    origins, default, context, com = (batch[k] for k in ("origins", "default_dof_pos", "context", "com_offsets"))
    relative = (batch["relative_target_pos"], batch["relative_target_quat"])
    sequence = learner.task.reference_sequence(frame,origins,o.horizon)
    critic_inputs, rewards, dones = [], [], []
    env = adapter.facade(state, previous_action, previous_action, frame, origins,
            relative_targets=relative, default_dof_pos=default, com_offsets=com)
    for step in range(o.horizon):
        reference = {name:value[step] for name,value in sequence.items()}
        obs = adapter.observations(env, include_noisy_actor=True)
        critic_inputs.append(obs["critic_obs"].detach())
        action = learner.actor.act_inference({"actor_obs": obs["noisy_actor_obs"]})
        target = adapter.action_targets(action, default)
        world_features = learner.task.world_terrain(state,origins,frame)
        state = learner.model(state, target, world_features, context)
        body_state = adapter.kinematics(state, com)
        scan_cache = env.simulator.scene.sensors["height_scanner"].data
        terminal = adapter.facade(state, action, previous_action, frame, origins,
            relative_targets=relative, default_dof_pos=default, com_offsets=com,
            body_state=body_state, scan_data=(scan_cache.pos_w, scan_cache.ray_hits_w))
        reward, _ = adapter.rewards(terminal)
        rewards.append(reward)
        errors = learner.task.tracking_errors(state,reference,com,bodies=body_state,relative=relative)
        dones.append(learner.model.termination_logits(errors).sigmoid())
        previous_action = action
        frame = frame+1
        next_env = adapter.facade(state, action, action, frame, origins,
            default_dof_pos=default, com_offsets=com, body_state=body_state)
        cmd = next_env.command_manager.get_state("motion_command")
        relative = (cmd.body_pos_relative_w, cmd.body_quat_relative_w)
        env = next_env
    critic_inputs.append(adapter.observations(next_env, noise=False)["critic_obs"])
    return critic_inputs, rewards, dones



if __name__ == "__main__":
    main()
