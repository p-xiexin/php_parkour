"""Full learner/physics checkpoints and existing PHP teacher export."""
from __future__ import annotations

import copy
import dataclasses
import os
from pathlib import Path
import random
import numpy as np
import torch

TRAINING_FORMAT = "php-supermimic-training-v5"
WORLD_FORMAT = "php-supermimic-world-v5"


def validate_world_payload(payload, expected_interface=None, model=None):
    """Reject incompatible model/physics contracts before learner mutation."""
    from .world_model import MODEL_FORMAT_VERSION
    if payload.get("format") not in (TRAINING_FORMAT,WORLD_FORMAT):
        raise ValueError("Incompatible SuperMimic checkpoint format: v5 requires the complete reference dynamics/termination world model; legacy actor exports remain evaluable")
    saved = payload.get("world_model",{}).get("format_version")
    if not isinstance(saved,torch.Tensor) or saved.numel() != 1 or saved.item() != MODEL_FORMAT_VERSION:
        raise ValueError(f"Incompatible world-model version; expected {MODEL_FORMAT_VERSION} explicit-integration model")
    if not isinstance(payload.get("model_config"),dict) or not payload["model_config"]:
        raise ValueError("World-model checkpoint lacks its model construction schema")
    if expected_interface is not None and payload.get("world_interface") != expected_interface:
        raise ValueError("World-model state/action/context/robot/clock interface mismatch")
    if model is not None:
        if payload["model_config"] != model.model_config:
            raise ValueError("World-model construction schema differs from the target model")
        expected, actual = model.state_dict(),payload["world_model"]
        if expected.keys() != actual.keys() or any(not isinstance(actual[k],torch.Tensor) or
            actual[k].shape != value.shape for k,value in expected.items()):
            raise ValueError("World-model parameter structure differs from the target model")
        # Physical scales, termination thresholds and control metadata are
        # fixed by the constructor, never fitted running statistics.
        for name,value in model.named_buffers():
            if not torch.equal(actual[name].to(value.device),value):
                raise ValueError(f"World-model fixed physical scale or control metadata differs: {name}")


def validate_completed_teacher(run, teacher, minimum_iteration):
    """A course may advance only with matching final actor/dynamics exports."""
    run = Path(run)
    last = torch.load(run/"last.pt",map_location="cpu",weights_only=False,mmap=True)
    world = torch.load(run/"world_model.pt",map_location="cpu",weights_only=False,mmap=True)
    actor = torch.load(run/"teacher.pt",map_location="cpu",weights_only=False,mmap=True)
    validate_world_payload(last)
    validate_world_payload(world,last.get("world_interface"))
    if last["format"] != TRAINING_FORMAT or world["format"] != WORLD_FORMAT:
        raise ValueError("Teacher course requires complete v5 training and world-model exports")
    if last["model_config"] != world["model_config"]:
        raise ValueError("Final world export construction schema differs from the resume checkpoint")
    counters = last["counters"],world["counters"],actor.get("infos",{})
    iterations = [last["counters"]["iteration"],world["counters"]["iteration"],actor.get("iteration",-1)]
    if any(c.get("teacher") != teacher for c in counters) or len(set(iterations)) != 1 or iterations[0] < minimum_iteration:
        raise ValueError("Final teacher/world/resume names or iteration budgets do not match")
    for source,target,label in ((last["world_model"],world["world_model"],"world"),
                                (last["actor"],actor["actor_model_state_dict"],"actor")):
        if source.keys() != target.keys() or any(not torch.equal(value,target[key]) for key,value in source.items()):
            raise ValueError(f"Final {label} export does not match the resume checkpoint")
    return iterations[0]


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def tensor_attributes(obj):
    """Serialize mutable numeric state without pickling the simulator graph."""
    result = {}
    for name, value in vars(obj).items():
        if isinstance(value, torch.Tensor):
            result[name] = value.detach().cpu().clone()
        elif isinstance(value, (int, float, bool, str)) or value is None:
            result[name] = value
    return result


def restore_attributes(obj, values, device):
    for name, value in values.items():
        current = getattr(obj, name, None)
        if isinstance(value, torch.Tensor):
            if isinstance(current, torch.Tensor):
                if value.shape != current.shape:
                    raise ValueError(f"State shape changed: {name}")
                current.copy_(value.to(current.device))
            else:
                setattr(obj, name, value.to(device))
        elif name != "device":
            setattr(obj, name, value)


def environment_state(env):
    from .environment import snapshot
    command = env.command_manager.get_state("motion_command")
    sampler = getattr(command, "adaptive_timesteps_sampler", None)
    return {"snapshot": {k: v.cpu() for k, v in snapshot(env).items()},
        "observations": {k: v.detach().cpu().clone() for k, v in env.obs_buf_dict.items()},
        "physical_context": {k: v.cpu() for k,v in env._supermimic_physical_context.items()},
        "command": tensor_attributes(command),
        "sampler": tensor_attributes(sampler) if sampler is not None else None,
        "sampler_config": getattr(sampler,"config",None),
        "env_buffers": {name: getattr(env, name).detach().cpu().clone() for name in
            ("episode_length_buf", "dr_episode_count", "reset_buf", "time_out_buf", "default_dof_pos")},
        "randomizers": {name: tensor_attributes(term) for name, term in env.randomization_manager._state_terms.items()},
        "common_step_counter": env.common_step_counter,
        "solver_note": "PhysX contact/solver caches are not portable; logical state is saved, not bitwise physics continuation"}


def save_training(path, ppo, learner, wm_optimizer, replay, counters, config, *, snapshot_replay=True, reference_replay=None):
    replay_path = Path(path).with_name("replay.pt")
    if snapshot_replay:
        atomic_save(replay.state_dict(), replay_path)
    reference_path = Path(path).with_name("reference-replay.pt")
    if reference_replay is not None and reference_replay.size:
        atomic_save(reference_replay.state_dict(), reference_path)
    payload = {"format": TRAINING_FORMAT,
        "world_interface": getattr(ppo.env, "_supermimic_world_interface", None),
        "actor": learner.actor.state_dict(), "critic": learner.critic.state_dict(),
        "world_model": learner.model.state_dict(), "value_scale": learner.values.state_dict(),
        "model_config": dict(learner.model.model_config),
        "world_model_settings": getattr(ppo.env,"_supermimic_world_settings",None),
        "actor_optimizer": learner.actor_optimizer.state_dict(), "critic_optimizer": learner.critic_optimizer.state_dict(),
        "world_optimizer": wm_optimizer.state_dict(), "rng": rng_state(),
        "environment": environment_state(ppo.env), "counters": counters,
        "options": dataclasses.asdict(learner.options), "experiment_config": config.to_serializable_dict(),
        "replay_snapshot": str(replay_path.resolve()) if snapshot_replay else None,
        "reference_replay_snapshot": str(reference_path.resolve()) if reference_replay is not None and reference_replay.size else None,
        "replay_size": replay.size, "resume_without_replay": "explicit re-warm required, not strict continuation"}
    atomic_save(payload, path)


def export_world_model(path, model, env, counters):
    schema = getattr(env, "_supermimic_world_interface", None)
    if schema is None:
        raise ValueError("Cannot export dynamics without its physical interface schema")
    atomic_save({"format": WORLD_FORMAT, "world_model": model.state_dict(),
        "model_config": dict(model.model_config),
        "world_interface": schema, "counters": dict(counters),
        "contents": "reference explicit-integration dynamics, learned termination head and fixed scales/thresholds; no actor or critic"}, path)


def initialize_world_model(path, model, expected_interface):
    import hashlib
    path = Path(path).resolve()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    validate_world_payload(payload,expected_interface,model)
    if payload["counters"].get("ppo_data_or_policy_used") is not False:
        raise ValueError("PPO-assisted initialization is outside this training recipe")
    model.load_state_dict(payload["world_model"], strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024), b""):
            digest.update(chunk)
    return {"source": str(path), "sha256": digest.hexdigest(),
        "source_iteration": payload["counters"]["iteration"], "source_teacher": payload["counters"].get("teacher"),
        "transferred": "reference world dynamics, learned termination head and fixed scales/thresholds", "actor_critic_reinitialized": True,
        "world_optimizer_reinitialized": True}


def restore_training(path, ppo, learner, wm_optimizer, replay, *, restore_replay=True, reference_replay=None):
    # Keep Adam's non-capturable step counters on CPU. load_state_dict moves
    # parameter moments to their owning device; mapping the whole payload to
    # CUDA would turn each optimizer step counter read into a GPU sync.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != TRAINING_FORMAT:
        raise ValueError("Not a complete SuperMimic training checkpoint")
    if payload["options"] != dataclasses.asdict(learner.options):
        raise ValueError("Learner options differ from the saved run")
    validate_world_payload(payload,getattr(ppo.env,"_supermimic_world_interface",None),learner.model)
    sampler = getattr(ppo.env.command_manager.get_state("motion_command"),"adaptive_timesteps_sampler",None)
    if payload["environment"].get("sampler_config") != getattr(sampler,"config",None):
        raise ValueError("Return sampling configuration differs from the saved run")
    for module, key in ((learner.actor, "actor"), (learner.critic, "critic"),
                        (learner.model, "world_model"), (learner.values, "value_scale")):
        module.load_state_dict(payload[key])
    for optimizer, key in ((learner.actor_optimizer, "actor_optimizer"),
                           (learner.critic_optimizer, "critic_optimizer"), (wm_optimizer, "world_optimizer")):
        optimizer.load_state_dict(payload[key])
    resumed_replay = False
    replay_path = payload.get("replay_snapshot")
    if restore_replay and replay_path and Path(replay_path).is_file():
        replay.load_state_dict(torch.load(replay_path, map_location="cpu", weights_only=False))
        resumed_replay = True
    reference_restored = False
    reference_path = payload.get("reference_replay_snapshot")
    if restore_replay and reference_replay is not None and reference_path and Path(reference_path).is_file():
        reference_replay.load_state_dict(torch.load(reference_path, map_location="cpu", weights_only=False))
        reference_restored = True
    env, state = ppo.env, payload["environment"]
    sim = env.simulator
    physical = state["physical_context"]
    view = sim._robot.root_physx_view
    env_ids_cpu = torch.arange(env.num_envs, dtype=torch.int32)
    for name, method in (("mass", "set_masses"), ("inertia", "set_inertias"),
                         ("com", "set_coms"), ("material", "set_material_properties")):
        getattr(view, method)(physical[name].cpu(), env_ids_cpu)
    env._supermimic_physical_context = {k: v.to(env.device) for k,v in physical.items()}
    for name, value in state["env_buffers"].items():
        getattr(env, name).copy_(value.to(getattr(env, name).device))
    command = env.command_manager.get_state("motion_command")
    restore_attributes(command, state["command"], env.device)
    if state["sampler"] is not None:
        restore_attributes(command.adaptive_timesteps_sampler, state["sampler"], env.device)
    for name, values in state["randomizers"].items():
        restore_attributes(env.randomization_manager.get_state(name), values, env.device)
    env.common_step_counter = state["common_step_counter"]
    snapshot = {k: v.to(env.device) for k,v in state["snapshot"].items()}
    ids = torch.arange(env.num_envs, device=env.device)
    for key, setter in (("actuator/joint_stiffness", "write_joint_stiffness_to_sim"),
                        ("actuator/joint_damping", "write_joint_damping_to_sim")):
        if key in snapshot:
            getattr(sim._robot, setter)(snapshot[key], env_ids=ids)
    from .environment import physical_context33
    env._supermimic_static_context = physical_context33(env,env._supermimic_physical_context)
    torch.testing.assert_close(env._supermimic_static_context,snapshot["context"],atol=1e-6,rtol=1e-5)
    sim.robot_root_states[ids] = snapshot["state"][:, :13]
    sim.dof_pos[ids] = snapshot["state"][:, 13:42]
    sim.dof_vel[ids] = snapshot["state"][:, 42:71]
    env.need_to_refresh_envs[ids] = True
    env._refresh_envs_after_reset(ids)
    sim.sim.forward()
    sim.refresh_sim_tensors()
    env.base_quat = snapshot["observation_base_quat"].clone()
    env.action_manager.action.copy_(snapshot["action"])
    env.action_manager.prev_action.copy_(snapshot["previous_action"])
    for name, term in env.action_manager.iter_terms():
        for field in ("_raw_actions", "_processed_actions", "_applied_position_targets"):
            key = f"controller/{name}/{field}"
            if key in snapshot:
                getattr(term, field).copy_(snapshot[key])
        if hasattr(term, "_raw_actions"):
            term.process_actions(snapshot["action"])
    env.action_manager.apply_actions()
    sim.contact_forces_history.copy_(snapshot["contact_forces_history"])
    sensor = sim.scene.sensors["height_scanner"]
    sensor.update(env.dt, force_recompute=True)
    # Reset-time scans can intentionally lag the physical state. Restore the
    # saved cache, so replay freshness tests and the saved actor input agree.
    sensor.data.pos_w.copy_(snapshot["scan_pos"])
    sensor.data.ray_hits_w.copy_(snapshot["scan_hits"])
    if "scan_quat" in snapshot:
        sensor.data.quat_w.copy_(snapshot["scan_quat"][:, [3,0,1,2]])
    for key, value in state["observations"].items():
        env.obs_buf_dict[key].copy_(value.to(env.device))
    restore_rng(payload["rng"])
    return payload["counters"], {"replay_restored": resumed_replay,
        "reference_replay_restored": reference_restored,
        "requires_rewarm": not resumed_replay,
        "physics_continuation": "logical state restored; PhysX solver/contact caches rebuilt, not bitwise"}


def teacher_checkpoint(path, ppo, learner, config, iteration, infos):
    # The training critic predicts normalized values. Bake its return scale
    # into a COPY of the last linear layer for standard PPO evaluation readers.
    critic = copy.deepcopy(learner.critic)
    last = [m for m in critic.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.mul_(learner.values.std)
        last.bias.mul_(learner.values.std).add_(learner.values.mean)
    payload = {"actor_model_state_dict": learner.actor.state_dict(),
        "critic_model_state_dict": critic.state_dict(),
        "actor_optimizer_state_dict": learner.actor_optimizer.state_dict(),
        "critic_optimizer_state_dict": learner.critic_optimizer.state_dict(),
        "actor_obs_normalizer_state_dict": None, "critic_obs_normalizer_state_dict": None,
        "iter": iteration, "iteration": iteration, "infos": infos,
        "experiment_config": config.to_serializable_dict(),
        "training_method": "PHP SuperMimic; no PPO surrogate updates",
        "compatibility_snapshot": True}
    atomic_save(payload, path)
