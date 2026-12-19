"""Bind the PHP teacher preset to Holosoma and read real G1 transitions."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from holosoma.config_types.terrain import MeshType
from holosoma.config_values.logger import disabled
from holosoma.simulator.base_simulator.hooks import Phase
from tensordict import TensorDict
from torch import Tensor
from wbt_training.config_values import experiment as presets
from wbt_training.utils.isaacsim_clock import use_php_isaacsim

from .scene import prepare_scene

if TYPE_CHECKING:
    from ..geom import KinematicTree


def build_experiment(cfg, folder: Path):
    """Keep PHP's native actions, actor observations, rewards, termination and randomization."""
    host = cfg.holosoma
    preset = getattr(presets, host.preset)
    if preset.robot.control.control_mode != "implicit_position_target":
        raise ValueError("G1 replay expects processed actions to be PD position targets")
    frame_scene_ids, bounds = prepare_scene(host, folder)

    # The scene already contains every variant. Disable the preset's second preprocessing pass.
    training = replace(preset.training, name=cfg.run_name, seed=cfg.train.seed, headless=host.headless,
                       num_envs=host.num_envs, registry_name=host.registry, preprocess_hook=None)
    terms = preset.command.setup_terms
    term = terms["motion_command"]
    motion = replace(term.params["motion_config"], motion_file=str(folder / "motion.npz"),
                     motion_dir="", shard_motions=False)
    command = replace(term, params={**term.params, "motion_config": motion})
    terrain = replace(preset.terrain.terrain_term, mesh_type=MeshType.LOAD_OBJ,
                      obj_file_path=str(folder / "terrain.obj"), num_rows=1, num_cols=1)
    observation = preset.observation
    experiment = replace(
        preset, training=training, command=replace(preset.command, setup_terms={**terms, "motion_command": command}),
        observation=replace(observation, groups={"actor_obs": observation.groups["actor_obs"]}),
        terrain=replace(preset.terrain, terrain_term=terrain), scene=replace(preset.scene, env_spacing=0.),
        logger=replace(disabled, base_dir=str(Path(cfg.output) / "holosoma")),
    )
    return use_php_isaacsim(experiment), frame_scene_ids, bounds


@torch.no_grad()
def physical_parameters(env, tree: "KinematicTree") -> tuple[Tensor, Tensor]:
    """Read startup randomization once. Return the 33 dynamics channels and COMs in FK order."""
    sim = env.simulator
    robot = sim._robot
    view = robot.root_physx_view
    setup = env.randomization_manager.cfg.setup_terms

    # PhysX indexes materials by shape, not by link. Average only the foot shapes.
    materials = view.get_material_properties()
    feet, offset = [], 0
    for name, path in zip(robot.body_names, view.link_paths[0], strict=True):
        count = robot._physics_sim_view.create_rigid_body_view(path).max_shapes
        if env.robot_config.foot_body_name in name:
            feet.extend(range(offset, offset + count))
        offset += count
    if not feet or offset != materials.shape[1]:
        raise ValueError("Cannot map G1 foot colliders to PhysX material slots")
    mu = materials[:, feet, 0].mean(dim=1, keepdim=True).to(env.device)
    lo, hi = setup["randomize_robot_rigid_body_material_startup"].params["static_friction_range"]
    mu_norm = (2 * mu - lo - hi) / (hi - lo)

    # The ankle overrides are additive to the base joint zero bias.
    bias = setup["setup_dof_pos_bias"].params
    base = bias["dof_pos_bias_range"][1]
    extra = bias["dof_pos_bias_additive_overrides"]
    scale = env.default_dof_pos.new_tensor([
        base + sum(bounds[1] for key, bounds in extra.items() if key in name) for name in env.dof_names
    ])
    bias_norm = (env.default_dof_pos_base - env.default_dof_pos) / scale

    # Keep nominal URDF COMs for fixed links absent from the articulation.
    measured = view.get_coms().to(env.device)[..., :3]
    torso = robot.body_names.index(env.robot_config.torso_name)
    offset_b = measured[:, torso] - sim.default_coms.to(env.device)[:, torso, :3]
    com_b = tree.com_b.expand(env.num_envs, -1, -1).clone()
    for i, name in enumerate(robot.body_names):
        if name in tree.body_names:
            com_b[:, tree.body_names.index(name)] = measured[:, i]
    return torch.cat((mu_norm, bias_norm, offset_b / .05), -1), com_b


def physical_state(env) -> Tensor:
    """Unclipped world state. Slice the Isaac root proxy before concatenation."""
    sim = env.simulator
    return torch.cat((sim.robot_root_states[:, :], sim.dof_pos, sim.dof_vel), -1)


def observation_valid(env, state: Tensor) -> Tensor:
    """Discard stale policy starts after WBT teleports, while retaining their physics data."""
    sensor = env.simulator.scene.sensors["height_scanner"].data
    valid = (sensor.pos_w - state[:, :3]).abs().amax(-1) < 1e-4
    quat = state[:, 3:7]
    for cached in (env.base_quat, sensor.quat_w[:, [1, 2, 3, 0]]):
        # Both signs represent the same orientation.
        valid &= torch.minimum((cached - quat).abs().amax(-1), (cached + quat).abs().amax(-1)) < 1e-5
    return valid


@contextmanager
def real_steps(env):
    """Bind one FRAME_END callback for the entire collection lifetime."""
    command = env.command_manager.get_state("motion_command")
    joint_control = env.action_manager.get_term("joint_control")
    frame_end = None

    def capture():
        # FRAME_END follows the last physics substep and precedes resets, clip changes and pushes.
        nonlocal frame_end
        frame_end = physical_state(env), joint_control.processed_actions.clone()

    @torch.no_grad()
    def step(action: Tensor):
        nonlocal frame_end
        state = physical_state(env)
        transition = TensorDict({
            "state": state, "reference_frame": command.time_steps.clone(),
            "episode_step": env.episode_length_buf.clone(), "previous_action": env.action_manager.action.clone(),
            "aligned_pos_w": command.body_pos_relative_w.clone(),
            "aligned_quat_w": command.body_quat_relative_w.clone(),
            "observation_valid": observation_valid(env, state),
        }, batch_size=[env.num_envs])
        obs, reward, done, extras = env.step({"actions": action})
        transition["next_state"], transition["control"] = frame_end
        frame_end = None

        # WBT clears reset refresh flags before applying the pushes that start new physics windows.
        done = done.bool()
        timeout = env.time_out_buf
        transition["terminated"] = done & ~timeout
        interrupted = timeout | command.motion_end_reset | env.need_to_refresh_envs
        transition["truncated"] = interrupted & ~transition["terminated"]
        return obs["actor_obs"], transition, reward, done, extras

    hook = env.simulator.hooks.add(Phase.FRAME_END, capture)
    try:
        yield step
    finally:
        hook.remove()


def episode_metrics(env, step, done, extras):
    """Use WBT's real tracking errors and completed episodes, including rewards before replay prefill."""
    metrics = {f"Env/{key.removeprefix('motion/')}": value.mean() for key, value in extras["to_log"].items()
               if key.startswith("motion/")}
    episode = extras["episode"]
    completed = len(next(iter(episode.values())))
    if completed:
        # PHP reports each weighted episode sum divided by the configured duration in seconds.
        metrics.update({f"Env/{key}": value for key, value in episode.items()})
        metrics["Train/mean_reward"] = sum(episode.values()) * env.max_episode_length_s
        ids = done.nonzero().flatten()
        metrics["Train/mean_episode_length"] = step["episode_step"][ids].float() + 1
        metrics["Episode/termination_rate"] = step["terminated"][ids].float()
        metrics["Episode/timeout_rate"] = env.time_out_buf[ids].float()
    return metrics, completed
