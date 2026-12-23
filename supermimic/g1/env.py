"""Launch Holosoma WBT, configure the PHP teacher and collect G1 transitions."""

import traceback
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
from holosoma.config_types.command import CommandTermCfg
from holosoma.config_types.reward import RewardTermCfg
from holosoma.config_types.terrain import MeshType
from holosoma.config_values.logger import disabled
from holosoma.simulator.base_simulator.hooks import Phase
from holosoma.utils.average_meters import TensorAverageMeterDict
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment
from hydra.utils import instantiate
from tensordict import TensorDict
from torch import Tensor
from wbt_training.config_values import experiment as presets
from wbt_training.utils.isaacsim_clock import use_php_isaacsim

from .scene import prepare_scene

if TYPE_CHECKING:
    from ..geom import KinematicTree


@contextmanager
def simulation(cfg):
    """Load task assets and initialize IsaacSim before importing the model's Warp kernels."""
    app = None
    try:
        # MotionLoader and the terrain manager read these files once during setup.
        with TemporaryDirectory(prefix="g1-wbt-") as folder:
            experiment, scene = instantiate(cfg.task, cfg, Path(folder))
            env, _, app = setup_simulation_environment(experiment)

        yield env, scene
    except BaseException:
        # Isaac shutdown can terminate the interpreter before Hydra prints the traceback.
        traceback.print_exc()
        raise
    finally:
        if app is not None:
            close_simulation_app(app)


def standing_error(q, ref, *, leg_count, body_ids, linear_speed, angular_speed):
    """Track the reference legs only while the reference pelvis, ankles and legs are still."""
    # STOP can start during the final stride. Never gate the penalty on the robot's own motion.
    v, omega = ref.body_lin_vel_w, ref.body_ang_vel_w
    still = ref.joint_vel[..., :leg_count].abs().amax(-1) < angular_speed
    for i in body_ids:
        still = still & (v[..., i, :].square().sum(-1) < linear_speed**2)
        still = still & (omega[..., i, :].square().sum(-1) < angular_speed**2)
    error = q[..., :leg_count] - ref.joint_pos[..., :leg_count]
    return still * error.square().sum(-1)


def stand_still(env, **params):
    """Holosoma applies weight and dt after evaluating this term."""
    return standing_error(env.simulator.dof_pos, env.command_manager.get_state("motion_command"), **params)


def prioritize_failure(env, env_ids):
    """Keep simultaneous tracking failures terminal before WBT clears its termination flags."""
    env.time_out_buf[env_ids] &= ~env.termination_manager.terminated[env_ids]


def refresh_after_motion_step(env):
    """Refresh only teleported poses before WBT reads the next Actor observation."""
    command = env.command_manager.get_state("motion_command")
    ids = (command.motion_end_reset | (env.episode_length_buf == 0)).nonzero().flatten()
    if ids.numel():
        # Clip changes follow WBT's root cache update. Final observations can also cache the old scan.
        env.base_quat[ids] = env.simulator.base_quat[ids]
        env.simulator.scene.sensors["height_scanner"].reset(ids)


def wbt_experiment(cfg, folder: Path):
    """Bind a packed motion timeline and collision mesh to the chosen PHP preset."""
    host = cfg.holosoma
    preset = getattr(presets, host.preset)
    if preset.robot.control.control_mode != "implicit_position_target":
        raise ValueError("G1 replay expects processed actions to be PD position targets")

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
    return replace(
        preset, training=training, command=replace(preset.command, setup_terms={**terms, "motion_command": command}),
        observation=replace(preset.observation, groups={"actor_obs": preset.observation.groups["actor_obs"]}),
        terrain=replace(preset.terrain, terrain_term=terrain), scene=replace(preset.scene, env_spacing=0.),
        logger=replace(disabled, base_dir=str(Path(cfg.output) / "holosoma")),
    )


def build_experiment(cfg, folder: Path):
    """Apply PHP teacher reset, push and reward settings."""
    host = cfg.holosoma
    preset = wbt_experiment(cfg, folder)
    # Holosoma rounds the interval bounds down to whole seconds before drawing.
    low, high = host.push_interval_s
    if not (1 <= low < high and low == int(low) and high == int(high)):
        raise ValueError("Holosoma push_interval_s requires integer bounds with 1 <= low < high")
    scene = prepare_scene(host, folder)
    failure = CommandTermCfg(func="supermimic.g1.env:prioritize_failure")
    refresh = CommandTermCfg(func="supermimic.g1.env:refresh_after_motion_step")
    commands = replace(preset.command,
                       reset_terms={**preset.command.reset_terms, "prioritize_failure": failure},
                       step_terms={**preset.command.step_terms, "refresh_after_motion_step": refresh})

    setup = preset.randomization.setup_terms
    push = setup["push_randomizer_state"]
    push = replace(push, params={**push.params, "push_interval_s": [low, high]})
    randomization = replace(preset.randomization, setup_terms={**setup, "push_randomizer_state": push})
    # The real reward manager and imagined reward share these tracking scales.
    rewards = dict(preset.reward.terms)
    for name, sigma in host.reward_sigmas.items():
        term = rewards[name]
        rewards[name] = replace(term, params={**term.params, "sigma": sigma})
    legs = preset.robot.lower_dof_names
    if preset.robot.dof_names[:len(legs)] != legs:
        raise ValueError("G1 standing reward requires the leg joints first in simulator order")
    bodies = ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link")
    motion = commands.setup_terms["motion_command"].params["motion_config"]
    rewards["stand_still"] = RewardTermCfg(
        func="supermimic.g1.env:stand_still", weight=host.standing.weight,
        params=dict(leg_count=len(legs), body_ids=tuple(motion.body_names_to_track.index(k) for k in bodies),
                    linear_speed=host.standing.linear_speed, angular_speed=host.standing.angular_speed),
    )
    experiment = replace(preset, command=commands, randomization=randomization,
                         reward=replace(preset.reward, terms=rewards))
    return use_php_isaacsim(experiment), scene


def foot_materials(env):
    """PhysX indexes materials by shape, not by link."""
    robot = env.simulator._robot
    view = robot.root_physx_view
    materials = view.get_material_properties()
    feet, offset = [], 0
    for name, path in zip(robot.body_names, view.link_paths[0], strict=True):
        count = robot._physics_sim_view.create_rigid_body_view(path).max_shapes
        if env.robot_config.foot_body_name in name:
            feet.extend(range(offset, offset + count))
        offset += count
    if not feet or offset != materials.shape[1]:
        raise ValueError("Cannot map G1 foot colliders to PhysX material slots")
    return materials, feet


def foot_friction_norm(env, static_friction_range) -> Tensor:
    """Normalize the measured mean static friction across both feet."""
    materials, feet = foot_materials(env)
    mu = materials[:, feet, 0].mean(dim=1, keepdim=True).to(env.device)
    lo, hi = static_friction_range
    return (2 * mu - lo - hi) / (hi - lo)


@torch.no_grad()
def physical_parameters(env, tree: "KinematicTree") -> tuple[Tensor, Tensor]:
    """Read startup randomization once. Return the 33 dynamics channels and COMs in FK order."""
    sim = env.simulator
    robot = sim._robot
    setup = env.randomization_manager.cfg.setup_terms
    material = setup["randomize_robot_rigid_body_material_startup"]
    mu_norm = foot_friction_norm(env, material.params["static_friction_range"])

    # The ankle overrides are additive to the base joint zero bias.
    bias = setup["setup_dof_pos_bias"].params
    base = bias["dof_pos_bias_range"][1]
    extra = bias["dof_pos_bias_additive_overrides"]
    scale = env.default_dof_pos.new_tensor([
        base + sum(bounds[1] for key, bounds in extra.items() if key in name) for name in env.dof_names
    ])
    bias_norm = (env.default_dof_pos_base - env.default_dof_pos) / scale

    # Keep nominal URDF COMs for fixed links absent from the articulation.
    measured = robot.root_physx_view.get_coms().to(env.device)[..., :3]
    torso = robot.body_names.index(env.robot_config.torso_name)
    com_b = tree.com_b.expand(env.num_envs, -1, -1).clone()
    for i, name in enumerate(robot.body_names):
        if name in tree.body_names:
            com_b[:, tree.body_names.index(name)] = measured[:, i]
    offset_b = measured[:, torso] - sim.default_coms.to(env.device)[:, torso, :3]
    return torch.cat((mu_norm, bias_norm, offset_b / .05), -1), com_b


def physical_state(env) -> Tensor:
    """Unclipped world state. Slice the Isaac root proxy before concatenation."""
    sim = env.simulator
    return torch.cat((sim.robot_root_states[:, :], sim.dof_pos, sim.dof_vel), -1)


@torch.no_grad()
def step_wbt(env, command, state: Tensor, action: Tensor):
    """Capture WBT metadata before step() mutates its buffers and report both boundaries."""
    torch._assert_async(torch.isfinite(action).all(), "Non-finite G1 action")
    transition = TensorDict({
        "state": state, "reference_frame": command.time_steps.clone(),
        "previous_action": env.action_manager.action.clone(), "episode_step": env.episode_length_buf.clone(),
    }, batch_size=[env.num_envs])
    obs, reward, done, extras = env.step({"actions": action})
    done = done.bool()
    transition["terminated"] = done & ~env.time_out_buf
    # Pushes break physical continuity without resetting sensor history.
    transition["history_end"] = done | command.motion_end_reset
    transition["physics_end"] = transition["history_end"] | env.need_to_refresh_envs
    return obs, transition, reward, done, extras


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
        aligned_pos = command.body_pos_relative_w.clone()
        aligned_quat = command.body_quat_relative_w.clone()
        obs, transition, reward, done, extras = step_wbt(env, command, physical_state(env), action)
        transition["aligned_pos_w"], transition["aligned_quat_w"] = aligned_pos, aligned_quat
        transition["next_state"], transition["control"] = frame_end
        frame_end = None

        # A wrap after an episode reset belongs to the new clip.
        command.adaptive_timesteps_sampler.record(
            transition["reference_frame"], reward, transition["terminated"],
            command.motion_end_reset & ~done, env.time_out_buf,
        )
        return obs["actor_obs"], transition, done, extras

    hook = env.simulator.hooks.add(Phase.FRAME_END, capture)
    try:
        yield step
    finally:
        hook.remove()


class TaskStats:
    """Aggregate WBT episodes and per-source sampling counts between log writes."""

    def __init__(self, names: list[str], motion_idxs: Tensor, max_episode_length_s: float):
        self.names = names
        self.task = motion_idxs
        self.counts = motion_idxs.new_zeros((len(names), 3))
        self.max_episode_length_s = max_episode_length_s
        self.metrics = TensorAverageMeterDict()
        self.completed = 0
        self.recent_episodes = torch.empty((0, 2), device=motion_idxs.device)

    def collect(self, step, done, extras, *, prefill=False):
        ids = self.task[step["reference_frame"]]
        self.counts[:, 0].scatter_add_(0, ids, torch.ones_like(ids))
        self.counts[:, 1].scatter_add_(0, ids, step["terminated"].long())
        if prefill:
            return

        self.metrics.add({f"Env/{k.removeprefix('motion/')}": v.mean() for k, v in extras["to_log"].items()
                          if k.startswith("motion/")})
        finished = done.nonzero().flatten()
        if not len(finished):
            return

        episode = extras["episode"]
        self.metrics.add({f"Env/{k}": v for k, v in episode.items()})
        failed = step["terminated"][finished]
        self.metrics.add({
            "Episode/termination_rate": failed.float(),
            "Episode/timeout_rate": (~failed).float(),
        })
        # PHP divides each weighted episode sum by the configured duration in seconds.
        returns = sum(episode.values()) * self.max_episode_length_s
        lengths = step["episode_step"][finished].float() + 1
        episodes = torch.stack((returns, lengths), dim=1)
        self.recent_episodes = torch.cat((self.recent_episodes, episodes))[-100:]
        self.completed += len(finished)

    def imagine(self, starts):
        ids = self.task[starts["reference_frame"]]
        self.counts[:, 2].scatter_add_(0, ids, torch.ones_like(ids))

    def flush(self):
        metrics = self.metrics.mean_and_clear()
        metrics["Episode/completed"] = self.completed
        self.completed = 0
        if len(self.recent_episodes):
            metrics["Train/mean_reward"], metrics["Train/mean_episode_length"] = self.recent_episodes.mean(0)
        for name, (samples, failures, starts) in zip(self.names, self.counts.tolist(), strict=True):
            metrics[f"Env/{name}_samples"] = samples
            metrics[f"Env/{name}_failures"] = failures
            metrics[f"Imagine/{name}_starts"] = starts
        self.counts.zero_()
        return metrics
