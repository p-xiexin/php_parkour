"""SuperVisualMimic PHP5 settings for the Holosoma G1 task."""

from dataclasses import replace
from pathlib import Path

import torch
from holosoma.config_types.command import CommandTermCfg
from holosoma.config_types.randomization import RandomizationTermCfg
from holosoma.config_types.termination import TerminationTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.utils.rotations import quat_apply
from torch import Tensor
from wbt_training.utils.isaacsim_clock import use_php_isaacsim

from .body import load_tree
from .env import foot_friction_norm, foot_materials, step_wbt, wbt_experiment
from .scene import prepare_php5_scene


def _link_velocity(v_com_w, omega_w, quat_w_b, com_b):
    """Isaac reports linear velocity at the COM. Motion targets use the link origin."""
    offset_w = quat_apply(quat_w_b, com_b, w_last=True)
    return v_com_w - torch.linalg.cross(omega_w, offset_w)


class PHP5MotionCommand(MotionCommand):
    """Expose link velocities to the policy and support fixed-frame evaluation."""

    def setup(self):
        super().setup()
        self.tree = load_tree(self._env)
        self._rebuild_reference(self.cfg.params["num_variants"])
        # Tracking and imagined references stop at the same inclusive clip boundary.
        ends = self.motion.motion_ends.nonzero().flatten()
        lengths = ends.diff(prepend=ends.new_tensor([-1]))
        self.last_frame = ends.repeat_interleave(lengths, output_size=self.motion.time_step_total)

        sim = self._env.simulator
        # Startup DR is static. Avoid reading the PhysX COM table back from the CPU on every step.
        com_b = sim._robot.root_physx_view.get_coms().to(self.device)[..., :3]
        self.root_com_b = com_b[:, 0]
        self.torso_com_b = com_b[:, sim._robot.body_names.index(self._env.robot_config.torso_name)]
        self.tracked_com_b = com_b[:, sim.body_ids][:, self.tracked_body_indexes]
        self.ref_tracked_index = self.motion_cfg.body_names_to_track.index(self.motion_cfg.body_name_ref[0])
        self.evaluation = self.cfg.params["evaluation"]
        if self.evaluation:
            self.start_frames = torch.zeros_like(self.time_steps)

    def _rebuild_reference(self, num_variants: int):
        """Compute link poses and twists once on the shared PHP timeline, then place each variant."""
        from ..geom import forward_kinematics

        motion = self.motion
        n = motion.time_step_total // num_variants
        root_id = self._root_body_index_in_motion
        root = torch.cat((torch.zeros_like(motion._body_pos_w[:n, root_id]), motion._body_quat_w[:n, root_id],
                          motion._body_lin_vel_w[:n, root_id], motion._body_ang_vel_w[:n, root_id]), -1)
        ids = torch.tensor([self.tree.body_names.index(k) for k in self.motion_cfg.body_names_to_track],
                           device=self.device)
        joints = self._joint_indexes_in_motion
        pos, quat, vel, omega = forward_kinematics(
            self.tree, root, motion._joint_pos[:n, joints], motion._joint_vel[:n, joints], ids,
            torch.zeros_like(self.tree.com_b),
        )
        bodies = self._tracked_body_indexes_in_motion
        for start in range(0, motion.time_step_total, n):
            rows = slice(start, start + n)
            motion._body_pos_w[rows, bodies] = pos + motion._body_pos_w[rows, root_id, None]
            motion._body_quat_w[rows, bodies] = quat
            motion._body_lin_vel_w[rows, bodies] = vel
            motion._body_ang_vel_w[rows, bodies] = omega

    def root_link_velocity(self):
        return _link_velocity(self.robot_root_lin_vel_w, self.robot_root_ang_vel_w,
                              self.robot_root_quat_w, self.root_com_b)

    @property
    def robot_ref_lin_vel_w(self):
        return _link_velocity(super().robot_ref_lin_vel_w, self.robot_ref_ang_vel_w,
                              self.robot_ref_quat_w, self.tracked_com_b[:, self.ref_tracked_index])

    @property
    def robot_body_lin_vel_w(self):
        return _link_velocity(super().robot_body_lin_vel_w, self.robot_body_ang_vel_w,
                              self.robot_body_quat_w, self.tracked_com_b)

    def reset(self, env_ids):
        env_ids = self._ensure_index_tensor(env_ids)
        if not len(env_ids):
            return
        sim = self._env.simulator
        if self.evaluation:
            self.time_steps[env_ids] = self.start_frames[env_ids]
            root = torch.cat((self.root_pos_w, self.root_quat_w, self.root_lin_vel_w, self.root_ang_vel_w), -1)
            sim.robot_root_states[env_ids] = root[env_ids]
            sim.dof_pos[env_ids] = self.joint_pos[env_ids]
            sim.dof_vel[env_ids] = self.joint_vel[env_ids]
            self.body_pos_relative_w[env_ids] = self.body_pos_w[env_ids]
            self.body_quat_relative_w[env_ids] = self.body_quat_w[env_ids]
        else:
            super().reset(env_ids)
        # Motion files store link velocities. Isaac's root-state setter expects v_COM = v_link + ω × r.
        root = sim.robot_root_states[env_ids]
        offset_w = quat_apply(root[:, 3:7], self.root_com_b[env_ids], w_last=True)
        sim.robot_root_states[env_ids, 7:10] = root[:, 7:10] + torch.linalg.cross(root[:, 10:13], offset_w)

    def set_reference(self, reference: Tensor):
        """Align the selected evaluation frame to the current robot before the action."""
        from ..geom.rotations import align_reference, quat_inverse, quat_mul, yaw_angle

        self.time_steps.copy_(reference)
        pos, quat = self.body_pos_w, self.body_quat_w
        anchor = self.ref_tracked_index
        delta = quat_mul(self.robot_ref_quat_w, quat_inverse(quat[:, anchor]))
        self.body_pos_relative_w, self.body_quat_relative_w = align_reference(
            pos, quat, anchor, self.robot_ref_pos_w, yaw_angle(delta),
        )


def tracking_error(root_pos, root_quat, ref_pos, ref_quat, *, height, tilt, distance):
    """Largest normalized pelvis error. Quaternions use xyzw throughout G1."""
    delta = root_pos - ref_pos
    # SuperVisualMimic, WorldModelEnv._compute_term_prob. Gravity z is 2(x²+y²)−1.
    gravity_z = 2 * (root_quat[..., :2].square().sum(-1) - ref_quat[..., :2].square().sum(-1))
    worst = torch.maximum(delta[..., 2].abs() / height, gravity_z.abs() / tilt)
    return torch.maximum(worst, delta.norm(dim=-1) / distance)


def bad_tracking(env, **thresholds):
    command = env.command_manager.get_state("motion_command")
    error = tracking_error(command.robot_ref_pos_w, command.robot_ref_quat_w,
                           command.ref_pos_w, command.ref_quat_w, **thresholds)
    return error > 1.


def motion_end(env):
    """The action taken on the last reference frame completes the clip."""
    command = env.command_manager.get_state("motion_command")
    return command.motion.motion_ends[command.time_steps]


def randomize_foot_friction(env, sampler, *, static_friction_range, enabled):
    """Apply the same friction to both feet without modifying other links."""
    materials, feet = foot_materials(env)
    ids = torch.arange(env.num_envs, device="cpu")
    if enabled:
        mu = sampler.draw(static_friction_range, env_ids=ids, device="cpu")
        materials[:, feet, :2] = mu[:, None, None]
    else:
        materials[:, feet, :2] = 1.  # SuperVisualMimic evaluation fixes both friction coefficients.
    env.simulator._robot.root_physx_view.set_material_properties(materials, ids)


def php5_settings(preset, num_variants: int, evaluation: bool, *, wbt_actor: bool = False):
    """Apply PHP5 episode rules while preserving the policy's observation and action convention."""
    command = preset.command
    term = command.setup_terms["motion_command"]
    motion = term.params["motion_config"]
    # Velocity perturbations apply at reset only. No pushes or motor delays during the episode.
    noise = replace(motion.noise_to_initial_pose, root_lin_vel=[.5, .5, .2], root_ang_vel=[.52, .52, .78],
                    overall_noise_scale=0. if evaluation else 1.)
    motion = replace(motion, noise_to_initial_pose=noise, use_adaptive_timesteps_sampler=not evaluation,
                     resample_on_motion_end=False)
    func = "supermimic.g1.php5:PHP5MotionCommand"
    hook = {"motion_command": CommandTermCfg(func=func)}
    params = {"motion_config": motion, "evaluation": evaluation, "num_variants": num_variants}
    # Evaluation selects each reference explicitly. WBT only advances the clock during training.
    command = replace(command, setup_terms={"motion_command": replace(term, func=func, params=params)},
                      reset_terms=hook, step_terms={} if evaluation else hook)

    setup = dict(preset.randomization.setup_terms)
    setup.pop("randomize_robot_rigid_body_material_startup")
    setup["foot_friction"] = RandomizationTermCfg(
        func="supermimic.g1.php5:randomize_foot_friction",
        params={"static_friction_range": [.3, 1.2], "enabled": not evaluation},
    )
    for name in ("push_randomizer_state", "randomize_base_com_startup", "setup_dof_pos_bias"):
        term = setup[name]
        params = dict(term.params, enabled=not evaluation and name != "push_randomizer_state")
        if name == "setup_dof_pos_bias":
            params["dof_pos_bias_additive_overrides"] = {}
        setup[name] = replace(term, params=params)
    randomization = replace(preset.randomization, setup_terms=setup, step_terms={})
    control = preset.robot.control
    obs = replace(preset.observation.groups["actor_obs"], enable_noise=False)
    if not wbt_actor:
        # The depth policy constructs its own sensor history and sends unclipped actions.
        control = replace(control, clip_actions=False)
        obs = replace(obs, terms={"actions": obs.terms["actions"]})
    robot = replace(preset.robot, control=control, soft_dof_pos_limit=.9)
    rewards = dict(preset.reward.terms)
    rewards.pop("undesired_contacts")
    for key, weight in (("motion_global_ref_position_error_exp", .5), ("motion_global_ref_orientation_error_exp", .5),
                        ("limits_dof_pos", -2.)):
        rewards[key] = replace(rewards[key], weight=weight)

    terms = {
        "timeout": preset.termination.terms["timeout"],
        "motion_end": TerminationTermCfg(func="supermimic.g1.php5:motion_end", is_timeout=True),
        "bad_tracking": TerminationTermCfg(func="supermimic.g1.php5:bad_tracking",
                                           params={"height": .25, "tilt": .8, "distance": 1.}),
    }
    return replace(preset, command=command, robot=robot, randomization=randomization,
                   observation=replace(preset.observation, groups={"actor_obs": obs}),
                   reward=replace(preset.reward, terms=rewards),
                   termination=replace(preset.termination, terms={} if evaluation else terms))


def build_experiment(cfg, folder: Path, *, evaluation: bool = False, wbt_actor: bool = False):
    """Bind the PHP5 split and its simulator settings before Isaac starts."""
    preset = wbt_experiment(cfg, folder)
    scene = prepare_php5_scene(cfg.holosoma, folder, evaluation=evaluation)
    variants = len(scene.bounds) // len(scene.clip_names)
    experiment = use_php_isaacsim(php5_settings(preset, variants, evaluation, wbt_actor=wbt_actor))
    if evaluation:
        # Run the clock and commander on each held-out terrain variant in parallel.
        experiment = replace(experiment, training=replace(experiment.training, num_envs=2 * len(scene.boxes)))
    return experiment, scene


@torch.no_grad()
def physical_parameters(env) -> Tensor:
    """SuperVisualMimic simulation context in friction, torso COM, encoder bias order."""
    setup = env.randomization_manager.cfg.setup_terms
    mu_norm = foot_friction_norm(env, setup["foot_friction"].params["static_friction_range"])
    # CoMOffsetSpec includes the torso's nominal offset as well as the randomized displacement.
    com = env.command_manager.get_state("motion_command").torso_com_b
    ranges = setup["randomize_base_com_startup"].params["base_com_range"]
    com_norm = com / com.new_tensor([ranges[axis][1] for axis in "xyz"])
    bias_range = setup["setup_dof_pos_bias"].params["dof_pos_bias_range"]
    bias_norm = (env.default_dof_pos_base - env.default_dof_pos) / bias_range[1]
    return torch.cat((mu_norm, com_norm, bias_norm), -1)


def physical_state(env) -> Tensor:
    """Measure both position and velocity at the root link origin."""
    sim = env.simulator
    root = sim.robot_root_states[:, :]
    command = env.command_manager.get_state("motion_command")
    return torch.cat((root[:, :7], command.root_link_velocity(), root[:, 10:], sim.dof_pos, sim.dof_vel), -1)


@torch.no_grad()
def reset_env(env):
    """Reset all poses without the extra zero-action simulation step in WBT.reset_all()."""
    command = env.command_manager.get_state("motion_command")
    ids = torch.arange(env.num_envs, device=env.device)
    env.reset_envs_idx(ids)
    env._refresh_envs_after_reset(ids)
    # mjlab advances the training reference on reset. Evaluation starts at the requested frame.
    if not command.evaluation:
        command.step()
    elif "height_scan" in env.observation_manager.cfg.groups["actor_obs"].terms:
        # The first scan must see the reset pose without advancing physics.
        sim = env.simulator
        sim.sim.forward()
        scanner = sim.scene.sensors["height_scanner"]
        scanner.reset(ids)
        scanner.update(0., force_recompute=True)
        sim.refresh_sim_tensors()
        env._pre_compute_observations_callback()


@torch.no_grad()
def step_env(env, action: Tensor, state: Tensor):
    """Record one causal frame. Replay uses the following frame for dynamics supervision."""
    command = env.command_manager.get_state("motion_command")
    # Encoder bias enters the physics context, so the recorded PD target is nominal.
    control = env.default_dof_pos_base + env.action_scales * action
    _, transition, reward, done, extras = step_wbt(env, command, state, action)
    transition["control"] = control

    # The last frame truncates the episode even if the time limit falls on the same step.
    frame = transition["reference_frame"]
    clip_end = command.motion.motion_ends[frame]
    command.adaptive_timesteps_sampler.record(
        frame, reward, transition["terminated"], clip_end, env.time_out_buf & ~clip_end,
    )
    return transition, done, extras
