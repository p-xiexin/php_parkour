"""G1 tracking on the Holosoma robot and terrain."""

import torch
from hydra.utils import instantiate
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from thirdparty.supermimic import ActorStep, MimicModel

from ... import NUM_JOINTS
from ...g1.scene import Scene
from ...geom import KinematicTree, forward_kinematics, integrate_state
from .. import CANONICAL_STATE_DIM
from ..norm import RunningNorm
from ..tracking import canonical_state
from .observation import Context, Frame, height_scan, policy_observations, scan_grids, terrain_patch


def teacher_policy(actor, env, _scene, weights):
    """Run the exported EMA on the WBT observation for the selected reference frame."""
    actor.load_state_dict(weights["policy"])
    observations = env.observation_manager
    clip = observations.cfg.clip_observations

    def act(_state, _direction):
        obs = observations.compute_group("actor_obs", modify_history=False)
        return actor(obs.clamp(-clip, clip))

    return act


class G1Model(MimicModel):
    """Read the WBT robot and control settings once. Rollouts use only the supplied context."""

    def __init__(self, cfg, env, scene: Scene, tree: KinematicTree) -> None:
        super().__init__(
            actor=instantiate(cfg.actor),
            critic=instantiate(cfg.critic),
            wm=instantiate(cfg.world_model),
        )
        self.state_normalizer = RunningNorm(CANONICAL_STATE_DIM)
        self.target_normalizer = RunningNorm(NUM_JOINTS)
        self.bf16 = cfg.bf16

        # FK selects links in motion order. All downstream indices refer to this reduced set.
        self.tree = tree
        motion = env.command_manager.get_state("motion_command").motion_cfg
        tracked = motion.body_names_to_track
        self.anchor_id = tracked.index(motion.body_name_ref[0])
        body_ids = [tree.body_names.index(name) for name in tracked]
        self.register_buffer("body_ids", torch.tensor(body_ids), persistent=False)

        self.register_buffer("boxes", scene.boxes, persistent=False)
        self.register_buffer("bounds", scene.bounds, persistent=False)
        wm_grid, actor_grid = scan_grids()
        self.register_buffer("wm_grid", wm_grid, persistent=False)
        self.register_buffer("actor_grid", actor_grid, persistent=False)

        # Holosoma concatenates each group in alphabetical term order.
        actor_obs = env.observation_manager.cfg.groups["actor_obs"]
        self.term_names = tuple(sorted(actor_obs.terms))
        self.actor_noise = tuple(actor_obs.terms[k].noise for k in self.term_names) if actor_obs.enable_noise else ()

        control = env.robot_config.control
        self.dt = float(env.dt)
        self.physics_substeps = env.simulator.simulator_config.sim.control_decimation_steps
        self.action_clip = control.action_clip_value if control.clip_actions else float("inf")
        self.register_buffer("action_scale", env.action_scales, persistent=False)
        self.to(env.device)

    @torch.no_grad()
    def update_stats(self, state: Tensor, applied_targets: Tensor) -> None:
        """Update statistics once per newly collected real transition, before sampling."""
        self.state_normalizer.update(canonical_state(state))
        self.target_normalizer.update(applied_targets)

    def observe(self, state: Tensor, memory: Tensor, context: Context) -> Frame:
        """Share one FK result and one policy scan across the actor, critic and reward."""
        previous_action = memory
        root, q, qd = state.split((13, NUM_JOINTS, NUM_JOINTS), -1)
        bodies = forward_kinematics(self.tree, root, q, qd, self.body_ids, context.com_b)
        h_scan = height_scan(state, context.env_origin, context.scene_id, self.boxes, self.bounds, self.actor_grid)
        terms, obs_v = policy_observations(
            state, previous_action, context, bodies, h_scan, self.anchor_id, self.term_names,
        )
        return Frame(terms, obs_v, state, previous_action, bodies, context)

    def act(self, frame: Frame) -> ActorStep:
        """Delay only the PD command. Reward and memory use the current raw action."""
        # The terminal bootstrap never calls act(), so it consumes no noise draws.
        terms = frame.actor_terms
        if self.actor.training and self.actor_noise:
            terms = tuple(x + (2 * torch.rand_like(x) - 1) * scale if scale > 0 else x
                          for x, scale in zip(terms, self.actor_noise, strict=True))
        action = self.actor(torch.cat(terms, -1).clamp(-100., 100.))
        if action.shape != frame.previous_action.shape:
            raise ValueError("The actor must produce one action per joint and environment")

        # Keep the gradient to the previous Actor output on delayed trajectories.
        applied = action
        if self.actor.training:
            applied = torch.where(frame.context.delay_action, frame.previous_action, action)
        applied = applied.clamp(-self.action_clip, self.action_clip)
        targets = frame.context.default_joint_pos + self.action_scale * applied
        return ActorStep(action, targets, memory=action)

    def _state_dot(self, state: Tensor, control: Tensor, context: Context) -> Tensor:
        terrain = terrain_patch(state, context.env_origin, context.scene_id, self.boxes, self.bounds, self.wm_grid)
        state_norm = self.state_normalizer(canonical_state(state))
        targets_norm = self.target_normalizer(control)
        with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=self.bf16 and state.is_cuda):
            return self.wm(state_norm, targets_norm, terrain, context.physics_norm)

    def transition(self, state: Tensor, control: Tensor, context: Context) -> tuple[Tensor, Tensor]:
        """Replay and imagination share the same transition under applied PD targets."""
        # A singleton control would silently broadcast against all 29 normalization channels.
        if control.shape != (*state.shape[:-1], NUM_JOINTS):
            raise ValueError("Each predicted state needs one set of applied PD targets")

        # Recompute deterministic dynamics during the actor backward pass, never observation noise.
        if control.requires_grad:
            state_dot = checkpoint(self._state_dot, state, control, context,
                                   use_reentrant=False, preserve_rng_state=False)
        else:
            state_dot = self._state_dot(state, control, context)

        state_next = integrate_state(state, state_dot.float(), dt=self.dt, physics_substeps=self.physics_substeps,
                                     root_com_b=context.com_b[..., 0, :])
        # The supervised prediction is the entire recurrent state.
        return state_next, state_next
