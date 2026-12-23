"""G1 tracking and visual control with shared differentiable terrain probes."""

from typing import NamedTuple

import torch
from hydra.utils import instantiate
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from thirdparty.supermimic import ActorStep, MimicModel

from ... import NUM_JOINTS
from ...g1.body import TERRAIN_PROBES
from ...g1.scene import PHP5Scene
from ...geom import forward_kinematics, integrate_state
from ...geom.probes import signed_distance
from ...geom.rotations import quat_apply, quat_rotate_inverse
from .. import CANONICAL_STATE_DIM
from ..norm import RunningNorm
from ..tracking import canonical_state
from .observation import Context, SensorHistory, VisualInputs, tracker_goal


def depth_policy(actor, env, scene: PHP5Scene, weights, *, sensors):
    """Run only the depth branch, starting with fresh sensor history for each snapshot."""
    actor.load_state_dict({k.removeprefix("actor."): v for k, v in weights["model"].items() if k.startswith("actor.")})
    vision = VisualInputs(sensors, env, scene.direction, scene.boxes)
    vision.share = 0.
    command = env.command_manager.get_state("motion_command")
    slots = torch.arange(len(scene.boxes), device=env.device).repeat(2)
    context = Context(env.simulator.scene.env_origins, slots, None, command.time_steps)
    history = None

    def act(state, direction):
        nonlocal history
        sensor = vision.proprioception(state, env.action_manager.action, env.default_dof_pos)
        action, history, _ = vision.act(actor, state, sensor, context, history, direction=direction)
        return action

    return act


class VisualFrame(NamedTuple):
    state: Tensor
    previous_action: Tensor
    history: SensorHistory
    context: Context
    bodies: tuple[Tensor, Tensor, Tensor, Tensor]
    goal: Tensor
    terrain: Tensor
    obs_v: Tensor


class VisualControl(NamedTuple):
    targets: Tensor
    terrain: Tensor


class G1VisualModel(MimicModel):
    """Tracking and depth share the controller, the world model and a privileged critic."""

    def __init__(self, cfg, env, scene: PHP5Scene) -> None:
        super().__init__(actor=instantiate(cfg.actor), critic=instantiate(cfg.critic), wm=instantiate(cfg.world_model))
        self.state_normalizer = RunningNorm(CANONICAL_STATE_DIM)
        self.target_normalizer = RunningNorm(NUM_JOINTS)
        self.dt = float(env.dt)
        self.physics_substeps = env.simulator.simulator_config.sim.control_decimation_steps
        self.register_buffer("action_scale", env.action_scales, persistent=False)
        self.register_buffer("action_offset", env.default_dof_pos_base[0], persistent=False)

        command = env.command_manager.get_state("motion_command")
        self.tree = command.tree
        # SuperVisualMimic uses link-origin twists, including the floating base.
        self.link_origins = torch.zeros_like(self.tree.com_b)
        self.boxes = scene.boxes.to(env.device)
        self.vision = VisualInputs(cfg.visual, env, scene.direction, self.boxes)

        # One FK pass in imagination. Tracked bodies come first in the reward's motion order.
        links = list(command.motion_cfg.body_names_to_track)
        self.num_tracked = len(links)
        links.extend(name for name, _ in TERRAIN_PROBES if name not in links)
        self.body_ids = torch.tensor([self.tree.body_names.index(name) for name in links], device=env.device)
        rows = [links.index(name) for name, points in TERRAIN_PROBES for _ in points]
        self.probe_rows = torch.tensor(rows, device=env.device)
        spheres = torch.tensor([point for _, points in TERRAIN_PROBES for point in points], device=env.device)
        self.local_points, self.radii = spheres[:, :3], spheres[:, 3]
        self.to(env.device)

    @torch.no_grad()
    def update_stats(self, state: Tensor, applied_targets: Tensor) -> None:
        """Normalize only the two input blocks measured in physical units."""
        self.state_normalizer.update(canonical_state(state))
        self.target_normalizer.update(applied_targets)

    def _geometry(self, state: Tensor, context: Context):
        root, q, qd = state.split((13, NUM_JOINTS, NUM_JOINTS), -1)
        bodies = forward_kinematics(self.tree, root, q, qd, self.body_ids, self.link_origins)
        pos_w, quat_w_link = bodies[:2]
        points = pos_w[:, self.probe_rows] + quat_apply(quat_w_link[:, self.probe_rows], self.local_points)
        points = points - context.env_origin[:, None]
        dist, normal_w = signed_distance(points, self.boxes[context.scene_id])

        # SuperVisualMimic, Sec. 3.2, Eq. (2). All clearances precede the attenuated body-frame normals.
        clearance = ((dist - self.radii) / .25).clamp(-1., 1.)
        fade = (1. - clearance).clamp(0., 1.)
        normal_b = quat_rotate_inverse(root[:, None, 3:7], normal_w) * fade[..., None]
        terrain = torch.cat((clearance, normal_b.flatten(1)), -1)
        return tuple(x[:, :self.num_tracked] for x in bodies), terrain

    def observe(self, state: Tensor, memory: tuple[Tensor, SensorHistory], context: Context) -> VisualFrame:
        previous_action, history = memory
        bodies, terrain = self._geometry(state, context)
        goal = tracker_goal(self.vision.goals, state, context.reference_frame, context.env_origin)
        # The bootstrap differentiates through the clean state, relative goal and terrain.
        obs_v = torch.cat((canonical_state(state), goal, context.physics_norm, terrain), -1)
        return VisualFrame(state, previous_action, history, context, bodies, goal, terrain, obs_v)

    def act(self, frame: VisualFrame) -> ActorStep:
        # The real encoder carries its bias. The imagined sensor uses the nominal joint offsets.
        sensor = self.vision.proprioception(frame.state, frame.previous_action, self.action_offset)
        action, history, bc = self.vision.act(
            self.actor, frame.state, sensor, frame.context, frame.history, goal=frame.goal,
        )
        targets = self.action_offset + self.action_scale * action
        return ActorStep(action, VisualControl(targets, frame.terrain), memory=(action, history), auxiliary=bc)

    def transition(self, state: Tensor, control: Tensor | VisualControl, context: Context) -> tuple[Tensor, Tensor]:
        """Replay supplies nominal PD targets. Imagination also supplies this state's probe readings."""
        if isinstance(control, Tensor):
            # SuperVisualMimic, Sec. 3.2, Eq. (3). Re-query at each predicted pose, never at the label.
            _, terrain = self._geometry(state, context)
            targets = control
        else:
            targets, terrain = control
        state_norm = self.state_normalizer(canonical_state(state))
        inputs = state_norm, self.target_normalizer(targets), context.physics_norm, terrain
        # Predict the velocity increment and integrate it (SuperVisualMimic, Sec. 3.2, Eq. (1)).
        if targets.requires_grad:
            state_dot = checkpoint(self.wm, *inputs, use_reentrant=False, preserve_rng_state=False)
        else:
            state_dot = self.wm(*inputs)
        state_next = integrate_state(state, state_dot, dt=self.dt, physics_substeps=self.physics_substeps)
        return state_next, state_next
