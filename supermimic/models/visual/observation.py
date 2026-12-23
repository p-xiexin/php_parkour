"""The same causal G1 sensor stream drives real collection and imagined actions."""

from typing import NamedTuple

import torch
from holosoma.managers.command.terms.wbt import MotionLoader
from torch import Tensor

from ...g1.body import DEPTH_CAPSULES
from ...g1.sampler import Reference
from ...geom.raycast import DepthCamera
from ...geom.rotations import quat_apply, quat_inverse, quat_mul, quat_rotate_inverse, quat_to_matrix


HISTORY_LENGTH = 10


class Context(NamedTuple):
    """The frame index selects the tracker goal and the current direction command."""

    env_origin: Tensor
    scene_id: Tensor
    physics_norm: Tensor | None
    reference_frame: Tensor
    reference: Reference | None = None


class SensorHistory(NamedTuple):
    """Past samples only. The latest state is appended when the policy acts."""

    proprio: Tensor                 # [B, 9, 93], oldest first
    states: Tensor                  # [B_vision, max_lag, 71]
    camera_noise: Tensor            # Fixed over the episode or rollout.
    restart: Tensor | None = None   # Repeat the first observation, including its noise.


class TrackerTargets(NamedTuple):
    motion: MotionLoader
    root_pos_w: Tensor
    root_quat_w: Tensor
    last_frame: Tensor
    offsets: Tensor


def tracker_targets(command) -> TrackerTargets:
    """Keep pelvis views and clip limits instead of materializing every ten-frame window."""
    motion, last_frame = command.motion, command.last_frame
    root = command._root_body_index_in_motion
    offsets = torch.arange(10, device=last_frame.device) * 5
    return TrackerTargets(motion, motion._body_pos_w[:, root], motion._body_quat_w[:, root], last_frame, offsets)


def tracker_goal(goals: TrackerTargets, state: Tensor, frame_ids: Tensor, env_origin: Tensor) -> Tensor:
    """Gather 10 reference frames at 100 ms intervals, holding the final pose within each clip."""
    ids = torch.minimum(frame_ids[:, None] + goals.offsets, goals.last_frame[frame_ids, None])
    times = ids.flatten()
    q, qd = goals.motion.get_joint_pos(times), goals.motion.get_joint_vel(times)
    joints = torch.cat((q, qd), -1).reshape(len(frame_ids), -1)

    # Express all ten targets in the current pelvis frame, including during backpropagation.
    quat_b_w = quat_inverse(state[:, None, 3:7])
    pos_ref_b = quat_apply(quat_b_w, goals.root_pos_w[ids] + (env_origin - state[:, :3])[:, None])
    R_b_ref = quat_to_matrix(quat_mul(quat_b_w, goals.root_quat_w[ids]))
    return torch.cat((joints, pos_ref_b.flatten(1), R_b_ref[..., :2].flatten(1)), -1)


class VisualInputs:
    """Read G1 sensors and motion targets. The caller owns each trajectory's history."""

    def __init__(self, cfg, env, direction: Tensor, boxes: Tensor):
        self.share = cfg.tracker_share
        self.min_lag, self.max_lag = cfg.depth_lag
        if not 0 <= self.min_lag <= self.max_lag < HISTORY_LENGTH:
            raise ValueError("Depth lag must fit inside the ten-frame sensor history")
        command = env.command_manager.get_state("motion_command")
        self.direction = direction.to(env.device)
        self.goals = tracker_targets(command)
        self.camera = DepthCamera(command.tree, boxes, DEPTH_CAPSULES)
        self.noise = torch.tensor([.05] * 3 + [.2] * 3 + [.01] * 29 + [.5] * 29 + [0.] * 29, device=env.device)

    def split(self, batch_size: int) -> int:
        return round(batch_size * self.share)

    def proprioception(self, state, previous_action, default_joint_pos):
        """Sensor order matches SuperVisualMimic. Never supply base velocity, terrain or a target."""
        gravity_w = torch.zeros_like(state[..., :3])
        gravity_w[..., 2] = -1.
        quat_w_b = state[..., 3:7]
        gravity_b = quat_rotate_inverse(quat_w_b, gravity_w)
        omega_b = quat_rotate_inverse(quat_w_b, state[..., 10:13])
        q, qd = state[..., 13:].chunk(2, -1)
        return torch.cat((gravity_b, omega_b, q - default_joint_pos, qd, previous_action), -1)

    def add_noise(self, sensor: Tensor) -> Tensor:
        return sensor + (2 * torch.rand_like(sensor) - 1) * self.noise

    def warm_start(self, starts) -> SensorHistory:
        """Reconstruct the real past from states and clean proprioception in Replay."""
        states, pad = starts["past_states"], starts["padding"]
        proprio = self.add_noise(starts["past_proprio"])
        # Padded copies must share the first real observation's single draw of sensor noise.
        first = (~pad).int().argmax(1)
        oldest = proprio[torch.arange(len(states), device=states.device), first]
        proprio = torch.where(pad[..., None], oldest[:, None], proprio)
        past = states[self.split(len(states)):, HISTORY_LENGTH - 1 - self.max_lag:]
        noise = past.new_empty((len(past), 7)).uniform_(-1., 1.)
        # With no real past, act() supplies the first noisy observation.
        return SensorHistory(proprio, past, noise, restart=pad.all(dim=1))

    def act(self, actor, state, sensor, context, history: SensorHistory | None, *,
            collect=False, goal=None, direction=None):
        """Use clean proprioception from the caller. Only real frames update statistics."""
        split = self.split(len(state))
        current = self.add_noise(sensor) if actor.training else sensor
        camera_state = state[split:].detach()
        if history is None:
            proprio = current[:, None].expand(-1, HISTORY_LENGTH, -1)
            states = camera_state[:, None].expand(-1, self.max_lag + 1, -1)
            noise = state.new_empty((len(camera_state), 7)).uniform_(-1., 1.)
        else:
            proprio = torch.cat((history.proprio, current[:, None]), 1)
            states = torch.cat((history.states, camera_state[:, None]), 1)
            noise = history.camera_noise
            if history.restart is not None:
                restart = history.restart
                proprio = torch.where(restart[:, None, None], current[:, None], proprio)
                # Replay already padded camera poses and drew noise for this rollout.
                if collect:
                    states = torch.where(restart[split:, None, None], camera_state[:, None], states)
                    noise = torch.where(restart[split:, None], 2 * torch.rand_like(noise) - 1, noise)

        # Only the image is late. The command and the tracker's target start at the current frame.
        frame = context.reference_frame
        if direction is None:
            direction = self.direction[frame[split:] % len(self.direction)]
        rows = torch.arange(len(states), device=state.device)
        lag = torch.randint(self.min_lag, self.max_lag + 1, rows.shape, device=state.device)
        delayed = states[rows, self.max_lag - lag]
        depth = self.camera(delayed, context.env_origin[split:], context.scene_id[split:], noise)
        if split:
            if goal is None:
                goal = tracker_goal(self.goals, state, frame, context.env_origin)
            action, bc = actor(proprio, goal, depth, direction)
            if collect:
                actor.update_stats(current, goal[:split])
        else:
            action, bc = actor.vision(proprio, depth, direction), None
        return action, SensorHistory(proprio[:, 1:], states[:, 1:], noise), bc
