"""G1 replay layout, physical windows and WBT motion lookups."""

from typing import NamedTuple

import torch
from tensordict import TensorDict
from torch import Tensor

from thirdparty.supermimic import WorldModelBatch
from thirdparty.supermimic.replay_buffer import Feature, ReplayBuffer

from .. import NUM_JOINTS


STATE_DIM = 13 + 2 * NUM_JOINTS
FRAME_FEATURES = {
    "state": Feature((STATE_DIM,)),
    "control": Feature((NUM_JOINTS,)),
    "physics_end": Feature((), torch.bool),
    "env_id": Feature((), torch.long),
    "reference_frame": Feature((), torch.long),
    "previous_action": Feature((NUM_JOINTS,)),
}


class Reference(NamedTuple):
    """One motion frame. All body tensors follow the same tracked order as FK."""

    joint_pos: Tensor
    joint_vel: Tensor
    body_pos_w: Tensor
    body_quat_w: Tensor
    body_lin_vel_w: Tensor
    body_ang_vel_w: Tensor


class ReplayData:
    """Static WBT geometry, frame indices and batch dimensions. The trainer owns the replay."""

    def __init__(self, cfg, env, frame_scene_ids: Tensor) -> None:
        self.window = cfg.world_model.horizon
        self.horizon = cfg.policy.horizon
        self.world_batch = cfg.world_model.batch_size
        self.policy_batch = cfg.policy.batch_size
        if not 1 <= self.window <= cfg.replay_capacity or self.horizon < 1:
            raise ValueError("Replay must fit a complete physics window and horizons must be positive")

        # Look up static environment data by ID instead of copying it into every step.
        self.device = torch.device(env.device)
        self.env_ids = torch.arange(env.num_envs, device=self.device)
        self.origins = env.simulator.scene.env_origins

        command = env.command_manager.get_state("motion_command")
        self.motion = command.motion
        self.body_ids = command.tracked_body_indexes
        self.scene_ids = frame_scene_ids.to(device=self.device, dtype=torch.long)
        if self.scene_ids.shape != self.motion.motion_ends.shape:
            raise ValueError("Each reference frame needs one terrain scene")
        self.offsets = torch.arange(self.horizon + 1, device=self.device)[:, None]


@torch.no_grad()
def append_frame(replay: ReplayBuffer, data: ReplayData, step: TensorDict) -> None:
    """Append consecutive real frames with the boundaries set by the environment.

    Call replay.truncate() before an external reset or a gap in collection.
    """
    step["env_id"] = data.env_ids
    # WBT uses fixed buffers. Check once before copy_at_ can broadcast a singleton or cast an index.
    if replay.step == 0:
        for key, column in replay.storage.items():
            value = step[key]
            if value.shape != column.shape[1:] or value.dtype != column.dtype:
                raise ValueError(f"Unexpected shape or dtype for G1 replay field {key}")
    replay.insert(step)


def pack_windows(seq: TensorDict, controls: Tensor, targets: Tensor) -> TensorDict:
    """Keep the update axis outside [K,B] and transfer only the first state and IDs per window."""
    return TensorDict({
        "state": seq["state"][0], "env_id": seq["env_id"][0], "reference_frame": seq["reference_frame"][0],
        "control": controls.transpose(0, 1), "next_state": targets.transpose(0, 1),
    }, batch_size=[seq.batch_size[1]])


def world_model_batch(window: TensorDict, data) -> WorldModelBatch:
    """One continuous window has a fixed scene and fixed physical parameters."""
    context = data.context(window["env_id"], window["reference_frame"])
    controls = window["control"]
    return WorldModelBatch(window["state"], controls, window["next_state"], (context,) * len(controls))


def reference_sequence(motion, body_ids: Tensor, frames: Tensor, env_origin: Tensor) -> tuple[Reference, ...]:
    """Read [H+1, B] motion frames in WBT tracking order, adding the scene origin only to positions."""
    # Holosoma's time-first getters expect a flat list and return bodies in simulator order.
    ids = frames.flatten()
    sequence = Reference(
        motion.get_joint_pos(ids).unflatten(0, frames.shape),
        motion.get_joint_vel(ids).unflatten(0, frames.shape),
        motion.get_body_pos_w(ids)[:, body_ids].unflatten(0, frames.shape) + env_origin[:, None, :],
        motion.get_body_quat_w(ids)[:, body_ids].unflatten(0, frames.shape),
        motion.get_body_lin_vel_w(ids)[:, body_ids].unflatten(0, frames.shape),
        motion.get_body_ang_vel_w(ids)[:, body_ids].unflatten(0, frames.shape),
    )
    return tuple(Reference(*step) for step in zip(*sequence, strict=True))
