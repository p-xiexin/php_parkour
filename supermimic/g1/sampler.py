"""G1 replay fields, imagination starts and time-major SuperMimic batches."""

import torch
from tensordict import TensorDict
from torch import Tensor

from thirdparty.supermimic import PolicyBatch, WorldModelBatch
from thirdparty.supermimic.replay_buffer import Feature, ReplayBuffer

from .. import NUM_JOINTS, NUM_TRACKED_BODIES
from .env import physical_parameters
from .observation import Context, Reference


STATE_DIM = 13 + 2 * NUM_JOINTS
FEATURES = {
    "state": Feature((STATE_DIM,)),
    "control": Feature((NUM_JOINTS,)),  # Applied PD targets.
    "next_state": Feature((STATE_DIM,)),  # Before any reset or push.
    "terminated": Feature((), torch.bool),
    "truncated": Feature((), torch.bool),
    "env_id": Feature((), torch.long),
    "reference_frame": Feature((), torch.long),
    "previous_action": Feature((NUM_JOINTS,)),
    "aligned_pos_w": Feature((NUM_TRACKED_BODIES, 3)),
    "aligned_quat_w": Feature((NUM_TRACKED_BODIES, 4)),
    "start_valid": Feature((), torch.bool),
}


class SamplingData:
    """Static WBT data shared by both samplers. The training loop owns the replay."""

    def __init__(self, cfg, env, frame_scene_ids: Tensor, tree) -> None:
        self.window = cfg.world_model.horizon
        self.horizon = cfg.policy.horizon
        self.world_batch = cfg.world_model.batch_size
        self.policy_batch = cfg.policy.batch_size
        self.action_delay_prob = cfg.policy.action_delay_prob
        if not 0 <= self.action_delay_prob <= 1:
            raise ValueError("train.policy.action_delay_prob must be in [0, 1]")
        if not 1 <= self.window <= cfg.replay_capacity or self.horizon < 1:
            raise ValueError("Replay must fit a complete physics window and horizons must be positive")

        # Look up static physics by environment ID instead of copying it into every step.
        self.device = torch.device(env.device)
        self.env_ids = torch.arange(env.num_envs, device=self.device)
        self.origins = env.simulator.scene.env_origins
        self.default_joint_pos = env.default_dof_pos.expand(env.num_envs, -1)
        self.max_episode_length = int(env.max_episode_length)

        command = env.command_manager.get_state("motion_command")
        self.motion = command.motion
        self.body_ids = command.tracked_body_indexes
        self.scene_ids = frame_scene_ids.to(device=self.device, dtype=torch.long)
        ends = self.motion.motion_ends
        if self.scene_ids.shape != ends.shape:
            raise ValueError("Each reference frame needs one terrain scene")

        # WBT resets on the marked end frame. Even the bootstrap must precede it.
        clip_start = torch.ones_like(ends)
        clip_start[1:] = ends[:-1] | (self.scene_ids[1:] != self.scene_ids[:-1])
        clip = clip_start.cumsum(0, dtype=torch.int32)
        h = self.horizon
        self.has_reference = torch.zeros_like(ends)
        self.has_reference[:-h] = (clip[:-h] == clip[h:]) & ~ends[h:]
        if cfg.iterations > cfg.wm_only_iterations:
            if h >= self.max_episode_length:
                raise ValueError("train.policy.horizon must leave a bootstrap frame before episode timeout")
            if not self.has_reference.any():
                raise ValueError("No reference clip fits train.policy.horizon and its bootstrap frame")
        self.offsets = torch.arange(h + 1, device=self.device)[:, None]
        self.physics_norm, self.com_b = physical_parameters(env, tree)

    def context(self, envs: Tensor, frames: Tensor) -> Context:
        return Context(self.origins[envs], self.scene_ids[frames], self.physics_norm[envs], self.com_b[envs])


@torch.no_grad()
def insert_transition(replay: ReplayBuffer, data: SamplingData, step: TensorDict) -> None:
    """Append consecutive real_steps, which mark all terminations and interruptions.

    Call replay.truncate() before an external reset or a gap in collection.
    """
    frame, episode_step = step["reference_frame"], step["episode_step"]
    # A push interrupts physics, but does not invalidate the next imagination start.
    step["env_id"] = data.env_ids
    before_timeout = episode_step + data.horizon < data.max_episode_length
    step["start_valid"] = data.has_reference.index_select(0, frame) & before_timeout

    # WBT uses fixed buffers. Check once before copy_at_ can broadcast a singleton or cast an index.
    if replay.step == 0:
        for key, feature in FEATURES.items():
            value = step[key]
            if value.shape != (replay.num_envs, *feature.shape) or value.dtype != feature.dtype:
                raise ValueError(f"Unexpected shape or dtype for G1 replay field {key}")
    replay.insert(step)


def policy_sampler(storage: TensorDict, candidates, batch_size: int) -> Tensor | None:
    """Draw uniformly from starts with H+1 reference frames before timeout."""
    rows = storage["start_valid"][candidates].nonzero().flatten()
    if not len(rows):
        return None
    return rows[torch.randint(len(rows), (batch_size,), device=storage.device)]


@torch.no_grad()
def sample_windows(replay: ReplayBuffer, data: SamplingData, updates: int) -> TensorDict | None:
    """Draw all independent batches at once so LoNG scans the ring only once per iteration."""
    seq = replay.sample_sequences(
        updates * data.world_batch, data.window, keys=("state", "control", "next_state", "env_id", "reference_frame"),
    )
    if seq is None:
        return None
    # Keep the update axis outside [K,B]. Transfer only the first state and IDs per window.
    seq = seq.reshape(data.window, updates, data.world_batch)
    return TensorDict({
        "state": seq["state"][0], "env_id": seq["env_id"][0], "reference_frame": seq["reference_frame"][0],
        "control": seq["control"].transpose(0, 1), "next_state": seq["next_state"].transpose(0, 1),
    }, batch_size=[updates]).to(data.device)


def world_model_batch(window: TensorDict, data: SamplingData) -> WorldModelBatch:
    """One continuous window has a fixed scene and fixed physical parameters."""
    context = data.context(window["env_id"], window["reference_frame"])
    return WorldModelBatch(window["state"], window["control"], window["next_state"], (context,) * data.window)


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


@torch.no_grad()
def sample_starts(replay: ReplayBuffer, data: SamplingData) -> TensorDict | None:
    """Sample real starts independently of the physics windows, including immediately after a push."""
    sampled = replay.sample_starts(
        data.policy_batch, sampler=policy_sampler,
        keys=("state", "env_id", "reference_frame", "previous_action", "aligned_pos_w", "aligned_quat_w"),
    )
    if sampled is None:
        return None
    starts, _, _ = sampled
    return starts.to(data.device)


def policy_batch(starts: TensorDict, data: SamplingData) -> PolicyBatch:
    """Gather H+1 reference frames on device, inside the captured update when enabled."""
    envs, frames = starts["env_id"], starts["reference_frame"]
    # Sample latency once per trajectory, shared by all joints and all imagined steps.
    delay_action = torch.rand(len(envs), 1, device=envs.device) < data.action_delay_prob
    context = data.context(envs, frames)._replace(
        default_joint_pos=data.default_joint_pos[envs], delay_action=delay_action,
    )

    # Only the first alignment comes from WBT. Later poses depend on the imagined state.
    refs = reference_sequence(data.motion, data.body_ids, frames + data.offsets, context.env_origin)
    contexts = [context._replace(reference=ref) for ref in refs]
    aligned = starts["aligned_pos_w"], starts["aligned_quat_w"]
    contexts[0] = contexts[0]._replace(aligned_reference=aligned)
    return PolicyBatch(starts["state"], starts["previous_action"], tuple(contexts))
