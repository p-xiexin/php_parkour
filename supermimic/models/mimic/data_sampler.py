"""Mimic replay of full transitions and valid, aligned tracking starts."""

import torch
from tensordict import TensorDict
from torch import Tensor

from thirdparty.supermimic import PolicyBatch
from thirdparty.supermimic.replay_buffer import Feature, ReplayBuffer

from ... import NUM_TRACKED_BODIES
from ...g1.env import physical_parameters
from ...g1.sampler import FRAME_FEATURES, STATE_DIM, ReplayData, append_frame, pack_windows, reference_sequence
from .observation import Context


FEATURES = {
    **FRAME_FEATURES,
    "next_state": Feature((STATE_DIM,)),  # Before any reset or push.
    "aligned_pos_w": Feature((NUM_TRACKED_BODIES, 3)),
    "aligned_quat_w": Feature((NUM_TRACKED_BODIES, 4)),
    "start_valid": Feature((), torch.bool),
}


class SamplingData(ReplayData):
    """Mimic starts need the entire reference horizon before a reset or timeout."""

    def __init__(self, cfg, env, frame_scene_ids: Tensor, tree) -> None:
        self.action_delay_prob = cfg.policy.action_delay_prob
        if not 0 <= self.action_delay_prob <= 1:
            raise ValueError("train.policy.action_delay_prob must be in [0, 1]")
        super().__init__(cfg, env, frame_scene_ids)
        self.default_joint_pos = env.default_dof_pos.expand(env.num_envs, -1)
        self.max_episode_length = int(env.max_episode_length)

        # WBT resets on the marked end frame. Even the bootstrap must precede it.
        ends = self.motion.motion_ends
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
        self.physics_norm, self.com_b = physical_parameters(env, tree)

    def context(self, envs: Tensor, frames: Tensor) -> Context:
        return Context(self.origins[envs], self.scene_ids[frames], self.physics_norm[envs], self.com_b[envs])


@torch.no_grad()
def insert_transition(replay: ReplayBuffer, data: SamplingData, step: TensorDict) -> None:
    """Mark starts with a complete future reference before storing a Mimic transition."""
    frame, episode_step = step["reference_frame"], step["episode_step"]
    before_timeout = episode_step + data.horizon < data.max_episode_length
    step["start_valid"] = data.has_reference.index_select(0, frame) & before_timeout
    append_frame(replay, data, step)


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
        updates * data.world_batch, data.window, boundary="physics_end",
        keys=("state", "control", "next_state", "env_id", "reference_frame"),
    )
    if seq is None:
        return None
    seq = seq.reshape(data.window, updates, data.world_batch)
    return pack_windows(seq, seq["control"], seq["next_state"]).to(data.device)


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
    aligned = starts["aligned_pos_w"], starts["aligned_quat_w"]
    contexts = tuple(context._replace(reference=ref, aligned_reference=aligned if t == 0 else None)
                     for t, ref in enumerate(refs))
    return PolicyBatch(starts["state"], starts["previous_action"], contexts)
