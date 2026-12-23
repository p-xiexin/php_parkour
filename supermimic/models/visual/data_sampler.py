"""SuperVisualMimic replay of real frames, clean sensor history and motor commands."""

import torch
from tensordict import TensorDict
from torch import Tensor

from thirdparty.supermimic import PolicyBatch
from thirdparty.supermimic.replay_buffer import Feature, ReplayBuffer

from ... import NUM_JOINTS
from ...g1.php5 import physical_parameters
from ...g1.sampler import FRAME_FEATURES, ReplayData, pack_windows, reference_sequence
from .observation import HISTORY_LENGTH, Context, SensorHistory


FEATURES = {
    **FRAME_FEATURES,
    "history_end": Feature((), torch.bool),
    "actor_obs": Feature((6 + 3 * NUM_JOINTS,)),  # Gravity, angular velocity, q, qd and previous action.
}


class SamplingData(ReplayData):
    """Read the same inclusive clip limits as the tracker from the motion command."""

    def __init__(self, cfg, env, frame_scene_ids: Tensor) -> None:
        if cfg.world_model.horizon < 2:
            raise ValueError("Visual dynamics require at least two recorded frames")
        if cfg.replay_capacity < HISTORY_LENGTH:
            raise ValueError("Visual replay must fit the full sensor history")
        super().__init__(cfg, env, frame_scene_ids)
        self.physics_norm = physical_parameters(env)
        self.last_frame = env.command_manager.get_state("motion_command").last_frame

    def real_context(self, frames: Tensor) -> Context:
        """Reuse environment-order arrays directly during collection."""
        return Context(self.origins, self.scene_ids[frames], self.physics_norm, frames)

    def context(self, envs: Tensor, frames: Tensor) -> Context:
        return Context(self.origins[envs], self.scene_ids[frames], self.physics_norm[envs], frames)


def _sample_by_env(storage: TensorDict, candidates, batch_size: int) -> Tensor:
    """Draw an eligible environment uniformly, then one of its valid starts."""
    # The replay groups candidates by env. Locate each range without sorting the ring again.
    _, envs = candidates
    edges = torch.searchsorted(envs, torch.arange(storage.batch_size[1] + 1, device=envs.device))
    counts = edges.diff()
    selected = torch.multinomial((counts > 0).float(), batch_size, replacement=True)
    offset = (torch.rand(batch_size, device=envs.device) * counts[selected]).long()
    return edges[selected] + offset


@torch.no_grad()
def sample_windows(replay: ReplayBuffer, data: SamplingData, updates: int) -> TensorDict | None:
    """Sample L recorded states and supervise the L−1 transitions between them."""
    seq = replay.sample_sequences(
        updates * data.world_batch, data.window, boundary="physics_end",
        keys=("state", "control", "env_id", "reference_frame"), env_first=True, sampler=_sample_by_env,
    )
    if seq is None:
        return None
    # The last frame supplies a target only (SuperVisualMimic, world model training).
    seq = seq.reshape(data.window, updates, data.world_batch)
    return pack_windows(seq, seq["control"][:-1], seq["state"][1:]).to(data.device)


@torch.no_grad()
def sample_starts(replay: ReplayBuffer, data: SamplingData) -> TensorDict | None:
    """Draw from every stored frame, including episode ends, with its real causal history."""
    sampled = replay.sample_starts(
        data.policy_batch, history_length=HISTORY_LENGTH, boundary="history_end",
        keys=("state", "env_id", "reference_frame", "previous_action"), history_keys=("state", "actor_obs"),
    )
    if sampled is None:
        return None
    starts, history, padding = sampled
    # The first imagined observation supplies the current frame. Noise is drawn after transfer.
    starts["past_states"] = history["state"][:-1].transpose(0, 1)
    starts["past_proprio"] = history["actor_obs"][:-1].transpose(0, 1)
    starts["padding"] = padding[:-1].T
    return starts.to(data.device)


def policy_batch(starts: TensorDict, data: SamplingData, history: SensorHistory) -> PolicyBatch:
    """Hold the last pose of each clip through the rollout and its bootstrap."""
    envs, frames = starts["env_id"], starts["reference_frame"]
    context = data.context(envs, frames)
    frame_ids = torch.minimum(frames + data.offsets, data.last_frame[frames])
    refs = reference_sequence(data.motion, data.body_ids, frame_ids, context.env_origin)
    contexts = tuple(context._replace(reference=ref, reference_frame=t) for ref, t in zip(refs, frame_ids, strict=True))
    return PolicyBatch(starts["state"], (starts["previous_action"], history), contexts)
