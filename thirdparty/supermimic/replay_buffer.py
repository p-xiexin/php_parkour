"""TensorDict replay adapted from HybridRobotics/supermimic (Apache-2.0).

Copyright 2026 The SuperMimic Authors.
Modified for multidimensional features, time-major storage and causal histories.
"""

from collections.abc import Callable, Mapping
from typing import NamedTuple

import torch
from tensordict import NestedKey, TensorDict


Sampler = Callable[[TensorDict, tuple[torch.Tensor, torch.Tensor], int], torch.Tensor | None]


def uniform_sampler(storage: TensorDict, candidates, batch_size: int) -> torch.Tensor:
    """Draw candidate rows uniformly with replacement."""
    slots, _ = candidates
    return torch.randint(len(slots), (batch_size,), device=storage.device)


class Feature(NamedTuple):
    """Shape and dtype of one field for a single environment and step."""

    shape: tuple[int, ...]
    dtype: torch.dtype = torch.float32


class ReplayBuffer:
    """Store [time, env] transitions. Only terminated and truncated define boundaries.

    A sampler(storage, candidates, batch_size) returns [B] row indices or None if all are filtered out.
    Read candidate values with storage[key][candidates] in time-major order.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        features: Mapping[NestedKey, Feature],
        device="cpu",
    ):
        for key in ("terminated", "truncated"):
            if features[key] != Feature((), torch.bool):
                raise ValueError(f"{key} must be a scalar boolean per environment")

        self.capacity = capacity
        self.num_envs = num_envs
        self.device = device
        self._keys = tuple(features)
        self.storage = TensorDict(
            {
                name: torch.empty(
                    (capacity, num_envs, *shape), dtype=dtype, device=device
                )
                for name, (shape, dtype) in features.items()
            },
            batch_size=[capacity, num_envs],
            device=device,
        )
        # A doubled slot index keeps chronological starts a view even across wrap.
        slots = torch.arange(capacity, device=device)
        self._slots = slots.repeat(2).repeat_interleave(num_envs)
        self._envs = torch.arange(num_envs, device=device).repeat(capacity)
        self.step = 0

    @torch.no_grad()
    def insert(self, transition: TensorDict) -> None:
        """Copy declared fields from [N] environments. Missing fields raise before writing."""
        fields = transition.select(*self._keys)
        self.storage.copy_at_(fields, self.step % self.capacity)
        self.step += 1

    def _sample_indices(self, candidates, batch_size, sampler):
        """Map the sampler's row selection to storage coordinates."""
        rows = sampler(self.storage, candidates, batch_size)
        if rows is None:
            return None
        if rows.shape != (batch_size,):
            raise ValueError("sampler must return one candidate index per sample")
        slots, envs = candidates
        return slots.index_select(0, rows), envs.index_select(0, rows)

    def sample_sequences(
        self,
        batch_size: int,
        horizon: int,
        *,
        keys=None,
        sampler: Sampler = uniform_sampler,
    ) -> TensorDict | None:
        """Draw [K,B] windows, uniformly by default. Return None if none fit."""
        size = min(self.step, self.capacity)
        if size < horizon:
            return None

        # Only the last transition may end an episode (SuperMimic, Sec. 3.2).
        oldest = self.step - size
        ended = self.storage["terminated"][:size] | self.storage["truncated"][:size]
        windows = ended.roll(-oldest, 0).unfold(0, horizon, 1)
        offset, envs = (~windows[..., :-1].any(-1)).nonzero(as_tuple=True)
        if not len(offset):
            return None

        candidates = (oldest + offset) % self.capacity, envs
        indices = self._sample_indices(candidates, batch_size, sampler)
        if indices is None:
            return None
        slot, env = indices
        steps = slot + torch.arange(horizon, device=self.device)[:, None]
        fields = self.storage if keys is None else self.storage.select(*keys)
        return fields[steps % self.capacity, env]

    def sample_starts(
        self,
        batch_size: int,
        history_length: int = 0,
        *,
        keys=None,
        history_keys=None,
        sampler: Sampler = uniform_sampler,
    ) -> tuple[TensorDict, TensorDict | None, torch.Tensor | None] | None:
        """Return current transitions [B], history [L,B] and a padding mask [L,B].

        Return None when the buffer is empty or the sampler finds no eligible starts.
        Positive lengths include the start. Zero returns None for history and mask.
        """
        size = min(self.step, self.capacity)
        if not size:
            return None
        oldest = self.step - size
        begin = (oldest % self.capacity) * self.num_envs
        count = size * self.num_envs
        candidates = self._slots[begin : begin + count], self._envs[:count]
        indices = self._sample_indices(candidates, batch_size, sampler)
        if indices is None:
            return None
        slot, env = indices
        fields = self.storage if keys is None else self.storage.select(*keys)
        starts = fields[slot, env]
        if history_length == 0:
            return starts, None, None

        # Repeat the first available frame after the last reset (SuperMimic, Sec. 3.1).
        start = oldest + (slot - oldest) % self.capacity
        steps = start + torch.arange(1 - history_length, 1, device=self.device)[:, None]
        idx = steps.clamp_min(oldest) % self.capacity, env
        ended = self.storage["terminated"][idx] | self.storage["truncated"][idx]
        # A terminal start still belongs to the episode that produced it.
        first = torch.where(ended & (steps < start), steps + 1, oldest).amax(0)
        fields = (
            self.storage if history_keys is None else self.storage.select(*history_keys)
        )
        history = fields[steps.maximum(first) % self.capacity, env]
        return starts, history, steps < first

    def truncate(self, mask: torch.Tensor | None = None) -> None:
        """Cut open sequences before an external reset of all or selected environments."""
        if self.step == 0:
            return
        last = self.storage[(self.step - 1) % self.capacity]
        interrupted = ~last["terminated"]
        if mask is not None:
            interrupted &= mask.view_as(interrupted)
        last["truncated"].logical_or_(interrupted)
