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
    """Store [time, env] transitions. Each sample call can name a boolean end field.

    With no boundary key, terminated or truncated ends a segment after that transition.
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
        self.capacity = capacity
        self.num_envs = num_envs
        self.device = device
        self._keys = tuple(features)
        self._gaps = None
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
        slot = self.step % self.capacity
        self.storage.copy_at_(fields, slot)
        if self._gaps is not None:
            self._gaps[slot].zero_()
        self.step += 1

    def _ended(self, boundary, idx):
        """Read only the requested rows and include external collection gaps."""
        if boundary is None:
            ended = self.storage["terminated"][idx] | self.storage["truncated"][idx]
        else:
            ended = self.storage[boundary][idx]
        if ended.ndim != 2 or ended.dtype != torch.bool:
            raise ValueError("Replay boundaries must be scalar booleans per environment")
        return ended if self._gaps is None else ended | self._gaps[idx]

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
        boundary: NestedKey | None = None,
        keys=None,
        sampler: Sampler = uniform_sampler,
        env_first: bool = False,
    ) -> TensorDict | None:
        """Draw [K,B] windows, uniformly by default. Return None if none fit.

        env_first groups candidates by environment for stratified samplers.
        """
        size = min(self.step, self.capacity)
        if size < horizon:
            return None

        # Only the last transition may end the segment (SuperMimic, Sec. 3.2).
        oldest = self.step - size
        ended = self._ended(boundary, slice(size))
        windows = ended.roll(-oldest, 0).unfold(0, horizon, 1)
        valid = ~windows[..., :-1].any(-1)
        if env_first:
            envs, offset = valid.T.nonzero(as_tuple=True)
        else:
            offset, envs = valid.nonzero(as_tuple=True)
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
        boundary: NestedKey | None = None,
        keys=None,
        history_keys=None,
        sampler: Sampler = uniform_sampler,
    ) -> tuple[TensorDict, TensorDict | None, torch.Tensor | None] | None:
        """Return current transitions [B], history [L,B] and a padding mask [L,B].

        Return None when the buffer is empty or the sampler finds no eligible starts.
        The boundary limits history, never the choice of starts. Positive lengths
        include the start. Zero returns None for history and mask.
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
        ended = self._ended(boundary, idx)
        # A terminal start still belongs to the episode that produced it.
        first = torch.where(ended & (steps < start), steps + 1, oldest).amax(0)
        fields = (
            self.storage if history_keys is None else self.storage.select(*history_keys)
        )
        history = fields[steps.maximum(first) % self.capacity, env]
        return starts, history, steps < first

    @torch.inference_mode(False)
    def truncate(self, mask: torch.Tensor | None = None) -> None:
        """Cut every sampling boundary after the last insert for all or selected environments."""
        if self.step == 0:
            return
        # Sampling may select a new boundary key long after the interruption.
        if self._gaps is None:
            self._gaps = torch.zeros(self.storage.batch_size, dtype=torch.bool, device=self.device)
        last = self._gaps[(self.step - 1) % self.capacity]
        if mask is None:
            last.fill_(True)
        else:
            last.logical_or_(mask.view_as(last))
