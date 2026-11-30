"""One timeline for physical transitions and Mimic observation history."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Transition:
    """One control step for all environments, with the successor before reset."""

    # 物理监督使用实际 PD 目标和重置前的后继状态。
    state: torch.Tensor
    applied_targets: torch.Tensor
    next_state: torch.Tensor
    segment_start: torch.Tensor
    scene_id: torch.Tensor

    # 每步只存一帧本体观测；仅真实重置允许采样时重复首帧补足历史。
    proprio: torch.Tensor
    reference_frame: torch.Tensor
    reset_start: torch.Tensor


class Replay:
    """Store real transitions and sample continuous windows or policy starts."""

    def __init__(self, capacity: int, num_envs: int, *, device: torch.device | str = "cpu", seed: int = 0) -> None:
        if capacity < 1 or num_envs < 1:
            raise ValueError("capacity and num_envs must be positive")
        self.capacity, self.num_envs = int(capacity), int(num_envs)
        self.device = torch.device(device)
        self._ptr = self._size = 0
        self._storage: dict[str, torch.Tensor] = {}
        self._generator = torch.Generator(device=self.device).manual_seed(seed)
        self._sequence_candidates: tuple[int, torch.Tensor] | None = None

    def __len__(self) -> int:
        return self._size

    @torch.no_grad()
    def append(self, transition: Transition) -> None:
        values = vars(transition)
        storage = self._storage
        if storage:
            # copy_ 会广播或转换 dtype。先确认所有列仍符合首次写入的约定。
            for name, value in values.items():
                column = storage[name]
                if value.shape != column.shape[1:] or value.dtype != column.dtype:
                    raise ValueError(f"Replay field {name!r} changed shape or dtype")
        else:
            for name, value in values.items():
                ndim = 2 if name in ("state", "applied_targets", "next_state", "proprio") else 1
                if value.ndim != ndim or value.shape[0] != self.num_envs:
                    raise ValueError(f"Replay field {name!r} must have one row per environment")
            if transition.next_state.shape != transition.state.shape:
                raise ValueError("state and next_state must have matching shapes")
            if transition.segment_start.dtype != torch.bool or transition.reset_start.dtype != torch.bool:
                raise ValueError("segment_start and reset_start must be boolean")

        segment_start = transition.segment_start
        reset_start = transition.reset_start.to(segment_start.device)
        # 保留断点约束，GPU 输入无需为读取一个布尔值暂停采集。
        torch._assert_async((segment_start | ~reset_start).all(), "Replay resets must start segments")

        if not storage:
            storage = {name: torch.empty((self.capacity, *value.shape), dtype=value.dtype, device=self.device)
                       for name, value in values.items()}
        # 写完同一个时间槽再推进环形指针。
        for name, value in values.items():
            storage[name][self._ptr].copy_(value)
        self._storage = storage
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        self._sequence_candidates = None

    def _ordered_slots(self) -> torch.Tensor:
        return (torch.arange(self._size, device=self.device) + self._ptr - self._size) % self.capacity

    def _sample_pairs(self, candidates: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not len(candidates):
            return None
        selected = torch.randint(len(candidates), (batch_size,), device=self.device, generator=self._generator)
        return candidates[selected].unbind(1)

    def sample_sequences(self, batch_size: int, horizon: int) -> dict[str, torch.Tensor] | None:
        """Sample H consecutive physical transitions from one segment per row."""
        if batch_size < 1 or horizon < 1:
            raise ValueError("batch_size and horizon must be positive")
        if self._size < horizon:
            return None

        order = self._ordered_slots()
        if self._sequence_candidates is None or self._sequence_candidates[0] != horizon:
            # 窗口首帧可以开始新段，后续任何重置或采集断点都切断窗口。
            segments = self._storage["segment_start"][order].cumsum(dim=0, dtype=torch.int32)
            candidates = (segments[horizon - 1:] == segments[:self._size - horizon + 1]).nonzero()
            self._sequence_candidates = horizon, candidates
        pairs = self._sample_pairs(self._sequence_candidates[1], batch_size)
        if pairs is None:
            return None

        starts, envs = pairs
        slots = order[starts[:, None] + torch.arange(horizon, device=self.device)]
        batch = {name: self._storage[name][slots, envs[:, None]]
                 for name in ("state", "applied_targets", "next_state", "scene_id")}
        batch["env_ids"] = envs
        return batch

    def sample_starts(self, batch_size: int, history_length: int) -> dict[str, torch.Tensor] | None:
        """Sample policy starts with the current observation at the end of each history."""
        if batch_size < 1 or history_length < 1:
            raise ValueError("batch_size and history_length must be positive")
        if not self._size:
            return None

        order = self._ordered_slots()
        positions = torch.arange(self._size, device=self.device)[:, None]
        first = torch.where(self._storage["segment_start"][order], positions, 0).cummax(0).values
        # 真实重置的首帧可重复。采集断点或环形覆盖必须等历史积满。
        allowed = (positions - first >= history_length - 1) | self._storage["reset_start"][order].gather(0, first)
        pairs = self._sample_pairs(allowed.nonzero(), batch_size)
        if pairs is None:
            return None

        starts, envs = pairs
        slots = order[starts]
        offsets = torch.arange(1 - history_length, 1, device=self.device)
        history = (starts[:, None] + offsets).clamp_min(first[starts, envs, None])
        batch = {name: self._storage[name][slots, envs] for name in ("state", "scene_id", "reference_frame")}
        batch["env_ids"] = envs
        batch["history"] = self._storage["proprio"][order[history], envs[:, None]]
        return batch

    def get_rng_state(self) -> torch.Tensor:
        return self._generator.get_state()

    def set_rng_state(self, state: torch.Tensor) -> None:
        self._generator.set_state(state.cpu())
