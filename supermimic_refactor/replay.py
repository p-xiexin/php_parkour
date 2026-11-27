"""A single timeline for real transitions, observation history and depth."""
from __future__ import annotations

from dataclasses import dataclass

import torch


def decode_depth(pixels: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
    """Decode sampled uint8 frames on the device that consumes them."""
    lo, span = bounds.unbind(-1)
    shape = lo.shape + (1,) * (pixels.ndim - lo.ndim)
    return pixels.float().mul_(span.reshape(shape) / 255).add_(lo.reshape(shape))


@dataclass(frozen=True)
class Transition:
    """One control step for all environments, with the successor before reset.

    segment_start[e] marks a break before this step. reset_start[e] allows history
    padding at a real reset. Each depth row belongs to a configured camera env.
    """

    # 物理监督使用实际 PD 目标和重置前的后继状态。
    state: torch.Tensor
    applied_targets: torch.Tensor
    next_state: torch.Tensor
    segment_start: torch.Tensor
    scene_id: torch.Tensor | None = None

    # 策略每步只存一帧本体观测和当时的参考帧，采样时再组历史。
    proprio: torch.Tensor | None = None
    reference_frame: torch.Tensor | None = None
    reset_start: torch.Tensor | None = None

    # 视觉只存相机环境当步实际看到的帧，逐行标记有效性。
    depth: torch.Tensor | None = None
    depth_valid: torch.Tensor | None = None


class Replay:
    """Sample continuous windows and policy starts from one ring."""

    def __init__(self, capacity: int, num_envs: int, *, device: torch.device | str = "cpu", seed: int = 0,
                 depth_env_ids: torch.Tensor | None = None) -> None:
        if capacity < 1 or num_envs < 1:
            raise ValueError("capacity and num_envs must be positive")
        self.capacity, self.num_envs = int(capacity), int(num_envs)
        self.device = torch.device(device)
        self._ptr = self._size = 0
        self._storage: dict[str, torch.Tensor] = {}
        self._generator = torch.Generator(device=self.device).manual_seed(seed)
        self._depth: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._sequence_candidates: tuple[int, torch.Tensor, torch.Tensor] | None = None
        self._camera_rows = torch.arange(num_envs, device=self.device)
        self._num_cameras = num_envs
        if depth_env_ids is not None:
            if depth_env_ids.ndim != 1 or depth_env_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("depth_env_ids must be a vector of integer environment IDs")
            ids = depth_env_ids.to(device=self.device, dtype=torch.long)
            if not len(ids) or (ids < 0).any() or (ids >= num_envs).any() or len(ids.unique()) != len(ids):
                raise ValueError("depth_env_ids must contain unique valid environment IDs")
            self._num_cameras = len(ids)
            self._camera_rows.fill_(-1)
            self._camera_rows[ids] = torch.arange(len(ids), device=self.device)

    def __len__(self) -> int:
        return self._size

    @torch.no_grad()
    def append(self, transition: Transition) -> None:
        state, targets = transition.state, transition.applied_targets
        next_state, segment_start = transition.next_state, transition.segment_start
        if state.ndim != 2 or state.shape[0] != self.num_envs or next_state.shape != state.shape:
            raise ValueError("state and next_state must have the same [num_envs, state_dim] shape")
        if targets.ndim != 2 or targets.shape[0] != self.num_envs:
            raise ValueError("applied_targets must have shape [num_envs, target_dim]")
        if segment_start.shape != (self.num_envs,) or segment_start.dtype != torch.bool:
            raise ValueError("segment_start must be boolean with shape [num_envs]")

        values = {"state": state, "applied_targets": targets, "next_state": next_state, "segment_start": segment_start}
        for name in ("scene_id", "reference_frame", "proprio", "reset_start"):
            value = getattr(transition, name)
            if value is not None:
                if value.shape[:1] != (self.num_envs,) or value.ndim != (2 if name == "proprio" else 1):
                    raise ValueError(f"Replay field {name!r} must have one row per environment")
                values[name] = value
        if transition.reset_start is not None:
            reset_start = transition.reset_start.to(segment_start.device)
            if reset_start.dtype != torch.bool or (reset_start & ~segment_start).any():
                raise ValueError("reset_start must be boolean and mark only segment starts")

        storage = self._storage
        if not storage:
            storage = {
                name: torch.empty((self.capacity, *value.shape), dtype=value.dtype, device=self.device)
                for name, value in values.items()
            }
        # 先核对所有列，再覆盖槽位。
        if storage.keys() != values.keys():
            raise ValueError("Replay observation fields changed after the first append")
        for name, value in values.items():
            column = storage[name]
            if value.shape != column.shape[1:] or value.dtype != column.dtype:
                raise ValueError(f"Replay field {name!r} changed shape or dtype")

        # 物理、本体观测和深度共用同一个时间槽，写完一步再移动环形指针。
        self._write_depth(transition.depth, transition.depth_valid)
        for name, value in values.items():
            storage[name][self._ptr].copy_(value)
        self._storage = storage
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        self._sequence_candidates = None

    def _write_depth(self, depth: torch.Tensor | None, valid: torch.Tensor | None) -> None:
        if depth is None:
            if valid is not None:
                raise ValueError("depth_valid requires depth")
            if self._depth is not None:
                _, _, depth_valid = self._depth
                depth_valid[self._ptr].zero_()
            return
        if depth.ndim < 3 or depth.shape[0] != self._num_cameras:
            raise ValueError("depth must contain one image per camera environment")
        if valid is None or valid.dtype != torch.bool or valid.shape != (self._num_cameras,):
            raise ValueError("depth_valid must be boolean with one row per camera environment")
        if self._depth is None:
            self._depth = (
                torch.empty((self.capacity, *depth.shape), dtype=torch.uint8, device=self.device),
                torch.empty((self.capacity, self._num_cameras, 2), device=self.device),
                torch.zeros((self.capacity, self._num_cameras), dtype=torch.bool, device=self.device),
            )
        images, bounds, depth_valid = self._depth
        if depth.shape != images.shape[1:]:
            raise ValueError("Replay depth changed shape")
        # 每张图保存自己的范围，避免为完整时间轴存 float32 图像。
        pixels = depth.float().flatten(1)
        pixels = torch.where(valid[:, None], pixels, 0.)
        lo, hi = torch.aminmax(pixels, dim=1)
        span = hi - lo
        packed = ((pixels - lo[:, None]) / span.clamp_min(1e-8)[:, None] * 255).round()
        images[self._ptr].copy_(packed.to(torch.uint8).reshape_as(depth))
        bounds[self._ptr].copy_(torch.stack((lo, span), -1))
        depth_valid[self._ptr].copy_(valid)

    def _ordered_slots(self) -> torch.Tensor:
        return (torch.arange(self._size, device=self.device) + self._ptr - self._size) % self.capacity

    def _sample_pairs(self, candidates: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not len(candidates):
            return None
        selected = torch.randint(len(candidates), (batch_size,), device=self.device, generator=self._generator)
        return candidates[selected].unbind(1)

    def _read_depth(self, slots: torch.Tensor, envs: torch.Tensor, rows: torch.Tensor,
                    limit: int | None = None) -> dict[str, torch.Tensor]:
        assert self._depth is not None
        images, bounds, depth_valid = self._depth
        camera_rows = self._camera_rows[envs]
        valid = (camera_rows >= 0) & depth_valid[slots, camera_rows.clamp_min(0)[:, None]].all(1)
        selected = valid.nonzero().flatten()[:limit]
        index = slots[selected], camera_rows[selected, None]
        # 采样保留 uint8 像素及每帧的 (min, span)，由消费端在目标设备解包。
        return {"depth_rows": rows[selected], "depth_uint8": images[index], "depth_bounds": bounds[index]}

    def sample_sequences(self, batch_size: int, horizon: int, *,
                         max_depth_rows: int | None = None) -> dict[str, torch.Tensor] | None:
        """Sample H transitions and attach H+1 packed images for each valid camera row."""
        if batch_size < 1 or horizon < 1:
            raise ValueError("batch_size and horizon must be positive")
        if self._size < horizon:
            return None

        # 按时间顺序抽取 H 条连续转移，窗口首帧可以是新段起点。
        order = self._ordered_slots()
        if self._sequence_candidates is None or self._sequence_candidates[0] != horizon:
            segments = self._storage["segment_start"][order].cumsum(dim=0, dtype=torch.int32)
            candidates = (segments[horizon - 1:] == segments[:self._size - horizon + 1]).nonzero()
            self._sequence_candidates = horizon, segments, candidates
        _, segments, candidates = self._sequence_candidates
        pairs = self._sample_pairs(candidates, batch_size)
        if pairs is None:
            return None

        starts, envs = pairs
        slots = order[starts[:, None] + torch.arange(horizon, device=self.device)]
        batch = {name: self._storage[name][slots, envs[:, None]]
                 for name in ("state", "applied_targets", "next_state", "scene_id") if name in self._storage}
        batch["env_ids"] = envs
        if self._depth is not None:
            # 在同一物理批次中找具备 H+1 张有效深度的行，末帧也必须属于同一段。
            end = starts + horizon
            same_segment = segments[end.clamp_max(self._size - 1), envs] == segments[starts, envs]
            rows = ((end < self._size) & same_segment).nonzero().flatten()
            depth_slots = order[starts[rows, None] + torch.arange(horizon + 1, device=self.device)]
            # depth_rows 对应原物理批次的行，只读取这些行的图像序列。
            batch.update(self._read_depth(depth_slots, envs[rows], rows, max_depth_rows))
        return batch

    def sample_starts(self, batch_size: int, history_length: int) -> dict[str, torch.Tensor] | None:
        """Sample shared policy starts; depth_rows indexes the camera observations that exist."""
        if batch_size < 1 or history_length < 1:
            raise ValueError("batch_size and history_length must be positive")
        if "proprio" not in self._storage:
            return None

        order = self._ordered_slots()
        positions = torch.arange(self._size, device=self.device)[:, None]
        first = torch.where(self._storage["segment_start"][order], positions, 0).cummax(0).values
        allowed = positions - first >= history_length - 1
        if "reset_start" in self._storage:
            # 仅真实 reset 可以重复首帧。采集断点或环形覆盖需要等历史积满。
            allowed |= self._storage["reset_start"][order].gather(0, first)
        pairs = self._sample_pairs(allowed.nonzero(), batch_size)
        if pairs is None:
            return None

        starts, envs = pairs
        slots = order[starts]
        offsets = torch.arange(1 - history_length, 1, device=self.device)
        # 历史最后一帧就是起点，能补齐的部分重复该段首帧。
        history = (starts[:, None] + offsets).clamp_min(first[starts, envs, None])
        # Mimic 和 Command 共用起点状态、本体历史、场景和参考帧，有相机时附带起点深度。
        batch = {name: self._storage[name][slots, envs]
                 for name in ("state", "scene_id", "reference_frame") if name in self._storage}
        batch["env_ids"] = envs
        batch["history"] = self._storage["proprio"][order[history], envs[:, None]]
        if self._depth is not None:
            batch.update(self._read_depth(slots[:, None], envs, torch.arange(batch_size, device=self.device)))
            batch["depth_uint8"] = batch["depth_uint8"][:, 0]
            batch["depth_bounds"] = batch["depth_bounds"][:, 0]
        return batch

    def get_rng_state(self) -> torch.Tensor:
        return self._generator.get_state()

    def set_rng_state(self, state: torch.Tensor) -> None:
        self._generator.set_state(state.cpu())
