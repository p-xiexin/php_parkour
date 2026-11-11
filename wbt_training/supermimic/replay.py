"""Real transition storage, sampling and reset/clip/layout masks."""
from __future__ import annotations

import torch
from .acceleration import require_finite
import time
from .world_model import model_context, select_fields


CONTINUITY_FIELD = "current/continuous_from_previous"


def physical_state_continuity(current: torch.Tensor, previous_terminal: torch.Tensor,
                              atol: float = 1e-5) -> torch.Tensor:
    """Compare logged states across callbacks outside the controlled transition.

    Root pose is xyzw and all other fields are physical scalar/vector values.
    Quaternion sign is immaterial. In particular, a post-reward velocity push
    is a boundary for deterministic model fitting, not a failure termination.
    """
    if current.shape != previous_terminal.shape or current.shape[-1] < 7:
        raise ValueError("Physical states must have matching pose/state shapes")
    linear = torch.cat((current[..., :3]-previous_terminal[..., :3],
                        current[..., 7:]-previous_terminal[..., 7:]), -1)
    q = current[..., 3:7]
    old_q = previous_terminal[..., 3:7]
    quaternion_error = torch.minimum((q-old_q).abs().amax(-1), (q+old_q).abs().amax(-1))
    return (linear.abs().amax(-1) <= atol) & (quaternion_error <= atol)


def valid_sequence_starts(
    episode: torch.Tensor,
    clip: torch.Tensor,
    frame: torch.Tensor,
    terrain: torch.Tensor,
    done: torch.Tensor,
    horizon: int,
    continuity: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return (time, env) starts for complete contiguous real transitions.

    Inputs are [time, env]. A terminal transition is allowed at the final step
    (its pre-reset state is available), but never in the middle of a sequence.
    A frame jump, even within the same clip, invalidates a sequence. Optional
    ``continuity[t]`` says current[t] equals terminal[t-1]; its first element
    is ignored, so starting AFTER an external perturbation remains valid.
    """
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if any(x.shape != episode.shape for x in (clip, frame, terrain, done)):
        raise ValueError("Boundary fields must have identical [time, env] shapes")
    if continuity is not None and continuity.shape != episode.shape:
        raise ValueError("Continuity must have the same [time, env] shape")
    n = episode.shape[0] - horizon + 1
    if n <= 0:
        return torch.empty((0, 2), dtype=torch.long, device=episode.device)
    valid = torch.ones((n, episode.shape[1]), dtype=torch.bool, device=episode.device)
    for offset in range(1, horizon):
        valid &= episode[offset:offset+n] == episode[:n]
        valid &= clip[offset:offset+n] == clip[:n]
        valid &= terrain[offset:offset+n] == terrain[:n]
        valid &= frame[offset:offset+n] == frame[:n] + offset
        valid &= ~done[offset-1:offset-1+n].bool()
        if continuity is not None:
            valid &= continuity[offset:offset+n].bool()
    return valid.nonzero(as_tuple=False)


def heldout_masks(clip: torch.Tensor, terrain: torch.Tensor, folds: int = 5):
    """Independent clip AND layout split; cross-partition pairs are discarded.

    Validation clips/layouts never enter model training. A combined-pair hash
    alone would leak the same clip or layout into both partitions.
    """
    if folds < 2:
        raise ValueError("At least two folds required")
    held_clip = clip.remainder(folds) == 0
    held_terrain = terrain.remainder(folds) == 0
    return ~held_clip & ~held_terrain, held_clip & held_terrain


class OnlineReplay:
    def __init__(self, capacity_ticks, num_envs, device="cpu", immutable_fields=()):
        if capacity_ticks < 8:
            raise ValueError("Replay must support at least eight ticks")
        self.capacity, self.num_envs = capacity_ticks, num_envs
        self.cursor, self.size = 0, 0
        self.fields = {}
        self.device = torch.device(device)
        self._masked_start_cache = {}
        self.immutable_fields = frozenset(immutable_fields)
        self._immutable_bases = {}

    @property
    def bytes(self):
        storage = {v.untyped_storage().data_ptr(): v.untyped_storage().nbytes() for v in self.fields.values()}
        return sum(storage.values())

    def append(self, current, terminal, actor_obs, critic_obs, action):
        self._masked_start_cache.clear()
        values = {"current/"+k: v for k, v in current.items()
                  if k not in {"contact_forces_history","contact_strengths"}}
        values.update({"next/"+k: v for k, v in terminal.items()
                       if k not in {"contact_forces_history","contact_strengths"}})
        values.update({"actor_obs": actor_obs, "critic_obs": critic_obs, "policy_action": action})
        if self.size:
            previous = self.fields["next/state"][(self.cursor-1) % self.capacity]
            continuity = physical_state_continuity(current["state"].detach().to(self.device), previous)
        else:
            continuity = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Derived from physical labels, never trusted from a reused caller dict.
        values[CONTINUITY_FIELD] = continuity
        for name, value in values.items():
            if value.shape[0] != self.num_envs:
                raise ValueError(f"Unexpected env axis for {name}: {value.shape}")
            if name in self.immutable_fields:
                # Current/next static context share ONE per-env table, with a
                # zero-stride time axis. Every label remains available. Assert
                # immutability rather than silently rewriting earlier history.
                key = name.partition("/")[2] or name
                if key not in self._immutable_bases:
                    self._immutable_bases[key] = value.detach().to(self.device).clone()
                base = self._immutable_bases[key]
                require_finite((base == value.to(self.device)).all(), f"Immutable replay field changed: {name}")
                if name not in self.fields:
                    self.fields[name] = base[None].expand(self.capacity, *base.shape)
                continue
            if name not in self.fields:
                self.fields[name] = torch.empty((self.capacity, *value.shape), dtype=value.dtype, device=self.device)
            self.fields[name][self.cursor].copy_(value.detach().to(self.device))
        self.cursor = (self.cursor+1) % self.capacity
        self.size = min(self.size+1, self.capacity)

    def order(self):
        start = self.cursor if self.size == self.capacity else 0
        return (torch.arange(self.size, device=self.device)+start).remainder(self.capacity)

    def sample(self, batch_size, horizon, *, partition="train", imagination=False, motion_ends=None,
               max_episode_steps=None, device="cuda", keys=None, valid_imagination_start=None):
        order = self.order()
        get = lambda name: self.fields[name][order]
        done = get("next/terminated").bool() | get("next/truncated").bool()
        starts = valid_sequence_starts(get("current/episode"), get("current/clip"),
            get("current/frame"), get("current/terrain"), done, 1 if imagination else horizon,
            continuity=get(CONTINUITY_FIELD))
        if not len(starts):
            raise RuntimeError("Replay has no valid sequence")
        t, e = starts.unbind(1)
        train, val = heldout_masks(get("current/clip"), get("current/terrain"))
        mask = train if partition == "train" else val if partition == "validation" else torch.ones_like(train)
        q, s = get("current/observation_base_quat"), get("current/state")
        fresh = torch.minimum((q-s[..., 3:7]).abs().amax(-1), (q+s[..., 3:7]).abs().amax(-1)) < 1e-5
        fresh &= (get("current/scan_pos")-s[..., :3]).abs().amax(-1) < 1e-4
        if "current/scan_quat" in self.fields:
            sensor_q = get("current/scan_quat")
            fresh &= torch.minimum((sensor_q-s[..., 3:7]).abs().amax(-1),
                (sensor_q+s[..., 3:7]).abs().amax(-1)) < 1e-5
        if imagination:
            allowed = mask[t, e] & fresh[t, e]
            frame = get("current/frame")[t, e]
            if (motion_ends is None and valid_imagination_start is None) or max_episode_steps is None:
                raise ValueError("Imagination requires reference and timeout boundaries")
            if valid_imagination_start is not None:
                allowed &= valid_imagination_start(frame, horizon)
            else:
                motion_ends = motion_ends.to(self.device)
                for offset in range(horizon+1):
                    index = frame+offset
                    allowed &= index < len(motion_ends)
                    allowed &= ~motion_ends[index.clamp_max(len(motion_ends)-1)]
            allowed &= get("current/episode_step")[t, e]+horizon < max_episode_steps
        else:
            allowed = torch.stack([mask[t+i, e] & fresh[t+i, e] for i in range(horizon)]).all(0)
        starts = starts[allowed]
        if len(starts) == 0:
            raise RuntimeError(f"Replay has no valid {partition} starts for horizon {horizon}")
        selected = starts[torch.randint(len(starts), (batch_size,), device=self.device)]
        t, e = selected.unbind(1)
        width = 1 if imagination else horizon
        times = order[t[:, None]+torch.arange(width, device=self.device)[None]]
        envs = e[:, None].expand(-1, width)
        result = {name: value[times, envs].to(device) for name, value in self.fields.items()
                  if keys is None or name in keys}
        result["env_id"] = e.to(device)
        return result

    def sample_masked(self, batch_size, horizon=8, *, partition="all", keys=None, device=None):
        """Sample windows with loss masks; stop at reset/clip/layout/push.

        Terminal transitions remain useful even if fewer than eight real steps
        survive. Later entries are masked rather than stitched to a new episode.
        """
        if self.size < horizon:
            raise RuntimeError("Not enough collected ticks for the requested window")
        cache_key = (horizon, partition)
        if cache_key not in self._masked_start_cache:
            order = self.order()
            candidates = order[:self.size-horizon+1]
            clip = self.fields["current/clip"][candidates]
            layout = self.fields["current/terrain"][candidates]
            train, val = heldout_masks(clip, layout)
            allowed = train if partition == "train" else val if partition == "validation" else torch.ones_like(train)
            starts = allowed.nonzero()
            if not len(starts):
                raise RuntimeError("No masked replay starts in partition")
            self._masked_start_cache[cache_key] = (order, starts)
        order, starts = self._masked_start_cache[cache_key]
        chosen = starts[torch.randint(len(starts), (batch_size,), device=self.device)]
        time, env = chosen.unbind(1)
        index = order[time[:, None]+torch.arange(horizon, device=self.device)[None]]
        slots = env[:, None].expand(-1, horizon)
        fields = {name: self.fields[name][index, slots] for name in
            ("current/episode", "current/clip", "current/terrain", "current/frame", "next/terminated", "next/truncated")}
        valid = torch.ones((batch_size, horizon), dtype=torch.bool, device=self.device)
        for name in ("current/episode", "current/clip", "current/terrain"):
            valid &= fields[name] == fields[name][:, :1]
        valid &= fields["current/frame"] == fields["current/frame"][:, :1]+torch.arange(horizon, device=self.device)[None]
        done = fields["next/terminated"].bool() | fields["next/truncated"].bool()
        valid[:, 1:] &= ~done[:, :-1]
        valid[:, 1:] &= self.fields[CONTINUITY_FIELD][index[:, 1:], slots[:, 1:]]
        mask = valid.float().cumprod(1)
        target_device = self.device if device is None else device
        result = {name: value[index, slots].to(target_device) for name,value in self.fields.items()
                  if keys is None or name in keys}
        result["mask"] = mask.to(target_device)
        result["env_id"] = env.to(target_device)
        return result

    def state_dict(self):
        return {"capacity": self.capacity, "num_envs": self.num_envs, "cursor": self.cursor,
                "size": self.size, "fields": self.fields, "immutable_fields": sorted(self.immutable_fields)}

    def load_state_dict(self, state):
        self._masked_start_cache.clear()
        if state["capacity"] != self.capacity or state["num_envs"] != self.num_envs:
            raise ValueError("Replay shape mismatch on resume")
        self.cursor, self.size = state["cursor"], state["size"]
        self.immutable_fields = frozenset(state.get("immutable_fields", self.immutable_fields))
        self.fields, self._immutable_bases = {}, {}
        valid_slots = (torch.arange(self.size)+(self.cursor if self.size == self.capacity else 0)) % self.capacity
        for name, value in state["fields"].items():
            if name in self.immutable_fields:
                key = name.partition("/")[2] or name
                first = value[int(valid_slots[0])]
                # Loading old dense checkpoints must verify all valid entries.
                # Native compressed checkpoints need only check their base.
                if value.stride(0) != 0:
                    require_finite((value[valid_slots.to(value.device)] == first).all(),
                        f"Checkpoint replay field is not immutable: {name}")
                if key not in self._immutable_bases:
                    self._immutable_bases[key] = first.to(self.device).clone()
                base = self._immutable_bases[key]
                require_finite((base == first.to(self.device)).all(), f"Checkpoint static aliases disagree: {name}")
                self.fields[name] = base[None].expand(self.capacity, *base.shape)
            else:
                self.fields[name] = value.to(self.device)
        if CONTINUITY_FIELD not in self.fields:
            # Legacy snapshots have all physical labels needed to recover the
            # boundary exactly. Do not silently treat old pushes as continuous.
            continuity = torch.zeros((self.capacity, self.num_envs), dtype=torch.bool, device=self.device)
            order = self.order()
            for offset in range(1, self.size):
                continuity[order[offset]] = physical_state_continuity(
                    self.fields["current/state"][order[offset]],
                    self.fields["next/state"][order[offset-1]])
            self.fields[CONTINUITY_FIELD] = continuity


def imagination_batch(replay, task, com, size, horizon):
    keys = {"current/"+name for name in ("state", "frame", "action", "env_origin", "context",
        "default_dof_pos",
        "relative_body_target_pos", "relative_body_target_quat")}
    sampled = replay.sample(size, horizon, partition="all", imagination=True,
        valid_imagination_start=task.valid_imagination_start, max_episode_steps=task.max_episode_steps,
        device=task.device, keys=keys)
    current = {k: v[:, 0] for k,v in select_fields(sampled, "current/").items()}
    return {"state": current["state"], "frame": current["frame"], "previous_action": current["action"],
        "origins": current["env_origin"], "context": model_context(current),
        "default_dof_pos": current["default_dof_pos"], "com_offsets": com[sampled["env_id"]],
        "relative_target_pos": current["relative_body_target_pos"],
        "relative_target_quat": current["relative_body_target_quat"]}
