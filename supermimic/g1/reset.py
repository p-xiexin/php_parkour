"""Return-based reset sampling on WBT's variant-major motion timeline."""

import torch
from holosoma.managers.command.terms.wbt import AdaptiveTimestepsSampler


class ReturnSampler(AdaptiveTimestepsSampler):
    """Share return estimates across terrain variants, using WBT for resets and metrics."""

    def __init__(self, env, cfg, *, gamma: float, v_max: float, num_variants: int):
        self.cfg = cfg
        self.gamma = gamma
        self.v_max = v_max
        self.num_variants = num_variants
        motion = env.command_manager.get_state("motion_command").motion
        self.frame_count = motion.time_step_total // self.num_variants
        super().__init__(self.frame_count, env.device, int(1 / env.dt))

        self.num_bins = int(self.frame_count // (self.cfg.bin_seconds / env.dt)) + 1
        self.valid_frames, self.offsets, self.sizes = self._reset_bins(motion.motion_ends[:self.frame_count])

        self.value = torch.full((self.num_bins,), v_max, device=env.device)
        self.count = torch.zeros_like(self.value)
        self.effort = torch.zeros_like(self.value, dtype=torch.float64)
        self.probabilities = torch.full_like(self.value, 1 / self.num_bins)

        shape = (self.cfg.horizon, env.num_envs)
        self.frames = torch.empty(shape, dtype=torch.long, device=env.device)
        self.rewards = torch.empty(shape, device=env.device)
        self.terminated = torch.empty(shape, dtype=torch.bool, device=env.device)
        self.clip_end = torch.empty_like(self.terminated)
        self.timeout = torch.empty_like(self.terminated)

    def _reset_bins(self, ends: torch.Tensor):
        # WBT reserves the final frame of each clip for teleporting.
        frames = (~ends).nonzero().flatten()
        bins = frames * self.num_bins // self.frame_count
        sizes = bins.bincount(minlength=self.num_bins)
        if (sizes == 0).any():
            raise ValueError("Each reset bin needs a non-terminal frame. Increase bin_seconds.")
        return frames, sizes.cumsum(0) - sizes, sizes

    def init_buffers(self):
        # WBT resets the simulator on resume. Only the incomplete rollout is discarded.
        self.cursor = 0

    def update_current_bin_failed_count(self, failed_at_time_step):
        """WBT failure hook. The outgoing transition already carries the termination flag."""

    def update_bin_failed_count(self):
        """WBT step hook. Only completed return windows update the distribution."""

    @property
    def sampling_probabilities(self):
        return self.probabilities

    def sample_global_time_steps(self, num_samples: int) -> torch.Tensor:
        """Draw a bin, a valid frame in that bin, then an independent terrain variant."""
        bins = torch.multinomial(self.probabilities, num_samples, replacement=True)
        offset = (torch.rand(num_samples, device=self.device) * self.sizes[bins]).long()
        frame = self.valid_frames[self.offsets[bins] + offset]
        variant = torch.randint(self.num_variants, (num_samples,), device=self.device)
        return frame + variant * self.frame_count

    @torch.no_grad()
    def record(self, frame, reward, terminated, clip_end, timeout):
        """Record the pre-step frame and real reward. Pushes do not end a return."""
        t = self.cursor
        self.frames[t] = frame % self.frame_count
        self.rewards[t] = reward
        self.terminated[t] = terminated
        self.clip_end[t] = clip_end
        self.timeout[t] = timeout
        self.cursor += 1
        if self.cursor == self.cfg.horizon:
            self._update()
            self.cursor = 0

    def _update(self):
        # Bootstrap failures from zero, clip ends from mean V, and timeouts/window ends from next V.
        done = self.terminated | self.clip_end | self.timeout
        next_bins = (self.frames + 1).clamp_max(self.frame_count - 1) * self.num_bins // self.frame_count
        bootstrap = torch.where(self.clip_end, self.value.mean(), self.value[next_bins])
        bootstrap.masked_fill_(self.terminated, 0.)
        returns = torch.empty_like(self.rewards)
        G = bootstrap[-1]
        for t in reversed(range(self.cfg.horizon)):
            G = self.rewards[t] + self.gamma * torch.where(done[t], bootstrap[t], G)
            returns[t] = G

        # Each (environment, episode, bin) contributes one mean return per window.
        horizon, num_envs = self.frames.shape
        episodes = done.long().cumsum(0) - done.long()
        episodes += torch.arange(num_envs, device=self.device) * horizon
        keys = episodes * self.num_bins + self.frames * self.num_bins // self.frame_count
        keys, inverse, visits = keys.flatten().unique(return_inverse=True, return_counts=True)
        samples = returns.new_zeros(len(keys)).scatter_add_(0, inverse, returns.flatten()) / visits
        bins = keys % self.num_bins
        new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
        total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        self.count.clamp_max_(self.cfg.memory).add_(new)
        self.value.add_((total - new * self.value) / self.count.clamp_min(1))

        self._refresh_probabilities(accumulate=True)

    def _refresh_probabilities(self, *, accumulate: bool):
        # Only a new return window contributes to historical focus. Resume just rebuilds the draw weights.
        cfg = self.cfg
        focus = torch.softmax(-cfg.steepness * self.value / self.v_max, dim=0)
        if accumulate:
            self.effort.add_(focus.double().square())
        total = self.effort.sum()
        keep = torch.where(total > 0, self.effort / total, focus).float()
        self.probabilities = cfg.explore / self.num_bins + (1 - cfg.explore - cfg.keep) * focus + cfg.keep * keep

    def state_dict(self):
        return {"value": self.value, "count": self.count, "effort": self.effort}

    def load_state_dict(self, state):
        if state["value"].shape != self.value.shape:
            raise ValueError("The checkpoint and current motions have different reset bin counts")
        for name, tensor in self.state_dict().items():
            tensor.copy_(state[name])
        self._refresh_probabilities(accumulate=False)
        self.init_buffers()


class PHP5ReturnSampler(ReturnSampler):
    """Use mjlab's frame boundaries while sharing return statistics across terrain variants."""

    def _reset_bins(self, ends: torch.Tensor):
        # Sample on [0, T-2), then back off clip ends by one frame (SuperVisualMimic, App. A.3).
        edges = torch.arange(self.num_bins + 1, device=self.device) * (self.frame_count - 2) // self.num_bins
        frames = torch.arange(self.frame_count, device=self.device) - ends.long()
        return frames, edges[:-1], edges.diff().clamp_min(1)
