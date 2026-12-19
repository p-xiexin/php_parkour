"""SuperMimic return-based reset curriculum on the WBT motion timeline."""

import torch
from holosoma.managers.command.terms.wbt import AdaptiveTimestepsSampler


class ResetSampler(AdaptiveTimestepsSampler):
    """Reuse WBT's global frame sampling and diagnostics. Estimate difficulty from real returns."""

    def __init__(self, env, cfg, gamma: float):
        motion = env.command_manager.get_state("motion_command").motion
        super().__init__(motion.time_step_total, env.device, int(1 / env.dt))
        self.cfg = cfg
        self.gamma = gamma
        self.ends = motion.motion_ends
        weights = (term.weight for term in env.reward_manager.cfg.terms.values())
        self.v_max = sum(max(w, 0.) for w in weights) * env.dt / (1 - gamma)
        self.value = torch.full((self.num_bins,), self.v_max, device=env.device)
        self.count = torch.zeros_like(self.value)
        self.effort = torch.zeros_like(self.value, dtype=torch.float64)
        self.probabilities = torch.full_like(self.value, 1 / self.num_bins)

        shape = (cfg.horizon, env.num_envs)
        self.frames = torch.empty(shape, device=env.device, dtype=torch.long)
        self.rewards = torch.empty(shape, device=env.device)
        self.failures = torch.empty(shape, device=env.device, dtype=torch.bool)
        self.timeouts = torch.empty_like(self.failures)

    @property
    def sampling_probabilities(self):
        return self.probabilities

    def init_buffers(self):
        # WBT calls this on reset_all. Only incomplete windows belong to the old episodes.
        self.cursor = 0

    def update_current_bin_failed_count(self, failed_at_time_step):
        """WBT failure callback. Failures are already included in record()."""

    def update_bin_failed_count(self):
        """WBT step callback. Only a complete return window changes our distribution."""

    @torch.no_grad()
    def record(self, step, reward, timeout):
        """Record the outgoing frame even when WBT has already selected a new one."""
        t = self.cursor
        self.frames[t] = step["reference_frame"]
        self.rewards[t] = reward
        self.failures[t] = step["terminated"]
        self.timeouts[t] = timeout
        self.cursor += 1
        if self.cursor == self.cfg.horizon:
            self.cursor = 0
            self._update()

    def _update(self):
        # Bootstrap clip ends from the global mean, timeouts from the next bin and failures from zero.
        following = (self.frames + 1).clamp_max(len(self.ends) - 1)
        clip_end = self.ends[following]
        done = self.failures | self.timeouts | clip_end
        next_value = self.value[following * self.num_bins // len(self.ends)]
        bootstrap = torch.where(clip_end, self.value.mean(), torch.where(self.failures, 0., next_value))
        returns = torch.empty_like(self.rewards)
        G = bootstrap[-1]
        for t in reversed(range(self.cfg.horizon)):
            G = self.rewards[t] + self.gamma * torch.where(done[t], bootstrap[t], G)
            returns[t] = G

        # Each (environment, episode, bin) contributes one sample, regardless of dwell time.
        horizon, num_envs = done.shape
        episode = done.long().cumsum(0) - done.long()
        episode += torch.arange(num_envs, device=self.device) * horizon
        keys = episode * self.num_bins + self.frames * self.num_bins // len(self.ends)
        keys, inverse, visits = keys.flatten().unique(return_inverse=True, return_counts=True)
        samples = returns.new_zeros(len(keys)).scatter_add_(0, inverse, returns.flatten()) / visits
        bins = keys % self.num_bins
        n = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
        total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        self.count.clamp_max_(self.cfg.memory).add_(n)
        self.value.add_((total - n * self.value) / self.count.clamp_min(1))

        focus = torch.softmax(-self.cfg.steepness * self.value / self.v_max, 0)
        self.effort.add_(focus.double().square())
        keep = (self.effort / self.effort.sum()).float()
        explore = self.cfg.explore
        self.probabilities = explore / self.num_bins + (1 - explore - self.cfg.keep) * focus + self.cfg.keep * keep

    def state_dict(self):
        return {k: getattr(self, k) for k in ("value", "count", "effort", "probabilities")}

    def load_state_dict(self, state):
        for name, target in self.state_dict().items():
            target.copy_(state[name])
        self.init_buffers()
