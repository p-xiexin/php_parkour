"""按固定窗口回报更新的重置起点采样。"""

import math

import torch


class ReturnQualitySampler:
    def __init__(self, env, config, gamma):
        self.env, self.config = env, dict(config)
        self.gamma = float(gamma)
        cmd = env.command_manager.get_state("motion_command")
        # 沿用 PHP 的全局分箱；一个合并动作文件仍是一条全局帧轴。
        self.bin_count = cmd.adaptive_timesteps_sampler.num_bins
        self.frame_count = cmd.motion.time_step_total
        self.v_max = sum(max(0., term.weight) for term in env.reward_manager._term_cfgs) * env.dt / (1 - self.gamma)
        self.value = torch.full((self.bin_count,), self.v_max, device=env.device)
        self.count = torch.zeros(self.bin_count, device=env.device)
        self.effort = torch.zeros(self.bin_count, dtype=torch.float64, device=env.device)
        self.probabilities = torch.full_like(self.value, 1 / self.bin_count)

        shape = (env.num_envs, self.config["horizon"])
        self._frames = torch.zeros(shape, dtype=torch.long, device=env.device)
        self._rewards = torch.zeros(shape, device=env.device)
        self._terminated = torch.zeros(shape, dtype=torch.bool, device=env.device)
        self._clip_end = torch.zeros(shape, dtype=torch.bool, device=env.device)
        self._timed_out = torch.zeros(shape, dtype=torch.bool, device=env.device)
        self._step = 0
        self.metrics = {}
        self.reference_envs = None
        self.uniform_reset = False

    def _bins(self, frames):
        return frames * self.bin_count // self.frame_count

    @torch.no_grad()
    def record(self, frames, rewards, terminated, clip_end, timed_out):
        """环境重置完成后记录原帧的转移；新分布用于下一次重置。"""
        if self.env.is_evaluating:
            return None
        col = self._step
        self._frames[:, col] = frames
        self._rewards[:, col] = rewards
        self._terminated[:, col] = terminated
        self._clip_end[:, col] = clip_end
        self._timed_out[:, col] = timed_out
        self._step += 1
        if self._step < self.config["horizon"]:
            return None
        self._step = 0
        self._update()
        self.probabilities = self._distribution()
        return self.probabilities

    def _dones(self):
        return self._terminated | self._clip_end | self._timed_out

    def _returns(self):
        # 失败接0，动作末尾接全局均值，超时和窗口末尾接下一帧所在bin的价值。
        f_next = (self._frames + 1).clamp(max=self.frame_count - 1)
        V_next = torch.where(
            self._terminated, 0.,
            torch.where(self._clip_end, self.value.mean(), self.value[self._bins(f_next)]),
        )
        done = self._dones()
        G = torch.empty_like(self._rewards)
        G_next = V_next[:, -1]
        for t in reversed(range(self.config["horizon"])):
            G_next = torch.where(done[:, t], V_next[:, t], G_next)
            G[:, t] = self._rewards[:, t] + self.gamma * G_next
            G_next = G[:, t]
        return G

    def _update(self):
        G = self._returns()
        done = self._dones()
        frames = self._frames
        if self.reference_envs is not None:
            G, done, frames = G[self.reference_envs], done[self.reference_envs], frames[self.reference_envs]
        n_env, horizon = done.shape
        # 每个环境、回合、bin只贡献一个样本：该bin内各步回报的均值。
        episode = done.long().cumsum(1) - done.long()
        envs = torch.arange(n_env, device=done.device).unsqueeze(1)
        key = (envs * horizon + episode) * self.bin_count + self._bins(frames)
        keys, inverse, visits = torch.unique(key.reshape(-1), return_inverse=True, return_counts=True)
        samples = torch.zeros(keys.numel(), device=G.device)
        samples.scatter_add_(0, inverse, G.reshape(-1))
        samples /= visits
        bins = keys % self.bin_count
        n_new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
        G_sum = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        self.count = self.count.clamp(max=self.config["memory"]) + n_new
        self.value = torch.where(
            n_new > 0, self.value + (G_sum - n_new * self.value) / self.count, self.value,
        )

    def _distribution(self):
        prob_focus = torch.softmax(-self.config["steepness"] * self.value / self.v_max, dim=0)
        self.effort += prob_focus.double().square()
        prob_keep = (self.effort / self.effort.sum()).float()
        explore, keep = self.config["explore"], self.config["keep"]
        return explore / self.bin_count + (1 - explore - keep) * prob_focus + keep * prob_keep

    @property
    def sampling_probabilities(self):
        return self.probabilities

    @torch.no_grad()
    def sample_global_time_steps(self, count):
        if count == 0:
            return torch.empty(0, dtype=torch.long, device=self.value.device)
        if self.uniform_reset:
            return torch.randint(self.frame_count, (count,), device=self.value.device)
        bins = torch.multinomial(self.probabilities, count, replacement=True)
        phase = (bins + torch.rand(count, device=self.value.device)) / self.bin_count
        return (phase * self.frame_count).long().clamp_(0, self.frame_count - 1)

    def update_current_bin_failed_count(self, frames):
        # PHP保留的失败计数回调；分布统一由record的窗口回报更新。
        pass

    def update_bin_failed_count(self):
        pass

    def get_stats(self):
        prob = self.probabilities
        self.metrics["sampling_entropy"] = -(prob * (prob + 1e-12).log()).sum() / math.log(max(2, self.bin_count))
        self.metrics["sampling_top1_prob"] = prob.max()
        self.metrics["sampling_top1_bin"] = prob.argmax().float() / self.bin_count

    def state_dict(self):
        return {name: getattr(self, name).clone() for name in ("value", "count", "effort", "probabilities")}

    def load_state_dict(self, state):
        for name, value in state.items():
            getattr(self, name).copy_(value)
        self.init_buffers()

    def init_buffers(self):
        # 重启从新回合采集；保留长期分箱统计，丢弃尚不足20步的窗口。
        for name in ("_frames", "_rewards", "_terminated", "_clip_end", "_timed_out"):
            getattr(self, name).zero_()
        self._step = 0
        self.metrics.clear()
