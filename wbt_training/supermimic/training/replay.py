"""固定转移存储、参数组和序列采样。"""
from __future__ import annotations

import torch


class ReplayBuffer:
    def __init__(self, capacity, num_envs, *, state_dim, action_dim, body_count,
                 link_count, depth_start, proprio_dim, context_dim=33, device="cpu",
                 depth_shape=(1, 58, 87)):
        self.capacity, self.num_envs = capacity, num_envs
        self.device = torch.device(device)
        self.cursor = self.size = 0
        self.depth_start = depth_start
        shape = (capacity, num_envs-depth_start, *depth_shape)
        self.depth = torch.empty(shape, dtype=torch.uint8, device=self.device)
        self.depth_range = torch.empty(capacity, num_envs-depth_start, 2,
                                      dtype=torch.float32, device=self.device)
        # 所有逐步字段一次分配；参数只保存一次，转移引用参数组编号。
        shapes = {
            "state": (state_dim,), "action": (action_dim,), "next_state": (state_dim,),
            "target_q": (action_dim,), "relative_body_target_pos": (body_count, 3),
            "relative_body_target_quat": (body_count, 4),
        }
        shapes.update(proprio=(proprio_dim,), command=(3,))
        self.fields = {name: torch.empty(capacity, num_envs, *shape, device=self.device)
                       for name, shape in shapes.items()}
        for name in ("frame", "episode_step", "parameter_id"):
            self.fields[name] = torch.zeros(capacity, num_envs, dtype=torch.long, device=self.device)
        for name in ("terminated", "truncated", "continuous", "observation_valid"):
            self.fields[name] = torch.zeros(capacity, num_envs, dtype=torch.bool, device=self.device)
        for name in ("branch", "goal_frame", "goal_end"):
            self.fields[name] = torch.zeros(capacity, num_envs, dtype=torch.long, device=self.device)
        for name in ("command_from_reference", "history_reset", "reference_active"):
            self.fields[name] = torch.zeros(capacity, num_envs, dtype=torch.bool, device=self.device)
        self.parameters = {name: torch.empty(0, *shape, device=self.device) for name, shape in {
            "env_origin": (3,), "default_dof_pos": (action_dim,),
            "context": (context_dim,), "com_offsets": (link_count, 3),
        }.items()}

    def add_parameters(self, *, env_origin, default_dof_pos, context, com_offsets):
        """登记一组环境参数，返回各环境的编号；旧参数组继续服务历史数据。"""
        start = len(self.parameters["context"])
        values = dict(env_origin=env_origin, default_dof_pos=default_dof_pos,
                      context=context, com_offsets=com_offsets)
        for name, value in values.items():
            self.parameters[name] = torch.cat((self.parameters[name], value.detach().to(self.device)), 0)
        return torch.arange(start, start+len(context), device=self.device)

    def append(self, transition, parameter_ids):
        for name, storage in self.fields.items():
            value = parameter_ids if name == "parameter_id" else transition[name]
            storage[self.cursor].copy_(value.detach())
        # 每图仿射量化，不裁去 PHP 噪声尾部；恒图使用零码值。
        d_norm = transition["depth"].detach().float()
        lo = d_norm.flatten(1).amin(1)
        span = d_norm.flatten(1).amax(1)-lo
        shape = (-1, *([1]*(d_norm.ndim-1)))
        scale = torch.where(span > 0, span, 1.).view(shape)
        d_u8 = ((d_norm-lo.view(shape))/scale*255).round().to(torch.uint8)
        self.depth[self.cursor].copy_(d_u8)
        self.depth_range[self.cursor].copy_(torch.stack((lo, span), -1))
        self.cursor = (self.cursor+1) % self.capacity
        self.size = min(self.size+1, self.capacity)

    def order(self):
        start = self.cursor if self.size == self.capacity else 0
        return (torch.arange(self.size, device=self.device)+start) % self.capacity

    def _gather(self, times, envs, device, fields=None):
        names = (*self.fields, *self.parameters) if fields is None else fields
        ids = self.fields["parameter_id"][times, envs]
        batch = {}
        for name in names:
            if name in ("depth", "next_depth"):
                t = (times+1) % self.capacity if name == "next_depth" else times
                value = self.depth[t, envs-self.depth_start].to(device).float()
                bounds = self.depth_range[t, envs-self.depth_start].to(device)
                shape = (*bounds.shape[:-1], *([1]*(self.depth.ndim-2)))
                value = value*(bounds[..., 1].view(shape)/255)+bounds[..., 0].view(shape)
            elif name in self.fields:
                value = self.fields[name][times, envs]
            else:
                value = self.parameters[name][ids]
            batch[name] = value.to(device)
        return batch

    def sample_sequences(self, batch_size, horizon, *, valid_starts=None, device=None, fields=None, mode="complete"):
        """complete：完整物理窗口；prefix：含真实后继图像的有效前缀。"""
        prefix_window = mode == "prefix"
        if prefix_window and self.size < 2:
            return None
        if not prefix_window and self.size < horizon:
            raise ValueError("Not enough replay ticks for the requested window")
        order = self.order()
        ended = self.fields["terminated"][order] | self.fields["truncated"][order]
        breaks = ~self.fields["continuous"][order][1:] | ended[:-1]
        if prefix_window:
            # 图像来自下一采集槽；终止步的物理目标可用，但其后继图像已重置。
            obs_valid = self.fields["observation_valid"][order]
            breaks |= self.fields["history_reset"][order][1:] | ~obs_valid[:-1] | ~obs_valid[1:]
            candidates = order[:-1]
            allowed = ~breaks
            allowed &= torch.arange(self.num_envs, device=self.device) >= self.depth_start
        else:
            # 物理窗口不跨回合/状态跳变，末步允许终止并保留重置前目标。
            candidates = order[:self.size-horizon+1]
            prefix = torch.cat((torch.zeros(1, self.num_envs, dtype=torch.long, device=self.device),
                                breaks.cumsum(0)), 0)
            allowed = prefix[horizon-1:] == prefix[:len(candidates)]
        if valid_starts is not None:
            allowed &= valid_starts.to(self.device)[candidates]
        counts = allowed.cumsum(0)
        total = counts[-1]
        if prefix_window and not (total > 0).any():
            return None
        device = self.device if device is None else device
        # CPU 存储仍使用训练设备的随机流，只传回选中的小批索引。
        e = torch.multinomial((total > 0).float().to(device), batch_size, replacement=True).to(self.device)
        rank = (torch.rand(batch_size, device=device).to(self.device) * total[e]).long()
        t = torch.searchsorted(counts.T[e].contiguous(), rank[:, None], right=True).squeeze(1)
        positions = t[:, None]+torch.arange(horizon, device=self.device)
        if prefix_window:
            # 固定张量长度；超出已写入后继帧的部分只填充已知槽，损失掩码为零。
            in_range = positions < self.size-1
            positions = positions.clamp_max(self.size-2)
        times = order[positions]
        envs = e[:, None].expand(-1, horizon)
        if fields is not None:
            fields = tuple(dict.fromkeys((*fields, "continuous", "terminated", "truncated")))
        batch = self._gather(times, envs, device, fields)
        if prefix_window:
            valid = (~breaks[positions, envs] & in_range).to(device)
        else:
            valid = batch["continuous"].clone()
            valid[:, 0] = True
            valid[:, 1:] &= ~batch["terminated"][:, :-1] & ~batch["truncated"][:, :-1]
        batch["mask"] = valid.float().cumprod(1)
        return batch

    def sample_starts(self, batch_size, valid_starts, *, device=None, fields=None, history_length=1):
        """合法性由任务层提供；只在已写入的数据中均匀采样。"""
        order = self.order()
        allowed = valid_starts.to(self.device)[order]
        starts = allowed.nonzero()
        device = self.device if device is None else device
        selected = torch.randint(len(starts), (batch_size,), device=device).to(self.device)
        t, e = starts[selected].unbind(1)
        batch = self._gather(order[t], e, device, fields)
        length = history_length
        if length > 1:
            # 本体历史在回合起点补齐；推扰不清除历史。
            positions = torch.arange(length, device=self.device)
            logical = (t[:, None] + positions - length + 1).clamp_min(0)
            slots = order[logical]
            reset = self.fields["history_reset"][slots, e[:, None]]
            boundary = torch.where(reset, positions, 0).amax(1)
            selected = torch.maximum(positions[None], boundary[:, None])
            slots = slots.gather(1, selected)
            batch["history"] = self.fields["proprio"][slots, e[:, None]].to(device)
        return batch

    @property
    def bytes(self):
        return sum(value.numel()*value.element_size()
                   for value in (*self.fields.values(), *self.parameters.values(), self.depth, self.depth_range)
                   if value is not None)
