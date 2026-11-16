"""固定转移存储、参数组和序列采样。"""
from __future__ import annotations

import torch


class ReplayBuffer:
    def __init__(self, capacity, num_envs, *, state_dim, action_dim, body_count,
                 link_count, actor_dim, critic_dim, context_dim=33, device="cpu"):
        self.capacity, self.num_envs = capacity, num_envs
        self.device = torch.device(device)
        self.cursor = self.size = 0
        self.dimensions = dict(state_dim=state_dim, action_dim=action_dim, body_count=body_count,
            link_count=link_count, actor_dim=actor_dim, critic_dim=critic_dim, context_dim=context_dim)
        # 所有逐步字段一次分配；参数只保存一次，转移引用参数组编号。
        shapes = {
            "state": (state_dim,), "action": (action_dim,), "next_state": (state_dim,),
            "target_q": (action_dim,), "relative_body_target_pos": (body_count, 3),
            "relative_body_target_quat": (body_count, 4),
            "actor_obs": (actor_dim,), "critic_obs": (critic_dim,),
        }
        self.fields = {name: torch.empty(capacity, num_envs, *shape, device=self.device)
                       for name, shape in shapes.items()}
        for name in ("frame", "episode_step", "parameter_id"):
            self.fields[name] = torch.zeros(capacity, num_envs, dtype=torch.long, device=self.device)
        for name in ("terminated", "truncated", "state_valid", "continuous", "observation_valid"):
            self.fields[name] = torch.zeros(capacity, num_envs, dtype=torch.bool, device=self.device)
        self.parameters = {name: torch.empty(0, *shape, device=self.device) for name, shape in {
            "env_origin": (3,), "default_dof_pos": (action_dim,),
            "context": (context_dim,), "com_offsets": (link_count, 3),
        }.items()}

    def add_parameters(self, *, env_origin, default_dof_pos, context, com_offsets):
        """登记一组环境参数，返回各环境的编号；旧参数组继续服务历史数据。"""
        start = len(self.parameters["context"])
        for name, value in dict(env_origin=env_origin, default_dof_pos=default_dof_pos,
                                context=context, com_offsets=com_offsets).items():
            self.parameters[name] = torch.cat((self.parameters[name], value.detach().to(self.device)), 0)
        return torch.arange(start, start+len(context), device=self.device)

    def append(self, transition, parameter_ids):
        for name, storage in self.fields.items():
            value = parameter_ids if name == "parameter_id" else transition[name]
            storage[self.cursor].copy_(value.detach())
        self.cursor = (self.cursor+1) % self.capacity
        self.size = min(self.size+1, self.capacity)

    def order(self):
        start = self.cursor if self.size == self.capacity else 0
        return (torch.arange(self.size, device=self.device)+start) % self.capacity

    def _gather(self, times, envs, device, fields=None):
        names = (*self.fields, *self.parameters) if fields is None else fields
        ids = self.fields["parameter_id"][times, envs]
        return {name: (self.fields[name][times, envs] if name in self.fields
                       else self.parameters[name][ids]).to(device) for name in names}

    def sample_sequences(self, batch_size, horizon, *, valid_starts=None, device=None, fields=None):
        """先均匀抽环境，再均匀抽完整合法窗口；末步允许终止。"""
        if self.size < horizon:
            raise ValueError("Not enough replay ticks for the requested window")
        order = self.order()
        candidates = order[:self.size-horizon+1]
        # 窗口内部不能跨回合、推扰或参考切换，且所有状态目标均有效。
        state_valid = self.fields["state_valid"][order]
        ended = self.fields["terminated"][order] | self.fields["truncated"][order]
        breaks = ~self.fields["continuous"][order][1:] | ended[:-1] | ~state_valid[:-1]
        prefix = torch.cat((torch.zeros(1, self.num_envs, dtype=torch.long, device=self.device),
                            breaks.cumsum(0)), 0)
        allowed = (prefix[horizon-1:] == prefix[:len(candidates)]) & state_valid[horizon-1:]
        if valid_starts is not None:
            allowed &= valid_starts.to(self.device)[candidates]
        counts = allowed.cumsum(0)
        total = counts[-1]
        device = self.device if device is None else device
        # CPU 存储仍使用训练设备的随机流，只传回选中的小批索引。
        e = torch.multinomial((total > 0).float().to(device), batch_size, replacement=True).to(self.device)
        rank = (torch.rand(batch_size, device=device).to(self.device) * total[e]).long()
        t = torch.searchsorted(counts.T[e].contiguous(), rank[:, None], right=True).squeeze(1)
        times = order[t[:, None]+torch.arange(horizon, device=self.device)]
        envs = e[:, None].expand(-1, horizon)
        if fields is not None:
            fields = tuple(dict.fromkeys((*fields, "continuous", "state_valid", "terminated", "truncated")))
        batch = self._gather(times, envs, device, fields)
        valid = batch["continuous"].clone()
        valid[:, 0] = True
        valid[:, 1:] &= batch["state_valid"][:, :-1] & ~batch["terminated"][:, :-1] & ~batch["truncated"][:, :-1]
        batch["mask"] = valid.float().cumprod(1)
        return batch

    def sample_starts(self, batch_size, valid_starts, *, device=None, fields=None):
        """合法性由任务层提供；只在已写入的数据中均匀采样。"""
        order = self.order()
        starts = valid_starts.to(self.device)[order].nonzero()
        device = self.device if device is None else device
        selected = torch.randint(len(starts), (batch_size,), device=device).to(self.device)
        t, e = starts[selected].unbind(1)
        return self._gather(order[t], e, device, fields)

    @property
    def bytes(self):
        return sum(value.numel()*value.element_size()
                   for value in (*self.fields.values(), *self.parameters.values()))

    def state_dict(self):
        return dict(capacity=self.capacity, num_envs=self.num_envs, dimensions=self.dimensions,
                    cursor=self.cursor, size=self.size, fields=self.fields, parameters=self.parameters)

    def load_state_dict(self, state):
        # CPU 恢复接管已加载的张量，避免复制整份回放；调用方不再修改 payload。
        self.cursor, self.size = state["cursor"], state["size"]
        for name, storage in self.fields.items():
            self.fields[name] = state["fields"][name].to(self.device).view_as(storage)
        self.parameters = {name: value.to(self.device) for name, value in state["parameters"].items()}
