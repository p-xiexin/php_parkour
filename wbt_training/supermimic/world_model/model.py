"""机体系速度增量预测与状态积分。"""
from __future__ import annotations

import torch
from torch import nn
from rsl_rl.modules import EmpiricalNormalization


# Physical context: friction, 29 encoder biases, torso COM xyz.
_CONTEXT_OFFSET = (.75,) + (0.,) * 32
_CONTEXT_SCALE = (.45,) + (.01,) * 29 + (.05,) * 3


class WorldModel(nn.Module):
    """PD targets -> 35 body-frame velocity increments -> next PHP state."""

    canonical_dim = 68
    context_dim = 33

    def __init__(self, terrain_dim=32, hidden=(2048, 2048, 2048), *,
                 heightmap_shape=(15, 23), dt=.02, decimation=4,
                 depth_dim=32, depth_hidden=(256, 256)):
        super().__init__()
        self.terrain_dim = terrain_dim
        self.heightmap_shape = tuple(heightmap_shape)
        self.hidden = tuple(hidden)
        self.dt = float(dt)
        self.decimation = int(decimation)
        self.depth_dim, self.depth_hidden = depth_dim, tuple(depth_hidden)

        def repeat(scales, sizes):
            return torch.cat([torch.full((n,), float(scale)) for scale, n in zip(scales, sizes)])

        # Bryson scales: root position, sqrt(1/2) rotation matrix, joints/velocities.
        self.register_buffer("err_scale", repeat((.01, .02, .1, 3.14), (3, 9, 29, 29)))
        self.state_normalizer = EmpiricalNormalization(68)
        self.action_normalizer = EmpiricalNormalization(29)
        # Relative terrain height + validity, preserving the local spatial layout.
        rows, columns = self.heightmap_shape
        self.terrain_encoder = nn.Sequential(
            nn.Conv2d(2, 8, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(), nn.Linear(16*((rows+3)//4)*((columns+3)//4), 64), nn.ELU(),
            nn.Linear(64, terrain_dim), nn.ELU(),
        )
        # G1: height, body gravity/velocities, joints; actual PD targets; context.
        layers = []
        d_in = 68 + 29 + 33 + terrain_dim
        for width in hidden:
            layers.extend((nn.Linear(d_in, width), nn.LayerNorm(width), nn.GELU()))
            d_in = width
        layers.append(nn.Linear(d_in, 35))
        self.dynamics = nn.Sequential(*layers)
        self.use_bf16 = False
        # 视觉残差与物理速度分开输出，保留原动力学网络。
        layers = []
        d_in = 68 + 29 + 33 + terrain_dim + depth_dim
        for width in depth_hidden:
            layers.extend((nn.Linear(d_in, width), nn.LayerNorm(width), nn.GELU()))
            d_in = width
        layers.append(nn.Linear(d_in, depth_dim))
        self.depth_dynamics = nn.Sequential(*layers)
        nn.init.zeros_(self.depth_dynamics[-1].weight)
        nn.init.zeros_(self.depth_dynamics[-1].bias)
        self.register_buffer("depth_mean", torch.zeros(depth_dim))
        self.register_buffer("depth_std", torch.ones(depth_dim))
        self.register_buffer("depth_delta_std", torch.ones(depth_dim))

    @property
    def config(self):
        return dict(terrain_dim=self.terrain_dim, heightmap_shape=self.heightmap_shape,
                    hidden=self.hidden, dt=self.dt, decimation=self.decimation,
                    depth_dim=self.depth_dim, depth_hidden=self.depth_hidden)

    def parameter_groups(self):
        mlps = (self.dynamics, self.depth_dynamics)
        muon = [seq[3*i].weight for seq in mlps for i in range(1, (len(seq)-1)//3)]
        ids = {id(p) for p in muon}
        return [p for p in self.parameters() if id(p) not in ids], muon

    @torch.no_grad()
    def update_normalization(self, state, applied_targets):
        """Update empirical statistics from newly collected real transitions only."""
        s = self.canonical(to_reference_state(state)).reshape(-1, 68)
        u = applied_targets.reshape(-1, 29)
        for normalizer, values in ((self.state_normalizer, s), (self.action_normalizer, u)):
            training, std = normalizer.training, normalizer._std
            normalizer.train()
            normalizer.update(values)
            # Keep captured graph addresses stable when the running std changes.
            std.copy_(normalizer._std)
            normalizer._std = std
            normalizer.train(training)

    def encode_inputs(self, state, applied_targets, terrain, context):
        """同一步的动力学与视觉预测共用输入；Critic 使用未归一化状态。"""
        s_wm = to_reference_state(state)
        with torch.autocast(state.device.type, dtype=torch.bfloat16,
                            enabled=self.use_bf16 and state.is_cuda):
            s = self.canonical(s_wm)
            s_norm = self.state_normalizer(s).reshape(*state.shape[:-1], 68)
            u_norm = self.action_normalizer(applied_targets).reshape(applied_targets.shape)
            z_terrain = self.terrain_encoder(terrain.reshape(-1, 2, *self.heightmap_shape))
            z_terrain = z_terrain.reshape(*state.shape[:-1], self.terrain_dim)
            z = torch.cat((s_norm, u_norm, normalize_context(context), z_terrain), -1)
        return s_wm, s, z

    def forward(self, reference_state, inputs):
        """由已编码输入预测速度增量，积分后返回 PHP 状态。"""
        with torch.autocast(inputs.device.type, dtype=torch.bfloat16,
                            enabled=self.use_bf16 and inputs.is_cuda):
            delta = self.dynamics(inputs)
        s_wm_hat = self.integrate(reference_state, delta.float())
        return from_reference_state(s_wm_hat)

    @torch.no_grad()
    def update_depth_statistics(self, latent, increments, mask, rate=.01):
        """真实图像编码及相邻编码增量的 EMA；原地更新供编译图读取。"""
        z_depth = latent.reshape(-1, self.depth_dim)
        dz_depth = increments.reshape(-1, self.depth_dim)
        w = mask.reshape(-1, 1).to(z_depth.dtype)
        n = w.sum().clamp_min(1)
        mu = (z_depth*w).sum(0)/n
        sigma = (((z_depth-mu).square()*w).sum(0)/n).sqrt().clamp_min(1e-3)
        sigma_delta = ((dz_depth.square()*w).sum(0)/n).sqrt().clamp_min(1e-3)
        alpha = (w.sum() > 0).to(z_depth.dtype)*rate
        self.depth_mean.lerp_(mu, alpha)
        self.depth_std.lerp_(sigma, alpha)
        self.depth_delta_std.lerp_(sigma_delta, alpha)

    def predict_depth(self, inputs, depth_latent):
        """复用动力学输入预测下一帧视觉编码，不生成深度图。"""
        with torch.autocast(inputs.device.type, dtype=torch.bfloat16,
                            enabled=self.use_bf16 and inputs.is_cuda):
            z_depth_norm = (depth_latent-self.depth_mean)/self.depth_std
            dz_depth_norm = self.depth_dynamics(torch.cat((inputs, z_depth_norm), -1))
        return depth_latent + dz_depth_norm.float()*self.depth_delta_std

    def canonical(self, state):
        """Height, gravity and velocities in the root body frame, joint state."""
        p_w, quat_wb_norm, q, v_w, omega_b, qd = split_state(state)
        quat_wb_norm = _wxyz_normalize(quat_wb_norm)
        gravity_w = torch.zeros_like(v_w)
        gravity_w[..., 2] = -1
        quat_bw = _wxyz_conjugate(quat_wb_norm)
        return torch.cat((p_w[..., 2:3], _wxyz_apply(quat_bw, gravity_w),
                          _wxyz_apply(quat_bw, v_w), omega_b, q, qd), -1)

    def integrate(self, state, increments):
        """Integrate body velocity increments, then express omega in the new frame."""
        dv_b, domega_b, dqd = increments[..., :3], increments[..., 3:6], increments[..., 6:]
        p_w, quat_wb_norm, q, v_w, omega_b, qd = split_state(state)
        quat_wb_norm = _wxyz_normalize(quat_wb_norm)
        # Average the velocity increment over the physics substeps.
        c = (self.decimation + 1) / (2 * self.decimation)
        dv_w = _wxyz_apply(quat_wb_norm, dv_b)
        omega_next_w = _wxyz_apply(quat_wb_norm, omega_b + domega_b)
        p_next_w = p_w + self.dt * (v_w + c * dv_w)
        quat_next_wb_norm = _wxyz_normalize(_wxyz_mul(
            quat_wb_norm, _wxyz_exp(self.dt * (omega_b + c * domega_b))))
        omega_next_b = _wxyz_apply(_wxyz_conjugate(quat_next_wb_norm), omega_next_w)
        q_next = q + self.dt * (qd + c * dqd)
        return torch.cat((p_next_w, quat_next_wb_norm, q_next,
                          v_w + dv_w, omega_next_b, qd + dqd), -1)

    def physical_state_error(self, predicted, target):
        p_w, quat_wb_norm, q, v_w, omega_b, qd = split_state(to_reference_state(predicted))
        p_tgt_w, quat_tgt_wb_norm, q_tgt, v_tgt_w, omega_tgt_b, qd_tgt = split_state(to_reference_state(target))
        quat_wb_norm = _wxyz_normalize(quat_wb_norm)
        quat_tgt_wb_norm = _wxyz_normalize(quat_tgt_wb_norm)
        e_rot = _wxyz_log(_wxyz_mul(_wxyz_conjugate(quat_tgt_wb_norm), quat_wb_norm))
        return torch.cat((p_w - p_tgt_w, e_rot, v_w - v_tgt_w,
                          omega_b - omega_tgt_b, q - q_tgt,
                          qd - qd_tgt), -1)

    def state_error(self, predicted, target):
        """70 loss channels: root position, rotation matrix, joint position/velocity."""
        quat_wb_norm = torch.nn.functional.normalize(
            torch.stack((predicted[..., 3:7], target[..., 3:7]), -2), dim=-1)
        x, y, z, w = quat_wb_norm.unbind(-1)
        R_wb = torch.stack((
            1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
            2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
            2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1)
        # 0.5 ||R_hat - R||_F² = 2(1-cos(theta)); no separate root twist loss.
        e_rot = (R_wb[..., 0, :] - R_wb[..., 1, :]) * .5**.5
        return torch.cat((predicted[..., :3] - target[..., :3], e_rot,
                          predicted[..., 13:42] - target[..., 13:42],
                          predicted[..., 42:] - target[..., 42:]), -1) / self.err_scale


def split_state(state):
    """Internal state: position, wxyz, joints, world v, body omega, joint v."""
    return (state[..., :3], state[..., 3:7], state[..., 7:36],
            state[..., 36:39], state[..., 39:42], state[..., 42:])


# PHP boundary conversions. Internal dynamics use reference wxyz/body omega;
# the environment, replay and learner continue to use PHP xyzw/world omega.
def to_reference_state(state):
    """PHP [position, xyzw, world velocities, joints] -> reference state71."""
    quat_wb_norm = _wxyz_normalize(torch.cat((state[..., 6:7], state[..., 3:6]), -1))
    quat_wb_norm = torch.where(quat_wb_norm[..., :1] < 0, -quat_wb_norm, quat_wb_norm)
    omega_b = _wxyz_apply(_wxyz_conjugate(quat_wb_norm), state[..., 10:13])
    return torch.cat((state[..., :3], quat_wb_norm, state[..., 13:42],
                      state[..., 7:10], omega_b, state[..., 42:]), -1)


def from_reference_state(state):
    p_w, quat_wb_norm, q, v_w, omega_b, qd = split_state(state)
    quat_wb_norm = _wxyz_normalize(quat_wb_norm)
    quat_wb_norm = torch.where(quat_wb_norm[..., :1] < 0, -quat_wb_norm, quat_wb_norm)
    return torch.cat((p_w, quat_wb_norm[..., 1:], quat_wb_norm[..., :1], v_w,
                      _wxyz_apply(quat_wb_norm, omega_b), q, qd), -1)


def normalize_context(context):
    """PHP calibration offsets have the opposite sign to reference encoder bias."""
    return torch.cat(((context[..., :1] - _CONTEXT_OFFSET[0]) / _CONTEXT_SCALE[0],
                      -context[..., 1:30] / _CONTEXT_SCALE[1],
                      context[..., 30:33] / _CONTEXT_SCALE[30]), -1)


# Reference quaternion algebra. Preserve its normalization and small-angle rules.
def _wxyz_normalize(q):
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _wxyz_conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def _wxyz_mul(a, b):
    return torch.cat((a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True),
                      a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:]
                      + torch.cross(a[..., 1:], b[..., 1:], dim=-1)), -1)


def _wxyz_apply(q, v):
    cross = torch.cross(q[..., 1:], v, dim=-1)
    return v + 2 * (q[..., :1] * cross + torch.cross(q[..., 1:], cross, dim=-1))


def _wxyz_exp(rotation_vector):
    theta_sq = rotation_vector.square().sum(-1, keepdim=True)
    theta = torch.sqrt(theta_sq.clamp_min(1e-30))
    theta_half = .5 * theta
    small = theta < 1e-4
    scale = torch.where(small, .5 - theta_sq / 48, torch.sin(theta_half) / theta)
    w = torch.where(small, 1 - theta_sq / 8, torch.cos(theta_half))
    return torch.cat((w, rotation_vector * scale), -1)


def _wxyz_log(q):
    q = torch.where(q[..., :1] < 0, -q, q)
    w, xyz = q[..., :1], q[..., 1:]
    xyz_l2 = xyz.norm(dim=-1, keepdim=True)
    theta = 2 * torch.atan2(xyz_l2, w)
    small = xyz_l2 < 1e-6
    scale = torch.where(small, 2 + theta.square() / 12,
                        theta / torch.where(small, torch.ones_like(xyz_l2), xyz_l2))
    return xyz * scale
