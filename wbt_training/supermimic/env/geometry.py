"""旋转、可微刚体运动学与高程缓存查询。"""
from __future__ import annotations

import torch
from torch import nn


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return torch.cat((aw*bv + bw*av + torch.cross(av, bv, dim=-1), aw*bw-(av*bv).sum(-1, keepdim=True)), -1)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    uv = torch.cross(q[..., :3], v, dim=-1)
    return v + 2*(q[..., 3:]*uv + torch.cross(q[..., :3], uv, dim=-1))


def rotation_vector(q: torch.Tensor) -> torch.Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    q = torch.where(q[..., 3:] < 0, -q, q)
    xyz_l2 = q[..., :3].norm(dim=-1, keepdim=True)
    theta = 2*torch.atan2(xyz_l2, q[..., 3:])
    # sinc gives the analytic limit at the identity without 0/0 gradients.
    return q[..., :3] * (2 / torch.sinc(theta / (2*torch.pi)))


def vector_quat(v: torch.Tensor) -> torch.Tensor:
    theta = v.norm(dim=-1, keepdim=True)
    return torch.cat((v*(.5*torch.sinc(theta/(2*torch.pi))), torch.cos(theta/2)), -1)


class Kinematics(nn.Module):
    """已准备好的关节树张量 → 世界坐标刚体位姿与速度。"""

    def __init__(self, *, names, root, joint_count, offset, axis, origin_quat, com,
                 levels, packed_output_ids, output_link_ids):
        super().__init__()
        self.names, self.root, self.joint_count = names, root, joint_count
        for name, value in (("offset", offset), ("axis", axis), ("origin_quat", origin_quat),
                            ("com", com), ("packed_output_ids", packed_output_ids),
                            ("output_link_ids", output_link_ids)):
            self.register_buffer(name, value)
        self.tree_levels = len(levels)
        for level, tensors in enumerate(levels):
            for name, value in zip(("parents", "edges", "joints", "moving"), tensors):
                self.register_buffer(f"level_{name}_{level}", value)

    def forward(self, state: torch.Tensor, com_offsets: torch.Tensor | None = None):
        B = state.shape[0]
        q, qd = state[:, 13:13+self.joint_count], state[:, 13+self.joint_count:]
        com_b = self.com[None].expand(B, -1, -1) if com_offsets is None else com_offsets
        p_levels_w = [torch.zeros_like(state[:, None, :3])]
        quat_levels_wb = [state[:, None, 3:7]]
        omega_levels_w = [state[:, None, 10:13]]
        v_levels_w = [(state[:, 7:10]-torch.cross(state[:, 10:13],
            quat_rotate(state[:, 3:7], com_b[:, self.root]), dim=-1))[:, None]]
        for level in range(self.tree_levels):
            parents = getattr(self, f"level_parents_{level}")
            edges = getattr(self, f"level_edges_{level}")
            joints = getattr(self, f"level_joints_{level}")
            moving = getattr(self, f"level_moving_{level}")
            quat_parent_wb = quat_levels_wb[-1].index_select(1, parents)
            omega_parent_w = omega_levels_w[-1].index_select(1, parents)
            dp_w = quat_rotate(quat_parent_wb, self.offset[edges][None].expand(B, -1, -1))
            quat_joint_wb = quat_mul(quat_parent_wb, self.origin_quat[edges][None].expand(B, -1, -1))
            axis = self.axis[edges][None].expand(B, -1, -1)
            if self.joint_count:
                q_joint = q[:, joints, None]*moving[None, :, None]
                qd_joint = qd[:, joints, None]*moving[None, :, None]
                quat_child_wb = quat_mul(quat_joint_wb, vector_quat(q_joint*axis))
                omega_w = omega_parent_w+quat_rotate(quat_joint_wb, axis)*qd_joint
            else:
                quat_child_wb, omega_w = quat_joint_wb, omega_parent_w
            p_levels_w.append(p_levels_w[-1].index_select(1, parents)+dp_w)
            quat_levels_wb.append(quat_child_wb)
            v_levels_w.append(v_levels_w[-1].index_select(1, parents)+torch.cross(omega_parent_w, dp_w, dim=-1))
            omega_levels_w.append(omega_w)
        ids = self.packed_output_ids
        p_w = torch.cat(p_levels_w, 1).index_select(1, ids)+state[:, None, :3]
        quat_wb = torch.cat(quat_levels_wb, 1).index_select(1, ids)
        omega_w = torch.cat(omega_levels_w, 1).index_select(1, ids)
        v_w = torch.cat(v_levels_w, 1).index_select(1, ids)
        v_w = v_w+torch.cross(omega_w, quat_rotate(quat_wb, com_b[:, self.output_link_ids]), dim=-1)
        return p_w, quat_wb, v_w, omega_w


class HeightMap(nn.Module):
    """静态地形栅格 → 本体周围高度差与有效性；局部图只随 yaw 转动。"""

    def __init__(self, heights, valid, origins, frame_layout, resolution=.05, shape=(15, 23)):
        super().__init__()
        self.register_buffer("heights", heights)
        self.register_buffer("valid", valid)
        self.register_buffer("origins", origins)
        self.register_buffer("frame_layout", frame_layout)
        self.resolution, self.shape = resolution, tuple(shape)
        y = (torch.arange(shape[0], dtype=heights.dtype)-(shape[0]-1)/2)*resolution
        x = (torch.arange(shape[1], dtype=heights.dtype)-(shape[1]-1)/2)*resolution
        y, x = torch.meshgrid(y, x, indexing="ij")
        self.register_buffer("offsets", torch.stack((x, y), -1).flatten(0, 1))

    def forward(self, state, env_origins, frames):
        batch_shape = state.shape[:-1]
        s = state.reshape(-1, state.shape[-1])
        p_env_w = env_origins.expand(*batch_shape, 3).reshape(-1, 3)
        ids = self.frame_layout[frames.expand(batch_shape).reshape(-1).long()]
        quat_wb_norm = torch.nn.functional.normalize(s[:, 3:7], dim=-1)
        x, y, z, w = quat_wb_norm.unbind(-1)
        yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        c, sn = yaw.cos()[:, None], yaw.sin()[:, None]
        dx, dy = self.offsets.unbind(-1)
        xy = torch.stack((c*dx-sn*dy, sn*dx+c*dy), -1)
        xy = xy+s[:, None, :2]-p_env_w[:, None, :2]
        uv = (xy-self.origins[ids, None])/self.resolution

        # 只取四邻点；不把整张场景图广播到训练 batch。
        rows, cols = self.heights.shape[-2:]
        ij = uv.floor().long()
        wx, wy = (uv-ij).unbind(-1)
        x0, y0 = ij.unbind(-1)
        x1, y1 = (x0+1).clamp(0, cols-1), (y0+1).clamp(0, rows-1)
        x0, y0 = x0.clamp(0, cols-1), y0.clamp(0, rows-1)
        indices = torch.stack((y0*cols+x0, y0*cols+x1, y1*cols+x0, y1*cols+x1), -1)
        indices = indices+ids[:, None, None]*(rows*cols)
        weights = torch.stack(((1-wx)*(1-wy), wx*(1-wy), (1-wx)*wy, wx*wy), -1)
        weights = weights*self.valid.flatten()[indices]
        coverage = weights.sum(-1)
        height = (weights*self.heights.flatten()[indices]).sum(-1)
        inside = (uv[..., 0]>=0)&(uv[..., 0]<=cols-1)&(uv[..., 1]>=0)&(uv[..., 1]<=rows-1)
        visible = inside & (coverage>=1-1e-6)
        h_rel = torch.where(visible, height+p_env_w[:, 2, None]-s[:, 2, None], 0.)
        valid = visible.to(height.dtype)
        return torch.stack((h_rel, valid), 1).reshape(*batch_shape, 2, *self.shape)
