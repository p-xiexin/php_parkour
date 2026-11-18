"""旋转、刚体运动学、高程图与射线查询。"""
from __future__ import annotations

import math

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


class TerrainScanner(nn.Module):
    def __init__(self, vertices, faces, ray_starts):
        super().__init__()
        tri = vertices[faces]
        a, b, c = tri.unbind(1)
        det = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
        self.register_buffer("triangles", tri[det.abs()>1e-10])
        self.register_buffer("ray_starts", ray_starts)
        # Exact broad phase: each cell lists every projected triangle whose
        # AABB intersects it. Queries still solve the original triangle planes,
        # not a sampled/smoothed height map. This avoids testing all 320 motion
        # sites for every ray of every imagined state.
        cpu = self.triangles.detach().cpu()
        lower = cpu[..., :2].amin(1)
        upper = cpu[..., :2].amax(1)
        extent = upper.amax(0)-lower.amin(0)
        self.cell_size = max(2., math.sqrt(float(extent.prod())/60000))
        origin = (lower.amin(0)/self.cell_size).floor()*self.cell_size-self.cell_size
        grid_shape = ((upper.amax(0)-origin)/self.cell_size).ceil().long()+2
        self.grid_x, self.grid_y = int(grid_shape[0]), int(grid_shape[1])
        buckets = [[] for _ in range(self.grid_x*self.grid_y)]
        margin = (upper-lower)*2e-6+2e-4
        first = ((lower-margin-origin)/self.cell_size).floor().long()
        last = ((upper+margin-origin)/self.cell_size).floor().long()
        for face_id in range(len(cpu)):
            for i in range(max(0, int(first[face_id, 0])), min(self.grid_x-1, int(last[face_id, 0]))+1):
                for j in range(max(0, int(first[face_id, 1])), min(self.grid_y-1, int(last[face_id, 1]))+1):
                    buckets[i*self.grid_y+j].append(face_id)
        max_candidates = max(1, max(map(len, buckets)))
        table = torch.full((len(buckets), max_candidates), -1, dtype=torch.long)
        for i, values in enumerate(buckets):
            if values:
                table[i, :len(values)] = torch.tensor(values)
        self.register_buffer("cell_origin", origin.to(vertices.device))
        self.register_buffer("candidate_faces", table.to(vertices.device))

    def forward(self, state):
        # Startup/audit queries do not benefit from Inductor's fused candidate
        # reduction. Bound their temporary (rays x candidates x xyz) arrays.
        # Compiled training still processes the complete configured batch.
        if not torch.compiler.is_compiling() and len(state)>128:
            chunks = [self.forward(chunk) for chunk in state.split(128)]
            return tuple(torch.cat([chunk[i] for chunk in chunks],0) for i in range(2))
        quat_wb = state[:, 3:7]
        # IsaacLab yaw_quat, xyzw convention; full roll/pitch never tilt grid.
        x, y, z, w = quat_wb.unbind(-1)
        yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        zero = torch.zeros_like(yaw)
        quat_wh_norm = torch.stack((zero, zero, torch.sin(yaw/2), torch.cos(yaw/2)), -1)
        quat_wh_norm = torch.nn.functional.normalize(quat_wh_norm,dim=-1)
        ray_offsets_h = self.ray_starts[None].expand(len(state), -1, -1)
        # Match IsaacLab yaw_quat normalization and quat_apply operation order.
        # Equivalent rearrangements can move world XY by one fp32 ULP, which
        # becomes millimetres of height on nearly vertical triangle faces.
        xyz = quat_wh_norm[:,None,:3].expand(-1,ray_offsets_h.shape[1],-1)
        cross_vec = torch.cross(xyz,ray_offsets_h,dim=-1)*2
        ray_offsets_w = ray_offsets_h+quat_wh_norm[:,None,3:]*cross_vec+torch.cross(xyz,cross_vec,dim=-1)
        ray_starts_w = ray_offsets_w+state[:,None,:3]
        xy = ray_starts_w[..., :2].flatten(0, 1)
        zmax = ray_starts_w[..., 2].flatten()
        # Discrete selection has no gradient. Retain only the winning face,
        # avoiding an O(rays*triangles*horizon) autograd graph during rollout.
        with torch.no_grad():
            cell = ((xy-self.cell_origin)/self.cell_size).floor().long()
            in_grid = (cell[:, 0]>=0)&(cell[:, 0]<self.grid_x)&(cell[:, 1]>=0)&(cell[:, 1]<self.grid_y)
            index = cell[:, 0].clamp(0, self.grid_x-1)*self.grid_y+cell[:, 1].clamp(0, self.grid_y-1)
            candidates = self.candidate_faces[index]
            a, b, c = self.triangles[candidates.clamp_min(0)].unbind(2)
            v0, v1 = b-a, c-a
            det = v0[..., 0]*v1[..., 1]-v0[..., 1]*v1[..., 0]
            dxy = xy[:, None]-a[..., :2]
            bary_u = (dxy[..., 0]*v1[..., 1]-dxy[..., 1]*v1[..., 0])/det
            bary_v = (v0[..., 0]*dxy[..., 1]-v0[..., 1]*dxy[..., 0])/det
            h = a[..., 2]+bary_u*v0[..., 2]+bary_v*v1[..., 2]
            # Match closed triangle membership. Expanding barycentric bounds
            # admits rays just OUTSIDE an overhanging top face, potentially
            # selecting a surface centimetres above the actual nearest hit.
            # Broad-phase AABB margins must not enlarge the physical surface.
            hit = (bary_u>=0)&(bary_v>=0)&(bary_u+bary_v<=1)&(h<=zmax[:, None])
            hit &= (candidates>=0)&in_grid[:, None]
            best, winner = h.masked_fill(~hit, -torch.inf).max(-1)
            face = candidates.gather(1, winner[:, None]).squeeze(1).clamp_min(0)
        a, b, c = self.triangles[face].unbind(1)
        v0, v1 = b-a, c-a
        det = v0[:, 0]*v1[:, 1]-v0[:, 1]*v1[:, 0]
        dxy = xy-a[:, :2]
        bary_u = (dxy[:, 0]*v1[:, 1]-dxy[:, 1]*v1[:, 0])/det
        bary_v = (v0[:, 0]*dxy[:, 1]-v0[:, 1]*dxy[:, 0])/det
        h_scan = a[:, 2]+bary_u*v0[:, 2]+bary_v*v1[:, 2]
        h_scan = torch.where(torch.isneginf(best), torch.inf, h_scan).view(ray_starts_w.shape[:2])
        ray_hits_w = torch.cat((ray_starts_w[..., :2], h_scan[..., None]), -1)
        # Sensor.data.pos_w is the attachment body origin, NOT ray origin +20m.
        return state[:, :3], ray_hits_w
