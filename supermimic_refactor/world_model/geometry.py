"""Analytic geometry and coordinate transforms used by the world model."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import torch
from torch import nn

from . import NUM_JOINTS


def quat_norm(quat: torch.Tensor) -> torch.Tensor:
    """Normalize xyzw quaternions without changing their leading dimensions."""
    return quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def quat_conjugate(quat: torch.Tensor) -> torch.Tensor:
    return torch.cat((-quat[..., :3], quat[..., 3:]), -1)


def quat_inverse(quat: torch.Tensor) -> torch.Tensor:
    return quat_conjugate(quat) / quat.square().sum(-1, keepdim=True).clamp_min(1e-8)


def quat_mul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Hamilton product of two xyzw quaternions."""
    xyz_l, w_l = left[..., :3], left[..., 3:]
    xyz_r, w_r = right[..., :3], right[..., 3:]
    xyz = w_l * xyz_r + w_r * xyz_l + torch.cross(xyz_l, xyz_r, dim=-1)
    return torch.cat((xyz, w_l * w_r - (xyz_l * xyz_r).sum(-1, keepdim=True)), -1)


def quat_apply(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate a vector by an xyzw quaternion."""
    xyz, w = quat[..., :3], quat[..., 3:]
    twice_cross = 2 * torch.cross(xyz, vector, dim=-1)
    return vector + w * twice_cross + torch.cross(xyz, twice_cross, dim=-1)


def quat_rotate_inverse(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_inverse(quat), vector)


def yaw_quat(quat: torch.Tensor) -> torch.Tensor:
    """Keep only the world-z heading of an xyzw quaternion."""
    quat = quat_norm(quat)
    x, y, z, w = quat.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    result = torch.zeros_like(quat)
    result[..., 2] = torch.sin(yaw / 2)
    result[..., 3] = torch.cos(yaw / 2)
    return result


def planar_velocity(v_w: torch.Tensor, omega_w: torch.Tensor,
                    quat_wh: torch.Tensor) -> torch.Tensor:
    """Return horizontal velocity in the heading frame and world-z turn rate."""
    v_h = quat_rotate_inverse(quat_wh, v_w)
    return torch.cat((v_h[..., :2], omega_w[..., 2:3]), -1)


def axis_angle_to_quat(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert an axis-angle vector to an xyzw quaternion."""
    angle = axis_angle.norm(dim=-1, keepdim=True)
    half = angle / 2
    # sin(angle / 2) / angle 在零角度的极限为 1/2。
    scale = .5 * torch.sinc(half / torch.pi)
    return quat_norm(torch.cat((axis_angle * scale, torch.cos(half)), -1))


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Convert intrinsic XYZ Euler angles to xyzw quaternions."""
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    return quat_norm(torch.stack((
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ), -1))


def quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Convert xyzw quaternions to rotation matrices shaped ``[..., 3, 3]``."""
    x, y, z, w = quat_norm(quat).unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), -1).reshape(*quat.shape[:-1], 3, 3)


def quat_error_magnitude(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Shortest unsigned rotation angle between two xyzw orientations."""
    # 相对四元数的实部取绝对值，q 和 -q 得到同一个最短转角。
    quat_rel = quat_mul(quat_conjugate(quat_norm(left)), quat_norm(right))
    sin_half, cos_half = quat_rel[..., :3].norm(dim=-1), quat_rel[..., 3].abs()
    return 2 * torch.atan2(sin_half, cos_half)


def align_reference(reference: dict[str, torch.Tensor], body_states: tuple[torch.Tensor, ...],
                    *, anchor_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Align a reference to the current body heading and xy position."""
    p_w, quat_wb = body_states[:2]
    p_ref_w, p_anchor_w = reference["ref_pos_w"][:, None], p_w[:, anchor_id, None]
    quat_align_w = yaw_quat(quat_mul(quat_wb[:, anchor_id], quat_inverse(reference["ref_quat_w"])))
    quat_align_w = quat_align_w[:, None].expand(-1, reference["body_pos_w"].shape[1], -1)
    dp_z_w = torch.cat((torch.zeros_like(p_ref_w[..., :2]), p_ref_w[..., 2:] - p_anchor_w[..., 2:]), -1)
    p_aligned_w = p_anchor_w + dp_z_w + quat_apply(quat_align_w, reference["body_pos_w"] - p_ref_w)
    return p_aligned_w, quat_mul(quat_align_w, reference["body_quat_w"])


class ForwardKinematics(nn.Module):
    """将单步 PHP 状态展开为指定连杆的世界坐标状态。

    根状态 + 关节状态 -> 按运动学树逐层传播 -> 连杆原点位姿/角速度 + 质心线速度

    这里只计算同一时刻的空间关系，不执行时间积分。四元数输入和输出均为 PHP 的 xyzw 顺序。
    """

    def __init__(self, *, names: list[str], root: int, joint_count: int,
                 offset: torch.Tensor, axis: torch.Tensor, origin_quat: torch.Tensor,
                 com: torch.Tensor, levels: list[tuple[torch.Tensor, ...]],
                 packed_output_ids: torch.Tensor, output_link_ids: torch.Tensor) -> None:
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

    def forward(
        self,
        state: torch.Tensor,
        com_offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回指定连杆的 ``(原点位置, 原点旋转, 质心线速度, 角速度)``。"""
        B = state.shape[0]
        q = state[:, 13:13 + self.joint_count]
        qd = state[:, 13 + self.joint_count:13 + 2 * self.joint_count]
        com_b = self.com[None].expand(B, -1, -1) if com_offsets is None else com_offsets

        # 根状态中的线速度位于质心；先还原根连杆原点速度，再从根节点逐层传播。
        p_levels_w = [torch.zeros_like(state[:, None, :3])]
        quat_levels_wb = [state[:, None, 3:7]]
        omega_levels_w = [state[:, None, 10:13]]
        root_com_w = quat_apply(state[:, 3:7], com_b[:, self.root])
        v_levels_w = [(state[:, 7:10] - torch.cross(state[:, 10:13], root_com_w, dim=-1))[:, None]]

        # 每层内的连杆互不依赖，可以批量从上一层父节点计算子节点状态。
        for level in range(self.tree_levels):
            parents = getattr(self, f"level_parents_{level}")
            edges = getattr(self, f"level_edges_{level}")
            joints = getattr(self, f"level_joints_{level}")
            moving = getattr(self, f"level_moving_{level}")
            quat_parent_wb = quat_levels_wb[-1].index_select(1, parents)
            omega_parent_w = omega_levels_w[-1].index_select(1, parents)
            dp_w = quat_apply(quat_parent_wb, self.offset[edges][None].expand(B, -1, -1))
            quat_joint_wb = quat_mul(quat_parent_wb, self.origin_quat[edges][None].expand(B, -1, -1))

            if self.joint_count:
                q_joint = q[:, joints, None] * moving[None, :, None]
                qd_joint = qd[:, joints, None] * moving[None, :, None]
                quat_child_wb = quat_mul(quat_joint_wb, axis_angle_to_quat(q_joint * self.axis[edges][None]))
                axis_w = quat_apply(quat_joint_wb, self.axis[edges][None].expand(B, -1, -1))
                omega_w = omega_parent_w + axis_w * qd_joint
            else:
                quat_child_wb, omega_w = quat_joint_wb, omega_parent_w

            p_levels_w.append(p_levels_w[-1].index_select(1, parents) + dp_w)
            quat_levels_wb.append(quat_child_wb)
            v_levels_w.append(v_levels_w[-1].index_select(1, parents)
                              + torch.cross(omega_parent_w, dp_w, dim=-1))
            omega_levels_w.append(omega_w)

        # 只输出任务实际使用的连杆，并把原点线速度转换为对应质心线速度。
        ids = self.packed_output_ids
        p_w = torch.cat(p_levels_w, 1).index_select(1, ids) + state[:, None, :3]
        quat_wb = torch.cat(quat_levels_wb, 1).index_select(1, ids)
        v_w = torch.cat(v_levels_w, 1).index_select(1, ids)
        omega_w = torch.cat(omega_levels_w, 1).index_select(1, ids)
        output_com_w = quat_apply(quat_wb, com_b[:, self.output_link_ids])
        v_w = v_w + torch.cross(omega_w, output_com_w, dim=-1)
        return p_w, quat_wb, v_w, omega_w


class HeightMap(nn.Module):
    """静态地形栅格到本体周围的相对高度与有效性图。"""

    def __init__(self, heights: torch.Tensor, valid: torch.Tensor, origins: torch.Tensor,
                 *, resolution: float = .05,
                 patch_shape: tuple[int, int] = (15, 23)) -> None:
        super().__init__()
        self.register_buffer("heights", heights)
        self.register_buffer("valid", valid)
        self.register_buffer("origins", origins)
        self.resolution, self.patch_shape = resolution, patch_shape

        # 查询点以机器人为中心排列，第一维为左右方向，第二维为前后方向。
        rows, columns = patch_shape
        y = (torch.arange(rows, dtype=heights.dtype) - (rows - 1) / 2) * resolution
        x = (torch.arange(columns, dtype=heights.dtype) - (columns - 1) / 2) * resolution
        y, x = torch.meshgrid(y, x, indexing="ij")
        self.register_buffer("offsets", torch.stack((x, y), -1).flatten(0, 1))

    def forward(self, state: torch.Tensor, env_origins: torch.Tensor,
                scene_ids: torch.Tensor) -> torch.Tensor:
        """返回 ``[..., 2, rows, columns]`` 的相对高度和有效性。"""
        batch_shape = state.shape[:-1]
        s = state.reshape(-1, state.shape[-1])
        p_env_w = env_origins.expand(*batch_shape, 3).reshape(-1, 3)
        map_ids = scene_ids.expand(batch_shape).reshape(-1).long()

        # 将机器人局部查询点按根节点 yaw 旋转到场景栅格坐标。
        quat_wb_norm = torch.nn.functional.normalize(s[:, 3:7], dim=-1)
        x, y, z, w = quat_wb_norm.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, sn = yaw.cos()[:, None], yaw.sin()[:, None]
        dx, dy = self.offsets.unbind(-1)
        xy = torch.stack((c * dx - sn * dy, sn * dx + c * dy), -1)
        xy = xy + s[:, None, :2] - p_env_w[:, None, :2]
        uv = (xy - self.origins[map_ids, None]) / self.resolution

        # 只读取每个查询点的四个邻接栅格，执行带有效性约束的双线性插值。
        rows, columns = self.heights.shape[-2:]
        ij = uv.floor().long()
        wx, wy = (uv - ij).unbind(-1)
        x0, y0 = ij.unbind(-1)
        x1, y1 = (x0 + 1).clamp(0, columns - 1), (y0 + 1).clamp(0, rows - 1)
        x0, y0 = x0.clamp(0, columns - 1), y0.clamp(0, rows - 1)
        indices = torch.stack((y0 * columns + x0, y0 * columns + x1,
                               y1 * columns + x0, y1 * columns + x1), -1)
        indices = indices + map_ids[:, None, None] * (rows * columns)
        weights = torch.stack(((1 - wx) * (1 - wy), wx * (1 - wy),
                               (1 - wx) * wy, wx * wy), -1)
        weights = weights * self.valid.flatten()[indices]

        # 越界或覆盖无效栅格的查询统一输出零高度和零有效性。
        coverage = weights.sum(-1)
        height = (weights * self.heights.flatten()[indices]).sum(-1)
        inside = ((uv[..., 0] >= 0) & (uv[..., 0] <= columns - 1)
                  & (uv[..., 1] >= 0) & (uv[..., 1] <= rows - 1))
        visible = inside & (coverage >= 1 - 1e-6)
        h_terrain = torch.where(visible, height + p_env_w[:, 2, None] - s[:, 2, None], 0.)
        return torch.stack((h_terrain, visible.to(height.dtype)), 1).reshape(*batch_shape, 2, *self.patch_shape)


def build_forward_kinematics(
    urdf: str,
    joint_names: list[str],
    output_body_names: list[str],
) -> ForwardKinematics:
    """解析 URDF，并构造按树层批量执行的可微 FK。"""
    tree = ET.fromstring(urdf)
    names = [link.attrib["name"] for link in tree.findall("link")]
    links = {name: i for i, name in enumerate(names)}
    rows, children = [], set()
    for joint in tree.findall("joint"):
        parent = links[joint.find("parent").attrib["link"]]
        child = links[joint.find("child").attrib["link"]]
        children.add(child)
        origin = joint.find("origin")
        xyz = [float(v) for v in (origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.attrib.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        axis = joint.find("axis")
        axis = [float(v) for v in (axis.attrib.get("xyz", "1 0 0") if axis is not None else "1 0 0").split()]
        if joint.attrib["type"] != "fixed" and joint.attrib["name"] not in joint_names:
            raise ValueError(f"Unmodelled moving joint {joint.attrib['name']}")
        joint_id = joint_names.index(joint.attrib["name"]) if joint.attrib["name"] in joint_names else -1
        rows.append((parent, child, joint_id, xyz, rpy, axis))

    roots = set(range(len(names))) - children
    if len(roots) != 1:
        raise ValueError("Expected a single URDF root")
    root = roots.pop()
    ordered, known = [], {root}
    while rows:
        remaining = []
        for row in rows:
            if row[0] in known:
                ordered.append(row)
                known.add(row[1])
            else:
                remaining.append(row)
        if len(remaining) == len(rows):
            raise ValueError("Disconnected or cyclic URDF")
        rows = remaining

    # 将关节原点和轴整理成与树边一一对应的静态张量。
    edges = [(row[0], row[1], row[2]) for row in ordered]
    output_link_ids = [links[name] for name in output_body_names]
    offset = torch.tensor([row[3] for row in ordered], dtype=torch.float32)
    axis = torch.tensor([row[5] for row in ordered], dtype=torch.float32)
    rpy = torch.tensor([row[4] for row in ordered], dtype=torch.float32)
    origin_quat = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
    com = []
    for link in tree.findall("link"):
        origin = link.find("inertial/origin")
        com.append([float(v) for v in (origin.attrib.get("xyz", "0 0 0")
                    if origin is not None else "0 0 0").split()])
    com = torch.tensor(com, dtype=torch.float32)

    # 同一深度的子节点互不依赖，保存为一组以便 FK 批量传播。
    depths = {root: 0}
    for parent, child, _ in edges:
        depths[child] = depths[parent] + 1
    groups = [[i for i, (_, child, _) in enumerate(edges) if depths[child] == depth]
              for depth in range(1, max(depths.values()) + 1)]
    previous, packed, levels = [root], [root], []
    for edge_ids in groups:
        level_edges = [edges[i] for i in edge_ids]
        levels.append((
            torch.tensor([previous.index(parent) for parent, _, _ in level_edges]),
            torch.tensor(edge_ids),
            torch.tensor([max(joint, 0) for _, _, joint in level_edges]),
            torch.tensor([joint >= 0 for _, _, joint in level_edges], dtype=torch.float32),
        ))
        previous = [child for _, child, _ in level_edges]
        packed.extend(previous)

    return ForwardKinematics(
        names=names, root=root, joint_count=len(joint_names), offset=offset, axis=axis,
        origin_quat=origin_quat, com=com, levels=levels,
        packed_output_ids=torch.tensor([packed.index(i) for i in output_link_ids]),
        output_link_ids=torch.tensor(output_link_ids),
    )


def canonical_state(state: torch.Tensor) -> torch.Tensor:
    """Convert PHP state to translation/yaw-invariant model input ``[..., 68]``."""
    quat, v_w, omega_w = state[..., 3:7], state[..., 7:10], state[..., 10:13]
    gravity_w = torch.zeros_like(v_w); gravity_w[..., 2] = -1.
    return torch.cat((state[..., 2:3], quat_rotate_inverse(quat, gravity_w),
                      quat_rotate_inverse(quat, v_w), quat_rotate_inverse(quat, omega_w),
                      state[..., 13:13 + 2 * NUM_JOINTS]), -1)


def physical_context(friction: torch.Tensor, encoder_bias: torch.Tensor,
                     torso_com_offset: torch.Tensor) -> torch.Tensor:
    """Assemble the fixed per-environment physical context ``[..., 33]``."""
    context = torch.cat((friction[..., None], encoder_bias, torso_com_offset), -1)
    if context.shape[-1] != 33:
        raise ValueError("physical context must contain friction 1 + encoder bias 29 + torso COM 3")
    return context


def normalize_context(context: torch.Tensor) -> torch.Tensor:
    """Apply the fixed PHP randomization ranges used by the world model."""
    if context.shape[-1] != 33:
        raise ValueError("context must end with 33 channels")
    return torch.cat(((context[..., :1] - .75) / .45,
                      -context[..., 1:30] / .01,
                      context[..., 30:] / .05), -1)
