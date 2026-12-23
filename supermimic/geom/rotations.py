"""Batched xyzw rotations in radians. quat_w_b maps body vectors into the world."""

import torch
from torch import Tensor
from torch.nn import functional as F


def quat_norm(quat: Tensor) -> Tensor:
    return F.normalize(quat, dim=-1, eps=1e-8)


def quat_standardize(quat: Tensor) -> Tensor:
    """Return a unit xyzw quaternion with nonnegative scalar part."""
    quat = quat_norm(quat)
    return torch.where(quat[..., 3:] < 0, -quat, quat)


def quat_inverse(quat: Tensor) -> Tensor:
    conjugate = torch.cat((-quat[..., :3], quat[..., 3:]), -1)
    return conjugate / quat.square().sum(-1, keepdim=True).clamp_min(1e-8)


def _cross(a: Tensor, b: Tensor) -> Tensor:
    # Shared axes and offsets may have fewer batch dimensions than the poses.
    return torch.linalg.cross(*torch.broadcast_tensors(a, b))


def quat_mul(left: Tensor, right: Tensor) -> Tensor:
    """Hamilton product. The right rotation acts first."""
    a, b = left[..., :3], right[..., :3]
    w, v = left[..., 3:], right[..., 3:]
    xyz = w * b + v * a + _cross(a, b)
    return torch.cat((xyz, w * v - (a * b).sum(-1, keepdim=True)), -1)


def quat_error_magnitude(left: Tensor, right: Tensor) -> Tensor:
    """Shortest rotation angle in radians, invariant to quaternion sign."""
    relative = quat_mul(quat_inverse(quat_norm(left)), quat_norm(right))
    return 2 * torch.atan2(relative[..., :3].norm(dim=-1), relative[..., 3].abs())


def quat_apply(quat: Tensor, vector: Tensor) -> Tensor:
    """Rotate vectors by unit quaternions with broadcastable batch axes."""
    xyz = quat[..., :3]
    twice_cross = 2 * _cross(xyz, vector)
    return vector + quat[..., 3:] * twice_cross + _cross(xyz, twice_cross)


def quat_rotate_inverse(quat: Tensor, vector: Tensor) -> Tensor:
    """Express a vector in the source frame of a unit quaternion."""
    return quat_apply(quat_inverse(quat), vector)


def axis_angle_to_quat(axis_angle: Tensor) -> Tensor:
    """Convert a rotation vector whose length is the angle in radians."""
    half = axis_angle.norm(dim=-1, keepdim=True) / 2
    # sin(theta/2) / theta tends to 1/2 at rest.
    scale = .5 * torch.sinc(half / torch.pi)
    return quat_norm(torch.cat((axis_angle * scale, half.cos()), -1))


def quat_from_rpy(rpy: Tensor) -> Tensor:
    """URDF fixed-axis roll, pitch, yaw, equivalent to Rz(yaw) Ry(pitch) Rx(roll)."""
    half = rpy / 2
    sr, sp, sy = half.sin().unbind(-1)
    cr, cp, cy = half.cos().unbind(-1)
    return torch.stack((sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                        cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy), -1)


def quat_to_matrix(quat: Tensor) -> Tensor:
    x, y, z, w = quat_norm(quat).unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), -1).unflatten(-1, (3, 3))


def yaw_angle(quat: Tensor) -> Tensor:
    """Extract world Z heading from a unit quaternion."""
    x, y, z, w = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def align_reference(body_pos_w: Tensor, body_quat_w: Tensor, anchor_id: int, anchor_pos_w: Tensor,
                    delta_yaw: Tensor) -> tuple[Tensor, Tensor]:
    """Align a reference to the anchor XY while rotating all body offsets by the relative yaw."""
    p_ref_w = body_pos_w[..., anchor_id, :]
    half_yaw = delta_yaw / 2
    zero = torch.zeros_like(half_yaw)
    alignment = torch.stack((zero, zero, half_yaw.sin(), half_yaw.cos()), -1).unsqueeze(-2)

    # Match the anchor's horizontal position and heading while retaining the reference height.
    origin = torch.cat((anchor_pos_w[..., :2], p_ref_w[..., 2:]), -1)
    offsets = body_pos_w - p_ref_w.unsqueeze(-2)
    return origin.unsqueeze(-2) + quat_apply(alignment, offsets), quat_mul(alignment, body_quat_w)
