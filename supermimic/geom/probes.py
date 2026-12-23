"""Differentiable point queries on an upright box course."""

import torch
from torch import Tensor


def _box_offsets(points: Tensor, boxes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    # PHP stores yaw-only rotations in wxyz order, unlike the robot's xyzw poses.
    x, y, z = (points - boxes[..., :3]).unbind(-1)
    w, qz = boxes[..., 3], boxes[..., 6]
    c, s = w.square() - qz.square(), 2 * w * qz
    return torch.stack((c * x + s * y, c * y - s * x, z), -1), c, s


@torch.no_grad()
def _nearest_boxes(points: Tensor, boxes: Tensor) -> Tensor:
    # Select one obstacle per point. Recompute the actual distance with gradients below.
    local, _, _ = _box_offsets(points[:, :, None], boxes[:, None])
    q = local.abs() - .5 * boxes[:, None, :, 7:]
    dist = q.clamp_min(0.).norm(dim=-1) + q.amax(-1).clamp_max(0.)
    dist.masked_fill_(boxes[:, None, :, 7] == 0, torch.inf)
    ids = dist.argmin(-1)
    return boxes.gather(1, ids[..., None].expand(-1, -1, 10))


def signed_distance(points: Tensor, boxes: Tensor) -> tuple[Tensor, Tensor]:
    """Signed distance and outward world normal at each [B,P,3] point, including the z=0 floor."""
    ground = points[..., 2]
    up = torch.zeros_like(points)
    up[..., 2] = 1.
    if boxes.shape[1] == 0:
        return ground, up

    box = _nearest_boxes(points, boxes)
    local, c, s = _box_offsets(points, box)
    q = local.abs() - .5 * box[..., 7:]
    outside = q.clamp_min(0.)
    length = outside.norm(dim=-1)
    face, axis = q.max(-1)
    dist = length + face.clamp_max(0.)

    # On an edge or corner the normal varies with the closest point. Inside,
    # use the nearest face, breaking ties in X, Y, Z order.
    unit = outside / length.clamp_min(1e-9)[..., None]
    face_normal = axis[..., None] == torch.arange(3, device=points.device)
    normal = torch.where((length > 0)[..., None], unit, face_normal)
    x, y, z = torch.where(local >= 0, normal, -normal).unbind(-1)
    normal_w = torch.stack((c * x - s * y, s * x + c * y, z), -1)
    floor = (ground < dist) | (box[..., 7] == 0)
    return torch.where(floor, ground, dist), torch.where(floor[..., None], up, normal_w)
