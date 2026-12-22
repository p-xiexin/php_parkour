"""Packed terrain heights with differentiable XY queries and yaw-aligned local scans."""

import torch
import warp as wp
from torch import Tensor

from .rotations import quat_norm, rotate_xy, yaw_angle


@wp.kernel(enable_backward=False)
def _rasterize(mesh: wp.uint64, origins: wp.array(dtype=wp.vec2), layout: wp.array(dtype=wp.vec3i),
               ends: wp.array(dtype=wp.int32), spacing: float, top: float, heights: wp.array(dtype=float)):
    # One thread per stored point. No padded grids or temporary ray clouds.
    i = wp.tid()
    scene = wp.lower_bound(ends, i + 1)
    cols = layout[scene][0]
    local = i - layout[scene][2]
    x = origins[scene][0] + float(local % cols) * spacing
    y = origins[scene][1] + float(local // cols) * spacing
    hit = wp.mesh_query_ray(mesh, wp.vec3(x, y, top), wp.vec3(0.0, 0.0, -1.0), 1.0e6)
    heights[i] = top - hit.t if hit.result else float(wp.nan)


@wp.kernel(enable_backward=False)
def _scan_kernel(points: wp.array2d(dtype=wp.vec2), pose: wp.array2d(dtype=float),
                 origins: wp.array(dtype=wp.vec2), layout: wp.array(dtype=wp.vec3i),
                 heights: wp.array(dtype=float), inv_res: float, out: wp.array2d(dtype=float),
                 valid: wp.array2d(dtype=wp.bool), slope: wp.array2d(dtype=wp.vec2)):
    b, i = wp.tid()
    # Local grids share offsets. World queries provide independent points per batch row.
    if pose:
        d = points[0, i]
        c = pose[b, 3]
        s = pose[b, 4]
        x = pose[b, 0] + (c * d[0] - s * d[1])
        y = pose[b, 1] + (s * d[0] + c * d[1])
        z = pose[b, 2]
    else:
        x = points[b, i][0]
        y = points[b, i][1]
        z = 0.0

    cols = layout[b][0]
    rows = layout[b][1]
    start = layout[b][2]
    u = (x - origins[b][0]) * inv_res
    v = (y - origins[b][1]) * inv_res
    if u >= 0.0 and v >= 0.0 and u <= float(cols - 1) and v <= float(rows - 1):
        x0 = int(wp.floor(u))
        y0 = int(wp.floor(v))
        x1 = wp.min(x0 + 1, cols - 1)
        y1 = wp.min(y0 + 1, rows - 1)
        row0 = start + y0 * cols
        row1 = start + y1 * cols
        h = wp.vec4(heights[row0 + x0], heights[row0 + x1], heights[row1 + x0], heights[row1 + x1])
        mask = wp.vec4(1.0)
        for j in range(4):
            if not wp.isfinite(h[j]):
                h[j] = 0.0
                mask[j] = 0.0

        fx = u - float(x0)
        fy = v - float(y0)
        w = wp.vec4((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy)
        coverage = wp.dot(w, mask)
        if coverage >= 0.999999:
            height = wp.dot(w, h) / coverage
            if slope:
                # Differentiate both numerator and coverage at partially observed grid edges.
                dh = (h - mask * height) * (inv_res / coverage)
                dx = (dh[1] - dh[0]) * (1.0 - fy) + (dh[3] - dh[2]) * fy
                dy = (dh[2] - dh[0]) * (1.0 - fx) + (dh[3] - dh[1]) * fx
                slope[b, i] = wp.vec2(dx, dy)
            out[b, i] = height - z
            valid[b, i] = True
            return

    if slope:
        slope[b, i] = wp.vec2(0.0)
    out[b, i] = 0.0
    valid[b, i] = False


def _scan_outputs(points, pose, origins, layout, heights, inv_res, need_slope):
    shape = (origins.shape[0], points.shape[1])
    # Preserve the custom op's output schema without allocating slope storage for sensor reads.
    slope = points.new_empty((*shape, 2) if need_slope else (0,))
    return points.new_empty(shape), points.new_empty(shape, dtype=torch.bool), slope


@torch.library.custom_op("supermimic::terrain_scan", mutates_args=())
def _scan(points: Tensor, pose: Tensor | None, origins: Tensor, layout: Tensor,
          heights: Tensor, inv_res: float, need_slope: bool) -> tuple[Tensor, Tensor, Tensor]:
    out, valid, slope = _scan_outputs(points, pose, origins, layout, heights, inv_res, need_slope)
    wp.launch(_scan_kernel, dim=tuple(out.shape), stream=wp.stream_from_torch(points.device),
              inputs=[wp.from_torch(points.detach().contiguous(), dtype=wp.vec2),
                      wp.from_torch(pose.detach()) if pose is not None else None,
                      wp.from_torch(origins, dtype=wp.vec2), wp.from_torch(layout, dtype=wp.vec3i),
                      wp.from_torch(heights), inv_res],
              outputs=[wp.from_torch(out), wp.from_torch(valid),
                       wp.from_torch(slope, dtype=wp.vec2) if need_slope else None])
    return out, valid, slope


def _save_scan(ctx, inputs, output):
    _, valid, slope = output
    ctx.mark_non_differentiable(valid, slope)
    ctx.save_for_backward(inputs[0], inputs[1], valid, slope)


def _scan_backward(ctx, grad_h, _valid, _slope):
    points, pose, valid, slope = ctx.saved_tensors
    grad_xy = grad_h.unsqueeze(-1) * slope
    if pose is None:
        return grad_xy, None, None, None, None, None, None

    # Accumulate derivatives for translation and (cos yaw, sin yaw) across the grid.
    gx, gy = grad_xy.unbind(-1)
    x, y = points.unbind(-1)
    grad_c = (gx * x + gy * y).sum(1)
    grad_s = (gy * x - gx * y).sum(1)
    grad_pose = torch.stack((gx.sum(1), gy.sum(1), -(grad_h * valid).sum(1), grad_c, grad_s), -1)
    grad_points = None
    if ctx.needs_input_grad[0]:
        c, s = pose[:, 3:4], pose[:, 4:5]
        grad_points = torch.stack((c * gx + s * gy, c * gy - s * gx), -1).sum(0, keepdim=True)
    return grad_points, grad_pose, None, None, None, None, None


_scan.register_fake(_scan_outputs)
_scan.register_autograd(_scan_backward, setup_context=_save_scan)


class HeightMap:
    """Rasterize a static Warp mesh once. bounds[S, 2, 2] gives each scene's lower and upper XY in mesh space."""

    def __init__(self, mesh: wp.Mesh, bounds: Tensor, resolution: float = .05) -> None:
        vertices = wp.to_torch(mesh.points)
        bounds = bounds.detach().to(device=vertices.device, dtype=torch.float32)
        if bounds.ndim != 3 or bounds.shape[1:] != (2, 2) or resolution <= 0:
            raise ValueError("Expected [scene, lower/upper, xy] bounds and positive grid spacing")

        # Snap each scene outwards to the same mesh-space lattice.
        lower, upper = (bounds / resolution).unbind(1)
        if (upper < lower).any():
            raise ValueError("Scene bounds must be ordered from lower to upper XY")
        self.resolution = resolution
        lower = lower.floor()
        self.origins = (lower * resolution).contiguous()
        sizes = (upper.ceil() - lower + 1).long()

        # Store (columns, rows, flat offset) per scene. Only rasterization needs the end indices.
        areas = sizes.prod(-1)
        ends = areas.cumsum(0)
        count = int(ends[-1])
        if count > torch.iinfo(torch.int32).max:
            raise ValueError("Packed heightmap exceeds the Warp kernel's 32-bit index range")
        self.layout = torch.column_stack((sizes, ends - areas)).int()
        self.heights = vertices.new_empty((count,))

        top = float(vertices[:, 2].max()) + 1.
        stream = wp.stream_from_torch(vertices.device) if vertices.is_cuda else None
        wp.launch(_rasterize, dim=count, device=mesh.device, stream=stream,
                  inputs=[mesh.id, wp.from_torch(self.origins, dtype=wp.vec2), wp.from_torch(self.layout, dtype=wp.vec3i),
                          wp.from_torch(ends.int()), resolution, top], outputs=[wp.from_torch(self.heights)])

    def _sample(self, points, pose, scene_id, shape):
        # Gather only the scene metadata. A query can never index another scene's cells.
        ids = scene_id.reshape(-1)
        origins = self.origins.index_select(0, ids)
        layout = self.layout.index_select(0, ids)
        # Read grad mode before custom-op dispatch, which runs the kernel without autograd.
        need_slope = torch.is_grad_enabled() and (points.requires_grad or (pose is not None and pose.requires_grad))
        height, valid, _ = _scan(points, pose, origins, layout, self.heights, 1. / self.resolution, need_slope)
        return height.reshape(shape), valid.reshape(shape)

    def scan(self, root_pose: Tensor, scene_id: Tensor, offsets: Tensor) -> tuple[Tensor, Tensor]:
        """Return ground minus root Z and validity for a shared yaw-aligned grid.

        root_pose is [..., 7] in mesh coordinates (xyz, xyzw). Offsets [*grid, 2] are in meters.
        Both outputs have shape [..., *grid]. Invalid samples have zero height and gradient.
        """
        pos, quat = root_pose.split((3, 4), -1)
        yaw = yaw_angle(quat_norm(quat))
        batch = root_pose.shape[:-1]
        scene_id = scene_id.expand(batch)
        shape = (*batch, *offsets.shape[:-1])
        grid = offsets.reshape(-1, 2)
        if root_pose.is_cuda and root_pose.dtype == offsets.dtype == torch.float32:
            pose = torch.cat((pos, yaw.cos().unsqueeze(-1), yaw.sin().unsqueeze(-1)), -1)
            return self._sample(grid.unsqueeze(0), pose.reshape(-1, 5), scene_id, shape)

        xy = pos[..., None, :2] + rotate_xy(grid, yaw)
        height, valid = self.query(xy, scene_id)
        relative = torch.where(valid, height - pos[..., 2:3], 0.)
        return relative.reshape(shape), valid.reshape(shape)

    def query(self, xy: Tensor, scene_id: Tensor) -> tuple[Tensor, Tensor]:
        """Sample [..., P, 2] mesh points with one scene ID per batch entry. Holes and outliers give (0, False)."""
        if xy.ndim < 2 or xy.shape[-1] != 2:
            raise ValueError("Height queries require [..., P, 2] points")
        scene_id = scene_id.expand(xy.shape[:-2])
        if xy.is_cuda and xy.dtype == torch.float32:
            points = xy.reshape(scene_id.numel(), xy.shape[-2], 2)
            return self._sample(points, None, scene_id, xy.shape[:-1])

        uv = (xy - self.origins[scene_id].unsqueeze(-2)) / self.resolution
        grid = self.layout[scene_id].unsqueeze(-2)
        cols, _, start = grid.unbind(-1)
        limit = grid[..., :2] - 1

        # Clamp indices within this scene, including the last row and column.
        ij = uv.floor()
        lo = ij.int().clamp_min(0).minimum(limit)
        x0, y0 = lo.unbind(-1)
        x1, y1 = (lo + 1).minimum(limit).unbind(-1)
        a, b = start + y0 * cols, start + y1 * cols
        z = self.heights[torch.stack((a + x0, a + x1, b + x0, b + x1), -1)]

        # Normalize at hole boundaries so missing corners cannot introduce a slope.
        u, v = (uv - ij).unbind(-1)
        weights = torch.stack(((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v), -1)
        coverage = (weights * z.isfinite()).sum(-1)
        valid = ((uv >= 0) & (uv <= limit)).all(-1) & (coverage >= 1 - 1e-6)
        height = (weights * z.nan_to_num()).sum(-1) / coverage.clamp_min(1e-6)
        return torch.where(valid, height, 0.), valid
