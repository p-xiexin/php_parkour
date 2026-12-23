"""Warp rays for depth images and yaw-aligned terrain scans on PHP box courses."""

import math

import torch
import warp as wp
from holosoma.sensors.warp.camera_config.d435i_depth_config import G1FlatRsD435iConfig as D435i
from torch import Tensor
from torch.nn import functional as F

from .. import NUM_JOINTS
from .kinematics import KinematicTree, forward_kinematics
from .rotations import quat_apply, quat_from_rpy, quat_mul, quat_norm, yaw_angle


@wp.func
def _ray_box(origin: wp.vec3, direction: wp.vec3, half: wp.vec3, near: float, far: float):
    # Clip the ray interval against the three slabs in the box frame.
    enter = near
    leave = far
    for axis in range(3):
        if wp.abs(direction[axis]) < 1.e-8:
            if wp.abs(origin[axis]) > half[axis]:
                return far
        else:
            inv = 1.0 / direction[axis]
            a = (-half[axis] - origin[axis]) * inv
            b = (half[axis] - origin[axis]) * inv
            enter = wp.max(enter, wp.min(a, b))
            leave = wp.min(leave, wp.max(a, b))
    return enter if enter <= leave else far


@wp.func
def _ray_scene(origin: wp.vec3, direction: wp.vec3, scene: int, boxes: wp.array3d(dtype=float),
               near: float, far: float):
    # Test the floor and only the selected variant's boxes. Zero width marks the end of the row.
    hit = far
    if direction[2] < -1.e-6:
        hit = wp.min(hit, wp.max(near, -origin[2] / direction[2]))
    for i in range(boxes.shape[1]):
        if boxes[scene, i, 7] == 0.0:
            break
        center = wp.vec3(boxes[scene, i, 0], boxes[scene, i, 1], boxes[scene, i, 2])
        rotation = wp.quat(boxes[scene, i, 4], boxes[scene, i, 5], boxes[scene, i, 6], boxes[scene, i, 3])
        half = wp.vec3(boxes[scene, i, 7], boxes[scene, i, 8], boxes[scene, i, 9]) * 0.5
        hit = _ray_box(wp.quat_rotate_inv(rotation, origin - center),
                       wp.quat_rotate_inv(rotation, direction), half, near, hit)
    return hit


@wp.kernel(enable_backward=False)
def _cast_grid(pose: wp.array2d(dtype=float), scene_id: wp.array(dtype=wp.int64), offsets: wp.array(dtype=wp.vec2),
               boxes: wp.array3d(dtype=float), bounds: wp.array2d(dtype=wp.vec2),
               height: wp.array2d(dtype=float), valid: wp.array2d(dtype=wp.bool)):
    b, i = wp.tid()
    scene = int(scene_id[b])
    d = offsets[i]
    c, s = pose[b, 3], pose[b, 4]
    x = pose[b, 0] + (c * d[0] - s * d[1])
    y = pose[b, 1] + (s * d[0] + c * d[1])
    lo, hi = bounds[scene, 0], bounds[scene, 1]
    inside = x >= lo[0] and x <= hi[0] and y >= lo[1] and y <= hi[1]
    valid[b, i] = inside
    if inside:
        # Parameterize the downward ray by t = -z. The first hit can be above the pelvis.
        t = _ray_scene(wp.vec3(x, y, 0.0), wp.vec3(0.0, 0.0, -1.0), scene, boxes, -wp.inf, 0.0)
        height[b, i] = -t - pose[b, 2]
    else:
        height[b, i] = 0.0


@torch.library.custom_op("supermimic::terrain_scan", mutates_args=())
def _scan(pose: Tensor, scene_id: Tensor, offsets: Tensor, boxes: Tensor, bounds: Tensor) -> tuple[Tensor, Tensor]:
    wp.init()
    height = pose.new_empty((pose.shape[0], offsets.shape[0]))
    valid = torch.empty_like(height, dtype=torch.bool)
    stream = wp.stream_from_torch(pose.device) if pose.is_cuda else None
    wp.launch(_cast_grid, dim=tuple(height.shape), device=str(pose.device), stream=stream,
              inputs=[wp.from_torch(pose), wp.from_torch(scene_id), wp.from_torch(offsets.detach(), dtype=wp.vec2),
                      wp.from_torch(boxes.detach()), wp.from_torch(bounds.detach(), dtype=wp.vec2)],
              outputs=[wp.from_torch(height), wp.from_torch(valid)])
    return height, valid


@_scan.register_fake
def _scan_shape(pose, scene_id, offsets, boxes, bounds):
    shape = (pose.shape[0], offsets.shape[0])
    return pose.new_empty(shape), pose.new_empty(shape, dtype=torch.bool)


@torch.no_grad()
def scan_terrain(root_pose: Tensor, scene_id: Tensor, offsets: Tensor,
                 boxes: Tensor, bounds: Tensor) -> tuple[Tensor, Tensor]:
    """Return surface minus root Z and validity for a shared yaw-aligned XY grid.

    Poses [..., 7] use scene coordinates and xyzw. Out-of-bounds samples return (0, False).
    """
    batch = root_pose.shape[:-1]
    shape = (*batch, *offsets.shape[:-1])
    yaw = yaw_angle(quat_norm(root_pose[..., 3:7]))
    pose = torch.cat((root_pose[..., :3], yaw.cos()[..., None], yaw.sin()[..., None]), -1)
    ids = scene_id.expand(batch).reshape(-1)
    height, valid = _scan(pose.reshape(-1, 5), ids, offsets.reshape(-1, 2), boxes, bounds)
    return height.reshape(shape), valid.reshape(shape)


@wp.func
def _ray_sphere(direction: wp.vec3, center: wp.vec3, radius_sq: float, limit: float):
    projection = wp.dot(direction, center)
    disc = projection * projection - wp.dot(center, center) + radius_sq
    if disc >= 0.0:
        root = wp.sqrt(disc)
        if projection + root >= 0.0:
            return wp.min(limit, wp.max(0.0, projection - root))
    return limit


@wp.func
def _ray_capsule(direction: wp.vec3, start: wp.vec3, end: wp.vec3, radii_sq: wp.vec2, limit: float):
    # Endpoints are relative to the camera. Reject the enclosing sphere first.
    center = (start + end) * 0.5
    projection = wp.max(0.0, wp.dot(direction, center))
    if wp.dot(center, center) - projection * projection > radii_sq[1]:
        return limit

    # Intersect the finite cylinder and its spherical ends, including zero-length links.
    axis = end - start
    axis_sq = wp.dot(axis, axis)
    along = wp.dot(axis, direction)
    offset = wp.dot(axis, start)
    a = axis_sq - along * along
    b = axis_sq * wp.dot(start, direction) - offset * along
    c = axis_sq * (wp.dot(start, start) - radii_sq[0]) - offset * offset
    disc = b * b - a * c
    if a > 1.e-6 * axis_sq and disc >= 0.0:
        t = (b - wp.sqrt(disc)) / a
        height = t * along - offset
        if t > 0.0 and height > 0.0 and height < axis_sq:
            return wp.min(limit, t)
    distance = _ray_sphere(direction, start, radii_sq[0], limit)
    return _ray_sphere(direction, end, radii_sq[0], distance)


@wp.kernel(enable_backward=False)
def _cast_depth(rays: wp.array2d(dtype=wp.vec4), camera: wp.array(dtype=wp.vec3), orientation: wp.array(dtype=wp.quat),
                scene_id: wp.array(dtype=wp.int64), boxes: wp.array3d(dtype=float),
                start: wp.array2d(dtype=wp.vec3), end: wp.array2d(dtype=wp.vec3), radii_sq: wp.array(dtype=wp.vec2),
                far: float, depth: wp.array3d(dtype=float)):
    b, y, x = wp.tid()
    scene = int(scene_id[b])
    origin = camera[b]
    ray = rays[y, x]
    direction = wp.quat_rotate(orientation[b], wp.vec3(ray[0], ray[1], ray[2]))
    distance = _ray_scene(origin, direction, scene, boxes, 0.0, far / ray[3])
    for j in range(start.shape[1]):
        distance = _ray_capsule(direction, start[b, j], end[b, j], radii_sq[j], distance)
    depth[b, y, x] = distance * ray[3]


@torch.library.custom_op("supermimic::depth", mutates_args=())
def _render(rays: Tensor, camera: Tensor, orientation: Tensor, scene_id: Tensor, boxes: Tensor,
            start: Tensor, end: Tensor, radii_sq: Tensor) -> Tensor:
    wp.init()
    depth = camera.new_empty((camera.shape[0], *rays.shape[:2]))
    stream = wp.stream_from_torch(camera.device) if camera.is_cuda else None
    wp.launch(_cast_depth, dim=tuple(depth.shape), device=str(camera.device), stream=stream,
              inputs=[wp.from_torch(rays, dtype=wp.vec4), wp.from_torch(camera, dtype=wp.vec3),
                      wp.from_torch(orientation, dtype=wp.quat), wp.from_torch(scene_id), wp.from_torch(boxes.detach()),
                      wp.from_torch(start, dtype=wp.vec3), wp.from_torch(end, dtype=wp.vec3),
                      wp.from_torch(radii_sq, dtype=wp.vec2), D435i.max_range],
              outputs=[wp.from_torch(depth)])
    return depth


@_render.register_fake
def _render_shape(rays, camera, orientation, scene_id, boxes, start, end, radii_sq):
    return camera.new_empty((camera.shape[0], *rays.shape[:2]))


class DepthCamera:
    """Render delayed G1 poses against the current scene's boxes and the robot's fitted capsules."""

    def __init__(self, tree: KinematicTree, boxes: Tensor, capsules: tuple):
        self.tree = tree
        device = tree.com_b.device
        self.boxes = boxes.to(device=device, dtype=torch.float32)
        sensor = "cam_front_depth"
        names, start, end, radius = zip(*capsules, strict=True)
        links = [D435i.base_link_frame[sensor], *names]
        self.links = torch.tensor([tree.body_names.index(name) for name in links], device=device)
        self.start, self.end = torch.tensor(start, device=device), torch.tensor(end, device=device)
        radius = torch.tensor(radius, device=device)
        bound = radius + 0.5 * (self.end - self.start).norm(dim=-1)
        self.radii_sq = torch.stack((radius, bound), dim=-1).square()

        # SuperVisualMimic D435i intrinsics after PHP's crop and resize. X forward, Y left, Z up.
        self.mount = torch.tensor(D435i.offset[sensor]["offset_pos"], device=device)
        self.shift = torch.tensor(D435i.max_translation[sensor], device=device)
        self.tilt = torch.deg2rad(torch.tensor(D435i.max_euler_rotation_deg[sensor], device=device))
        v, u = torch.meshgrid(torch.arange(58) + .5, torch.arange(87) + .5, indexing="ij")
        rays = torch.stack((torch.ones_like(u), (43.5 - u) / 47.464, (28. - v) / 53.465), -1)
        rays = F.normalize(rays, dim=-1)
        pitch = quat_from_rpy(torch.tensor([0., math.radians(D435i.offset[sensor]["offset_rot"][1]), 0.]))
        self.rays = torch.cat((quat_apply(pitch, rays), rays[..., :1]), -1).to(device)

        sobel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        self.sobel = torch.stack((sobel, sobel.T))[:, None].to(device)
        self.inner = torch.zeros_like(u, dtype=torch.bool, device=device)
        self.inner[3:-3, 3:-3] = True

    # SuperVisualMimic, Sec. 3.3, Eq. (5). Stop gradients only at the depth renderer.
    @torch.no_grad()
    def __call__(self, state: Tensor, env_origin: Tensor, scene_id: Tensor,
                 episode_noise: Tensor | None = None) -> Tensor:
        """Image [B,58,87] for a delayed state. Pass [B,7] uniform(-1,1) per episode to enable noise."""
        root, q, qd = state.split((13, NUM_JOINTS, NUM_JOINTS), -1)
        pos, rot, _, _ = forward_kinematics(self.tree, root, q, qd, self.links)
        pos = pos - env_origin[:, None]
        mount, orientation = self.mount, rot[:, 0]
        if episode_noise is not None:
            mount = mount + self.shift * episode_noise[:, :3]
            orientation = quat_mul(orientation, quat_from_rpy(self.tilt * episode_noise[:, 3:6]))
        camera = pos[:, 0] + quat_apply(rot[:, 0], mount)
        pos, rot = pos[:, 1:], rot[:, 1:]
        offset = pos - camera[:, None]
        start = offset + quat_apply(rot, self.start)
        end = offset + quat_apply(rot, self.end)
        depth = _render(self.rays, camera, orientation, scene_id, self.boxes, start, end, self.radii_sq)
        depth = depth.clamp(D435i.min_range, D435i.max_range)
        if episode_noise is not None:
            depth = self._noise(depth, episode_noise[:, 6])
        return (depth - D435i.min_range) / (D435i.max_range - D435i.min_range) - .5

    def _noise(self, depth: Tensor, offset: Tensor) -> Tensor:
        # PHP edge shuffling and dropout. Only interior pixels can move to a neighbour.
        gradient = F.conv2d(depth[:, None], self.sobel, padding=1).norm(dim=1)
        chance = torch.rand_like(depth)
        shuffle = self.inner & (gradient > 1.) & (chance < .9)
        shuffle = F.max_pool2d(shuffle.float(), 3, stride=1, padding=1).bool()
        b, h, w = depth.shape
        index = torch.arange(h * w, device=depth.device).view(h, w)
        index = index + w * torch.randint(-1, 2, depth.shape, device=depth.device)
        index = index + torch.randint(-1, 2, depth.shape, device=depth.device)
        other = depth.flatten(1).gather(1, index.flatten(1).clamp(0, h * w - 1))
        depth = torch.where(shuffle, other.view_as(depth), depth)
        lost = self.inner & (gradient > .6) & (F.max_pool2d(depth, 3, stride=1, padding=1) > 2.5) & (chance < .7)

        # SuperVisualMimic's 1.3% quantile for a bicubic 4x5 noise field at 58x87.
        field = torch.randn(b, 1, 4, 5, device=depth.device)
        field = F.interpolate(field, (h, w), mode="bicubic", align_corners=True)[:, 0]
        holes = (field < -1.827343225479126) & (depth > .2) & (depth < 2.)
        depth = depth.masked_fill(lost | holes, D435i.max_range)
        bias = math.sqrt(2.) * torch.erfinv(offset.clamp(-.999999, .999999))
        return depth + .03 * torch.randn_like(depth) + .03 * bias[:, None, None]
