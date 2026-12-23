"""Verify G1 sensor geometry independently of the visual policy."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import torch
from holosoma.sensors.warp.camera_config.d435i_depth_config import G1FlatRsD435iConfig

from supermimic.geom import build_tree
from supermimic.geom.raycast import DepthCamera, _render, scan_terrain
from supermimic.g1.body import DEPTH_CAPSULES


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def camera(request):
    device = request.param
    root = Path(G1FlatRsD435iConfig.asset_meshes_root).parent
    urdf = (root / "main_mesh_arm_collision_halfspherehand.urdf").read_text()
    joints = [j.get("name") for j in ET.fromstring(urdf).findall("joint") if j.get("type") != "fixed"]
    tree = build_tree(urdf, joints, device)
    # A wall at x=1 is visible only in the first scene.
    boxes = torch.zeros(2, 1, 10)
    boxes[0, 0] = torch.tensor([1.1, 0., 2.5, 1., 0., 0., 0., .2, 10., 5.])
    return DepthCamera(tree, boxes, DEPTH_CAPSULES)


def test_depth_uses_optical_distance_and_rejects_neighbouring_scenes(camera):
    device = camera.links.device
    state = torch.zeros(3, 71, device=device)
    state[:, 2], state[:, 6] = .85, 1.
    origins = torch.zeros(3, 3, device=device)
    origins[1] = state.new_tensor([3., -1., .5])
    state[:, :3] += origins
    image = camera(state.requires_grad_(), origins, torch.tensor([0, 0, 1], device=device))
    assert image.shape == (3, 58, 87) and not image.requires_grad
    torch.testing.assert_close(image[0], image[1], atol=2.e-5, rtol=0)
    # Combine the URDF waist offset and camera mount at zero joint angles.
    pitch = math.radians(27.)
    x, z = -.0039635 + .01, .85 + .044 + .44
    wall_depth = (1 - x) / (math.cos(pitch) + 7.5 / 53.465 * math.sin(pitch))
    ground_depth = z / (math.sin(pitch) + 2.5 / 53.465 * math.cos(pitch))
    metres = .3 + 2.7 * (image + .5)
    torch.testing.assert_close(metres[0, 20], torch.full_like(metres[0, 20], wall_depth))
    assert metres[2, 20, 43].item() == pytest.approx(3.)
    assert metres[2, 30, 43].item() == pytest.approx(ground_depth)


def test_fk_arm_occludes_terrain_and_noise_is_optional(camera):
    state = torch.zeros(2, 71, device=camera.links.device)
    state[:, 2], state[:, 6] = .85, 1.
    state[1, 13 + camera.tree.joint_names.index("left_shoulder_pitch_joint")] = -1.4
    origins = torch.zeros_like(state[:, :3])
    scenes = torch.ones(2, device=state.device, dtype=torch.long)
    clean = camera(state, origins, scenes)
    assert (clean[1, :, :43] < clean[0, :, :43] - .2).sum() > 100
    assert clean.amin() == -.5 and clean.amax() == .5
    noise = state.new_zeros(2, 7)
    noisy = camera(state, origins, scenes, noise)
    assert noisy.isfinite().all() and not torch.equal(noisy, clean)
    torch.testing.assert_close(clean, camera(state, origins, scenes))


def test_camera_inside_box_sees_zero_and_upward_rays_ignore_floor(camera):
    device = camera.links.device
    # A quarter turn makes the box's short local Y axis parallel to the viewing ray.
    q = math.sqrt(.5)
    boxes = torch.tensor([[[2., 0., 1., q, 0., 0., q, 3., 1., 2.]]], device=device)
    origins = torch.tensor([[0., 0., 1.], [2., 0., 1.], [0., 0., -.6], [0., 0., -.05]], device=device)
    rays = torch.tensor([[[1., 0., 0., 1.], [0., 0., 1., 1.]]], device=device)
    identity = origins.new_tensor([0., 0., 0., 1.]).repeat(4, 1)
    scenes = torch.zeros(4, dtype=torch.long, device=device)
    empty = origins.new_empty(4, 0, 3)
    depth = _render(rays, origins, identity, scenes, boxes, empty, empty, camera.radii_sq)
    torch.testing.assert_close(depth[:2, 0, 0], origins.new_tensor([1.5, 0.]))
    torch.testing.assert_close(depth[2:, 0, 1], origins.new_tensor([3., 3.]))


def test_vertical_depth_matches_terrain_at_box_and_floor(camera):
    device = camera.links.device
    boxes = torch.tensor([[[0., 0., .25, 1., 0., 0., 0., 1., 1., .5]]], device=device)
    bounds = boxes.new_tensor([[[-1., -1.], [1., 1.]]])
    origins = boxes.new_tensor([[0., 0., 2.], [.75, 0., 2.]])
    rays = boxes.new_tensor([[[0., 0., -1., 1.]]])
    identity = boxes.new_tensor([0., 0., 0., 1.]).repeat(2, 1)
    scenes = torch.zeros(2, dtype=torch.long, device=device)
    empty = boxes.new_empty(2, 0, 3)
    depth = _render(rays, origins, identity, scenes, boxes, empty, empty, camera.radii_sq)
    pose = torch.cat((origins, identity), -1)
    height, valid = scan_terrain(pose, scenes, boxes.new_zeros(1, 1, 2), boxes, bounds)
    assert valid.all()
    torch.testing.assert_close(depth.flatten(), boxes.new_tensor([1.5, 2.]))
    torch.testing.assert_close(height, -depth)


def test_capsule_side_end_and_degenerate_sphere_on_empty_terrain(camera):
    device = camera.links.device
    origins = torch.zeros(3, 3, device=device)
    rays = origins.new_tensor([[[1., 0., 0., 1.]]])
    identity = origins.new_tensor([0., 0., 0., 1.]).repeat(3, 1)
    scenes = torch.zeros(3, dtype=torch.long, device=device)
    start = origins.new_tensor([[[1., 0., -.5]], [[1., 0., 0.]], [[2., 0., 0.]]])
    end = origins.new_tensor([[[1., 0., .5]], [[2., 0., 0.]], [[2., 0., 0.]]])
    radii_sq = origins.new_tensor([[.1, .6]]).square()
    depth = _render(rays, origins, identity, scenes, origins.new_empty(1, 0, 10), start, end, radii_sq)
    torch.testing.assert_close(depth.flatten(), origins.new_tensor([.9, .9, 1.9]))
