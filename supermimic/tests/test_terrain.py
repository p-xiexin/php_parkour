"""Packed mesh heights, scene boundaries and gradients with respect to query points."""

import pytest
import torch
import warp as wp

from supermimic.geom import HeightMap
from supermimic.g1.observation import height_scan, terrain_patch


def _mesh(*quads, device="cpu"):
    wp.init()
    vertices = torch.tensor(quads, device=device, dtype=torch.float32).reshape(-1, 3)
    faces = torch.tensor([0, 1, 2, 0, 2, 3], device=device, dtype=torch.int32)
    indices = 4 * torch.arange(len(quads), device=device, dtype=torch.int32)[:, None] + faces
    return wp.Mesh(points=wp.from_torch(vertices, dtype=wp.vec3), indices=wp.from_torch(indices.flatten()))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Warp scans run on CUDA"))])
def test_local_scans_preserve_origin_yaw_invalid_cells_and_gradients(device):
    # z = x + 2y. A quarter turn maps local X to mesh Y.
    mesh = _mesh([[-2, -2, -6], [2, -2, -2], [2, 2, 6], [-2, 2, 2]], device=device)
    terrain = HeightMap(mesh, torch.tensor([[[-1., -1.], [1., 1.]]]), resolution=.5)
    origin = torch.tensor([[10., -2., 3.]], device=device)
    state = torch.tensor([[[10., -2., 4., 0., 0., 1., 1.]]], device=device, requires_grad=True)
    grid = torch.tensor([[[.25, 0.], [0., .25], [2., 0.]]], device=device, requires_grad=True)
    scene = torch.tensor([0], device=device)
    patch = terrain_patch(state, origin, scene, terrain, grid)
    actor = height_scan(state, origin, scene, terrain, grid)
    torch.testing.assert_close(patch, state.new_tensor([[[[[-.5, -1.25, 0.]], [[1., 1., 0.]]]]]))
    torch.testing.assert_close(actor, state.new_tensor([[[0., .75, -100.]]]))
    pose_grad, grid_grad = torch.autograd.grad(patch.sum(), (state, grid))
    torch.testing.assert_close(pose_grad, state.new_tensor([[[2., 4., -2., 0., 0., -.75, .75]]]))
    torch.testing.assert_close(grid_grad, grid.new_tensor([[[2., -1.], [2., -1.], [0., 0.]]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp scans run on CUDA")
def test_warp_allocates_slopes_only_for_differentiable_queries(monkeypatch):
    mesh = _mesh([[-2, -2, -6], [2, -2, -2], [2, 2, 6], [-2, 2, 2]], device="cuda")
    terrain = HeightMap(mesh, torch.tensor([[[-1., -1.], [1., 1.]]]), resolution=.5)
    scene = torch.tensor([0], device="cuda")
    pose = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]], device="cuda", requires_grad=True)
    points = torch.tensor([[[.25, .25], [2., 0.]]], device="cuda", requires_grad=True)

    launch = wp.launch
    slopes = []

    def record_launch(*args, **kwargs):
        slopes.append(kwargs["outputs"][-1] is not None)
        return launch(*args, **kwargs)

    monkeypatch.setattr(wp, "launch", record_launch)
    expected = terrain.query(points, scene)
    grad, = torch.autograd.grad(expected[0].sum(), points)
    torch.testing.assert_close(grad, points.new_tensor([[[1., 2.], [0., 0.]]]))
    torch.testing.assert_close(terrain.scan(pose, scene, points.detach()[0]), expected)
    torch.testing.assert_close(terrain.scan(pose.detach(), scene, points[0]), expected)
    assert slopes == [True, True, True]

    slopes.clear()
    torch.testing.assert_close(terrain.query(points.detach(), scene), expected)
    torch.testing.assert_close(terrain.scan(pose.detach(), scene, points.detach()[0]), expected)
    with torch.no_grad():
        torch.testing.assert_close(terrain.query(points, scene), expected)
        torch.testing.assert_close(terrain.scan(pose, scene, points[0]), expected)
    assert slopes == [False, False, False, False]


def test_height_map_interpolates_at_scene_coordinates_with_analytic_gradient():
    # The second surface is z = 4 + 2(x-3) - 3(y-5).
    mesh = _mesh([[-3, 0, 1], [-1, 0, 1], [-1, 2, 1], [-3, 2, 1]],
                 [[2.5, 4.5, 4.5], [4.5, 4.5, 8.5], [4.5, 6.5, 2.5], [2.5, 6.5, -1.5]])
    bounds = torch.tensor([[[-2., 1.], [-1.5, 1.5]], [[3., 5.], [4., 6.]]])
    terrain = HeightMap(mesh, bounds, resolution=.5)
    assert terrain.heights.numel() == 2 * 2 + 3 * 3

    xy = torch.tensor([[[3.25, 5.25], [3.125, 5.25]], [[-1.75, 1.25], [-2., 1.]]], requires_grad=True)
    height, valid = terrain.query(xy, torch.tensor([1, 0]))
    assert valid.dtype == torch.bool and valid.all()
    torch.testing.assert_close(height, torch.tensor([[3.75, 3.5], [1., 1.]]))
    grad, = torch.autograd.grad(height.sum(), xy)
    torch.testing.assert_close(grad, torch.tensor([[[2., -3.], [2., -3.]], [[0., 0.], [0., 0.]]]))


def test_height_map_boundaries_and_missing_samples():
    mesh = _mesh([[-1, -1, 0], [3, -1, 4], [3, .25, 4], [-1, .25, 0]],
                 [[1.75, .75, 6], [2.25, .75, 6], [2.25, 1.25, 6], [1.75, 1.25, 6]])
    terrain = HeightMap(mesh, torch.tensor([[[0., 0.], [2., 1.]]]), resolution=1.)
    xy = torch.tensor([[.5, 0.], [.5, .5], [-.01, 0.], [2., 1.], [2.01, 1.]], requires_grad=True)
    height, valid = terrain.query(xy, torch.tensor(0))
    torch.testing.assert_close(valid, torch.tensor([True, False, False, True, False]))
    torch.testing.assert_close(height, torch.tensor([1.5, 0., 0., 6., 0.]))
    grad, = torch.autograd.grad(height.sum(), xy)
    assert grad.isfinite().all() and not grad[~valid].any()


@pytest.mark.parametrize("rise", [0., .125])
def test_grid_edge_slope_is_invariant_to_vertical_shifts(rise):
    # Only the left column is valid. The slope along the column must survive.
    offsets = torch.tensor([0., .5, 1.])
    mesh = _mesh(*[
        [[x-.25, -1, z-rise], [x+.25, -1, z-rise], [x+.25, 2, z+2*rise], [x-.25, 2, z+2*rise]]
        for x, z in enumerate(offsets.tolist())
    ])
    origins = torch.tensor([[0., 0.], [1., 0.], [2., 0.]])
    bounds = torch.stack((origins, origins + torch.tensor([.5, .5])), 1)
    terrain = HeightMap(mesh, bounds, resolution=.5)
    xy = (origins[:, None] + torch.tensor([[0., .25], [.5, .25]])).requires_grad_()
    height, valid = terrain.query(xy, torch.arange(3))
    assert valid[:, 0].all() and not valid[:, 1].any()
    torch.testing.assert_close(height[:, 0], offsets + rise / 4)
    grad, = torch.autograd.grad(height.sum(), xy)
    torch.testing.assert_close(grad[:, 0], torch.tensor([0., rise]).expand(3, 2))
    assert not grad[:, 1].any()


def test_scene_ids_can_share_time_but_cannot_add_a_batch_axis():
    mesh = _mesh([[-1, -1, -1], [2, -1, 2], [2, 1, 2], [-1, 1, -1]])
    origins = torch.tensor([[0., 0.], [1., 0.]])
    terrain = HeightMap(mesh, torch.stack((origins, origins), 1))
    ids = torch.tensor([1, 0])
    xy = origins[ids, None].expand(3, 2, 4, 2)
    height, valid = terrain.query(xy, ids)
    torch.testing.assert_close(height, torch.tensor([[1.], [0.]]).expand(3, 2, 4))
    assert valid.all()
    with pytest.raises(RuntimeError):
        terrain.query(xy[0], ids[:, None])


def test_raster_keeps_highest_surface_and_isolates_adjacent_scenes():
    mesh = _mesh([[-1, -1, 0], [5, -1, 0], [5, 3, 0], [-1, 3, 0]],
                 [[2.5, -.5, 2], [2.5, 1.5, 2], [4.5, 1.5, 2], [4.5, -.5, 2]])
    bounds = torch.tensor([[[0., 0.], [2., 2.]], [[3., 0.], [4., 1.]]])
    terrain = HeightMap(mesh, bounds, resolution=1.)
    xy = torch.tensor([[[2., 2.], [3., 0.]], [[3., 0.], [4., 1.]]], requires_grad=True)
    height, valid = terrain.query(xy, torch.arange(2))
    torch.testing.assert_close(valid, torch.tensor([[True, False], [True, True]]))
    torch.testing.assert_close(height, torch.tensor([[0., 0.], [2., 2.]]))
    assert not torch.autograd.grad(height.sum(), xy)[0].any()
