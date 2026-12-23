"""Analytic vertical scans of PHP boxes for the G1 actor and world model."""

import math

import pytest
import torch

from supermimic.models.mimic.observation import height_scan, terrain_patch
from supermimic.geom.raycast import scan_terrain


pytestmark = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])


def test_local_scans_use_yaw_origin_validity_and_detach_sensors(device):
    # A quarter turn maps local X to the step at scene Y = 0.5.
    q = math.sqrt(.5)
    state = torch.tensor([[[10., -2., 4., 0., 0., q, q]]], device=device, requires_grad=True)
    origin = state.new_tensor([[10., -2., 3.]])
    grid = state.new_tensor([[[.5, 0.], [0., .5], [2., 0.]]], requires_grad=True)
    boxes = state.new_tensor([[[0., .5, .15, 1., 0., 0., 0., .2, .2, .3]]], requires_grad=True)
    bounds = state.new_tensor([[[-1., -1.], [1., 1.]]])
    scene = torch.tensor([0], device=device)
    patch = terrain_patch(state, origin, scene, boxes, bounds, grid)
    actor = height_scan(state, origin, scene, boxes, bounds, grid)
    torch.testing.assert_close(patch, state.new_tensor([[[[[-.7, -1., 0.]], [[1., 1., 0.]]]]]))
    torch.testing.assert_close(actor, state.new_tensor([[[.2, .5, -100.]]]))
    assert not patch.requires_grad and not actor.requires_grad
    assert state.grad is grid.grad is boxes.grad is None


def test_scans_choose_highest_surface_without_interpolating_step_edges(device):
    # The tall box rises above the pelvis. The rotated lower step ends exactly at X = 0.5.
    q = math.sqrt(.5)
    boxes = torch.zeros(2, 2, 10, device=device)
    boxes[0] = boxes.new_tensor([[0., 0., .7, 1., 0., 0., 0., .4, .4, 1.4],
                                 [0., 0., .2, q, 0., 0., q, 2., 1., .4]])
    bounds = boxes.new_tensor([[[-1., -1.], [1., 1.]]]).repeat(2, 1, 1)
    pose = boxes.new_tensor([0., 0., .8, 0., 0., 0., 1.]).repeat(3, 2, 1)
    grid = boxes.new_tensor([[0., 0.], [.499, 0.], [.501, 0.], [0., .75]])
    # Both scenes cover the same XY. Scene IDs are shared across three time steps.
    height, valid = scan_terrain(pose, torch.tensor([1, 0], device=device), grid, boxes, bounds)
    expected = boxes.new_tensor([[-.8] * 4, [.6, -.4, -.8, -.4]])
    torch.testing.assert_close(height, expected.expand(3, 2, 4))
    assert valid.dtype == torch.bool and valid.all()


def test_empty_scene_keeps_exact_closed_bounds(device):
    pose = torch.tensor([[0., 0., 1., 0., 0., 0., 1.]], device=device)
    bounds = pose.new_tensor([[[-.21, -.5], [.21, .5]]])
    grid = pose.new_tensor([[-.211, 0.], [-.21, -.5], [.21, .5], [.211, 0.]])
    height, valid = scan_terrain(pose, torch.tensor([0], device=device), grid, pose.new_empty(1, 0, 10), bounds)
    torch.testing.assert_close(valid, torch.tensor([[False, True, True, False]], device=device))
    torch.testing.assert_close(height, pose.new_tensor([[0., -1., -1., 0.]]))
