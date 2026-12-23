"""Signed distances, surface normals and derivatives on small analytic courses."""

import math

import torch

from supermimic.geom.probes import signed_distance


def test_empty_and_padded_courses_return_floor_distance_and_normal():
    points = torch.tensor([[[0., 0., .15], [0., 1., .4], [1., 2., -.02]]], requires_grad=True)
    for n in (0, 2):
        dist, normal = signed_distance(points, torch.zeros(1, n, 10))
        torch.testing.assert_close(dist, points[..., 2])
        torch.testing.assert_close(normal, torch.tensor([0., 0., 1.]).expand_as(points))
        grad, = torch.autograd.grad(dist.sum(), points)
        torch.testing.assert_close(grad, normal)


def test_nearest_rotated_box_faces_corners_and_ground_gradients():
    q = math.sqrt(.5)
    boxes = torch.tensor([[[0., 0., 1., q, 0., 0., q, 2., 1., 2.],
                           [4., 0., 1., 1., 0., 0., 0., 2., 2., 2.],
                           [0.] * 10]], dtype=torch.float64)
    points = boxes.new_tensor([[[.4, 0., 1.], [.8, 1.4, 1.], [4., 0., 2.1], [2., 2., .1]]], requires_grad=True)
    dist, normal = signed_distance(points, boxes)
    torch.testing.assert_close(dist, boxes.new_tensor([[-.1, .5, .1, .1]]))
    torch.testing.assert_close(normal, boxes.new_tensor([[[1., 0., 0.], [.6, .8, 0.], [0., 0., 1.], [0., 0., 1.]]]))
    assert torch.autograd.gradcheck(lambda p: signed_distance(p, boxes), (points,))
