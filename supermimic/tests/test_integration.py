"""State layout, frame conversions and differentiable integration."""

import math

import pytest
import torch

from supermimic.geom import integrate_state
from supermimic.geom.rotations import axis_angle_to_quat


def test_body_increment_and_joint_motion_match_semi_implicit_substeps():
    # At 90 degrees of yaw, a forward velocity increment points along world Y.
    s = torch.zeros(2, 3, 15, dtype=torch.double)
    s[..., 5:7] = math.sqrt(.5)
    s[..., 7], s[..., 12], s[..., 13], s[..., 14] = 1., .2, .3, -.4
    ds = torch.tensor([2., 0., 0., 0., 0., .8, 1.6], dtype=s.dtype).expand(2, 3, 7)
    actual = integrate_state(s, ds, dt=.02, physics_substeps=4)

    y = 0.
    yaw, q = math.pi / 2, .3
    for i in range(1, 5):
        y += .005 * (i * .5)
        yaw += .005 * (.2 + i * .2)
        q += .005 * (-.4 + i * .4)
    expected = s.new_tensor([.02, y, 0., 0., 0., math.sin(yaw / 2), math.cos(yaw / 2),
                             1., 2., 0., 0., 0., 1., q, 1.2])
    torch.testing.assert_close(actual, expected.expand_as(actual))


def test_zero_rotation_has_finite_jacobian():
    jac = torch.autograd.functional.jacobian(axis_angle_to_quat, torch.zeros(3, dtype=torch.double))
    torch.testing.assert_close(jac, torch.eye(4, 3, dtype=torch.double) * .5)


def test_free_body_state_and_increment_gradients():
    state = torch.tensor([.1, -.2, 1., .1, -.2, .3, .9, 1., 2., 3., 3., 2., 1.],
                         dtype=torch.double, requires_grad=True)
    delta = torch.linspace(-.3, .4, 6, dtype=torch.double, requires_grad=True)
    r_b = torch.tensor([.1, -.2, -.07605], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda s, d, r: integrate_state(s, d, root_com_b=r, dt=.1, physics_substeps=1), (state, delta, r_b)
    )


def test_pure_rotation_keeps_the_root_com_stationary():
    # Rotate about Y with a COM 76.05 mm below the G1 pelvis origin.
    state = torch.zeros(13, dtype=torch.double)
    state[6], state[11] = 1., 1.
    r_b = state.new_tensor([0., 0., -.07605])
    s_next = integrate_state(state, state.new_zeros(6), root_com_b=r_b, dt=.02, physics_substeps=4)
    expected = .07605 * state.new_tensor([math.sin(.02), 0., math.cos(.02) - 1])
    torch.testing.assert_close(s_next[:3], expected)
    torch.testing.assert_close(s_next[7:10], state[7:10])


def test_increments_cannot_add_a_batch_axis():
    with pytest.raises(ValueError, match="batch axes"):
        integrate_state(torch.zeros(2, 71), torch.zeros(2, 1, 35), dt=.02, physics_substeps=4)
