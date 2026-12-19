"""G1 network interfaces before task composition."""

import torch

from supermimic.model import Actor, Critic, WorldModel


def test_teacher_outputs_preserve_time_and_batch_axes():
    torch.manual_seed(27)
    actor, critic = Actor(), Critic()
    assert actor(torch.randn(3, 2, 449)).shape == (3, 2, 29)
    assert critic(torch.randn(3, 2, 575)).shape == (3, 2, 1)
    assert not actor.network[-1].bias.detach().any()
    assert actor.network[-1].weight.detach().abs().max() <= .01 / 128**.5


def test_world_model_feature_order_and_input_gradients():
    torch.manual_seed(27)
    wm = WorldModel()
    state = torch.randn(3, 2, 68, requires_grad=True)
    targets = torch.randn(3, 2, 29, requires_grad=True)
    terrain = torch.randn(3, 2, 2, 15, 23, requires_grad=True)
    context = torch.randn(3, 2, 33, requires_grad=True)
    state_dot = wm(state, targets, terrain, context)
    assert state_dot.shape == (3, 2, 35)

    # The terrain argument precedes context, but its encoding is last in the trained MLP.
    with torch.no_grad():
        z = wm.terrain_encoder(terrain.flatten(0, 1)).view(3, 2, 32)
        expected = wm.dynamics(torch.cat((state, targets, context, z), -1))
        torch.testing.assert_close(state_dot, expected)

    state_dot.square().mean().backward()
    for tensor in (state, targets, terrain, context, wm.terrain_encoder[0].weight, wm.dynamics[0].weight):
        assert tensor.grad.isfinite().all() and tensor.grad.abs().sum() > 0
