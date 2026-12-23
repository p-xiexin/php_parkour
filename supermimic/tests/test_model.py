"""G1 network interfaces before task composition."""

import torch

from supermimic.models.mimic.networks import Actor, Critic, WorldModel
from supermimic.models.norm import RunningNorm


def test_running_norm_resumes_with_unequal_batches_and_a_constant_channel():
    samples = torch.tensor([[2., 3.], [-2., 3.], [6., 3.], [2., 3.], [7., 3.]])
    norm = RunningNorm(2)
    norm.update(samples[:4].reshape(2, 2, 2))
    restored = RunningNorm(2)
    restored.load_state_dict(norm.state_dict())
    restored.update(samples[4:])

    restored.eval()
    restored.update(samples)
    assert restored.count == len(samples)
    x = torch.tensor([[1., 4.]], requires_grad=True)
    scale = samples.std(0, unbiased=False) + 1e-2
    y = restored(x)
    torch.testing.assert_close(y, (x - samples.mean(0)) / scale)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], scale.reciprocal()[None])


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
