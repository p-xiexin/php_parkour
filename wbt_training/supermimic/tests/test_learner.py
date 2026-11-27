"""Imagined policy objectives, gradients and batching."""


import torch

from wbt_training.supermimic.training.learner import frozen_parameters
from wbt_training.supermimic.policy.loss import imagined_objective, lambda_value_targets


def test_failure_masks_terminal_value_but_horizon_keeps_bootstrap():
    rewards = torch.tensor([[1., 1.], [2., 2.]])
    done = torch.tensor([[0., 0.], [1., 0.]])
    values = torch.tensor([[0., 0.], [4., 4.], [8., 8.]], requires_grad=True)
    target = lambda_value_targets(rewards, done, values, gamma=.5, lam=1.)
    torch.testing.assert_close(target, torch.tensor([[2., 4.], [2., 6.]]))
    assert not target.requires_grad
    objective = imagined_objective(rewards, done, values[-1], gamma=.5)
    torch.testing.assert_close(objective, torch.tensor([2., 4.]))


def test_soft_survival_and_frozen_critic_state_gradient():
    critic = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        critic.weight.fill_(2.)
    state = torch.tensor([[3.]], requires_grad=True)
    with frozen_parameters(critic):
        result = imagined_objective(torch.ones(2, 1), torch.full((2, 1), .5), critic(state).flatten(), .9)
        result.sum().backward()
    torch.testing.assert_close(state.grad, torch.tensor([[.405]]))
    assert critic.weight.grad is None
    assert critic.weight.requires_grad


def test_static_survival_recurrence_preserves_cumprod_values_and_zero_gradients():
    torch.manual_seed(42)
    rewards = torch.randn(32, 8, requires_grad=True)
    done = torch.rand(32, 8)*.2
    done[2, 0] = 1
    done[7, 0] = 1  # Multiple zero-survival factors remain differentiable.
    done[3, 1] = 0
    done.requires_grad_(True)
    terminal = torch.randn(8, requires_grad=True)
    alive = torch.cumprod(1-done, dim=0)
    before = torch.cat((torch.ones_like(alive[:1]), alive[:-1]), 0)
    discount = .99**torch.arange(32)
    reference = (discount[:, None]*before*rewards).sum(0)+.99**32*alive[-1]*terminal
    actual = imagined_objective(rewards, done, terminal, .99)
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
    reference_grads = torch.autograd.grad(reference.sum(), (rewards, done, terminal))
    actual_grads = torch.autograd.grad(actual.sum(), (rewards, done, terminal))
    for a, b in zip(actual_grads, reference_grads):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    compiled = torch.compile(imagined_objective.__wrapped__, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(rewards, done, terminal, .99), reference, atol=1e-6, rtol=1e-5)
