"""Imagined policy objectives, gradients and batching."""

from types import SimpleNamespace

import pytest
import torch

from wbt_training.supermimic import learner as module
from wbt_training.supermimic.imagination import ImaginedRollout
from wbt_training.supermimic.learner import (
    ImaginedLearner,
    frozen_parameters,
    imagined_objective,
    lambda_value_targets,
)


def test_terminal_chunking_preserves_every_sample_reference_and_gradient():
    torch.manual_seed(9)
    inputs = [torch.randn(517,3,requires_grad=True) for _ in range(8)]
    state,previous,default,ref,com,*bodies = inputs
    calls = []
    def observation(state,previous,default,reference,com,bodies):
        calls.append(len(state))
        return (state.sin()+previous.square()+default.square()+reference['target']*com+
                bodies[0]*bodies[1]+bodies[2].tanh())
    learner = object.__new__(ImaginedRollout)
    learner.terminal_observation = observation
    expected = observation(state,previous,default,{'target':ref},com,bodies)
    expected_grad = torch.autograd.grad(expected.square().sum(),inputs,retain_graph=True)
    calls.clear()
    actual = learner.terminal_critic_inputs(state,previous,default,{'target':ref},com,bodies)
    actual_grad = torch.autograd.grad(actual.square().sum(),inputs)
    assert calls == [256,256,5]
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    for actual_value,expected_value in zip(actual_grad,expected_grad):
        torch.testing.assert_close(actual_value,expected_value,atol=0,rtol=0)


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


@pytest.mark.parametrize("normalize_values", [False, True])
def test_critic_diagnostics_cover_all_minibatches_without_extra_rng(monkeypatch, normalize_values):
    torch.manual_seed(87)
    critic = torch.nn.Linear(3, 1)
    critic.evaluate = lambda obs: critic(obs["critic_obs"])
    optimizers = [torch.optim.Adam([parameter], lr=.02) for parameter in critic.parameters()]
    learner = ImaginedLearner(SimpleNamespace(task=SimpleNamespace(max_step_reward=100.)), critic, [], optimizers,
        gamma=.99, lam=.95, critic_epochs=2, critic_minibatches=3,
        value_ema=.01, normalize_values=normalize_values)
    learner.value = lambda obs: ImaginedLearner.value.__wrapped__(learner, obs)
    monkeypatch.setattr(module, "lambda_value_targets", lambda_value_targets.__wrapped__)
    obs_seq = [torch.randn(4, 3) for _ in range(4)]
    r_seq = [torch.randn(4) for _ in range(3)]
    done_seq = [torch.rand(4)*.2 for _ in range(3)]
    with torch.no_grad():
        values = learner.value(torch.stack(obs_seq).flatten(0, 1)).reshape(4, 4)
        targets = module.lambda_value_targets(torch.stack(r_seq), torch.stack(done_seq), values, .99, .95).clamp(max=learner.value_max)
    losses, norms = [], []

    def loss(obs, targets):
        value = ImaginedLearner.critic_loss.__wrapped__(learner, obs, targets)
        losses.append(value.detach().clone())
        return value

    original_clip = torch.nn.utils.clip_grad_norm_

    def clip(parameters, max_norm):
        norm = original_clip(parameters, max_norm)
        norms.append(norm.clone())
        return norm

    learner.critic_loss = loss
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    before = torch.random.get_rng_state()
    last_loss = learner.update_critic((obs_seq, r_seq, done_seq))
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(before)
    for _ in range(2):
        torch.randperm(12)
    assert torch.equal(torch.random.get_rng_state(), after)
    torch.random.set_rng_state(after)

    assert len(losses) == len(norms) == 6
    assert all(optimizer.state[parameter]['step'] == 6
               for optimizer, parameter in zip(optimizers, critic.parameters()))
    torch.testing.assert_close(last_loss, losses[-1])
    torch.testing.assert_close(learner.critic_metrics["critic_loss"], torch.stack(losses).mean())
    torch.testing.assert_close(learner.critic_metrics["critic_grad_norm"], torch.stack(norms).mean())
    torch.testing.assert_close(learner.critic_metrics["critic_grad_norm_max"], torch.stack(norms).max())
    torch.testing.assert_close(learner.critic_metrics["imagined_value_mean"], values.mean())
    torch.testing.assert_close(learner.critic_metrics["critic_target_mean"], targets.mean())
    torch.testing.assert_close(learner.critic_metrics["critic_explained_variance"],
        1 - (targets-values[:-1]).var(unbiased=False) / targets.var(unbiased=False))
    torch.testing.assert_close(learner.critic_metrics["imagined_reward_mean"], torch.stack(r_seq).mean())
    torch.testing.assert_close(learner.critic_metrics["imagined_termination_mean"], torch.stack(done_seq).mean())
    assert all(not value.requires_grad for value in learner.critic_metrics.values())


@pytest.mark.parametrize("normalize_values", [False, True])
@pytest.mark.parametrize("prediction,expected", [
    ("perfect", 1.), ("constant", 0.), ("reversed", -3.), ("constant_target", float("nan")),
])
def test_critic_explained_variance_uses_raw_pre_update_returns_without_bootstrap(
        monkeypatch, normalize_values, prediction, expected):
    critic = torch.nn.Linear(1, 1)
    with torch.no_grad():
        critic.weight.fill_(1.)
        critic.bias.zero_()
    critic.evaluate = lambda obs: critic(obs["critic_obs"])
    learner = ImaginedLearner(SimpleNamespace(task=SimpleNamespace(max_step_reward=100.)), critic, [],
        [torch.optim.Adam(critic.parameters(), lr=.02)], gamma=0., lam=.95,
        critic_epochs=1, critic_minibatches=1, value_ema=.01, normalize_values=normalize_values)
    learner.value = lambda obs: ImaginedLearner.value.__wrapped__(learner, obs)
    learner.critic_loss = lambda obs, targets: ImaginedLearner.critic_loss.__wrapped__(learner, obs, targets)
    monkeypatch.setattr(module, "lambda_value_targets", lambda_value_targets.__wrapped__)

    targets = torch.tensor([[1., 2.], [3., 4.]])
    values = targets.clone()
    if prediction == "constant":
        values.fill_(7.)
    elif prediction == "reversed":
        values.neg_()
    elif prediction == "constant_target":
        targets.fill_(3.)
    if normalize_values:
        # 更新后的归一化目标会全部裁到 -20；日志仍须使用原始回报。
        learner.value_mean.fill_(10.)
        learner.value_std.fill_(.1)
        learner.value_initialized.fill_(True)
    values = torch.cat((values, torch.tensor([[1e5, -1e5]])))
    obs_seq = ((values - learner.value_mean) / learner.value_std).unsqueeze(-1).unbind(0)
    # gamma=0 令 lambda 目标等于 rewards，末帧只用于检查统计范围。
    learner.update_critic((obs_seq, targets.unbind(0), torch.zeros_like(targets).unbind(0)))
    actual = learner.critic_metrics["critic_explained_variance"]
    torch.testing.assert_close(actual, torch.tensor(expected), equal_nan=True, atol=1e-6, rtol=1e-6)
    assert not actual.requires_grad
    if normalize_values:
        assert ((targets - learner.value_mean) / learner.value_std).clamp(-20, 20).eq(-20).all()


@pytest.mark.parametrize("normalize_values", [False, True])
def test_critic_caps_completed_lambda_returns_not_raw_bootstrap_values(monkeypatch, normalize_values):
    critic = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        critic.weight.fill_(1.)
    critic.evaluate = lambda obs: critic(obs["critic_obs"])
    learner = ImaginedLearner(SimpleNamespace(task=SimpleNamespace(max_step_reward=2.)),
        critic, [], [torch.optim.Adam(critic.parameters(), lr=0.)], gamma=.5, lam=.95,
        critic_epochs=1, critic_minibatches=1, value_ema=.01, normalize_values=normalize_values)
    learner.value = lambda obs: ImaginedLearner.value.__wrapped__(learner, obs)
    fitted = []

    def loss(obs, targets):
        fitted.append(targets.detach().clone())
        return ImaginedLearner.critic_loss.__wrapped__(learner, obs, targets)

    learner.critic_loss = loss
    monkeypatch.setattr(module, "lambda_value_targets", lambda_value_targets.__wrapped__)
    monkeypatch.setattr(torch, "randperm", lambda size, device=None: torch.arange(size, device=device))
    obs = [torch.zeros(3, 1), torch.tensor([[100.], [-100.], [100.]])]
    reward = [torch.tensor([-48., 0., -20.])]
    learner.update_critic((obs, reward, [torch.zeros(3)]))
    # raw targets=[2,-50,30]，只在完整return上施加max=4；负值不裁剪。
    expected = torch.tensor([2., -50., 4.])
    assert learner.value_max == 4.
    torch.testing.assert_close(learner.critic_metrics["critic_target_mean"], expected.mean())
    torch.testing.assert_close(learner.critic_metrics["imagined_value_mean"], torch.stack(obs).mean())
    if normalize_values:
        torch.testing.assert_close(learner.value_mean, expected.mean())
        torch.testing.assert_close(learner.value_std, expected.std())
        expected = ((expected-learner.value_mean)/learner.value_std).clamp(-20,20)
    torch.testing.assert_close(fitted[0], expected)


def test_actor_caps_only_positive_bootstrap_and_keeps_reward_and_soft_survival(monkeypatch):
    actor = torch.nn.Linear(1, 1, bias=False)
    critic = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        actor.weight.fill_(1.)
        critic.weight.fill_(1.)
    critic.evaluate = lambda obs: critic(obs["critic_obs"])
    learner = ImaginedLearner(SimpleNamespace(actor=actor, task=SimpleNamespace(max_step_reward=1.)),
        critic, [torch.optim.Adam(actor.parameters(), lr=0.)], [], gamma=.5, lam=.95,
        critic_epochs=1, critic_minibatches=1, value_ema=.01, normalize_values=False)
    learner.value = lambda obs: ImaginedLearner.value.__wrapped__(learner, obs)
    monkeypatch.setattr(module, "imagined_objective", imagined_objective.__wrapped__)
    terminal = torch.tensor([[3.], [-4.]], requires_grad=True)
    done = torch.tensor([.25, 0.], requires_grad=True)
    trajectory = ([torch.zeros(2, 1), actor(terminal)], [torch.tensor([-5., -6.])], [done])
    with frozen_parameters(critic):
        loss, _ = learner.update_actor(trajectory)
    # Vmax=2；两个样本回报为-4.25和-8，负奖励与负bootstrap均保留。
    torch.testing.assert_close(loss, torch.tensor(6.125))
    torch.testing.assert_close(terminal.grad, torch.tensor([[0.], [-.25]]))
    torch.testing.assert_close(done.grad, torch.tensor([.5, -1.]))
    assert critic.weight.grad is None


def test_critic_fits_all_steps_after_failure_without_survival_weights(monkeypatch):
    critic = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        critic.weight.fill_(1.)
    critic.evaluate = lambda obs: critic(obs["critic_obs"])
    learner = ImaginedLearner(SimpleNamespace(task=SimpleNamespace(max_step_reward=100.)), critic,
        [], [torch.optim.Adam(critic.parameters(), lr=0.)], gamma=0., lam=.95,
        critic_epochs=2, critic_minibatches=2, value_ema=.01, normalize_values=False)
    learner.value = lambda obs: ImaginedLearner.value.__wrapped__(learner, obs)
    learner.critic_loss = lambda obs, target: ImaginedLearner.critic_loss.__wrapped__(learner, obs, target)
    monkeypatch.setattr(module, "lambda_value_targets", lambda_value_targets.__wrapped__)
    monkeypatch.setattr(torch, "randperm", lambda size, device=None: torch.arange(size, device=device))
    values = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    rewards = torch.tensor([[2., 4.], [-6., -8.]])
    done = torch.tensor([[1., 1.], [0., 0.]])
    learner.update_critic((values[...,None].unbind(), rewards.unbind(), done.unbind()))
    torch.testing.assert_close(learner.critic_metrics["critic_loss"], (values[:-1]-rewards).square().mean())
    torch.testing.assert_close(learner.critic_metrics["critic_target_mean"], rewards.mean())
    torch.testing.assert_close(learner.critic_metrics["imagined_reward_mean"], rewards.mean())
    assert learner.critic_optimizers[0].state[critic.weight]["step"] == 4


def test_unweighted_critic_loss_and_gradients_compile():
    critic = torch.nn.Linear(1, 1, dtype=torch.float64)
    critic.evaluate = lambda obs: critic(obs["critic_obs"])
    learner = ImaginedLearner(SimpleNamespace(task=SimpleNamespace(max_step_reward=100.)), critic,
        [], [], gamma=.99, lam=.95, critic_epochs=1, critic_minibatches=1,
        value_ema=.01, normalize_values=False)
    obs = torch.tensor([[2.], [-4.]], dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([3., -8.], dtype=torch.float64, requires_grad=True)
    loss = ImaginedLearner.critic_loss.__wrapped__(learner, obs, targets)
    inputs = (obs, targets, *critic.parameters())
    gradients = torch.autograd.grad(loss, inputs)
    compiled = torch.compile(ImaginedLearner.critic_loss.__wrapped__, fullgraph=True, backend="aot_eager")
    actual = compiled(learner, obs, targets)
    actual_gradients = torch.autograd.grad(actual, inputs)
    torch.testing.assert_close(actual, loss, rtol=0, atol=0)
    for expected, value in zip(gradients, actual_gradients):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
