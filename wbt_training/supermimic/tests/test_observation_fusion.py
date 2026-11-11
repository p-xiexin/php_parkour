from types import SimpleNamespace as NS

import torch

from wbt_training.supermimic.environment import PhpTaskTerms


def test_fused_observations_preserve_noise_clipping_and_gradients():
    calls = []
    x = torch.tensor([[.2, -.7, 1.4]], requires_grad=True)

    def feature(env):
        calls.append(1)
        return env

    actor_term = NS(func=feature, params={}, noise=.3, scale=[2., -3., .5], clip=(-1., 1.))
    critic_term = NS(func=feature, params={}, noise=0., scale=1., clip=None)
    adapter = PhpTaskTerms.__new__(PhpTaskTerms)
    adapter.source = NS(observation_manager=NS(cfg=NS(clip_observations=.8)))
    adapter.groups = {
        "actor_obs": NS(history_length=1, concatenate=True, enable_noise=True, terms={"feature": actor_term}),
        "critic_obs": NS(history_length=1, concatenate=True, enable_noise=False, terms={"feature": critic_term}),
    }
    clean = adapter.observations(x)
    torch.manual_seed(17)
    noisy = adapter.observations(x, noise=True)
    calls.clear()
    torch.manual_seed(17)
    fused = adapter.observations(x, include_noisy_actor=True)
    assert len(calls) == 2  # Each feature is evaluated once per group.
    for group in ("actor_obs", "critic_obs"):
        torch.testing.assert_close(fused[group], clean[group], rtol=0, atol=0)
    torch.testing.assert_close(fused["noisy_actor_obs"], noisy["actor_obs"], rtol=0, atol=0)
    old_grad = torch.autograd.grad(noisy["actor_obs"].sum(), x, retain_graph=True)[0]
    new_grad = torch.autograd.grad(fused["noisy_actor_obs"].sum(), x)[0]
    torch.testing.assert_close(new_grad, old_grad, rtol=0, atol=0)
