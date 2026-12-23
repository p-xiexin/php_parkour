"""G1 actor and critic share one clean, anchor-relative observation."""

import torch
from wbt_training.config_values.terrain import wbt_terrain_actor_obs

from supermimic.g1.sampler import Reference
from supermimic.models.mimic.observation import Context, policy_observations


def test_reference_and_tracked_links_are_relative_to_the_current_anchor():
    # The torso faces world Y. The target and the first link are one meter ahead.
    state = torch.zeros(1, 71)
    state[:, 6] = 1.
    p_w = torch.tensor([3., 4., 1.]).expand(1, 14, 3).clone()
    p_w[:, 0, 1] += 1.
    quat = torch.tensor([0., 0., .5**.5, .5**.5]).expand(1, 14, 4)
    velocity = torch.zeros_like(p_w)
    bodies = (p_w, quat, velocity, velocity)
    q_ref, qd_ref = torch.ones(1, 29), torch.full((1, 29), 2.)
    ref = Reference(q_ref, qd_ref, p_w + torch.tensor([0., 1., 0.]), quat, velocity, velocity)
    context = Context(state[:, :3], torch.tensor([0]), torch.zeros(1, 33), p_w, torch.zeros(1, 29), ref)

    scan = torch.arange(289)[None] / 289
    names = tuple(sorted(wbt_terrain_actor_obs.terms))
    terms, obs_v = policy_observations(state, torch.zeros(1, 29), context, bodies, scan, 7, names)
    obs_pi = torch.cat(terms, -1)
    assert obs_pi.shape == (1, 449) and obs_v.shape == (1, 575)
    torch.testing.assert_close(obs_pi, obs_v[:, :449])
    torch.testing.assert_close(obs_pi[:, 93:382], scan)
    torch.testing.assert_close(obs_pi[:, -67:-9], torch.cat((q_ref, qd_ref), -1))
    torch.testing.assert_close(obs_pi[:, -9:], torch.tensor([[1., 0., 0., 1., 0., 0., 1., 0., 0.]]))
    torch.testing.assert_close(obs_v[:, 533:536], torch.tensor([[1., 0., 0.]]))
