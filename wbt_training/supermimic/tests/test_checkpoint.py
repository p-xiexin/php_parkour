import copy
import random
from types import SimpleNamespace as NS

import numpy as np
import torch

from wbt_training.supermimic.checkpoint import rng_state, restore_rng, teacher_checkpoint


def test_rng_roundtrip_restores_python_numpy_and_torch():
    state = rng_state()
    try:
        expected = (random.random(), np.random.random(), torch.rand(4))
        restore_rng(state)
        actual = (random.random(), np.random.random(), torch.rand(4))
        assert expected[:2] == actual[:2]
        torch.testing.assert_close(expected[2], actual[2])
    finally:
        restore_rng(state)


def test_compatible_critic_bakes_return_scale_without_mutating_training_model(tmp_path):
    actor = torch.nn.Linear(3, 2)
    critic = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ELU(), torch.nn.Linear(3, 1))
    learner = NS(actor=actor, critic=critic, values=NS(std=torch.tensor(2.5), mean=torch.tensor(3.)),
        actor_optimizer=torch.optim.Adam(actor.parameters()), critic_optimizer=torch.optim.Adam(critic.parameters()))
    config = NS(to_serializable_dict=lambda: {"test": "unchanged network structure"})
    observations = torch.randn(10, 4)
    original = critic(observations).detach()
    path = tmp_path / "teacher.pt"
    teacher_checkpoint(path, None, learner, config, 12, {})
    saved = torch.load(path, weights_only=True)
    exported = copy.deepcopy(critic)
    exported.load_state_dict(saved["critic_model_state_dict"])
    torch.testing.assert_close(exported(observations), original*2.5+3.)
    torch.testing.assert_close(critic(observations), original)
    assert saved["iter"] == 12 and not path.with_suffix(".pt.tmp").exists()
