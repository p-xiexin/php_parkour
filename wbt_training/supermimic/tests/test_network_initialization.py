"""Real PHP network construction preserves the removed PPO setup's RNG order."""

import copy
import dataclasses
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


def test_direct_networks_match_ppo_initialization_and_warmup(tmp_path):
    # PHP's algorithm imports are intentionally optional for pure tensor tests.
    from holosoma.agents.modules.module_utils import setup_ppo_actor_module, setup_ppo_critic_module
    from holosoma.agents.ppo.ppo import PPO
    from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale

    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/teachers.yaml")
    php = g1_wbt_terrain_ref_noscale.algo.config
    assert not php.empirical_normalization and not php.use_symmetry
    assert cfg.model.init_noise_std == php.init_noise_std == 1.0
    for name in ("actor", "critic"):
        assert dataclasses.asdict(instantiate(cfg.model[name])) == dataclasses.asdict(
            getattr(php.module_dict, name)
        )

    dims = {"actor_obs": 7, "critic_obs": 11}
    history = {"actor_obs": 1, "critic_obs": 1}

    class Environment:
        def __init__(self):
            self.num_envs = 2
            self.device = "cpu"
            self.robot_config = SimpleNamespace(actions_dim=29)
            self.observation_manager = SimpleNamespace(
                get_obs_dims=lambda: dims,
                cfg=SimpleNamespace(groups={name: SimpleNamespace(history_length=n) for name, n in history.items()}),
            )
            self.events = []

        def reset_all(self):
            self.events.append(("reset", random.random(), float(np.random.rand()), torch.rand(3)))
            self.obs_buf_dict = {name: torch.randn(self.num_envs, width) for name, width in dims.items()}
            return self.obs_buf_dict

        def step(self, actions):
            self.events.append(("step", actions["actions"].detach().clone()))
            self.obs_buf_dict = {name: torch.randn(self.num_envs, width) for name, width in dims.items()}
            return self.obs_buf_dict, None, None, None

    def construct(legacy):
        random.seed(913)
        np.random.seed(913)
        torch.manual_seed(913)
        env = Environment()
        if legacy:
            networks = PPO(env, copy.deepcopy(php), log_dir=str(tmp_path / "ppo"), device="cpu")
            try:
                networks.setup()
                actor, critic = networks.actor, networks.critic
            finally:
                networks.writer.close()
        else:
            obs_dims = env.observation_manager.get_obs_dims()
            histories = {name: group.history_length for name, group in env.observation_manager.cfg.groups.items()}
            env.reset_all()
            actor = setup_ppo_actor_module(
                obs_dim_dict=obs_dims,
                module_config=instantiate(cfg.model.actor),
                num_actions=env.robot_config.actions_dim,
                init_noise_std=cfg.model.init_noise_std,
                device=env.device,
                history_length=histories,
            )
            critic = setup_ppo_critic_module(
                obs_dim_dict=obs_dims,
                module_config=instantiate(cfg.model.critic),
                device=env.device,
                history_length=histories,
            )
        with torch.no_grad():
            head = [module for module in actor.modules() if isinstance(module, torch.nn.Linear)][-1]
            head.weight.mul_(0.01)
            head.bias.zero_()
            for _ in range(4):
                env.step({"actions": actor.act_inference({"actor_obs": env.obs_buf_dict["actor_obs"]})})
            actor.std.fill_(cfg.exploration_std)
        actor.std.requires_grad_(False)
        return actor, critic, env.events, random.getstate(), np.random.get_state(), torch.get_rng_state()

    before, after = construct(True), construct(False)
    for old_module, new_module in zip(before[:2], after[:2]):
        assert old_module.state_dict().keys() == new_module.state_dict().keys()
        for name, old_value in old_module.state_dict().items():
            torch.testing.assert_close(old_value, new_module.state_dict()[name], rtol=0, atol=0)
    assert len(before[2]) == len(after[2]) == 5
    assert before[2][0][:3] == after[2][0][:3]
    torch.testing.assert_close(before[2][0][3], after[2][0][3], rtol=0, atol=0)
    for old_event, new_event in zip(before[2][1:], after[2][1:]):
        assert old_event[0] == new_event[0] == "step"
        torch.testing.assert_close(old_event[1], new_event[1], rtol=0, atol=0)
    assert before[3] == after[3]
    assert before[4][0] == after[4][0] and before[4][2:] == after[4][2:]
    np.testing.assert_array_equal(before[4][1], after[4][1])
    assert torch.equal(before[5], after[5])
