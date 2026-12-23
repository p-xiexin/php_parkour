"""Visual collection and learner clock without launching Isaac."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from holosoma.utils.average_meters import TensorAverageMeterDict
from omegaconf import OmegaConf
from torch import nn

from supermimic.models.visual.observation import SensorHistory
from supermimic.trainers.visual import VisualMimicTrainer, update_groups
from supermimic.utils.checkpoint import Progress
from thirdparty.supermimic import SuperMimic


def test_visual_entry_point_leaves_warp_loading_to_isaacsim():
    subprocess.run([sys.executable, "-c", """
import sys, supermimic.train, supermimic.evaluate
import supermimic.g1.php5
assert 'warp' not in sys.modules
import supermimic.trainers.visual
assert 'supermimic.trainers.mimic' not in sys.modules
"""], check=True)


def test_visual_collection_carries_history_and_restarts_only_at_sensor_boundaries(monkeypatch):
    trainer = VisualMimicTrainer.__new__(VisualMimicTrainer)
    state, previous = torch.zeros(2, 71), torch.zeros(2, 29)
    trainer.cfg = OmegaConf.create({"train": {"policy": {"noise": .1}}})
    trainer.env = SimpleNamespace(num_envs=2, action_manager=SimpleNamespace(action=previous), default_dof_pos=previous)
    trainer.command = SimpleNamespace(time_steps=torch.tensor([5, 10]))
    trainer.data, trainer.history = Mock(), None
    trainer.model = SimpleNamespace(actor=nn.Identity(), vision=Mock(), update_stats=Mock())
    trainer.progress, trainer.replay, trainer.task_stats = Progress(), Mock(), Mock()
    history = SensorHistory(torch.zeros(2, 9, 93), torch.zeros(1, 4, 71), torch.zeros(1, 7))
    action = torch.ones_like(previous)
    sensor = torch.randn(2, 93)
    trainer.model.vision.proprioception.return_value = sensor
    trainer.model.vision.act.return_value = action, history, None
    # A clip wrap and a push both cut physics, but only the wrap resets sensor history.
    step = {"history_end": torch.tensor([True, False]), "physics_end": torch.tensor([True, True]),
            "state": state, "control": action}
    advance = Mock(return_value=(step, torch.tensor([False, False]), {}))
    monkeypatch.setattr("supermimic.trainers.visual.physical_state", lambda _: state)
    monkeypatch.setattr("supermimic.trainers.visual.step_env", advance)
    append = Mock()
    monkeypatch.setattr("supermimic.trainers.visual.append_frame", append)

    with torch.random.fork_rng(devices=[]):
        explored = action + .1 * torch.randn_like(action)
    trainer.collect()
    assert trainer.progress.num_samples == 2
    append.assert_called_once_with(trainer.replay, trainer.data, step)
    assert step["actor_obs"] is sensor
    trainer.data.real_context.assert_called_once_with(trainer.command.time_steps)
    trainer.model.vision.act.assert_called_once_with(
        trainer.model.actor, state, sensor, trainer.data.real_context.return_value, None, collect=True,
    )
    torch.testing.assert_close(advance.call_args.args[1:], (explored, state))
    torch.testing.assert_close(trainer.history, history._replace(restart=step["history_end"]))
    carried = trainer.history
    trainer.collect()
    assert trainer.model.vision.act.call_args.args[-1] is carried


def test_visual_uses_the_php5_real_step_clock_and_fixed_ratio(visual_cfg):
    train = visual_cfg.train
    assert (train.iterations, train.snapshot_interval) == (20001, 2500)
    assert train.policy.noise == .1 and train.lr == .0002
    assert "ema_decay" not in train.policy and "wm_only_iterations" not in train
    assert "lr_min" not in train.policy and "action_delay_prob" not in train.policy
    # The first scheduled groups are discarded while fewer than eight frames exist.
    settings = OmegaConf.to_object(train)
    settings = SimpleNamespace(replay_ratio=settings["replay_ratio"], world_model=SimpleNamespace(**settings["world_model"]))
    groups = [update_groups(t, 4096, settings) for t in range(train.iterations)]
    assert [i for i, n in enumerate(groups[:14]) if n] == [0, 3, 5, 8, 10, 13]
    assert sum(groups[7:]) == 7998
    assert update_groups(1, 20480, settings) == 2


@pytest.mark.parametrize("ratio, expected", [(16., 32), (.5, 1)])
def test_visual_fractional_replay_ratio_returns_integer_update_counts(visual_cfg, ratio, expected):
    train = visual_cfg.train
    train.replay_ratio = ratio
    # At 4096 environments a group replays 40 real steps' worth of frames.
    groups = [update_groups(t, 4096, train) for t in range(1, 81)]
    assert all(isinstance(n, int) for n in groups)
    assert sum(groups) == expected


def test_visual_group_runs_sequential_world_updates_before_each_policy_update(monkeypatch):
    trainer = VisualMimicTrainer.__new__(VisualMimicTrainer)
    trainer.cfg = OmegaConf.create({"train": {
        "world_model": {"horizon": 8, "batch_size": 1, "num_batches": 2}, "replay_ratio": 8,
    }})
    trainer.progress, trainer.env = Progress(iteration=1), SimpleNamespace(num_envs=4)
    trainer.replay, trainer.data = SimpleNamespace(step=7), Mock()
    trainer.task_stats, trainer.metrics = Mock(), TensorAverageMeterDict()
    order = []
    windows = Mock(return_value=torch.tensor([1., 3.]))
    starts = Mock(side_effect=["first", "second"])
    monkeypatch.setattr("supermimic.trainers.visual.sampler.sample_windows", windows)
    monkeypatch.setattr("supermimic.trainers.visual.sampler.sample_starts", starts)
    monkeypatch.setattr("supermimic.trainers.base.world_model_batch", lambda window, data: window)

    def update_world(value):
        order.append(value.item())
        return {"Loss/World": value}

    def update_policy(start):
        order.append(start)
        return {"Loss/Actor": torch.tensor(1.)}

    trainer.algo = SimpleNamespace(update_world_model=update_world)
    trainer.update_policy = update_policy
    trainer.learn()
    windows.assert_not_called()
    trainer.replay.step = 8
    trainer.learn()
    assert order == [1., 3., "first", 1., 3., "second"]
    assert (trainer.progress.world_updates, trainer.progress.policy_updates) == (4, 2)
    assert trainer.metrics.mean_and_clear()["Loss/World"] == pytest.approx(2.)


@pytest.mark.parametrize("step, iterations", [(0, 1), (2500, 2)])
def test_visual_snapshot_records_current_step_and_checkpoint_resumes_next(visual_cfg, tmp_path, step, iterations):
    visual_cfg.run_name, visual_cfg.output = "test", str(tmp_path)
    visual_cfg.train.iterations = step + iterations
    trainer = VisualMimicTrainer.__new__(VisualMimicTrainer)
    trainer.cfg, trainer.progress = visual_cfg, Progress(iteration=step, num_samples=step * 4)
    trainer.device = torch.device("cpu")
    trainer.metrics, trainer.task_stats = TensorAverageMeterDict(), Mock()
    trainer.task_stats.flush.return_value = {}
    trainer.model = nn.Linear(2, 1)
    trainer.algo = SimpleNamespace(model=trainer.model, optimizers={})
    trainer.reset_sampler = Mock()
    trainer.reset_sampler.state_dict.return_value = {}

    def collect():
        trainer.progress.num_samples += 4

    trainer.collect, trainer.learn = collect, Mock()
    rows = {}
    trainer.train(rows.__setitem__)
    assert list(rows) == list(range(step, step + iterations))
    assert rows[step]["Perf/total_fps"] * rows[step]["Perf/iteration_time"] == pytest.approx(4.)
    snapshot = torch.load(tmp_path / f"snapshots/{step}/model.pt", weights_only=True)
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=True)
    assert snapshot["iteration"] == step and checkpoint["progress"]["iteration"] == step + iterations
    assert not (tmp_path / f"snapshots/{step + 1}").exists()
    assert "actor_ema" not in checkpoint and not (tmp_path / "teacher.pt").exists()
    torch.testing.assert_close(snapshot["model"], checkpoint["model"])


def test_visual_uses_one_permutation_for_all_five_critic_epochs(monkeypatch):
    critic = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(critic.parameters(), lr=1e-4)
    algo = SuperMimic(SimpleNamespace(evaluate=critic), None, {"critic": optimizer}, horizon=2,
                      critic_mini_batches=4, critic_epochs=5, reshuffle_critic=False)
    shuffled = Mock(wraps=torch.randperm)
    monkeypatch.setattr(torch, "randperm", shuffled)
    args = (torch.randn(2, 8, 2), torch.randn(2, 8))
    before = critic.weight.detach().clone()
    terms = algo._update_critic(*args)
    assert shuffled.call_count == 1 and not torch.equal(critic.weight, before)
    assert torch.isfinite(terms["Loss/Critic"])
    algo.reshuffle_critic = True
    algo._update_critic(*args)
    assert shuffled.call_count == 6
