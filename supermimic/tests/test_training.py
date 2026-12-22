"""Real-step boundaries, persistence and reporting without launching Isaac."""

import json
import random
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import trimesh
from holosoma.simulator.base_simulator.hooks import HookRegistry, Phase
from holosoma.utils.average_meters import TensorAverageMeterDict
from omegaconf import OmegaConf
from torch import nn

from supermimic.g1.env import TaskStats, prioritize_failure, real_steps, refresh_after_motion_step
from supermimic.g1.reset import ReturnSampler
from supermimic.g1.scene import prepare_scene
from supermimic.trainer import Trainer
from supermimic.utils.checkpoint import Progress, load_checkpoint, save_checkpoint
from supermimic.utils.logging import _log_to_swanlab, metric_writer


def test_entry_point_leaves_warp_loading_to_isaacsim():
    # Other tests import the terrain kernels, so check startup in a fresh interpreter.
    subprocess.run([sys.executable, "-c", "import sys, supermimic.train; assert 'warp' not in sys.modules"],
                   check=True)


def test_scene_preserves_one_original_clip_per_terrain_variant(tmp_path):
    source = tmp_path / "motions-low-step"
    source.mkdir()
    pos = np.array([[0., 1., .8], [1., 1.5, .8]], dtype=np.float32)
    quat = np.tile([1., 0., 0., 0.], (2, 1))
    np.savez(
        source / "step_motion.npz", fps=50, joint_names=["joint"], body_names=["pelvis"],
        joint_pos=np.column_stack((pos, quat, [1., 2.])), joint_vel=np.zeros((2, 7)),
        body_pos_w=pos[:, None], body_quat_w=quat[:, None],
        body_lin_vel_w=np.zeros((2, 1, 3)), body_ang_vel_w=np.zeros((2, 1, 3)),
    )
    boxes = np.array([[[.5, y, .1, 1., 0., 0., 0., .2, .3, .2] for y in (1., 1.5)]])
    np.save(source / "step_terrain.npy", boxes)
    host = SimpleNamespace(registry=source.as_uri(), num_variants=2)
    ids, bounds, names = prepare_scene(host, tmp_path)
    assert names == ["low_step"]
    assert ids.tolist() == [0, 0, 1, 1] and bounds.shape == (2, 2, 2)
    with np.load(tmp_path / "motion.npz") as motion:
        assert motion["motion_ends"].tolist() == [False, True, False, True]
        root = motion["body_pos_w"][:, 0]
        np.testing.assert_allclose(root, motion["joint_pos"][:, :3])
        np.testing.assert_allclose(root[1::2] - root[::2], np.tile(pos[1] - pos[0], (2, 1)))
    mesh = trimesh.load(tmp_path / "terrain.obj", process=False)
    centers = mesh.vertices.reshape(-1, 8, 3)[1:].mean(1)
    np.testing.assert_allclose(centers - root[::2], boxes[0, :, :3] - pos[0], atol=1e-6)


def test_motion_step_refreshes_root_and_invalidates_only_teleported_scans():
    scanner = Mock()
    command = SimpleNamespace(motion_end_reset=torch.tensor([True, False, False]))
    root = torch.zeros(3, 13)
    root[:, 6] = 1.
    sim = SimpleNamespace(scene=SimpleNamespace(sensors={"height_scanner": scanner}), base_quat=root[:, 3:7])
    env = SimpleNamespace(simulator=sim, episode_length_buf=torch.tensor([17, 0, 23]),
                          command_manager=SimpleNamespace(get_state=lambda name: command),
                          base_quat=torch.zeros(3, 4))
    refresh_after_motion_step(env)
    torch.testing.assert_close(env.base_quat[:2], sim.base_quat[:2])
    assert not env.base_quat[2].any()
    assert scanner.reset.call_args.args[0].tolist() == [0, 1]
    command.motion_end_reset.zero_()
    env.episode_length_buf += 1
    refresh_after_motion_step(env)
    assert scanner.reset.call_count == 1


def test_frame_end_precedes_failure_timeout_motion_reset_and_push():
    n = 5
    root = torch.zeros(n, 13)
    root[:, 6] = 1
    sim = SimpleNamespace(
        hooks=HookRegistry(), robot_root_states=root, dof_pos=torch.zeros(n, 29), dof_vel=torch.zeros(n, 29),
    )
    term = SimpleNamespace(processed_actions=torch.zeros(n, 29))
    command = SimpleNamespace(
        time_steps=torch.arange(n), motion_end_reset=torch.arange(n) == 2, adaptive_timesteps_sampler=Mock(),
        body_pos_relative_w=torch.ones(n, 14, 3), body_quat_relative_w=torch.ones(n, 14, 4),
    )
    env = SimpleNamespace(
        num_envs=n, simulator=sim, base_quat=root[:, 3:7], episode_length_buf=torch.arange(n),
        time_out_buf=torch.arange(n) < 2, need_to_refresh_envs=torch.arange(n) == 3,
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)),
        command_manager=SimpleNamespace(get_state=lambda name: command),
        action_manager=SimpleNamespace(action=torch.ones(n, 29), get_term=lambda name: term),
    )

    def step(inputs):
        env.action_manager.action.copy_(inputs["actions"])
        term.processed_actions.copy_(inputs["actions"] + 2)
        root[:, 7] += 1
        sim.hooks.emit(Phase.FRAME_END)
        # Both hit the time limit, but the first also fails tracking on the same step.
        env.time_out_buf[:2] = True
        env.termination_manager.terminated[0] = True
        prioritize_failure(env, torch.arange(2))
        env.termination_manager.terminated.zero_()
        # Only the next actor should see these changes.
        root[:4, 7] = -10
        term.processed_actions[:3].zero_()
        command.body_pos_relative_w.zero_()
        command.time_steps.zero_()
        return {"actor_obs": root[:, 7:8].clone()}, torch.zeros(n), torch.arange(n) < 2, {}

    env.step = step
    with real_steps(env) as advance:
        obs, transition, *_ = advance(torch.full((n, 29), 3.))
        advance(torch.zeros(n, 29))
    assert obs[:, 0].tolist() == [-10., -10., -10., -10., 1.]
    assert transition["terminated"].tolist() == [True, False, False, False, False]
    assert transition["truncated"].tolist() == [False, True, True, True, False]
    frames, _, failures, wraps, timeouts = command.adaptive_timesteps_sampler.record.call_args_list[0].args
    torch.testing.assert_close(frames, torch.arange(n))
    torch.testing.assert_close(failures, torch.arange(n) == 0)
    torch.testing.assert_close(wraps, torch.arange(n) == 2)
    torch.testing.assert_close(timeouts, torch.arange(n) == 1)
    assert (transition["state"][:, 7] == 0).all() and (transition["next_state"][:, 7] == 1).all()
    assert (transition["control"] == 5).all() and (transition["previous_action"] == 1).all()
    assert (transition["aligned_pos_w"] == 1).all()
    torch.testing.assert_close(transition["reference_frame"], torch.arange(n))


def test_only_reward_and_length_follow_the_last_100_completed_episodes(monkeypatch):
    trainer = Trainer.__new__(Trainer)
    trainer.cfg = OmegaConf.create({
        "train": {"iterations": 5, "prefill_steps": 0, "utd": 1, "save_every": 5},
        "log": {"every": 1},
    })
    trainer.env = SimpleNamespace(num_envs=110, max_episode_length_s=10.)
    trainer.data = SimpleNamespace(device=torch.device("cpu"))
    trainer.model, trainer.actor_obs = Mock(actor=nn.Identity()), torch.zeros(110, 1)
    trainer.task_stats = TaskStats(["low_step"], torch.tensor([0]), trainer.env.max_episode_length_s)
    trainer.actor_ema = nn.Identity()
    trainer.replay, trainer.algo, trainer.reset_sampler = None, None, None
    trainer.progress, trainer.metrics = Progress(), TensorAverageMeterDict()
    trainer.learn = lambda: trainer.metrics.add({"Loss/Actor": torch.tensor(float(trainer.progress.iteration))})
    batches = iter([(1, 0), (1, 80), (81, 30), (111, 0), (111, 110)])

    def advance(action):
        torch.testing.assert_close(action, trainer.actor_obs)
        start, count = next(batches)
        ids = torch.arange(110)
        done = ids < count
        timeout = done & (ids % 2 == 0)
        step = {"episode_step": 2 * (ids + start), "terminated": done & ~timeout, "truncated": timeout,
                "state": action, "control": action, "reference_frame": torch.zeros_like(ids)}
        episode = {"rew_tracking": (ids[done] + start) / 10} if count else {}
        return action, step, done, {"episode": episode, "to_log": {}}

    monkeypatch.setattr("supermimic.trainer.real_steps", lambda env: nullcontext(advance))
    monkeypatch.setattr("supermimic.trainer.insert_transition", Mock())
    monkeypatch.setattr("supermimic.trainer.save_checkpoint", Mock())
    rows = {}
    trainer.train(rows.__setitem__)
    assert list(rows) == [1, 2, 3, 4, 5]
    assert "Train/mean_reward" not in rows[1] and "Train/mean_episode_length" not in rows[1]
    for i, mean in enumerate([40.5, 60.5, 60.5, 170.5], start=2):
        assert rows[i]["Train/mean_reward"] == pytest.approx(mean)
        assert rows[i]["Train/mean_episode_length"] == 2 * mean + 1
    assert [row["Episode/completed"] for row in rows.values()] == [0, 80, 30, 0, 110]
    assert [row["Loss/Actor"] for row in rows.values()] == [0, 1, 2, 3, 4]
    assert rows[3]["Env/rew_tracking"] == pytest.approx(9.55)
    assert rows[3]["Env/low_step_samples"] == 110 and rows[3]["Env/low_step_failures"] == 15
    assert rows[3]["Episode/termination_rate"] == rows[3]["Episode/timeout_rate"] == .5
    assert "Episode/termination_rate" not in rows[4]


def test_task_stats_count_actual_samples_and_starts_before_reset():
    stats = TaskStats(["low_step", "high_step"], torch.tensor([0, 1, 0, 1]), 10.)
    step = {"reference_frame": torch.tensor([1, 3, 2]), "terminated": torch.tensor([True, False, False])}
    stats.collect(step, step["terminated"], {}, prefill=True)
    stats.imagine({"reference_frame": torch.tensor([0, 2, 2])})
    assert stats.flush() == {
        "Episode/completed": 0,
        "Env/low_step_samples": 1, "Env/low_step_failures": 0, "Imagine/low_step_starts": 3,
        "Env/high_step_samples": 2, "Env/high_step_failures": 1, "Imagine/high_step_starts": 0,
    }
    assert not any(stats.flush().values())


def _return_sampler():
    # Three 10-frame bins per variant, with a clip boundary inside the second bin.
    ends = torch.zeros(29, dtype=torch.bool)
    ends[[14, 28]] = True
    motion = SimpleNamespace(time_step_total=8 * len(ends), motion_ends=ends.repeat(8))
    env = SimpleNamespace(device="cpu", dt=.02, num_envs=4,
                          command_manager=SimpleNamespace(get_state=lambda _: SimpleNamespace(motion=motion)))
    cfg = SimpleNamespace(horizon=2, bin_seconds=.2, memory=256, steepness=2., explore=.5, keep=.1)
    return ReturnSampler(env, cfg, gamma=.5, v_max=10., num_variants=8)


def test_reset_shares_returns_across_variants_and_samples_bins_before_terrain():
    sampler = _return_sampler()
    sampler.value.copy_(torch.tensor([2., 4., 6.]))
    flags = torch.zeros(4, dtype=torch.bool)
    sampler.record(torch.tensor([0, 29, 13, 19]), torch.ones(4), flags, torch.arange(4) == 2, torch.arange(4) == 3)
    torch.testing.assert_close(sampler.count, torch.zeros(3))
    sampler.record(torch.tensor([1, 30, 15, 20]), torch.tensor([2., 6., 5., 7.]), torch.arange(4) < 3, flags, flags)

    # Variants 0 and 1 share bin 0. Two visits per episode count once.
    # A clip wrap contributes 1 + .5 * mean(V), timeout 1 + .5 * V[2].
    torch.testing.assert_close(sampler.count, torch.tensor([2., 3., 1.]))
    expected = torch.tensor([3.5, 4., 10.])
    torch.testing.assert_close(sampler.value, expected)
    focus = torch.softmax(-2 * expected / 10, 0)
    probs = .5 / 3 + .4 * focus + .1 * focus.square() / focus.square().sum()
    torch.testing.assert_close(sampler.sampling_probabilities, probs)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        frames = sampler.sample_global_time_steps(100000)
    local, variant = frames % 29, frames // 29
    assert not ((local == 14) | (local == 28)).any()
    joint = (local * 3 // 29 * 8 + variant).bincount().reshape(3, 8) / len(frames)
    torch.testing.assert_close(joint, probs[:, None].expand(-1, 8) / 8, atol=.003, rtol=0)


def test_resume_rebuilds_reset_probabilities_without_counting_an_extra_window():
    sampler = _return_sampler()
    restored = _return_sampler()
    restored.load_state_dict(sampler.state_dict())
    torch.testing.assert_close(restored.sampling_probabilities, torch.full((3,), 1 / 3))

    flags = torch.zeros(4, dtype=torch.bool)
    for t in range(5):
        sampler.record(torch.tensor([0, 10, 20, 20]) + t % 2, torch.arange(4.) + t, flags, flags, flags)
    state = sampler.state_dict()
    assert set(state) == {"value", "count", "effort"}
    restored.load_state_dict(state)
    assert restored.cursor == 0
    torch.testing.assert_close(restored.effort, sampler.effort, rtol=0, atol=0)
    torch.testing.assert_close(restored.sampling_probabilities, sampler.sampling_probabilities)


def test_lr_and_ema_follow_only_completed_policy_updates(monkeypatch):
    trainer = Trainer.__new__(Trainer)
    trainer.task_stats = Mock()
    trainer.cfg = OmegaConf.create({"train": {
        "wm_only_iterations": 1, "world_updates_per_iteration": 2, "lr": .0002,
        "policy": {"lr_min": .00005, "lr_decay_steps": 2, "ema_decay": .995},
    }})
    trainer.actor_lr = torch.tensor(0.)
    trainer.model = SimpleNamespace(actor=nn.Linear(1, 1, bias=False))
    trainer.actor_ema = nn.Linear(1, 1, bias=False).requires_grad_(False)
    trainer.actor_ema.weight.fill_(1.)
    trainer.progress, trainer.metrics = Progress(), TensorAverageMeterDict()
    trainer.replay = trainer.data = None
    trainer.update_world = lambda _: {"Loss/World": torch.tensor(0.)}
    monkeypatch.setattr("supermimic.trainer.sample_windows", lambda *_: torch.zeros(2))
    starts = iter([None, 3., 5., 7.])
    monkeypatch.setattr("supermimic.trainer.sample_starts", lambda *_: next(starts))

    @torch.no_grad()
    def update_policy(value):
        trainer.model.actor.weight.fill_(value)
        return {"Loss/Actor": torch.tensor(0.)}

    trainer.update_policy = update_policy
    trainer.learn()  # World model warmup.
    trainer.progress.iteration = 1
    trainer.learn()  # No eligible starts.
    assert trainer.actor_ema.weight.item() == 1.
    assert trainer.actor_lr.item() == 0.
    trainer.learn()
    assert trainer.actor_lr.item() == pytest.approx(.0002)
    trainer.learn()
    assert trainer.actor_lr.item() == pytest.approx(.000125)
    assert trainer.progress.policy_updates == 2
    assert trainer.model.actor.weight.item() == 5.
    assert trainer.actor_ema.weight.item() == pytest.approx((.995 + .005 * 3.) * .995 + .005 * 5.)
    assert not trainer.actor_ema.weight.requires_grad
    trainer.progress = Progress(iteration=32000, policy_updates=31500)
    trainer.learn()
    assert trainer.actor_lr.item() == pytest.approx(.00005)


def test_resume_restores_learning_state_and_keeps_last_on_failed_write(tmp_path, monkeypatch):
    cfg = OmegaConf.create({
        "output": str(tmp_path), "holosoma": {"registry": "low, high", "num_variants": 8},
        "train": {"resume": None, "init_from": None, "reset_sampling": {"bin_seconds": .2}},
    })
    model = nn.Module()
    model.actor, model.critic = nn.Linear(2, 1), nn.Linear(2, 1)
    model.register_buffer("count", torch.tensor(17))
    lr = torch.tensor(.001)
    opt = torch.optim.Adam(model.actor.parameters(), lr=lr)
    model.actor(torch.ones(2)).sum().backward()
    opt.step()
    critic = torch.optim.Adam(model.critic.parameters(), lr=.001)
    algo = SimpleNamespace(model=model, optimizers={"actor": (opt,), "critic": (critic,)})
    progress = Progress(iteration=8, num_samples=42, world_updates=17, policy_updates=2, collection_remainder=.5)
    actor_ema = nn.Linear(2, 1).requires_grad_(False)
    actor_ema.weight.fill_(2.)
    live_weight = model.actor.weight.detach().clone()
    sampler = _return_sampler()
    sampler.value[1] = 3.
    save_checkpoint(cfg, algo, sampler, progress, actor_ema=actor_ema)
    sample = random.random(), np.random.rand(), torch.rand(3)
    model.count.zero_()
    opt.state.clear()
    critic.param_groups[0]["lr"] = .002
    lr.zero_()
    with torch.no_grad():
        model.actor.weight.zero_()
    actor_ema.weight.zero_()
    sampler = _return_sampler()
    cfg.train.resume = str(tmp_path / "last.pt")
    assert load_checkpoint(cfg, algo, sampler, actor_ema=actor_ema) == progress
    sampler.init_buffers()
    assert sampler.value[1] == 3.
    assert opt.param_groups[0]["lr"] is lr and lr.item() == pytest.approx(.001)
    assert critic.param_groups[0]["lr"] == .002
    torch.testing.assert_close(model.actor.weight, live_weight)
    torch.testing.assert_close(actor_ema.weight, torch.full_like(live_weight, 2.))
    assert model.count == 17 and opt.state[model.actor.weight]["step"] == 1
    assert sample[:2] == (random.random(), np.random.rand())
    torch.testing.assert_close(sample[2], torch.rand(3))
    teacher = torch.load(tmp_path / "teacher.pt", weights_only=True)
    torch.testing.assert_close(teacher["policy"], actor_ema.state_dict())

    sampler = _return_sampler()
    for key, value in (("holosoma.num_variants", 4), ("train.reset_sampling.bin_seconds", .25)):
        changed = OmegaConf.merge(cfg, OmegaConf.from_dotlist([f"{key}={value}"]))
        with pytest.raises(ValueError, match=key.split(".")[-1]):
            load_checkpoint(changed, algo, sampler, actor_ema=actor_ema)
    cfg.holosoma.registry = "high, low"
    with pytest.raises(ValueError, match="registry order"):
        load_checkpoint(cfg, algo, sampler, actor_ema=actor_ema)
    cfg.train.init_from, cfg.train.resume = cfg.train.resume, None
    assert load_checkpoint(cfg, algo, sampler, actor_ema=actor_ema) == Progress()
    assert sampler.value[1] == sampler.v_max
    torch.testing.assert_close(actor_ema.state_dict(), model.actor.state_dict())

    def fail_save(data, path):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(cfg, algo, sampler, progress, actor_ema=actor_ema)
    assert torch.load(tmp_path / "last.pt", weights_only=True)["progress"]["iteration"] == 8
    assert not (tmp_path / "last.pt.tmp").exists()


@pytest.mark.parametrize("online, mode", [(False, "local"), (True, "online")])
def test_swanlab_matches_jsonl_and_completed_iterations(tmp_path, monkeypatch, online, mode):
    cfg = OmegaConf.create({
        "output": str(tmp_path), "run_name": "g1-mimic-1gpu", "train": {"iterations": 12},
        "log": {"online": online, "project": "php-supermimic"},
    })
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"iteration": 3}\n')
    logger = Mock()
    logger.poll.return_value = None
    logger.wait.return_value = 0
    offset = path.stat().st_size
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=logger))
    sdk = Mock()
    sdk.init.return_value.log.side_effect = [OSError("unavailable"), None]
    monkeypatch.setitem(sys.modules, "swanlab", sdk)
    state = torch.get_rng_state()
    with metric_writer(cfg) as write:
        metrics = {"Loss/Dynamics": torch.tensor(2.), "Perf/iteration_time": 1.5, "Perf/total_fps": 8.}
        write(9, metrics)
        write(12, {**metrics, "Loss/Actor": torch.tensor(-1.)})

    assert torch.equal(state, torch.get_rng_state())
    # A slow worker can start after the parent has already closed its pipe.
    with path.open("rb") as closed_parent:
        closed_parent.seek(0, 2)
        monkeypatch.setattr(sys, "stdin", closed_parent)
        _log_to_swanlab(tmp_path, offset)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["iteration"] for row in rows] == [3, 9, 12]
    assert rows[1]["Loss/Dynamics"] == 2. and rows[2]["Loss/Actor"] == -1.
    assert sdk.init.call_args.kwargs["mode"] == mode
    run = sdk.init.return_value
    assert [call.args[0] for call in run.log.call_args_list] == rows[1:]
    assert [call.kwargs["step"] for call in run.log.call_args_list] == [9, 12]
    run.finish.assert_called_once_with()


def test_stalled_swanlab_does_not_block_local_records(tmp_path, monkeypatch):
    cfg = OmegaConf.create({"output": str(tmp_path), "train": {"iterations": 2}})
    logger = Mock()
    logger.poll.return_value = None
    logger.stdin.write.side_effect = AssertionError("Training must not stream metrics to the SDK")
    logger.wait.side_effect = [subprocess.TimeoutExpired("swanlab", 1), 0]
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=logger))
    with metric_writer(cfg) as write:
        for i in (1, 2):
            write(i, {"Perf/iteration_time": .5, "Perf/total_fps": 1.})
    logger.kill.assert_called_once_with()
    rows = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(row)["iteration"] for row in rows] == [1, 2]
