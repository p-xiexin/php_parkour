"""Real-step boundaries, persistence and reporting without launching Isaac."""

import json
import random
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import trimesh
from holosoma.simulator.base_simulator.hooks import HookRegistry, Phase
from omegaconf import OmegaConf
from torch import nn

from supermimic.g1.env import real_steps
from supermimic.g1.reset import ResetSampler
from supermimic.g1.scene import prepare_scene
from supermimic.utils.checkpoint import Progress, load_checkpoint, save_checkpoint
from supermimic.utils.logging import metric_writer


def test_entry_point_leaves_warp_loading_to_isaacsim():
    # Other tests import the terrain kernels, so check startup in a fresh interpreter.
    subprocess.run([sys.executable, "-c", "import sys, supermimic.train; assert 'warp' not in sys.modules"],
                   check=True)


def test_scene_preserves_one_original_clip_per_terrain_variant(tmp_path):
    source = tmp_path / "source"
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
    ids, bounds = prepare_scene(host, tmp_path)
    assert ids.tolist() == [0, 0, 1, 1] and bounds.shape == (2, 2, 2)
    with np.load(tmp_path / "motion.npz") as motion:
        assert motion["motion_ends"].tolist() == [False, True, False, True]
        root = motion["body_pos_w"][:, 0]
        np.testing.assert_allclose(root, motion["joint_pos"][:, :3])
        np.testing.assert_allclose(root[1::2] - root[::2], np.tile(pos[1] - pos[0], (2, 1)))
    mesh = trimesh.load(tmp_path / "terrain.obj", process=False)
    centers = mesh.vertices.reshape(-1, 8, 3)[1:].mean(1)
    np.testing.assert_allclose(centers - root[::2], boxes[0, :, :3] - pos[0], atol=1e-6)


def test_frame_end_precedes_failure_timeout_motion_reset_and_push():
    n = 5
    root = torch.zeros(n, 13)
    root[:, 6] = 1
    sensor = SimpleNamespace(pos_w=root[:, :3].clone(), quat_w=-root[:, [6, 3, 4, 5]])
    sensor.pos_w[-1, 1] = 1
    sim = SimpleNamespace(
        hooks=HookRegistry(), robot_root_states=root, dof_pos=torch.zeros(n, 29), dof_vel=torch.zeros(n, 29),
        scene=SimpleNamespace(sensors={"height_scanner": SimpleNamespace(data=sensor)}),
    )
    term = SimpleNamespace(processed_actions=torch.zeros(n, 29))
    command = SimpleNamespace(
        time_steps=torch.arange(n), motion_end_reset=torch.arange(n) == 2,
        body_pos_relative_w=torch.ones(n, 14, 3), body_quat_relative_w=torch.ones(n, 14, 4),
    )
    env = SimpleNamespace(
        num_envs=n, simulator=sim, base_quat=root[:, 3:7], episode_length_buf=torch.arange(n),
        time_out_buf=torch.arange(n) == 1, need_to_refresh_envs=torch.arange(n) == 3,
        command_manager=SimpleNamespace(get_state=lambda name: command),
        action_manager=SimpleNamespace(action=torch.ones(n, 29), get_term=lambda name: term),
    )

    def step(inputs):
        env.action_manager.action.copy_(inputs["actions"])
        term.processed_actions.copy_(inputs["actions"] + 2)
        root[:, 7] += 1
        sim.hooks.emit(Phase.FRAME_END)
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
    assert transition["observation_valid"].tolist() == [True, True, True, True, False]
    assert (transition["state"][:, 7] == 0).all() and (transition["next_state"][:, 7] == 1).all()
    assert (transition["control"] == 5).all() and (transition["previous_action"] == 1).all()
    assert (transition["aligned_pos_w"] == 1).all()
    torch.testing.assert_close(transition["reference_frame"], torch.arange(n))


def test_reset_curriculum_separates_failures_timeouts_and_clip_ends():
    motion = SimpleNamespace(time_step_total=12, motion_ends=torch.arange(12) == 9)
    env = SimpleNamespace(
        device="cpu", num_envs=3, dt=.25,
        command_manager=SimpleNamespace(get_state=lambda name: SimpleNamespace(motion=motion)),
        reward_manager=SimpleNamespace(cfg=SimpleNamespace(terms={"tracking": SimpleNamespace(weight=4.)})),
    )
    cfg = SimpleNamespace(horizon=1, memory=256, steepness=25., explore=.5, keep=.1)
    sampler = ResetSampler(env, cfg, gamma=.5)
    sampler.value.copy_(torch.tensor([2., 4., 6., 8.]))
    step = {"reference_frame": torch.tensor([0, 3, 8]), "terminated": torch.tensor([True, False, False])}
    sampler.record(step, torch.ones(3), torch.tensor([False, True, False]))
    torch.testing.assert_close(sampler.value, torch.tensor([1., 3., 3.5, 8.]))
    saved = sampler.state_dict()
    restored = ResetSampler(env, cfg, gamma=.5)
    restored.load_state_dict(saved)
    restored.init_buffers()
    torch.testing.assert_close(restored.sampling_probabilities, sampler.sampling_probabilities)


def test_resume_restores_learning_state_and_keeps_last_on_failed_write(tmp_path, monkeypatch):
    cfg = OmegaConf.create({"output": str(tmp_path)})
    model = nn.Module()
    model.actor, model.critic = nn.Linear(2, 1), nn.Linear(2, 1)
    model.register_buffer("count", torch.tensor(17))
    opt = torch.optim.Adam(model.actor.parameters(), lr=.001)
    model.actor(torch.ones(2)).sum().backward()
    opt.step()
    algo = SimpleNamespace(model=model, optimizers={"actor": (opt,)})
    sampler = nn.Linear(2, 2)
    progress = Progress(iteration=8, num_samples=42, world_updates=17, policy_updates=2, collection_remainder=.5)
    save_checkpoint(cfg, algo, sampler, progress)
    sample = random.random(), np.random.rand(), torch.rand(3)
    model.count.zero_()
    opt.state.clear()
    with torch.no_grad():
        model.actor.weight.zero_()
    assert load_checkpoint(tmp_path / "last.pt", algo, sampler) == progress
    assert model.count == 17 and opt.state[model.actor.weight]["step"] == 1
    assert sample[:2] == (random.random(), np.random.rand())
    torch.testing.assert_close(sample[2], torch.rand(3))
    teacher = torch.load(tmp_path / "teacher.pt", weights_only=True)
    torch.testing.assert_close(teacher["policy"]["weight"], model.actor.weight)

    def fail_save(data, path):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(cfg, algo, sampler, progress)
    assert torch.load(tmp_path / "last.pt", weights_only=True)["progress"]["iteration"] == 8
    assert not (tmp_path / "last.pt.tmp").exists()


@pytest.mark.parametrize("online, logged_in, mode", [
    (False, True, "local"), (True, False, "local"), (True, True, "cloud"),
])
def test_swanlab_matches_jsonl_and_completed_iterations(tmp_path, monkeypatch, online, logged_in, mode):
    cfg = OmegaConf.create({
        "output": str(tmp_path), "run_name": "g1-mimic-1gpu", "train": {"iterations": 12},
        "log": {"online": online, "project": "php-supermimic"},
    })
    sdk = Mock()
    sdk.package.has_api_key.return_value = logged_in
    monkeypatch.delenv("SWANLAB_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "swanlab", sdk)
    run = sdk.init.return_value
    run.log.side_effect = [OSError("unavailable"), None]
    run.finish.side_effect = lambda: torch.rand(1)
    state = torch.get_rng_state()
    with metric_writer(cfg) as write:
        metrics = {"Loss/Dynamics": torch.tensor(2.), "Perf/iteration_time": 1.5, "Perf/total_fps": 8.}
        write(9, metrics)
        write(12, {**metrics, "Loss/Actor": torch.tensor(-1.)})

    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert sdk.init.call_args.kwargs["mode"] == mode
    assert [row["iteration"] for row in rows] == [9, 12]
    assert rows[0]["Loss/Dynamics"] == 2. and rows[1]["Loss/Actor"] == -1.
    assert [call.args[0] for call in run.log.call_args_list] == rows
    assert [call.kwargs["step"] for call in run.log.call_args_list] == [9, 12]
    run.finish.assert_called_once_with()
    assert torch.equal(state, torch.get_rng_state())
