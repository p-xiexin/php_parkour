"""Shared PHP5 evaluation of the teacher and depth policy without IsaacSim."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from supermimic.evaluate import evaluate, evaluation_config, evaluation_weights, policies, score_trials, summarize


def test_evaluation_keeps_run_settings_after_a_package_move(visual_cfg, tmp_path):
    run = OmegaConf.to_container(visual_cfg)
    del run["task"], run["trainer"], run["evaluation"]
    run["model"]["actor"]["_target_"] = "retired_package.VisualActor"
    run["model"]["visual"]["depth_lag"] = [1, 2]
    OmegaConf.save(run, tmp_path / "config.yaml")
    restored = evaluation_config(tmp_path)
    assert restored.task._target_ == visual_cfg.task._target_ and restored.task.evaluation
    assert restored.model.actor._target_ == "supermimic.models.visual.networks.VisualActor"
    assert restored.model.visual.depth_lag == restored.evaluation.policy.sensors.depth_lag == [1, 2]
    assert OmegaConf.load(tmp_path / "config.yaml") == run


def test_depth_evaluation_reads_only_the_actor_from_the_last_four_snapshots(visual_cfg, tmp_path, monkeypatch):
    visual_cfg.train.iterations = 10001
    visual_cfg.model.actor = {"_target_": "torch.nn.Linear", "in_features": 1, "out_features": 1, "bias": False}
    OmegaConf.save(visual_cfg, tmp_path / "config.yaml")
    cfg = evaluation_config(tmp_path)
    for step in (0, 2500, 5000, 7500, 10000):
        folder = tmp_path / "snapshots" / str(step)
        folder.mkdir(parents=True)
        weights = {"actor.weight": torch.tensor([[float(step)]]), "critic.weight": torch.zeros(2, 3)}
        torch.save({"iteration": step, "model": weights}, folder / "model.pt")

    def read_depth(actor, state, sensor, context, history, *, direction):
        assert history is None and not actor.training
        return actor.weight.item(), "next", None

    vision = Mock()
    vision.act.side_effect = read_depth
    monkeypatch.setattr("supermimic.models.visual.model.VisualInputs", lambda *_: vision)
    command = SimpleNamespace(time_steps=torch.zeros(2, dtype=torch.long))
    env = SimpleNamespace(device="cpu", simulator=SimpleNamespace(scene=SimpleNamespace(env_origins=None)),
                          command_manager=SimpleNamespace(get_state=lambda _: command),
                          action_manager=SimpleNamespace(action=None), default_dof_pos=None)
    scene = SimpleNamespace(direction=None, boxes=[None])
    expected, paths = evaluation_weights(tmp_path, cfg.train)
    assert expected == [2500, 5000, 7500, 10000]
    assert [(i, act(None, None)) for i, act in policies(paths, cfg, env, scene)] == [(i, i) for i in expected]


def test_resume_uses_only_scheduled_snapshots_from_before_the_checkpoint(visual_cfg, tmp_path):
    parent, run = tmp_path / "parent", tmp_path / "resume"
    for folder, steps in ((parent, [10000, 12500, 15000, 17500, 20000]), (run, [20000, 22000])):
        for step in steps:
            path = folder / "snapshots" / str(step)
            path.mkdir(parents=True)
            (path / "model.pt").touch()
    OmegaConf.save(visual_cfg, parent / "config.yaml")
    train = OmegaConf.create({"resume": str(parent / "last.pt"), "resume_iteration": 18001,
                              "iterations": 20001, "snapshot_interval": 2500})
    expected, paths = evaluation_weights(run, train)
    assert expected == [12500, 15000, 17500, 20000]
    original = [parent / "snapshots" / str(step) / "model.pt" for step in expected]
    assert evaluation_weights(parent, train) == (expected, original)
    assert paths == [*original[:-1], run / "snapshots/20000/model.pt"]
    paths[1].unlink()
    assert evaluation_weights(run, train) == (expected, [paths[-1]])
    row = dict(clock=30, commander=32, trials=80, iteration=20000)
    scores = summarize([row], expected)
    assert scores["status"] == "preview" and scores["Eval/trials"] == 80
    assert not {"final", "final_v8", "final_v9", "final_over"}.intersection(scores)

    paths[-1].unlink()
    assert evaluation_weights(run, train) == (expected, [paths[2]])


def test_php5_score_excludes_flat_clips_and_averages_both_modes_and_variants():
    trials = score_trials(
        ["flat", "up", "down"], torch.tensor([0, 2, 1]), torch.tensor([0, 2, 1]),
        torch.tensor([False, False, True]), torch.tensor([True, False, True]), torch.tensor([0., .7, .1]),
        torch.zeros(3, dtype=torch.bool),
    )
    assert trials["success_rate"] == .5 and trials["clips_with_obstacles"] == 2
    assert trials["clips"][1]["crossed_all_on_feet"] and not trials["clips"][1]["completed"]
    row = dict(clock_v8=1, clock_v9=0, commander_v8=1, commander_v9=1, clock=1, commander=2, mean=1.5, trials=8)
    steps = [12500, 15000, 17500, 20000]
    scores = summarize([dict(row, iteration=i) for i in steps], steps)
    assert scores["status"] == "final" and scores["final_over"] == steps
    assert scores["final_v8"] == 1 and scores["final_v9"] == .5 and scores["final"] == 1.5
    assert scores["Eval/trials"] == 32 and scores["Eval/success_rate"] == 12 / 32


def test_score_requires_all_obstacles_and_final_height_and_tilt():
    scores = score_trials(
        ["flat", "crossed", "fell", "short"], torch.tensor([0, 2, 1, 1]), torch.tensor([0, 2, 1, 2]),
        torch.tensor([False, False, True, False]), torch.ones(4, dtype=torch.bool), torch.tensor([.1, 2., .2, .1]),
        torch.zeros(4, dtype=torch.bool),
    )
    assert scores["clips_with_obstacles"] == 3
    assert scores["crossed_all_on_feet"] == 1
    assert scores["success_rate"] == pytest.approx(1 / 3)
    assert scores["clips"][0]["completed"] and not scores["clips"][1]["completed"]


def test_teacher_uses_ema_and_reads_the_commanders_current_reference(g1_cfg, tmp_path):
    actor = instantiate(g1_cfg.model.actor)
    torch.save({"iteration": 32000, "policy": actor.state_dict()}, tmp_path / "teacher.pt")
    run = OmegaConf.to_container(g1_cfg)
    del run["evaluation"]
    run["model"]["actor"]["_target_"] = "retired_package.Actor"
    OmegaConf.save(run, tmp_path / "config.yaml")
    cfg = evaluation_config(tmp_path)
    assert cfg.task.wbt_actor and cfg.task.evaluation
    assert cfg.holosoma.preset == g1_cfg.holosoma.preset

    command = SimpleNamespace(time_steps=torch.zeros(2, dtype=torch.long))
    obs = torch.randn(2, 449)
    obs[:, 0] = 101.
    manager = SimpleNamespace(cfg=SimpleNamespace(clip_observations=100.))

    def compute_group(name, *, modify_history):
        assert name == "actor_obs" and not modify_history
        obs[:, -1] = command.time_steps
        return obs

    manager.compute_group = compute_group
    env = SimpleNamespace(device="cpu", observation_manager=manager,
                          command_manager=SimpleNamespace(get_state=lambda _: command))
    expected, paths = evaluation_weights(tmp_path, cfg.train)
    assert expected == [32000]
    (step, act), = policies(paths, cfg, env, None)
    assert step == 32000
    frames = torch.tensor([5, 13])
    command.time_steps.copy_(frames)
    action = act(None, None)
    torch.testing.assert_close(obs[:, -1], frames.float())
    torch.testing.assert_close(action, actor(obs.clamp(-100., 100.)))


@pytest.mark.parametrize("fault", [None, "pose", "action"])
def test_php5_tracks_both_modes_and_variants_on_the_same_pelvis_path(fault):
    # The two terrain variants have separate origins. Only body 1 is the pelvis.
    path = torch.zeros(12, 2, 3)
    path[:, 1, 0] = torch.arange(6).repeat(2)
    path[6:, 1, 1] = 10.
    quat = torch.zeros(12, 2, 4)
    quat[..., 3] = 1.
    motion = SimpleNamespace(motion_ends=torch.arange(12) % 6 == 5, _body_pos_w=path, _body_quat_w=quat)
    frames = torch.zeros(4, dtype=torch.long)
    root = torch.zeros(4, 13)
    command = SimpleNamespace(motion=motion, _root_body_index_in_motion=1, start_frames=frames.clone(),
                              set_reference=frames.copy_, evaluation=True, root_link_velocity=lambda: root[:, 7:10])
    boxes = torch.tensor([[[1., 0., .1, 1., 0., 0., 0., .5, .5, .2]]]).repeat(2, 1, 1)
    boxes[1, 0, 1] = 10.
    scene = SimpleNamespace(clip_names=["step"], boxes=boxes, direction=torch.eye(15)[[1] * 6])
    origins = torch.arange(4.)[:, None].expand(-1, 3)
    root[:, :3] = origins + path[[0, 6, 0, 6], 1]
    root[:, 6] = 1.
    sim = SimpleNamespace(scene=SimpleNamespace(env_origins=origins), robot_root_states=root,
                          dof_pos=torch.zeros(4, 29), dof_vel=torch.zeros(4, 29))
    env = SimpleNamespace(device="cpu", dt=.02, num_envs=4, simulator=sim, reset_envs_idx=Mock(),
                          command_manager=SimpleNamespace(get_state=lambda _: command),
                          observation_manager=SimpleNamespace(cfg=SimpleNamespace(groups={"actor_obs": Mock(terms={})})),
                          _refresh_envs_after_reset=Mock())
    # Pause once at the starting line. Commander waits while the clock advances.
    seen = []

    def advance(inputs):
        assert torch.isfinite(inputs["actions"]).all()
        if len(seen) > 1:
            root[:, 0] += 1
        if fault == "pose" and len(seen) == 5:
            root[0, 2] = float("nan")

    def act(state, direction):
        assert torch.isfinite(state).all()
        seen.append(frames.clone())
        assert direction.argmax(-1).tolist() == [1] * 4
        action = torch.zeros(4, 29)
        if fault == "action" and len(seen) == 6:
            action[0, 0] = float("inf")
        return action

    env.step = advance
    scores = evaluate(env, scene, act)
    assert seen[1].tolist() == [1, 7, 0, 6]
    assert seen[-1].tolist() == [5, 11, 5, 11]
    assert set(scores) == {"clock_v8", "clock_v9", "commander_v8", "commander_v9"}
    json.dumps(scores, allow_nan=False)
    assert all(score["success_rate"] == 1 for name, score in scores.items() if name != "clock_v8")
    trial = scores["clock_v8"]["clips"][0]
    assert trial["crossed"] == 1
    assert trial["invalid"] == trial["lost"] == (fault is not None)
    assert trial["crossed_all_on_feet"] == (fault is None)
    assert (trial["distance"] is None) == (fault is not None)
    assert not scores["clock_v8"]["clips"][0]["completed"]
    assert scores["commander_v9"]["clips"][0]["completed"]
