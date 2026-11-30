from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from wbt_training.config_values.experiment import g1_wbt_terrain_ref_noscale, g1_wbt_terrain_warp_distill_finetune
from wbt_training.utils.registry import RegistryResolver

from supermimic_refactor import distill
from supermimic_refactor.policy import ACTION_DIM, HISTORY_LENGTH, PROPRIO_DIM, REFERENCE_DIM, Policy


@pytest.fixture
def teacher_checkpoint(tmp_path):
    teacher = Policy().eval()
    path = tmp_path / "teacher.pt"
    torch.save({
        "format": "supermimic-teacher-v1", "policy": teacher.state_dict(), "iteration": 17,
        "config": {"holosoma": {"preset": "g1_wbt_terrain_ref_noscale", "registry": "first, second", "num_variants": 7},
                   "train": {"seed": 41}},
    }, path)
    return teacher, path


@pytest.mark.parametrize("command_width", [15, 3, None])
def test_distill_uses_php_preset_on_the_teachers_layout(teacher_checkpoint, tmp_path, monkeypatch, command_width):
    _, path = teacher_checkpoint
    config_path = Path(distill.__file__).with_name("configs") / "distill.yaml"
    cfg = OmegaConf.load(config_path)
    cfg.teacher, cfg.output = str(path), str(tmp_path)
    cfg.holosoma.num_envs = 8
    cfg.train.iterations = 2
    cfg.train.dagger_end_epoch = 2

    monkeypatch.setattr(RegistryResolver, "resolve", lambda self, registry: [
        SimpleNamespace(directory=entry.strip()) for entry in registry.split(",")
    ])
    motion = {"motion_idxs": np.array([0, 0, 1, 1]), "motion_ends": np.array([False, True, False, True])}
    if command_width is not None:
        motion["vel_cmd"] = np.zeros((4, command_width))
    layout = (motion, object(), torch.arange(4), torch.arange(4), torch.arange(4))

    def build_scene(sources, variants):
        assert sources == ["first", "second"] and variants == 7
        return layout

    def prepare(experiment, *, num_variants, scene):
        assert num_variants == 7 and scene is layout
        np.testing.assert_array_equal(motion["motion_idxs"], [0, 0, 0, 0])
        np.testing.assert_array_equal(motion["motion_ends"], [False, True, False, True])
        return experiment

    monkeypatch.setattr(distill, "build_reference_scene", build_scene)
    monkeypatch.setattr(distill, "prepare_reference_box_terrain", prepare)
    if command_width != 15:
        with pytest.raises(ValueError, match="requires a 15-D vel_cmd"):
            distill.build_experiment(cfg)
        return
    experiment = distill.build_experiment(cfg)

    php = g1_wbt_terrain_warp_distill_finetune
    assert experiment.training.num_envs == 8
    assert experiment.training.teacher_checkpoint == str(path)
    assert experiment.training.registry_name == "first, second"
    assert experiment.training.seed == 41
    assert experiment.training.preprocess_hook is None
    assert experiment.action == g1_wbt_terrain_ref_noscale.action
    assert experiment.robot == g1_wbt_terrain_ref_noscale.robot
    assert experiment.reward == php.reward
    assert experiment.algo.config.module == php.algo.config.module
    assert experiment.algo.config.dagger_end_epoch == 2
    assert experiment.algo.config.num_learning_iterations == 2
    assert experiment.command == php.command
    assert experiment.observation.groups["actor_obs"] == php.observation.groups["actor_obs"]
    depth = experiment.observation.groups["depth_camera"]
    depth_cam = depth.terms["depth_cam"]
    php_depth = php.observation.groups["depth_camera"]
    assert depth_cam.func == "supermimic_refactor.distill:MimicDepthObservation"
    assert replace(depth, terms={"depth_cam": replace(depth_cam, func=php_depth.terms["depth_cam"].func)}) == php_depth
    assert list(experiment.observation.groups["teacher_obs"].terms) == ["mimic_teacher"]


def test_teacher_history_resets_per_environment_and_never_on_preview(monkeypatch):
    count = 2
    q = torch.zeros(count, 29)
    p = torch.zeros(count, 3)
    quat = torch.tensor([[0., 0., 0., 1.]]).expand(count, -1)
    motion = SimpleNamespace(
        motion_end_reset=torch.zeros(count, dtype=torch.bool), joint_pos=q, joint_vel=q,
        ref_pos_w=p, ref_quat_w=quat, robot_ref_pos_w=p.clone(), robot_ref_quat_w=quat,
        body_pos_relative_w=torch.zeros(count, 14, 3), robot_body_pos_w=torch.zeros(count, 14, 3),
    )
    env = SimpleNamespace(
        num_envs=count, device="cpu", command_manager=SimpleNamespace(get_state=lambda _: motion),
        observation_manager=SimpleNamespace(cfg=SimpleNamespace(clip_observations=100.)),
    )
    value = 1.
    for i, (name, width) in enumerate((
        ("actions", 29), ("base_ang_vel", 3), ("dof_pos", 29), ("dof_vel", 29),
        ("robot_anchor_projected_gravity", 3),
    )):
        monkeypatch.setattr(distill.proprio, name, lambda _, n=width, i=i: torch.full((count, n), value + i))
    monkeypatch.setattr(
        "holosoma.managers.termination.terms.wbt.gravity_vector",
        lambda _: torch.tensor([[0., 0., -1.]]).expand(count, -1),
    )
    obs = distill.MimicTeacherObservation(None, env)
    first = obs(env)
    torch.testing.assert_close(obs.history[:, :, 0], torch.full((count, HISTORY_LENGTH), 1.))
    assert first.shape == (count, HISTORY_LENGTH * PROPRIO_DIM + REFERENCE_DIM + 1)
    assert first[:, -1].bool().all()

    value = 2.
    obs(env, modify_history=False)
    torch.testing.assert_close(obs.history[:, :, 0], torch.full((count, HISTORY_LENGTH), 1.))
    obs(env)
    assert (obs.history[:, -1, 0] == 2).all()

    value = 3.
    motion.motion_end_reset[0] = True
    motion.robot_ref_pos_w[1, 0] = 1.0
    result = obs(env)
    assert (obs.history[0, :, 0] == 3).all()
    assert obs.history[1, -2:, 0].tolist() == [2., 3.]
    assert result[:, -1].tolist() == [1., 0.]

    value = 4.
    motion.motion_end_reset.zero_()
    obs.reset(torch.tensor([1]))
    obs(env)
    assert obs.history[0, -2:, 0].tolist() == [3., 4.]
    assert (obs.history[1, :, 0] == 4).all()


def test_frozen_teacher_matches_mimic_and_is_excluded_from_php_optimizer(teacher_checkpoint):
    teacher, path = teacher_checkpoint
    learner = object.__new__(distill.MimicDistillationPPO)
    learner.config = g1_wbt_terrain_warp_distill_finetune.algo.config
    learner.num_teachers, learner.num_act, learner.device = 1, ACTION_DIM, "cpu"
    learner.actor_obs_dim, learner.critic_obs_dim = PROPRIO_DIM + 15, 20
    learner.teacher_obs_dim = HISTORY_LENGTH * PROPRIO_DIM + REFERENCE_DIM + 1
    learner.distill_loss_fn = torch.nn.functional.mse_loss
    learner._build_policy()
    learner._build_optimizer()
    learner.load_teacher(str(path))

    history = torch.randn(2, HISTORY_LENGTH, PROPRIO_DIM)
    goal = torch.randn(2, REFERENCE_DIM)
    valid = torch.tensor([[1.], [0.]])
    labels = learner.policy.teacher_act(torch.cat((history.flatten(1), goal, valid), -1))
    torch.testing.assert_close(labels[0], teacher(history, goal)[0], atol=0., rtol=0.)
    torch.testing.assert_close(labels[1], torch.zeros(ACTION_DIM), atol=0., rtol=0.)
    assert not labels.requires_grad
    assert learner._dagger_loss_per_sample(torch.ones_like(labels), labels)[1] == 0.
    assert not set(learner.policy.teachers.parameters()).intersection(
        parameter for group in learner.optimizer.param_groups for parameter in group["params"]
    )


def test_depth_resets_latency_for_forward_clip_switch_and_real_reset(monkeypatch):
    # Keep the Warp camera backend out of test collection.
    from holosoma.managers.observation.terms.depth import WarpDepthImageObsTerm

    monkeypatch.setattr(WarpDepthImageObsTerm, "_init_camera", lambda *_: None)
    env = SimpleNamespace(device="cpu", num_envs=3)
    cfg = SimpleNamespace(params={"command_name": "test_motion", "latency_frame": 4, "buffer_len": 6, "resize": (1, 1)})
    camera = distill.MimicDepthObservation(cfg, env)
    native = camera.depth
    motion = SimpleNamespace(time_steps=torch.full((3,), 20), motion_end_reset=torch.zeros(3, dtype=torch.bool))

    def get_state(name):
        assert name == "test_motion"
        return motion

    env.command_manager = SimpleNamespace(get_state=get_state)
    old = torch.tensor([10., 20., 30.])[:, None, None]
    current = old
    native.depth_buffer.copy_(old[:, None].expand_as(native.depth_buffer))
    native._get_depth_images = lambda _: current
    native._process_depth_images = lambda frames, **_: frames
    torch.testing.assert_close(camera(env), old)

    current = torch.tensor([100., 200., 300.])[:, None, None]
    motion.time_steps.copy_(torch.tensor([200, 201, 21]))
    motion.motion_end_reset[0] = True
    camera.reset(torch.tensor([1]))
    torch.testing.assert_close(camera(env, modify_history=False), old)
    assert native.reset_episodes.tolist() == [False, True, False]
    depth = camera(env)
    torch.testing.assert_close(depth.flatten(), torch.tensor([100., 200., 30.]))
    assert not native.reset_episodes.any()
    torch.testing.assert_close(native.depth_buffer[:2], current[:2, None].expand_as(native.depth_buffer[:2]))


def test_distill_gae_cuts_clip_reset_and_keeps_native_timeout_bootstrap():
    count = 3
    motion = SimpleNamespace(motion_end_reset=torch.zeros(count, dtype=torch.bool))
    action = torch.zeros(count, 1)

    def observations(value):
        return {"actor_obs": action, "teacher_obs": action, "critic_obs": torch.full((count, 1), value),
                "depth_camera": {"depth_cam": action.unsqueeze(-1)}}

    done = torch.tensor([False, True, False])
    first_info = {"time_outs": done, "final_observations": {"critic_obs": torch.tensor([[0.], [8.], [0.]])}}
    transition = iter((
        (observations(11.), torch.tensor([1., 2., 3.]), done, first_info, torch.tensor([True, True, False])),
        (observations(100.), torch.tensor([4., 5., 6.]), torch.zeros_like(done), {}, torch.zeros_like(done)),
    ))

    def step(_):
        obs, rewards, dones, info, clip_end = next(transition)
        motion.motion_end_reset.copy_(clip_end)
        return obs, rewards, dones, info

    learner = object.__new__(distill.MimicDistillationPPO)
    learner.env = SimpleNamespace(num_envs=count, command_manager=SimpleNamespace(get_state=lambda _: motion), step=step)
    learner.config = SimpleNamespace(num_steps_per_env=2, gamma=.5, lam=.5)
    learner.device, learner.is_multi_gpu, learner._warmup_active = "cpu", False, False
    learner.num_act = learner.actor_obs_dim = learner.teacher_obs_dim = learner.critic_obs_dim = 1
    learner.depth_shape = (1, 1)
    logged, policy_resets = [], []
    learner.log_dir = "enabled"
    learner.logging_helper = SimpleNamespace(update_episode_stats=lambda _, dones, __: logged.append(dones.clone()))
    learner.policy = SimpleNamespace(
        act=lambda _: action, teacher_act=lambda _: action, evaluate=lambda obs: obs["critic_obs"],
        get_actions_log_prob=lambda _: action[:, 0], action_mean=action, action_std=action,
        reset=lambda dones: policy_resets.append(dones.clone()),
    )
    learner._build_storage()
    learner._rollout_step(observations(0.))

    assert learner.storage["dones"][:, :, 0].tolist() == [[True, True, False], [False, False, False]]
    assert learner.storage["rewards"][0, :, 0].tolist() == [1., 6., 3.]
    torch.testing.assert_close(learner.storage["returns"][:, :, 0], torch.tensor([[1., 6., 19.75], [54., 55., 56.]]))
    for record in (logged, policy_resets):
        assert torch.stack(record).tolist() == [[False, True, False], [False, False, False]]
