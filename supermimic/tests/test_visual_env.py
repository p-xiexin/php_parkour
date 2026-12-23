"""CPU checks for PHP5 data, normalized controls, rewards and episode boundaries."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from holosoma.managers.command.manager import CommandManager
from hydra.utils import instantiate
from omegaconf import OmegaConf
from wbt_training.config_values.experiment import g1_wbt_terrain_ref_pelvis as preset

from supermimic.evaluate import evaluation_config
from supermimic.g1.php5 import (
    bad_tracking, build_experiment, motion_end, php5_settings, physical_parameters,
    randomize_foot_friction, reset_env, step_env,
)
from supermimic.g1.reset import PHP5ReturnSampler
from supermimic.g1.sampler import Reference
from supermimic.g1.scene import prepare_php5_scene, prepare_scene, resolve_split
from supermimic.models.visual.reward import bind_reward
from supermimic.train import main


def _config(cfg, folder, clip_count=6):
    cfg.output, cfg.run_name = str(folder), "test"
    source = folder / "motions-low-step"
    source.mkdir()
    cfg.holosoma.registry = source.as_uri()
    # The cached body table deliberately disagrees with the root and joint coordinates.
    poses, velocities = np.zeros((3, 36)), np.zeros((3, 35))
    poses[:, 2], poses[:, 3] = .8, [-1., 1., -1.]
    velocities[:, 0], velocities[:, 5] = 2., 1.
    bodies = np.zeros((3, len(preset.robot.body_names), 3))
    boxes = np.array([[[2., 0., .1, 1., 0., 0., 0., .5, .5, .2 + i * .01] for i in range(10)]])
    for i in reversed(range(clip_count)):
        np.savez(source / f"{i}_motion.npz", fps=50, joint_names=preset.robot.dof_names,
                 body_names=preset.robot.body_names, joint_pos=poses, joint_vel=velocities,
                 body_pos_w=bodies, body_quat_w=np.zeros((*bodies.shape[:2], 4)),
                 body_lin_vel_w=bodies, body_ang_vel_w=bodies, vel_cmd=np.eye(15)[[i] * 3])
        np.save(source / f"{i}_terrain.npy", boxes)
    return cfg


def test_visual_and_teacher_scenes_place_the_same_boxes_for_shared_clips(tmp_path, visual_cfg):
    # The first held-out clip is at index four. Both loaders see the same two clips here.
    cfg = _config(visual_cfg, tmp_path, clip_count=2)
    teacher = prepare_scene(cfg.holosoma, tmp_path)
    visual = prepare_php5_scene(cfg.holosoma, tmp_path)
    torch.testing.assert_close(visual.scene_ids, teacher.scene_ids)
    torch.testing.assert_close(visual.boxes, teacher.boxes)


def test_training_entry_builds_php5_and_closes_isaac_on_error(tmp_path, visual_cfg, monkeypatch):
    cfg = _config(visual_cfg, tmp_path)
    env, app = object(), object()
    close, train = Mock(), Mock(side_effect=RuntimeError("training failed"))

    def setup(experiment):
        motion = experiment.command.setup_terms["motion_command"].params["motion_config"]
        assert Path(motion.motion_file).is_file()
        assert Path(experiment.terrain.terrain_term.obj_file_path).is_file()
        return env, None, app

    def trainer(config, environment, scene):
        assert environment is env and config == cfg
        assert scene.clip_names == [f"{i}_motion" for i in (0, 1, 2, 3, 5)]
        return SimpleNamespace(train=train)

    monkeypatch.setattr("supermimic.g1.env.setup_simulation_environment", setup)
    monkeypatch.setattr("supermimic.g1.env.close_simulation_app", close)
    monkeypatch.setattr("supermimic.trainers.visual.VisualMimicTrainer", trainer)
    monkeypatch.setattr("supermimic.train.metric_writer", lambda _: nullcontext(None))
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    with pytest.raises(RuntimeError, match="training failed"):
        main.__wrapped__(cfg)
    train.assert_called_once_with(None)
    close.assert_called_once_with(app)
    assert OmegaConf.load(tmp_path / "config.yaml") == cfg


def test_php5_evaluation_keeps_the_teachers_wbt_interface(tmp_path, g1_cfg, visual_cfg):
    cfg = _config(g1_cfg, tmp_path)
    _, cfg.holosoma.split = resolve_split(cfg.holosoma)
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    cfg = evaluation_config(tmp_path)
    teacher, scene = instantiate(cfg.task, cfg, tmp_path)
    visual_cfg.holosoma.registry = cfg.holosoma.registry
    visual_cfg.holosoma.split = cfg.holosoma.split
    visual, reference = build_experiment(visual_cfg, tmp_path, evaluation=True)
    assert scene.clip_names == reference.clip_names
    torch.testing.assert_close(scene.boxes, reference.boxes)
    torch.testing.assert_close(scene.direction, reference.direction)
    assert teacher.training.num_envs == visual.training.num_envs == 4
    assert not teacher.termination.terms and not visual.termination.terms
    control = teacher.robot.control
    assert control.clip_actions and control.action_scale == 1. and not control.action_scales_by_effort_limit_over_p_gain
    assert teacher.command.setup_terms["motion_command"].params["motion_config"].body_name_ref == ["torso_link"]
    group = teacher.observation.groups["actor_obs"]
    assert not group.enable_noise and "height_scan" in group.terms
    assert not visual.robot.control.clip_actions and "height_scan" not in visual.observation.groups["actor_obs"].terms


def test_visual_split_and_training_settings(tmp_path, visual_cfg):
    cfg = _config(visual_cfg, tmp_path)
    train, scene = build_experiment(cfg, tmp_path)
    assert scene.clip_names == [f"{i}_motion" for i in (0, 1, 2, 3, 5)]
    assert scene.boxes.shape == (5 * 8, 1, 10)
    assert scene.direction.argmax(-1).tolist() == [i for i in (0, 1, 2, 3, 5) for _ in range(3)]
    assert train.robot.control.action_scales_by_effort_limit_over_p_gain and not train.robot.control.clip_actions
    assert train.simulator.config.sim.fps / train.simulator.config.sim.control_decimation_steps == 50
    assert set(train.termination.terms) == {"motion_end", "timeout", "bad_tracking"}
    assert not train.randomization.step_terms
    assert "motion_command" in train.command.step_terms

    with pytest.warns(UserWarning, match="No saved motion split"):
        evaluation, scene = build_experiment(cfg, tmp_path, evaluation=True)
    assert scene.clip_names == ["4_motion"] and not evaluation.termination.terms
    assert evaluation.training.num_envs == 4
    torch.testing.assert_close(scene.boxes[:, 0, 9], torch.tensor([.28, .29]))


@pytest.mark.parametrize("wbt_actor", [False, True])
def test_evaluation_reference_and_link_twists(tmp_path, g1_cfg, visual_cfg, wbt_actor):
    cfg = _config(g1_cfg if wbt_actor else visual_cfg, tmp_path)
    _, cfg.holosoma.split = resolve_split(cfg.holosoma)
    evaluation, _ = build_experiment(cfg, tmp_path, evaluation=True, wbt_actor=wbt_actor)
    names = evaluation.robot.body_names
    com = torch.zeros(2, len(names), 7)
    com[:, :, 0] = .1
    com[:, names.index("torso_link"), 0] = .25
    sim = SimpleNamespace(
        _body_list=names, body_ids=list(range(len(names))), dof_names=evaluation.robot.dof_names,
        scene=SimpleNamespace(env_origins=torch.zeros(2, 3), sensors={"height_scanner": Mock()}),
        sim=Mock(), refresh_sim_tensors=Mock(), _robot=Mock(), robot_root_states=torch.zeros(2, 13),
        dof_pos=torch.zeros(2, 29), dof_vel=torch.zeros(2, 29),
        _rigid_body_pos=torch.zeros(2, len(names), 3), _rigid_body_rot=torch.zeros(2, len(names), 4),
        _rigid_body_vel=torch.zeros(2, len(names), 3), _rigid_body_ang_vel=torch.zeros(2, len(names), 3),
    )
    sim._robot.body_names = names
    sim._robot.root_physx_view.get_coms.return_value = com
    sim._rigid_body_rot[..., 3] = 1.
    env = SimpleNamespace(device="cpu", num_envs=2, dt=.02, episode_length_buf=torch.zeros(2),
                          viewer=None, robot_config=evaluation.robot, simulator=sim, dof_names=sim.dof_names,
                          _refresh_envs_after_reset=Mock(), _pre_compute_observations_callback=Mock())
    env.observation_manager = SimpleNamespace(cfg=evaluation.observation)
    env.command_manager = CommandManager(evaluation.command, env, "cpu")
    env.command_manager.setup()
    env.reset_envs_idx = env.command_manager.reset
    command = env.command_manager.get_state("motion_command")
    assert command.last_frame.tolist() == [2, 2, 2, 5, 5, 5]
    torch.testing.assert_close(command.torso_com_b, com[:, names.index(evaluation.robot.torso_name), :3])
    command.start_frames[:] = torch.tensor([0, 3])
    reset_env(env)
    assert command.time_steps.tolist() == [0, 3]
    torch.testing.assert_close(sim.robot_root_states[:, 7:10], torch.tensor([[2., .1, 0.]]).expand(2, 3))
    torch.testing.assert_close(command.root_link_velocity(), torch.tensor([[2., 0., 0.]]).expand(2, 3))
    # Under a pure yaw rate, each link velocity differs by omega cross its offset.
    offsets = command.body_pos_w - command.root_pos_w[:, None]
    expected = torch.linalg.cross(command.root_ang_vel_w[:, None], offsets)
    torch.testing.assert_close(command.body_lin_vel_w, command.root_lin_vel_w[:, None] + expected)
    # A half turn puts the local COM offset along negative world X.
    anchor = names.index("torso_link" if wbt_actor else "pelvis")
    sim._rigid_body_pos[:, anchor] = torch.tensor([1., 2., 3.])
    sim._rigid_body_rot[:, anchor] = torch.tensor([0., 0., 1., 0.])
    sim._rigid_body_vel[:, anchor] = torch.tensor([4., 5., 6.])
    sim._rigid_body_ang_vel[:, anchor, 2] = 2.
    velocity = torch.tensor([4., 5.5 if wbt_actor else 5.2, 6.])
    torch.testing.assert_close(command.robot_ref_lin_vel_w, velocity.expand(2, 3))

    # Skip two frames in one environment and hold the other. WBT must not advance either again.
    command.motion._body_pos_w[2, :, 2] += .3
    command.set_reference(torch.tensor([2, 3]))
    env.command_manager.step()
    assert command.time_steps.tolist() == [2, 3] and motion_end(env).tolist() == [True, False]
    assert not command.motion_end_reset.any()
    tracked = command.tracked_body_indexes.tolist().index(anchor)
    anchor_pos = command.body_pos_relative_w[:, tracked]
    torch.testing.assert_close(anchor_pos[:, :2], sim._rigid_body_pos[:, anchor, :2])
    torch.testing.assert_close(anchor_pos[:, 2], command.ref_pos_w[:, 2])
    torch.testing.assert_close(command.body_quat_relative_w[:, tracked, 2].abs(), torch.ones(2))


def test_motion_sampler_uses_integer_bins_and_clip_end_truncation():
    ends = torch.zeros(29, dtype=torch.bool)
    ends[[14, 28]] = True
    motion = SimpleNamespace(time_step_total=8 * len(ends), motion_ends=ends.repeat(8))
    command = SimpleNamespace(motion=motion, time_steps=torch.tensor([28, 16, 17, 18]),
                              motion_end_reset=torch.zeros(4, dtype=torch.bool))
    env = SimpleNamespace(device="cpu", dt=.02, num_envs=4, episode_length_buf=torch.zeros(4),
                          command_manager=SimpleNamespace(get_state=lambda _: command), action_manager=Mock(),
                          default_dof_pos_base=torch.ones(1, 29), action_scales=torch.arange(29) / 10,
                          need_to_refresh_envs=torch.zeros(4, dtype=torch.bool),
                          time_out_buf=torch.tensor([True, False, True, False]))
    env.action_manager.action = torch.zeros(4, 29)
    cfg = SimpleNamespace(horizon=1, bin_seconds=.2, memory=256, steepness=25., explore=.5, keep=.1)
    sampler = PHP5ReturnSampler(env, cfg, gamma=.5, v_max=10., num_variants=8)
    command.adaptive_timesteps_sampler = sampler
    assert sampler.offsets.tolist() == [0, 9, 18] and sampler.sizes.tolist() == [9, 9, 9]
    assert sampler.valid_frames[14] == 13
    sampler.value[:] = torch.tensor([2., 4., 6.])

    def step(inputs):
        command.time_steps.zero_()
        env.episode_length_buf.zero_()
        env.action_manager.action.copy_(inputs["actions"])
        env.need_to_refresh_envs[3] = True
        return {"actor_obs": inputs["actions"]}, torch.ones(4), torch.tensor([1, 1, 1, 0]), {}

    env.episode_length_buf.copy_(torch.arange(4))
    env.step = step
    row, _, _ = step_env(env, torch.full((4, 29), 2.), torch.zeros(4, 71))
    assert row["episode_step"].tolist() == [0, 1, 2, 3]
    assert row["reference_frame"].tolist() == [28, 16, 17, 18]
    assert not row["previous_action"].any()
    torch.testing.assert_close(row["control"], (1 + env.action_scales * 2).expand(4, 29))
    assert row["physics_end"].all()
    assert row["history_end"].tolist() == [True, True, True, False]
    assert sampler.terminated[0].tolist() == [False, True, False, False]
    assert sampler.timeout[0].tolist() == [False, False, True, False]
    assert sampler.clip_end[0].tolist() == [True, False, False, False]
    # The final frame bootstraps from mean(V). The other three samples contribute 1, 3, 3.
    torch.testing.assert_close(sampler.value, torch.tensor([2., 7 / 3, 3.]))


def test_visual_reward_uses_post_step_alignment_and_matches_real_fall_thresholds():
    cfg = php5_settings(preset, 8, False)
    env = SimpleNamespace(dt=.02, termination_manager=SimpleNamespace(cfg=cfg.termination),
                          reward_manager=SimpleNamespace(cfg=cfg.reward),
                          simulator=SimpleNamespace(dof_pos_limits=torch.tensor([[-1., 1.]]).expand(29, 2)))
    reward, vmax = bind_reward(env, gamma=.99)
    assert vmax == pytest.approx(10.)
    action = torch.zeros(4, 29)
    p = torch.zeros(4, 14, 3)
    quat = torch.zeros(4, 14, 4)
    quat[..., 3] = 1.
    ref = Reference(action, action, p, quat, p, p)
    frame = SimpleNamespace(context=SimpleNamespace(reference=ref), previous_action=action)
    state = torch.zeros(4, 71)
    state[0, 13] = 1.1
    shifted = p + torch.tensor([[.3, 0., 0.], [1., 0., 0.], [0., 0., .26], [0., 0., 0.]])[:, None]
    shifted.requires_grad_()
    rotated = quat.clone()
    rotated[3, 0] = torch.tensor([1., 0., 0., 0.])
    next_frame = SimpleNamespace(state=state, bodies=(shifted, rotated, p, p))
    control = action.clone()
    control[0, 1] = 1.
    values, done = reward(frame, control, next_frame)
    # Horizontal translations leave relative poses unchanged. Only global position and penalties drop.
    assert values[0].item() == pytest.approx(.02 * (4.5 + .5 * np.exp(-1) - .2 - .1), abs=1e-7)
    assert done[1] == .5
    command = SimpleNamespace(robot_ref_pos_w=shifted[:, 0], robot_ref_quat_w=rotated[:, 0],
                              ref_pos_w=p[:, 0], ref_quat_w=quat[:, 0])
    env.command_manager = SimpleNamespace(get_state=lambda _: command)
    failures = bad_tracking(env, **cfg.termination.terms["bad_tracking"].params)
    assert failures.tolist() == [False, False, True, True]
    torch.testing.assert_close(done > .5, failures)
    grad, = torch.autograd.grad(values.sum() + done.sum(), shifted)
    assert torch.isfinite(grad).all() and grad[0, 0, 0] < 0


def test_friction_com_and_encoder_bias_use_visual_context_order():
    cfg = php5_settings(preset, 8, False)
    names = ["torso_link", "left_ankle_roll_link", "right_ankle_roll_link"]
    view = Mock(link_paths=[names])
    view.get_material_properties.return_value = torch.ones(2, 3, 3)
    command = SimpleNamespace(torso_com_b=torch.tensor([.025, -.05, .1]).expand(2, 3))
    robot = SimpleNamespace(root_physx_view=view, body_names=names, _physics_sim_view=Mock())
    robot._physics_sim_view.create_rigid_body_view.return_value.max_shapes = 1
    env = SimpleNamespace(num_envs=2, device="cpu", robot_config=cfg.robot, dof_names=cfg.robot.dof_names,
                          command_manager=SimpleNamespace(get_state=lambda _: command),
                          simulator=SimpleNamespace(_robot=robot), default_dof_pos_base=torch.zeros(1, 29),
                          default_dof_pos=torch.full((2, 29), -.005),
                          randomization_manager=SimpleNamespace(cfg=cfg.randomization))
    sampler = Mock()
    sampler.draw.return_value = torch.tensor([.3, 1.2])
    randomize_foot_friction(env, sampler, **cfg.randomization.setup_terms["foot_friction"].params)
    materials, _ = view.set_material_properties.call_args.args
    assert (materials[:, 0] == 1).all() and (materials[..., 2] == 1).all()
    torch.testing.assert_close(materials[:, 1:, :2], sampler.draw.return_value[:, None, None].expand(2, 2, 2))
    context = physical_parameters(env)
    view.get_coms.assert_not_called()
    torch.testing.assert_close(context[:, :4], torch.tensor([[-1., 1., -1., 2.], [1., 1., -1., 2.]]))
    torch.testing.assert_close(context[:, 4:], torch.full((2, 29), .5))

    evaluation = php5_settings(preset, 2, True)
    randomize_foot_friction(env, sampler, **evaluation.randomization.setup_terms["foot_friction"].params)
    sampler.draw.assert_called_once()
    materials, _ = view.set_material_properties.call_args.args
    torch.testing.assert_close(materials[:, 1:, :2], torch.ones(2, 2, 2))
