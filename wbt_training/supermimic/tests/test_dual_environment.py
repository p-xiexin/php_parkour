"""真实采集中的分支边界；无需启动 Isaac。"""
import json
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch
from wbt_training.supermimic.env.task import TensorTask
from holosoma.agents.modules.logging_utils import LoggingHelper

from wbt_training.config_values.depth_distillation import wbt_distill_depth_obs
from wbt_training.supermimic.env.environment import TransitionCapture
from wbt_training.supermimic.env import environment as environment_module


@pytest.fixture(autouse=True)
def capture_feedback(monkeypatch):
    # Isolate PHP hook timing from task formula tests in test_environment / test_latent_rollout.
    monkeypatch.setattr(environment_module, 'velocity_feedback', lambda task, *a, **k: task.fake.feedback(*a, **k))
    monkeypatch.setattr(environment_module, 'transition_terms', lambda task, *a, **k: task.fake.transition_terms(*a, **k))
    monkeypatch.setattr(environment_module, 'tracking_errors', lambda task, *a, **k: task.fake.tracking_errors(*a, **k))


@dataclass
class MotionConfig:
    freeze_at_timestep_zero_prob: float = .25


class Motion:
    def __init__(self, env):
        self.env = env
        self.time_steps = torch.full((4,), 4, dtype=torch.long)
        self.body_pos_relative_w = torch.zeros(4, 2, 3)
        self.body_quat_relative_w = torch.zeros(4, 2, 4)
        self._root_body_index_in_motion = 0
        self._ref_body_index_in_motion = 0
        q = torch.zeros(12, 1, 4); q[..., 3] = 1.
        v = torch.zeros(12, 1, 3); v[:6, 0, 0] = 1.; v[6:, 0, 0] = 100.
        self.motion = NS(time_step_total=12,
            motion_ends=torch.tensor([False] * 5 + [True] + [False] * 5 + [True]),
            motion_idxs=torch.tensor([0] * 6 + [1] * 6),
            _body_pos_w=torch.tensor([0., 0., .8]).expand(12, 1, 3).clone(),
            _joint_vel=torch.zeros(12, 29),
            _body_quat_w=q, _body_lin_vel_w=v, _body_ang_vel_w=torch.zeros(12, 1, 3))
        self.motion_cfg = MotionConfig()
        self.reset_calls = []
        self.motion_end_reset = torch.zeros(4, dtype=torch.bool)
        self.adaptive_timesteps_sampler = NS(reference_envs=None, uniform_reset=False,
            record=lambda *args: None)

    def _ensure_index_tensor(self, ids):
        return torch.arange(4) if ids is None else torch.as_tensor(ids, dtype=torch.long)

    def reset(self, ids=None):
        ids = self._ensure_index_tensor(ids)
        if len(ids):
            uniform = self.adaptive_timesteps_sampler.uniform_reset
            self.reset_calls.append((ids.clone(), uniform))
            frames = torch.randint(12, (len(ids),)) if uniform else torch.zeros(len(ids), dtype=torch.long)
            self.time_steps[ids] = (frames + self.motion.motion_ends[frames].long()) % 12

    def step(self):
        self.time_steps += 1
        ended = self.motion.motion_ends[self.time_steps]
        self.motion_end_reset.copy_(ended)
        self.reset(ended.nonzero().flatten())


def fixture(yaw=0., configure_motion=None, **capture_kwargs):
    root = torch.zeros(4, 13); root[:, 2] = 1.; root[:, 6] = 1.
    sim = NS(robot_root_states=root, dof_pos=torch.zeros(4, 29), dof_vel=torch.zeros(4, 29),
        _rigid_body_pos=root[:, None, :3].expand(-1, 2, -1),
        _rigid_body_rot=root[:, None, 3:7].expand(-1, 2, -1),
        _rigid_body_vel=root[:, None, 7:10].expand(-1, 2, -1),
        _rigid_body_ang_vel=root[:, None, 10:13].expand(-1, 2, -1),
        scene=NS(env_origins=torch.zeros(4, 3)))
    env = NS(num_envs=4, device="cpu", simulator=sim, base_quat=root[:, 3:7],
        episode_length_buf=torch.zeros(4, dtype=torch.long), dr_episode_count=torch.zeros(4),
        default_dof_pos=torch.zeros(4, 29),
        rew_buf=torch.zeros(4), reset_buf=torch.zeros(4, dtype=torch.bool),
        time_out_buf=torch.zeros(4, dtype=torch.bool),
        termination_manager=NS(terminated=torch.zeros(4, dtype=torch.bool)),
        reward_manager=NS(episode_sums={"tracking": torch.zeros(4)},
            episode_sums_raw={"tracking": torch.zeros(4)}),
        obs_buf_dict={"dual_proprio": torch.zeros(4, 93), "dual_goal": torch.zeros(4, 67),
                      "depth_camera": {"depth_cam": torch.zeros(4, 58, 87)}})
    cmd = Motion(env)
    # World forward velocity follows root yaw; the command must remain heading-local.
    angle = torch.tensor(yaw)
    cmd.motion._body_quat_w[..., 2] = torch.sin(angle / 2)
    cmd.motion._body_quat_w[..., 3] = torch.cos(angle / 2)
    speed = cmd.motion._body_lin_vel_w[..., 0].clone()
    cmd.motion._body_lin_vel_w[..., 0] = speed * torch.cos(angle)
    cmd.motion._body_lin_vel_w[..., 1] = speed * torch.sin(angle)
    if configure_motion is not None:
        configure_motion(cmd.motion)
    env.command_manager = NS(get_state=lambda _: cmd)
    control = NS(_applied_position_targets=torch.zeros(4, 29))
    env.action_manager = NS(action=torch.zeros(4, 29), prev_action=torch.zeros(4, 29),
        iter_terms=lambda: [("joint_control", control)])

    def check():
        # Native PHP declares every slot as a tracking failure.
        env.termination_manager.terminated.fill_(True)
        env.reset_buf.fill_(True)

    def reward():
        env.rew_buf.fill_(5.)
        for sums in (env.reward_manager.episode_sums, env.reward_manager.episode_sums_raw):
            sums["tracking"] += 5.

    env._check_termination, env._compute_reward = check, reward

    def step(actor_state):
        env.action_manager.prev_action.copy_(env.action_manager.action)
        env.action_manager.action.copy_(actor_state["actions"])
        env.episode_length_buf += 1
        env._check_termination()
        env._compute_reward()
        ended = env.reset_buf.nonzero().flatten()
        full_rewards = {f"rew_{name}": value.clone() for name, value in env.reward_manager.episode_sums.items()}
        full_raw = {f"raw_rew_{name}": value.clone() for name, value in env.reward_manager.episode_sums_raw.items()}
        env.extras = {
            "episode": {name: value[ended] for name, value in full_rewards.items()},
            "episode_all": full_rewards,
            "raw_episode": {name: value[ended] for name, value in full_raw.items()},
            "raw_episode_all": full_raw,
            "to_log": {"motion/error_body_pos": torch.arange(4).float(),
                       "average_episode_length": torch.tensor(10.)},
        }
        env.dr_episode_count[ended] += 1
        env.episode_length_buf[ended] = 0
        cmd.reset(ended)
        env.termination_manager.terminated[ended] = False
        cmd.step()
        return env.obs_buf_dict, env.rew_buf, env.reset_buf, env.extras

    env.step = step

    def feedback(state, action, previous, command, origins, frames, com, bodies=None):
        failed = state[:, 2] < .2
        return action[:, 0] - previous[:, 0] + 7., failed.float(), failed

    def bodies(state, com):
        pytest.fail("真实采集不应调用 FK")

    def reference(frames, origins, horizon):
        return {"frame": frames[None], "ref_pos_w": cmd.motion._body_pos_w[frames, 0][None]+origins[None]}

    def aligned(ref, body_state):
        # 用目标帧显式编码，检查采集保存的是推进目标，而不是固定 PHP frame。
        return (ref["frame"][:, None, None].float().expand(-1, 2, 3), body_state[1].clone())

    fake = NS(reference_sequence=reference, kinematics=bodies, aligned_reference=aligned,
        transition_terms=lambda state, action, previous, default, ref, com, relative, body_state:
            (25.+ref["frame"].float()+action[:, 0]-previous[:, 0], {}),
        tracking_errors=lambda state, ref, com, body_state, relative:
            torch.cat(((state[:, 2]-.8).abs()[:, None], state.new_zeros(len(state), 2)), -1),
        termination_thresholds=(.5, .8, .3))

    cmd.tracked_body_indexes = torch.tensor([0, 1])
    cmd.ref_body_index = 0
    cmd._tracked_body_indexes_in_motion = torch.tensor([0, 1])
    env.dt, env.max_episode_length = .02, 100
    env.action_scales = torch.ones(1, 29)*.25
    env.dof_names = ['knee']*12+['shoulder']*17
    env.robot_config = NS(control=NS(clip_actions=True, action_clip_value=10.),
        init_state=NS(default_joint_angles={'knee': 0., 'shoulder': 0.}))
    sim.hard_dof_pos_limits = torch.tensor([[-2., 2.]]).expand(29, -1)
    env.termination_manager.cfg = NS(terms={'bad_tracking': NS(params={
        'body_names_to_track': ['foot'], 'bad_motion_body_pos_body_names': ['foot'],
        'bad_ref_pos_threshold': .5, 'bad_ref_ori_threshold': .8, 'bad_motion_body_pos_threshold': .3})})
    env.reward_manager._term_names = ['tracking']
    env.reward_manager._term_cfgs = [NS(weight=1.)]
    fk = NS(names=['torso_link', 'left_ankle_roll_link', 'right_ankle_roll_link'],
            output_link_ids=torch.arange(3))
    settings = dict(reference_fraction=.5, command_interval=3, standing_probability=.1,
        command_ranges=((-1.5, 2.), (-1.32, 1.32), (-3.35, 3.35)), min_height=.25, max_tilt=1.5,
        reward=dict(tracking_linear=2., tracking_yaw=2.))
    settings.update(capture_kwargs)
    task = TensorTask(env, fk, None, **settings)
    task.reference_sequence, task.kinematics, task.aligned_reference = reference, bodies, aligned
    task.fake = fake
    task.fake.feedback = feedback
    capture = TransitionCapture(env, task, torch.zeros(12, dtype=torch.long), torch.zeros(12, dtype=torch.long),
        history_length=2, proprio_dim=93)
    capture.proprio = torch.zeros(4, 93)
    capture.history_reset = torch.zeros(4, dtype=torch.bool)
    capture.depth = torch.zeros(2, 1, 58, 87)
    # 旧速度任务断言显式使用随机来源；匹配参考测试自行选择对应回合。
    capture.task.command_from_reference.zero_()
    return env, cmd, capture


def test_capture_uses_php_body_order_quaternion_and_com_velocities(monkeypatch):
    env, _, capture = fixture()
    sim = env.simulator
    expected = (sim._rigid_body_pos, sim._rigid_body_rot,
                sim._rigid_body_vel, sim._rigid_body_ang_vel)
    seen = []
    aligned = capture.task.aligned_reference
    feedback = capture.task.fake.feedback

    def check(bodies):
        assert len(bodies) == 4
        for actual, full in zip(bodies, expected, strict=True):
            torch.testing.assert_close(actual, full[capture.task.reference_count:])
            assert actual.untyped_storage().data_ptr() == full.untyped_storage().data_ptr()
        seen.append(True)

    def align(reference, bodies):
        check(bodies)
        return aligned(reference, bodies)

    def feedback_from_sim(*args):
        check(args[-1])
        assert args[-2] is None  # 无需重新读取 COM 来计算真实身体状态。
        return feedback(*args)

    monkeypatch.setattr(capture.task, 'aligned_reference', align)
    monkeypatch.setattr(capture.task.fake, 'feedback', feedback_from_sim)
    capture.step(torch.zeros(4, 29))
    assert len(seen) == 2


def test_added_feedback_only_visits_command_environments(monkeypatch):
    env, _, capture = fixture()
    n_ref = capture.task.reference_count
    capture.task.command_from_reference[n_ref] = True
    capture.task.birth_frame[n_ref:] = 0
    capture.task.goal_end[n_ref:] = 4
    capture.task.update_commands(capture.motion_command.time_steps, env.episode_length_buf)
    seen = []
    for name in ('feedback', 'transition_terms', 'tracking_errors'):
        original = getattr(capture.task.fake, name)

        def checked(state, *args, _name=name, _original=original, **kwargs):
            assert len(state) == env.num_envs-n_ref
            torch.testing.assert_close(state[:, :13], env.simulator.robot_root_states[n_ref:])
            seen.append(_name)
            return _original(state, *args, **kwargs)

        monkeypatch.setattr(capture.task.fake, name, checked)
    reference = capture.task.reference_sequence

    def command_reference(frames, origins, horizon):
        torch.testing.assert_close(frames, capture.task.goal_frame[n_ref:])
        assert len(origins) == env.num_envs-n_ref
        return reference(frames, origins, horizon)

    monkeypatch.setattr(capture.task, 'reference_sequence', command_reference)
    transition, result = capture.step(torch.ones(env.num_envs, 29))
    assert seen == ['feedback', 'transition_terms', 'tracking_errors']
    torch.testing.assert_close(result[1], torch.tensor([5., 5., 26., 8.]))
    assert transition['terminated'].tolist() == [True, True, False, False]


@pytest.mark.parametrize('quaternion, valid', [([0., 0., 0., -1.], True),
                                              ([0., 0., .1, .995], False)])
def test_capture_preserves_root_observation_sync_without_height_sensor(quaternion, valid):
    env, _, capture = fixture()
    env.base_quat = torch.tensor(quaternion).expand(4, -1)
    transition, _ = capture.step(torch.zeros(4, 29))
    assert transition['observation_valid'].eq(valid).all()


def test_reference_commands_have_clip_local_windows():
    _, _, capture = fixture()
    torch.testing.assert_close(capture.task.reference_commands[:6, 0], torch.ones(6))
    torch.testing.assert_close(capture.task.reference_commands[6:, 0], torch.full((6,), 2.))


def test_reference_command_planar_velocity_uses_heading_coordinates():
    _, _, capture = fixture(yaw=torch.pi / 2)
    torch.testing.assert_close(capture.task.reference_commands[:6, 0], torch.ones(6))
    torch.testing.assert_close(capture.task.reference_commands[:, 1:], torch.zeros(12, 2), atol=2e-5, rtol=0.)


def test_reference_command_table_uses_original_wide_command_clipping():
    _, _, capture = fixture()
    assert capture.task.reference_commands[:, 0].max() == capture.task.command_ranges[0, 1]
    capture.task.command_from_reference[2:] = True
    capture.task.birth_frame[2:] = 6
    capture.task.goal_end[2:] = 10
    capture.task.update_commands(capture.motion_command.time_steps, capture.env.episode_length_buf)
    torch.testing.assert_close(capture.task.command[2:], capture.task.reference_commands[capture.task.goal_frame[2:]])


def test_php_reward_and_tracking_rows_include_only_reference_environments():
    env, _, capture = fixture()

    def one_reference_failure():
        env.termination_manager.terminated.zero_()
        env.termination_manager.terminated[1] = True
        env.reset_buf.copy_(env.termination_manager.terminated)

    capture.native_check = one_reference_failure
    env.simulator.robot_root_states[2, 2] = .1
    _, result = capture.step(torch.zeros(4, 29))
    info = result[3]
    assert result[2].tolist() == [False, True, True, False]
    assert info["episode"]["rew_tracking"].tolist() == [5.]
    assert info["raw_episode"]["raw_rew_tracking"].tolist() == [5.]
    assert info["episode_all"]["rew_tracking"].tolist() == [5., 5.]
    assert info["raw_episode_all"]["raw_rew_tracking"].tolist() == [5., 5.]
    assert info["to_log"]["motion/error_body_pos"].tolist() == [0., 1.]
    assert info["to_log"]["average_episode_length"].item() == 10.
    # Filtering creates logging views, without changing PHP's full environment extras.
    assert env.extras["to_log"]["motion/error_body_pos"].tolist() == [0., 1., 2., 3.]

    def no_reference_failure():
        env.termination_manager.terminated.zero_()
        env.reset_buf.zero_()

    capture.native_check = no_reference_failure
    _, result = capture.step(torch.zeros(4, 29))
    next_info = result[3]
    assert next_info["episode"]["rew_tracking"].numel() == 0
    # Stable keys and empty rows let PHP aggregate batches with command-only resets.
    helper = object.__new__(LoggingHelper)
    helper.is_main_process, helper.device = True, "cpu"
    helper.ep_infos = [info["episode"], next_info["episode"]]
    helper.raw_ep_infos = [info["raw_episode"], next_info["raw_episode"]]
    _, scalars = helper._log_episode_info()
    assert scalars == {"Episode/rew_tracking": 5., "RawEpisode/raw_rew_tracking": 5.}


def test_command_goal_advances_independently_of_fixed_terrain_frame():
    env, cmd, capture = fixture()
    capture.task.birth_frame[2:] = 0
    capture.task.goal_end[2:] = 4
    capture.task.reference_commands[:5, 0] = torch.arange(5) * .1
    capture.task.command_from_reference[2:] = torch.tensor([True, False])
    capture.task.command[3] = torch.tensor([.7, -.2, .4])
    capture.task.update_commands(capture.motion_command.time_steps, capture.env.episode_length_buf)
    for frame in range(2):
        transition, _ = capture.step(torch.zeros(4, 29))
        assert transition["goal_frame"][2:].tolist() == [frame, frame]
        assert cmd.time_steps[2:].tolist() == [4, 4]
        torch.testing.assert_close(transition["command"][2, 0], torch.tensor(frame * .1))
        torch.testing.assert_close(transition["command"][3], torch.tensor([.7, -.2, .4]))
    assert capture.task.command_age[2:].tolist() == [2, 2]
    capture.step(torch.zeros(4, 29))
    assert capture.task.command_age[2:].tolist() == [3, 0]
    assert capture.task.goal_frame[2:].tolist() == [3, 3]
    assert capture.task.command_from_reference[2:].tolist() == [True, False]


def test_paired_commands_use_advancing_tracking_targets_and_truncate_at_clip_end():
    env, cmd, capture = fixture()
    capture.task.command_from_reference[2] = True
    capture.task.birth_frame[2] = 0
    capture.task.goal_end[2] = 2
    capture.task.update_commands(capture.motion_command.time_steps, capture.env.episode_length_buf)
    for frame in range(3):
        transition, result = capture.step(torch.zeros(4, 29))
        assert transition["goal_frame"][2] == frame
        assert result[1][2] == 25.+frame
        assert transition["relative_body_target_pos"][2].eq(frame).all()
        assert not transition["terminated"][2]
        assert transition["truncated"][2] == (frame == 2)
        assert result[2][2] == (frame == 2)
        if frame < 2:
            assert cmd.time_steps[2] == 4
            assert capture.task.command_from_reference[2]
    assert capture.clip_end[2]


def test_paired_tracking_failure_does_not_fall_back_to_velocity_reward():
    env, _, capture = fixture()
    capture.task.command_from_reference[2] = True
    capture.task.birth_frame[2] = 0
    capture.task.goal_end[2] = 4
    capture.task.update_commands(capture.motion_command.time_steps, capture.env.episode_length_buf)
    env.simulator.robot_root_states[2, 2] = 1.5
    transition, result = capture.step(torch.zeros(4, 29))
    assert transition["command_from_reference"][2]
    assert transition["terminated"][2] and not transition["truncated"][2]
    assert result[1][2] == 25.


def test_command_slots_ignore_reference_failure_and_motion_end():
    env, cmd, capture = fixture()
    previous_command = capture.task.command.clone()
    transition, output = capture.step(torch.ones(4, 29))
    assert transition["terminated"].tolist() == [True, True, False, False]
    assert capture.clip_end.tolist() == [True, True, False, False]
    assert output[2].tolist() == [True, True, False, False]
    assert cmd.time_steps.tolist() == [1, 1, 4, 4]
    assert transition["frame"].tolist() == [4, 4, 4, 4]
    assert transition["branch"].tolist() == [0, 0, 1, 1]
    torch.testing.assert_close(transition["command"], previous_command)
    torch.testing.assert_close(output[1], torch.tensor([5., 5., 8., 8.]))
    assert env.reward_manager.episode_sums["tracking"].tolist() == [5., 5., 0., 0.]
    # The second velocity transition is consecutive although its terrain frame is fixed.
    transition, _ = capture.step(torch.ones(4, 29))
    assert transition["continuous"].tolist() == [False, False, True, True]


def test_velocity_failure_and_timeout_remain_real_episode_boundaries():
    env, cmd, capture = fixture()
    env.simulator.robot_root_states[2, 2] = .1
    env.time_out_buf[3] = True
    transition, output = capture.step(torch.zeros(4, 29))
    assert transition["terminated"].tolist() == [True, True, True, False]
    assert transition["truncated"].tolist() == [False, False, False, True]
    assert output[2].all()
    reset = torch.cat([ids for ids, custom in cmd.reset_calls if custom])
    assert sorted(reset.tolist()) == [2, 3]
    assert cmd.time_steps[2:].min() >= 0 and cmd.time_steps[2:].max() < 12
    assert not capture.sampler.uniform_reset


def test_close_restores_native_php_methods_and_configuration():
    env, cmd, capture = fixture()
    assert cmd.motion_cfg.freeze_at_timestep_zero_prob == 0.
    capture.close()
    assert cmd.motion_cfg.freeze_at_timestep_zero_prob == .25
    assert env._check_termination == capture.native_check
    assert cmd.step == capture.native_motion_step
    assert cmd.reset == capture.native_motion_reset
    assert capture.sampler.reference_envs is None
    assert not capture.sampler.uniform_reset


def test_command_sampling_matches_nov19_mixture_and_rng_sequence():
    _, _, capture = fixture()
    ids = capture.task.velocity_mask.nonzero().flatten()
    rng = torch.get_rng_state()
    expected_source = torch.rand(len(ids)) < .5
    low, high = capture.task.command_ranges.unbind(1)
    expected = low + torch.rand(len(ids), 3) * (high-low)
    expected[torch.rand(len(ids)) < .1] = 0.
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(rng)
    capture.task.resample_commands(ids)
    torch.testing.assert_close(capture.task.command[ids], expected, rtol=0, atol=0)
    assert torch.equal(capture.task.command_from_reference[ids], expected_source)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert capture.task.command_age[ids].eq(0).all()
    assert capture.task.command_ranges.tolist() == torch.tensor(
        [[-1.5, 2.], [-1.32, 1.32], [-3.35, 3.35]]).tolist()


def test_command_resets_cover_all_families_without_forcing_standing():
    _, cmd, capture = fixture(standing_probability=0.)
    families, multi_axis = set(), False
    for _ in range(40):
        capture._reset_motion(torch.arange(4))
        assert cmd.time_steps[:2].eq(0).all()
        families.update(cmd.motion.motion_idxs[cmd.time_steps[2:]].tolist())
        random = capture.task.velocity_mask & ~capture.task.command_from_reference
        if random.any():
            assert capture.task.command[random].count_nonzero(dim=-1).eq(3).all()
            multi_axis = True
        assert not capture.sampler.uniform_reset
    assert families == {0, 1} and multi_axis
    assert capture.sampler.reference_envs.tolist() == [True, True, False, False]


def test_dual_environment_only_adds_php_observations_to_original_data_preparation(monkeypatch, tmp_path):
    calls = []

    def scene(registries, variants):
        calls.append(variants)
        return (None, None, None, None, None)

    def prepare(config, **kwargs):
        assert set(kwargs) == {"num_variants", "scene"}
        return config

    monkeypatch.setattr(environment_module, "build_reference_scene", scene)
    monkeypatch.setattr(environment_module, "prepare_reference_box_terrain", prepare)
    monkeypatch.setattr(environment_module, "RegistryResolver", lambda: NS(
        resolve=lambda _: [NS(directory=tmp_path/"step"), NS(directory=tmp_path/"flat")]))
    config, *_ = environment_module.make_environment_config(
        "all", 4, 42, tmp_path, registry=["motions-low-step", "motions-locomotion"],
        variants=10)
    assert calls == [10]
    assert json.loads(config.training.preprocess_hook_kwargs) == {"num_variants": 10}
    assert {"dual_proprio", "dual_goal", "depth_camera"} == config.observation.groups.keys()
    assert config.observation.groups["depth_camera"] == wbt_distill_depth_obs
