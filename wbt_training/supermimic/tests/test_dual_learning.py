"""双分支的坐标、缓存起点、BPTT 边界和批量权重。"""
from wbt_training.supermimic.tests.helpers import configure_task
from wbt_training.supermimic.env.reward import velocity_feedback
from functools import partial
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from holosoma.config_values.robot import g1_29dof_w_object
from holosoma.utils.inference_helpers import get_urdf_text_from_robot_config

from wbt_training.supermimic.training import learner as learning
from wbt_training.supermimic.env.data import prepare_kinematics
from wbt_training.supermimic.env.geometry import Kinematics, quat_mul, quat_rotate, vector_quat
from wbt_training.supermimic.training.imagination import ImaginedRollout
from wbt_training.supermimic.env.reward import velocity_terms
from wbt_training.supermimic.policy.model import Policy


@pytest.fixture
def reward_config():
    return dict(tracking_linear=2., tracking_yaw=2., tracking_linear_variance=.25,
                tracking_yaw_variance=.5, action_rate=.3, joint_limits=2., torso_rate=.05,
                upright=4., standing_pose=.5,
                moving_upper_pose=.1, standing_joint_velocity=.01, foot_slip=.2,
                standing_linear_threshold=.1, standing_yaw_threshold=.1,
                contact_height=.05, contact_width=.02)


@pytest.fixture
def reward_inputs(reward_config):
    return dict(default_joint_pos=torch.zeros(29), upper_body_indices=list(range(12, 29)),
                foot_position=torch.tensor([[[0., .1, .035], [0., -.1, .035]]]),
                foot_velocity=torch.zeros(1, 2, 3), reward_config=reward_config)


def test_velocity_reward_uses_yaw_frame_and_support_relative_height(reward_inputs):
    s = torch.zeros(1, 71)
    s[:, 2], s[:, 6], s[:, 7], s[:, 12] = .78, 1., .7, .3
    a = torch.zeros(1, 29)
    cmd = torch.tensor([[.7, 0., .3]])
    limits = torch.tensor([[-2., 2.]]).expand(29, -1)
    omega = torch.tensor([[0., 0., .3]])
    args = (a, a, cmd, limits, .02, torch.zeros(1))
    reward, prob, done = velocity_terms(s, *args, s[:, 3:7], omega, **reward_inputs)
    torch.testing.assert_close(reward, torch.tensor([.08]))
    assert not done.any() and prob.max() < 1e-6

    yaw = vector_quat(torch.tensor([[0., 0., 1.2]]))
    rotated = s.clone()
    rotated[:, 3:7] = yaw
    rotated[:, 7:10] = quat_rotate(yaw, s[:, 7:10])
    rotated_inputs = {**reward_inputs,
        'foot_position': quat_rotate(yaw[:, None], reward_inputs['foot_position']),
        'foot_velocity': quat_rotate(yaw[:, None], reward_inputs['foot_velocity'])}
    actual = velocity_terms(rotated, *args, yaw, quat_rotate(yaw, omega), **rotated_inputs)
    for value, expected in zip(actual, (reward, prob, done)):
        torch.testing.assert_close(value, expected)

    # 速度仍按yaw计算；新增姿态项同时惩罚前后倾和侧倾。
    pitch = vector_quat(torch.tensor([[0., .8, 0.]]))
    rotated[:, 3:7] = quat_mul(yaw, pitch)
    tilted = velocity_terms(rotated, *args, rotated[:, 3:7], omega, **rotated_inputs)[0]
    torch.testing.assert_close(tilted, reward-.02*4*torch.sin(torch.tensor(.8)).square())
    raised = s.clone()
    raised[:, 2] += 1.
    raised_inputs = {**reward_inputs,
                     'foot_position': reward_inputs['foot_position']+torch.tensor([0., 0., 1.])}
    actual = velocity_terms(raised, a, a, cmd, limits, .02, torch.ones(1), raised[:, 3:7], omega,
                            **raised_inputs)
    for value, expected in zip(actual, (reward, prob, done)):
        torch.testing.assert_close(value, expected)
    assert velocity_terms(s, a, a, cmd, limits, .02, torch.tensor([.7]), s[:, 3:7], omega,
                          **reward_inputs)[2].all()


def test_standing_pitch_loses_reward_and_has_correcting_gradient(reward_inputs):
    s = torch.zeros(1, 71)
    s[:, 2], s[:, 6] = .78, 1.
    a, cmd = torch.zeros(1, 29), torch.zeros(1, 3)
    limits = torch.tensor([[-2., 2.]]).expand(29, -1)
    pitch = torch.tensor(25.*torch.pi/180, requires_grad=True)
    quat = vector_quat(torch.stack((pitch*0, pitch, pitch*0))[None])
    reward, _, done = velocity_terms(s, a, a, cmd, limits, .02, torch.zeros(1), quat,
                                      torch.zeros(1, 3), **reward_inputs)
    torch.testing.assert_close(reward, .08-.08*pitch.sin().square()[None])
    assert reward.item() < .067 and not done.any()
    assert torch.autograd.grad(reward.sum(), pitch)[0] < 0


def test_posture_reward_keeps_original_command_termination_thresholds(reward_inputs):
    s = torch.zeros(4, 71)
    s[:, 2], s[:, 6] = .78, 1.
    s[:2, 2] = torch.tensor([.30, .20])
    s[2:, 3:7] = vector_quat(torch.tensor([[0., torch.pi/2, 0.], [0., torch.pi, 0.]]))
    action = torch.zeros(4, 29)
    _, probability, done = velocity_terms(
        s, action, action, torch.zeros(4, 3), torch.tensor([[-2., 2.]]).expand(29, -1),
        .02, torch.zeros(4), s[:, 3:7], torch.zeros(4, 3), **reward_inputs)
    assert done.tolist() == [False, True, False, True]
    expected = torch.sigmoid(torch.tensor([-.2, .2, -1/3, 1/3])/.05)
    torch.testing.assert_close(probability, expected)


def test_standing_pose_and_velocity_gates_leave_moving_legs_free(reward_inputs):
    s = torch.zeros(1, 71)
    s[:, 2], s[:, 6] = .78, 1.
    a, cmd = torch.zeros(1, 29), torch.zeros(1, 3)
    limits = torch.tensor([[-2., 2.]]).expand(29, -1)

    def reward(state):
        return velocity_terms(state, a, a, cmd, limits, .02, torch.zeros(1), state[:, 3:7],
                              torch.zeros(1, 3), **reward_inputs)[0]

    leg, arm, velocity = s.clone(), s.clone(), s.clone()
    leg[:, 13], arm[:, 13+15], velocity[:, 42] = .5, .5, 2.
    base = reward(s)
    torch.testing.assert_close(base-reward(leg), torch.tensor([.02*.5*.25]))
    torch.testing.assert_close(base-reward(arm), torch.tensor([.02*.5*.25]))
    torch.testing.assert_close(base-reward(velocity), torch.tensor([.02*.01*4]))
    cmd[:, 0] = .5
    base = reward(s)
    torch.testing.assert_close(base, reward(leg))
    torch.testing.assert_close(base, reward(velocity))
    torch.testing.assert_close(base-reward(arm), torch.tensor([.02*.1*.25]))
    # 原地转向不是站立，不能用全身静态姿态锁住腿。
    cmd[:, 0], cmd[:, 2] = 0., .4
    torch.testing.assert_close(reward(s), reward(leg))


def test_near_ground_slip_penalty_has_velocity_and_height_gradients(reward_inputs):
    s = torch.zeros(1, 71)
    s[:, 2], s[:, 6] = .78, 1.
    a, cmd = torch.zeros(1, 29), torch.zeros(1, 3)
    limits = torch.tensor([[-2., 2.]]).expand(29, -1)
    feet = reward_inputs['foot_position'].clone().requires_grad_()
    v = torch.tensor([[[.4, 0., 0.], [0., 0., 0.]]], requires_grad=True)
    kwargs = {**reward_inputs, 'foot_position': feet, 'foot_velocity': v}
    reward = velocity_terms(s, a, a, cmd, limits, .02, torch.zeros(1), s[:, 3:7],
                            torch.zeros(1, 3), **kwargs)[0]
    contact = torch.sigmoid(torch.tensor((.05-.035)/.02))
    torch.testing.assert_close(reward, torch.tensor([.08])-.02*.2*contact*.4**2)
    grad_p, grad_v = torch.autograd.grad(reward.sum(), (feet, v))
    assert grad_v[0, 0, 0] < 0 and grad_p[0, 0, 2] > 0
    assert grad_v[0, 1].count_nonzero() == 0


def test_velocity_reward_fullgraph_value_and_gradient_parity(reward_inputs):
    s = torch.zeros(1, 71)
    s[:, 2], s[:, 6], s[:, 7], s[:, 13] = .72, 1., .15, .2
    s.requires_grad_()
    a, cmd = torch.zeros(1, 29), torch.zeros(1, 3)
    limits = torch.tensor([[-2., 2.]]).expand(29, -1)
    quat = vector_quat(torch.tensor([[.1, .4, .2]])).requires_grad_()
    feet = reward_inputs['foot_position'].clone().requires_grad_()
    velocity = torch.full((1, 2, 3), .2, requires_grad=True)
    kwargs = {**reward_inputs, 'foot_position': feet, 'foot_velocity': velocity}
    args = (s, a, a, cmd, limits, .02, torch.zeros(1), quat, torch.zeros(1, 3))
    eager = velocity_terms(*args, **kwargs)
    compiled = torch.compile(velocity_terms, backend='aot_eager', fullgraph=True, dynamic=False)
    actual = compiled(*args, **kwargs)
    for value, expected in zip(actual, eager):
        torch.testing.assert_close(value, expected)
    inputs = (s, quat, feet, velocity)
    for value, expected in zip(torch.autograd.grad(actual[0].sum(), inputs),
                               torch.autograd.grad(eager[0].sum(), inputs)):
        torch.testing.assert_close(value, expected)


def test_feedback_batches_nominal_target_with_real_g1_fk(reward_config):
    robot = g1_29dof_w_object
    names = list(robot.dof_names)
    _, urdf = get_urdf_text_from_robot_config(robot)
    fk = Kinematics(**prepare_kinematics(urdf, names, list(robot.body_names)))

    def flat_heightmap(state, origins, frames):
        height = (origins[:, 2]-state[:, 2])[:, None, None, None]
        return torch.cat((height, torch.ones_like(height)), 1)

    task = SimpleNamespace(kinematics=fk, max_step_reward=.2, dt=.02, device='cpu',
        world_geometry=flat_heightmap,
        joint_limits=torch.tensor(list(zip(robot.dof_pos_lower_limit_list, robot.dof_pos_upper_limit_list))))
    nominal = torch.tensor([[robot.init_state.default_joint_angles[name] for name in names]], dtype=torch.float64)
    rollout = ImaginedRollout(None, None, configure_task(task, None, reward_config, names, nominal), observations=None)
    assert rollout.task.default_joint_pos.shape == (1, 29)
    assert rollout.task.default_joint_pos.dtype == torch.float32
    state = torch.zeros(4, 71)
    state[:, 2], state[:, 6], state[:, 13:42] = .78, 1., nominal.float()
    origins = torch.tensor([[0., 0., 0.], [10., -20., 2.], [0., 0., 0.], [0., 0., 0.]])
    state[:, :3] += origins
    state[2, 3:7] = vector_quat(torch.tensor([0., .4, 0.]))
    state[3, 42] = .2
    state.requires_grad_()
    action, command = torch.zeros(4, 29), torch.zeros(4, 3)
    args = (state, action, action, command, origins, torch.zeros(4, dtype=torch.long),
            fk.com[None].expand(4, -1, -1))
    expected = velocity_feedback(rollout.task, *args)
    assert all(value.shape == (4,) for value in expected)
    torch.testing.assert_close(expected[0][0], expected[0][1])
    assert expected[0][2] < expected[0][0]
    compiled = torch.compile(partial(velocity_feedback, rollout.task), fullgraph=True, dynamic=False, backend='aot_eager')
    actual = compiled(*args)
    for value, target in zip(actual, expected):
        torch.testing.assert_close(value, target)
    grad_eager = torch.autograd.grad(expected[0].sum(), state)[0]
    grad_compiled = torch.autograd.grad(actual[0].sum(), state)[0]
    assert torch.isfinite(grad_eager).all()
    torch.testing.assert_close(grad_compiled, grad_eager)


def test_imagination_encodes_cached_depth_once_then_predicts_future_latents():
    rollout = ImaginedRollout.__new__(ImaginedRollout)
    rollout.horizon = 7
    rollout.reference_commands = torch.zeros(20, 3)
    encoded, seen_latents = [], []

    def encode(depth):
        assert not torch.is_grad_enabled()
        assert depth.dtype == torch.float32
        encoded.append(depth.clone())
        return depth.flatten(1)

    def step(state, previous, history, latent, *args):
        seen_latents.append(float(latent[0, 0]))
        return (state+1., previous, history, state.detach(), state[:, 0],
                state[:, 0]*0., latent+10.)

    rollout.actor = SimpleNamespace(encode_depth=encode)
    rollout.task = SimpleNamespace(reference_sequence=lambda *args:
                                  {'frame': torch.arange(8)[:, None]},
                                  kinematics=lambda state, com: None)
    rollout.goal = lambda bodies, reference: torch.zeros(1, 67)
    rollout.command_step = step
    rollout.terminal_value = lambda state, *args: state
    batch = {key: torch.zeros(1, 1) for key in (
        'state', 'action', 'history', 'default_dof_pos', 'context', 'com_offsets',
        'env_origin', 'relative_body_target_pos', 'relative_body_target_quat')}
    batch.update(frame=torch.zeros(1, dtype=torch.long), goal_frame=torch.zeros(1, dtype=torch.long),
                 goal_end=torch.full((1,), 19), command=torch.zeros(1, 3),
                 command_from_reference=torch.zeros(1, dtype=torch.bool),
                 depth=torch.tensor([[[[.5]]]], dtype=torch.float16))
    obs, rewards, dones = rollout.imagine(batch, branch=1)
    assert len(encoded) == 1
    torch.testing.assert_close(encoded[0], batch['depth'].float())
    assert seen_latents == [.5+10*t for t in range(7)]
    assert not hasattr(rollout, 'camera')
    assert obs.shape[0] == 8 and rewards.shape == dones.shape == (7, 1)


def test_torso_and_feet_indices_use_fk_output_order(reward_config):
    fk = SimpleNamespace(names=['pelvis', 'torso_link', 'left_ankle_roll_link', 'right_ankle_roll_link'],
                         output_link_ids=torch.tensor([3, 0, 1, 2]))
    task = SimpleNamespace(kinematics=fk, max_step_reward=.2, dt=.02, device='cpu')
    rollout = ImaginedRollout(None, None, configure_task(task, None, reward_config, ['left_knee_joint', 'waist_yaw_joint'], torch.zeros(2)), observations=None)
    assert rollout.task.torso_index == 2 and rollout.task.foot_indices == [3, 0]
    assert rollout.task.upper_body_indices == [1] and rollout.value_max == (.2, .2)


class GradientRollout:
    """小动力学保留真实Policy和Learner，隔离参数冻结与分组累积。"""

    def __init__(self, actor):
        self.actor, self.model = actor, nn.Linear(29, 1, bias=False)
        nn.init.constant_(self.model.weight, .3)
        self.value_max = (1., 1.)

    def imagine(self, batch, branch):
        state = batch['state'][:, :1]
        observations, rewards = [state], []
        for _ in range(2):
            if branch:
                with torch.no_grad():
                    latent = self.actor.encode_depth(batch['depth'])
                action = self.actor.command_from_latent(batch['history'], batch['command'], latent.detach())
            else:
                action = self.actor.reference(batch['history'], batch['goal'])
            state = state+self.model(action)
            observations.append(state)
            rewards.append(state[:, 0])
        rewards = torch.stack(rewards)
        return torch.stack(observations), rewards, torch.zeros_like(rewards)


def make_learner(actor, microbatch):
    rollout = GradientRollout(actor)
    critics = nn.ModuleList([nn.Linear(1, 1), nn.Linear(1, 1)])
    for critic in critics:
        nn.init.constant_(critic.weight, .2)
        nn.init.zeros_(critic.bias)
    actor_opts = [[torch.optim.SGD(params, lr=.2)] for params in
                  ([p for module in actor.training_modules(0) for p in module.parameters()], [p for module in actor.training_modules(1) for p in module.parameters()])]
    critic_opts = [[torch.optim.SGD(critic.parameters(), lr=.01)] for critic in critics]
    result = learning.ImaginedLearner(rollout.actor, rollout.model, rollout, critics, actor_opts, critic_opts, critic_epochs=1, critic_minibatches=1, microbatch=microbatch)
    return result


@pytest.mark.parametrize('branch', [0, 1])
def test_learner_updates_only_selected_branch_and_microbatch_weight_is_exact(monkeypatch, branch):
    monkeypatch.setattr(learning, 'imagined_objective', learning.imagined_objective.__wrapped__)
    monkeypatch.setattr(learning, 'lambda_value_targets', learning.lambda_value_targets.__wrapped__)
    torch.manual_seed(29)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    first, second = make_learner(actor, 2), make_learner(copy.deepcopy(actor), 8)
    before = copy.deepcopy(actor.state_dict())
    before_model = copy.deepcopy(first.rollout.model.state_dict())
    before_critics = copy.deepcopy(first.critics.state_dict())
    batch = {'state': torch.randn(7, 1), 'history': torch.randn(7, 2, 93),
             'command': torch.randn(7, 3), 'goal': torch.randn(7, 67),
             'depth': torch.rand(7, 1, 58, 87)-.5}
    metrics = first.update_branch(batch, branch)
    second.update_branch(batch, branch)
    unchanged = ('reference_encoder.', 'decoder.', 'depth_encoder.') if branch else ('depth_encoder.', 'command_encoder.')
    changed = ('command_encoder.',) if branch else ('reference_encoder.', 'decoder.')
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(value, second.rollout.actor.state_dict()[name], atol=2e-7, rtol=1e-6)
        if name.startswith(unchanged):
            torch.testing.assert_close(value, before[name], atol=0., rtol=0.)
    for prefix in changed:
        assert any(not torch.equal(value, before[name]) for name, value in actor.state_dict().items()
                   if name.startswith(prefix))
    for name, value in first.rollout.model.state_dict().items():
        torch.testing.assert_close(value, before_model[name], atol=0., rtol=0.)
    for name, value in first.critics.state_dict().items():
        torch.testing.assert_close(value, second.critics.state_dict()[name], atol=2e-7, rtol=1e-6)
        if name.startswith(str(1-branch)+'.'):
            torch.testing.assert_close(value, before_critics[name], atol=0., rtol=0.)
    assert all(parameter.requires_grad for parameter in actor.parameters())
    assert all(parameter.grad is None for parameter in first.rollout.model.parameters())
    assert metrics[('command' if branch else 'reference')+'_actor_grad_norm'] > 0.


def test_tail_batches_keep_compiled_value_targets_at_fixed_size(monkeypatch):
    monkeypatch.setattr(learning, 'imagined_objective', learning.imagined_objective.__wrapped__)
    graphs, shapes = [], []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(learning.lambda_value_targets.__wrapped__, backend=backend,
                             fullgraph=True, dynamic=False)

    def targets(rewards, dones, values, gamma, lam):
        shapes.append((rewards.shape, dones.shape, values.shape))
        return compiled(rewards, dones, values, gamma, lam)

    monkeypatch.setattr(learning, 'lambda_value_targets', targets)
    torch.manual_seed(31)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    learner = make_learner(actor, microbatch=4)
    batch = {'state': torch.randn(15, 1), 'history': torch.randn(15, 2, 93),
             'command': torch.randn(15, 3), 'goal': torch.randn(15, 67),
             'depth': torch.rand(15, 1, 58, 87)-.5}
    learner.update_branch(batch, branch=1)
    learner.update_branch(batch, branch=1)
    assert len(shapes) == 8
    assert all(shape == ((2, 4), (2, 4), (3, 4)) for shape in shapes)
    assert len(graphs) == 1


def test_real_latent_alignment_and_imagination_share_one_update(monkeypatch):
    monkeypatch.setattr(learning, 'imagined_objective', learning.imagined_objective.__wrapped__)
    monkeypatch.setattr(learning, 'lambda_value_targets', learning.lambda_value_targets.__wrapped__)
    torch.manual_seed(101)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    with torch.no_grad():
        actor.decoder[-1].weight.mul_(20.)
    first, second = make_learner(actor, 2), make_learner(copy.deepcopy(actor), 8)
    first.alignment_weight = second.alignment_weight = .7
    imagined = {'state': torch.randn(7, 1), 'history': torch.randn(7, 2, 93),
                'command': torch.randn(7, 3), 'goal': torch.randn(7, 67),
                'depth': torch.rand(7, 1, 58, 87)-.5}
    real = {'history': torch.randn(5, 2, 93), 'command': torch.randn(5, 3),
            'depth': torch.rand(5, 1, 58, 87)-.5,
            'goal': torch.randn(5, 67, requires_grad=True),
            'reference_valid': torch.tensor([True, False, True, False, True])}
    with torch.no_grad():
        target = actor.reference_latent(real['goal'])
        expected_align = (actor.command_latent(real['history'], real['command'], actor.encode_depth(real['depth']))-
                       target).square().mean(-1)[real['reference_valid']].mean()
        real['goal'][~real['reference_valid']] = float('nan')
    before = copy.deepcopy(actor.state_dict())
    model_before = copy.deepcopy(first.rollout.model.state_dict())
    optimizer = first.actor_optimizers[1][0]
    step = optimizer.step
    calls = []

    def counted_step(*args, **kwargs):
        calls.append(1)
        return step(*args, **kwargs)

    monkeypatch.setattr(optimizer, 'step', counted_step)
    metrics = first.update_branch(imagined, branch=1, alignment_batch=real)
    second.update_branch(imagined, branch=1, alignment_batch=real)
    assert calls == [1]
    assert metrics['command_latent_alignment_loss'] == pytest.approx(float(expected_align), rel=1e-6)
    assert metrics['reference_valid_fraction'] == pytest.approx(.6)
    assert real['goal'].grad is None
    assert all(torch.isfinite(p.grad).all() for p in [p for module in actor.training_modules(1) for p in module.parameters()])
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(value, second.rollout.actor.state_dict()[name], atol=2e-7, rtol=1e-6)
        if name.startswith(('decoder.', 'reference_encoder.')):
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    for prefix in ('depth_encoder.', 'command_encoder.'):
        assert any(not torch.equal(value, before[name]) for name, value in actor.state_dict().items()
                   if name.startswith(prefix))
    for name, value in first.rollout.model.state_dict().items():
        torch.testing.assert_close(value, model_before[name], atol=0, rtol=0)
    assert all(p.grad is None for p in actor.reference_encoder.parameters())


def test_no_valid_reference_preserves_cnn_parameters_and_existing_optimizer_momentum(monkeypatch):
    monkeypatch.setattr(learning, 'imagined_objective', learning.imagined_objective.__wrapped__)
    monkeypatch.setattr(learning, 'lambda_value_targets', learning.lambda_value_targets.__wrapped__)
    torch.manual_seed(103)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    learner = make_learner(actor, 2)
    optimizer = torch.optim.Adam([p for module in actor.training_modules(1) for p in module.parameters()], lr=.003, weight_decay=.1)
    learner.actor_optimizers[1] = [optimizer]
    imagined = {'state': torch.randn(3, 1), 'history': torch.randn(3, 2, 93),
                'command': torch.randn(3, 3), 'goal': torch.randn(3, 67),
                'depth': torch.rand(3, 1, 58, 87)-.5}
    real = {'history': torch.randn(3, 2, 93), 'command': torch.randn(3, 3),
            'depth': torch.rand(3, 1, 58, 87)-.5, 'goal': torch.randn(3, 67),
            'reference_valid': torch.ones(3, dtype=torch.bool)}
    learner.update_branch(imagined, branch=1, alignment_batch=real)
    cnn_before = copy.deepcopy(actor.depth_encoder.state_dict())
    command_before = copy.deepcopy(actor.command_encoder.state_dict())
    momentum_before = {p: copy.deepcopy(optimizer.state[p]) for p in actor.depth_encoder.parameters()}
    assert all(state['exp_avg'].abs().sum() > 0 for state in momentum_before.values())
    real['reference_valid'].zero_()
    real['goal'].fill_(float('nan'))
    metrics = learner.update_branch(imagined, branch=1, alignment_batch=real)
    assert metrics['command_latent_alignment_loss'] == metrics['reference_valid_fraction'] == 0.
    assert all(p.grad is None for p in actor.depth_encoder.parameters())
    for name, value in actor.depth_encoder.state_dict().items():
        torch.testing.assert_close(value, cnn_before[name], atol=0, rtol=0)
    for p, saved in momentum_before.items():
        for name, value in saved.items():
            torch.testing.assert_close(optimizer.state[p][name], value, atol=0, rtol=0)
    assert any(not torch.equal(value, command_before[name])
               for name, value in actor.command_encoder.state_dict().items())


def test_latent_alignment_loss_compiles_with_invalid_reference_goals_masked_before_math():
    torch.manual_seed(107)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    learner = make_learner(actor, 4)
    batch = {'history': torch.randn(4, 2, 93), 'command': torch.randn(4, 3),
             'depth': torch.rand(4, 1, 58, 87, requires_grad=True),
             'goal': torch.randn(4, 67),
             'reference_valid': torch.tensor([True, False, True, False])}
    batch['goal'][~batch['reference_valid']] = float('nan')
    params = tuple([p for module in actor.training_modules(1) for p in module.parameters()])
    with learning.frozen_parameters(actor.decoder, actor.reference_encoder):
        expected = learning.latent_alignment_loss(learner.actor, batch)
        expected_grad = torch.autograd.grad(expected.sum(), (*params, batch['depth']))
        compiled = torch.compile(partial(learning.latent_alignment_loss.__wrapped__, learner.actor), fullgraph=True, backend='aot_eager')
        actual = compiled(batch)
        actual_grad = torch.autograd.grad(actual.sum(), (*params, batch['depth']))
    torch.testing.assert_close(actual, expected)
    assert actual[~batch['reference_valid']].count_nonzero() == 0
    assert actual_grad[-1][~batch['reference_valid']].count_nonzero() == 0
    for value, target in zip(actual_grad, expected_grad):
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value, target)


def test_latent_alignment_recomputes_current_reference_target_with_stop_gradient():
    torch.manual_seed(109)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    with torch.no_grad():
        actor.decoder[-1].weight.mul_(20.)
    learner = make_learner(actor, 4)
    batch = {'history': torch.randn(4, 2, 93), 'command': torch.randn(4, 3),
             'depth': torch.rand(4, 1, 58, 87), 'goal': torch.randn(4, 67, requires_grad=True),
             'reference_valid': torch.ones(4, dtype=torch.bool)}
    compiled = torch.compile(partial(learning.latent_alignment_loss.__wrapped__, learner.actor), fullgraph=True, backend='aot_eager')
    # 即使参考编码器仍允许梯度，在线参考目标也必须停止梯度。
    actor.decoder.requires_grad_(False)
    loss_before = compiled(batch)
    with torch.no_grad():
        target_before = actor.reference_latent(batch['goal'])
        expected_before = (actor.command_latent(batch['history'], batch['command'], actor.encode_depth(batch['depth']))-
                           target_before).square().mean(-1)
    torch.testing.assert_close(loss_before, expected_before)
    target_inputs = (*actor.reference_encoder.parameters(), batch['goal'])
    target_grads = torch.autograd.grad(loss_before.sum(), target_inputs, allow_unused=True)
    assert all(value is None for value in target_grads)
    with torch.no_grad():
        actor.reference_encoder[-2].bias.add_(torch.linspace(-1., 1., actor.latent_dim))
        target_after = actor.reference_latent(batch['goal'])
        expected_after = (actor.command_latent(batch['history'], batch['command'], actor.encode_depth(batch['depth']))-
                          target_after).square().mean(-1)
    loss_after = compiled(batch)
    assert not torch.allclose(target_after, target_before)
    assert not torch.allclose(loss_after, loss_before)
    torch.testing.assert_close(loss_after, expected_after)
    params = tuple([p for module in actor.training_modules(1) for p in module.parameters()])
    gradients = torch.autograd.grad(loss_after.sum(), params)
    assert all(torch.isfinite(value).all() for value in gradients)
    assert sum(value.abs().sum() for value in gradients) > 0


def test_alignment_compares_motion_latents_independently_of_control_decoder():
    torch.manual_seed(113)
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,))
    learner = make_learner(actor, 2)
    batch = dict(history=torch.randn(2, 2, 93), command=torch.randn(2, 3),
                 depth=torch.rand(2, 1, 58, 87), goal=torch.randn(2, 67),
                 reference_valid=torch.ones(2, dtype=torch.bool))
    loss_before = learning.latent_alignment_loss(learner.actor, batch)
    grads = torch.autograd.grad(loss_before.sum(), tuple(actor.decoder.parameters()), allow_unused=True)
    assert all(grad is None for grad in grads)
    with torch.no_grad():
        for parameter in actor.decoder.parameters():
            parameter.add_(7.)
    torch.testing.assert_close(learning.latent_alignment_loss(learner.actor, batch), loss_before, atol=0., rtol=0.)


@pytest.mark.parametrize('batch_size', [16, 512])
@pytest.mark.parametrize('precision', ['highest', 'high'])
def test_cuda_latent_alignment_fullgraph_preserves_gradients_and_frozen_modules(batch_size,
                                                                                precision,
                                                                                record_property):
    """正式网络尺寸与 TF32 设置下，对照真实 Inductor 的潜变量对齐前反向。"""
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for the actual Inductor consistency loss')
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(127)
    torch.set_float32_matmul_precision(precision)
    torch.backends.cuda.matmul.allow_tf32 = precision == 'high'
    torch.backends.cudnn.allow_tf32 = precision == 'high'
    actor = Policy().cuda()
    learner = learning.ImaginedLearner.__new__(learning.ImaginedLearner)
    learner.actor = actor
    valid = torch.arange(batch_size, device='cuda') % 3 != 1
    goal = torch.randn(batch_size, 67, device='cuda')
    goal[~valid] = float('nan')
    batch = dict(history=torch.randn(batch_size, 10, 93, device='cuda'),
                 command=torch.randn(batch_size, 3, device='cuda'),
                 depth=torch.rand(batch_size, 1, 58, 87, device='cuda')-.5,
                 goal=goal.requires_grad_(), reference_valid=valid)
    batch['depth'].requires_grad_()
    parameters = tuple([p for module in actor.training_modules(1) for p in module.parameters()])
    inputs = (*parameters, batch['depth'], batch['goal'])
    before = {name: value.detach().clone() for name, value in actor.named_parameters()}
    eager = partial(learning.latent_alignment_loss.__wrapped__, learner.actor)
    optimizer = torch.optim.Adam(parameters, lr=3e-4)
    with learning.frozen_parameters(actor.decoder, actor.reference_encoder):
        expected = eager(batch)
        expected_grad = torch.autograd.grad(expected.sum()/valid.sum(), inputs, allow_unused=True)
        actual = learning.latent_alignment_loss(learner.actor, batch)
        actual_grad = torch.autograd.grad(actual.sum()/valid.sum(), inputs, allow_unused=True)
        assert actual[~valid].count_nonzero() == 0
        assert actual_grad[-2][~valid].count_nonzero() == 0
        assert actual_grad[-1] is expected_grad[-1] is None
        loss_error = ((actual-expected).norm()/expected.norm()).item()
        errors, max_errors = [], []
        for value, target in zip(actual_grad[:-1], expected_grad[:-1]):
            assert torch.isfinite(value).all()
            error = (value-target).norm()/target.norm().clamp_min(1e-30)
            errors.append(error.item())
            max_errors.append(((value-target).abs().max()/target.abs().max().clamp_min(1e-30)).item())
        record_property('batch_size', batch_size)
        record_property('precision', precision)
        record_property('loss_relative_l2', loss_error)
        record_property('gradient_max_relative_l2', max(errors))
        record_property('gradient_max_scaled_absolute', max(max_errors))
        # TF32 在两个潜变量相减后会放大相对舍入误差；严格 FP32 另行对照。
        tolerance = 5e-3 if precision == 'high' else 1e-4
        assert loss_error < tolerance
        assert max(errors) < tolerance
        assert max(max_errors) < tolerance
        for parameter, grad in zip(parameters, actual_grad):
            parameter.grad = grad
        optimizer.step()
    for prefix in ('depth_encoder.', 'command_encoder.'):
        assert any(not torch.equal(value, before[name]) for name, value in actor.named_parameters()
                   if name.startswith(prefix))
    for name, value in actor.named_parameters():
        if name.startswith(('reference_encoder.', 'decoder.')):
            assert value.grad is None
            torch.testing.assert_close(value, before[name], atol=0., rtol=0.)
    record_property('peak_allocated_mib', torch.cuda.max_memory_allocated()/2**20)
    record_property('peak_reserved_mib', torch.cuda.max_memory_reserved()/2**20)


def test_failure_keeps_terminal_reward_and_masks_later_actor_rewards():
    rewards = torch.tensor([[1.], [2.], [300.]], requires_grad=True)
    dones = torch.tensor([[0.], [1.], [0.]])
    terminal = torch.tensor([400.], requires_grad=True)
    objective = learning.imagined_objective.__wrapped__(rewards, dones, terminal, .9)
    torch.testing.assert_close(objective, torch.tensor([2.8]))
    grad_rewards, grad_terminal = torch.autograd.grad(objective.sum(), (rewards, terminal))
    torch.testing.assert_close(grad_rewards, torch.tensor([[1.], [.9], [0.]]))
    assert grad_terminal.count_nonzero() == 0
