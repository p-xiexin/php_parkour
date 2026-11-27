"""缓存视觉起点、逐步编译的完整 BPTT 及策略/视觉学习的梯度边界。"""
from wbt_training.supermimic.tests.helpers import configure_task
from wbt_training.supermimic.env.reward import transition_terms, tracking_errors, termination_probability, velocity_feedback
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from holosoma.config_types.observation import ObservationManagerCfg

from wbt_training.supermimic.training import learner as learning
from wbt_training.supermimic.training.trainer import Trainer
from wbt_training.supermimic.training.imagination import ImaginedRollout
from wbt_training.supermimic.env.task import TensorTask
from wbt_training.supermimic.training.learner import ImaginedLearner, frozen_parameters
from wbt_training.supermimic.policy.loss import imagined_objective
from wbt_training.supermimic.policy.model import Policy
from wbt_training.supermimic.env.observations import PolicyObservations, observation_groups
from wbt_training.supermimic.world_model.model import WorldModel, from_reference_state, normalize_context, to_reference_state
from wbt_training.supermimic.tests.test_dual_learning import reward_config


class SimpleBodies(nn.Module):
    """小型连续几何，用真实观测、奖励和物理网络检查整段计算图。"""
    names = ['torso_link', 'left_ankle_roll_link', 'right_ankle_roll_link']
    output_link_ids = torch.arange(3)

    def forward(self, state, com):
        offset = state.new_tensor([[0., 0., 0.], [0., .1, -.74], [0., -.1, -.74]])
        p_w = state[:, None, :3]+offset[None]
        quat_wb = state[:, None, 3:7].expand(-1, 3, -1)
        return p_w, quat_wb, state[:, None, 7:10].expand(-1, 3, -1), state[:, None, 10:13].expand(-1, 3, -1)


def latent_case(reward_config, horizon=4):
    torch.manual_seed(73)
    B = 2

    def terrain(state, origins, frames):
        h = (origins[:, 2]-state[:, 2])[:, None, None, None].expand(-1, 1, 15, 23)
        return torch.cat((h, torch.ones_like(h)), 1)

    actor = Policy(history_length=2, depth_dim=4, latent_dim=4, encoder_hidden=(8,),
                   decoder_hidden=(8,))
    model = WorldModel(hidden=(12,), depth_dim=4, depth_hidden=(8,)).eval()
    task = SimpleNamespace(kinematics=SimpleBodies(), world_geometry=terrain, device='cpu',
        anchor_id=0, dt=.02, action_clip=10., action_scales=torch.full((1, 29), .25),
        joint_limits=torch.tensor([[-2., 2.]]).expand(29, -1), max_step_reward=.2)
    task.body_ids, task.tracking_ee_indices = [0, 1, 2], [1, 2]
    task.gravity = torch.tensor([[0., 0., -1.]])
    task.termination_thresholds = (.3, .8, .3)
    task.reward_cfg = {name: SimpleNamespace(weight=1., params={'sigma': .5}) for name in
        ('motion_global_ref_position_error_exp', 'motion_global_ref_orientation_error_exp',
         'motion_relative_body_position_error_exp', 'motion_relative_body_orientation_error_exp',
         'motion_global_body_lin_vel', 'motion_global_body_ang_vel')}
    task.reward_cfg.update(action_rate_l2=SimpleNamespace(weight=-.1, params={}),
                           limits_dof_pos=SimpleNamespace(weight=-.1, params={}))
    for name in ('aligned_reference',):
        setattr(task, name, getattr(TensorTask, name).__get__(task))
    observations = PolicyObservations(ObservationManagerCfg(groups=observation_groups()))
    commands = torch.randn(64, 3)*.1
    rollout = ImaginedRollout(actor, model, configure_task(task, commands, reward_config, ['knee'] * 12 + ['shoulder'] * 17, torch.zeros(1, 29)), observations=observations, horizon=horizon)
    # CPU fixture 保持 eager；编译对照只替换这一个控制步。
    rollout.command_step = ImaginedRollout.command_step.__wrapped__.__get__(rollout)
    s = torch.randn(B, 71)*.01
    s[:, 2], s[:, 3:7] = .78, torch.tensor([0., 0., 0., 1.])
    batch = dict(state=s.requires_grad_(), action=torch.randn(B, 29)*.01,
        history=torch.randn(B, 2, 93, requires_grad=True), default_dof_pos=torch.zeros(B, 29),
        context=torch.cat((torch.full((B, 1), .75), torch.zeros(B, 32)), 1),
        com_offsets=torch.zeros(B, 3, 3), env_origin=torch.zeros(B, 3),
        frame=torch.zeros(B, dtype=torch.long), goal_frame=torch.zeros(B, dtype=torch.long),
        goal_end=torch.full((B,), 63), command=torch.tensor([[.3, .1, .05], [0., 0., 0.]]),
        command_from_reference=torch.tensor([True, False]),
        reference_active=torch.ones(B, dtype=torch.bool),
        depth=(torch.rand(B, 1, 58, 87)-.5).half())
    ref = dict(frame=torch.arange(horizon+1)[:, None].expand(-1, B),
        joint_pos=torch.zeros(horizon+1, B, 29), joint_vel=torch.zeros(horizon+1, B, 29),
        ref_pos_w=s.detach()[None, :, :3].expand(horizon+1, -1, -1),
        ref_quat_w=s.detach()[None, :, 3:7].expand(horizon+1, -1, -1))
    body_state = task.kinematics(s.detach(), batch['com_offsets'])
    for name, value in zip(('body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w'), body_state):
        ref[name] = value[None].expand(horizon+1, *value.shape)
    batch['relative_body_target_pos'], batch['relative_body_target_quat'] = task.aligned_reference(
        {name: value[0] for name, value in ref.items()}, body_state)
    task.reference_sequence = lambda *args: ref
    return rollout, batch, ref


@pytest.mark.parametrize('device,bf16', [('cpu', False), ('cuda', False), ('cuda', True)])
@pytest.mark.parametrize('compiled', [False, True])
def test_shared_inputs_match_separate_predictions_and_gradients(reward_config, device, bf16, compiled):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    rollout, batch, _ = latent_case(reward_config)
    model = rollout.model.to(device)
    model.use_bf16 = bf16
    torch.nn.init.normal_(model.depth_dynamics[-1].weight, std=.02)
    args = tuple(batch[name].detach().to(device).requires_grad_() for name in
                 ('state', 'action', 'context', 'env_origin'))
    z_depth = torch.randn(2, model.depth_dim, device=device, requires_grad=True)
    frames = batch['frame'].to(device)
    goal = torch.randn(2, 67, device=device)

    def separate(state, targets, context, origins, depth):
        # 独立保留重构前的三次编码作为数值对照，不调用新的共享接口。
        terrain = rollout.task.world_geometry(state, origins, frames)
        obs_v = torch.cat((model.canonical(to_reference_state(state)), context,
                           model.terrain_encoder(terrain).float(), goal), -1).detach()
        s_wm = to_reference_state(state)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            z = torch.cat((model.state_normalizer(model.canonical(s_wm)),
                           model.action_normalizer(targets), normalize_context(context),
                           model.terrain_encoder(terrain)), -1)
            delta = model.dynamics(z)
        following = from_reference_state(model.integrate(s_wm, delta.float()))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            z = torch.cat((model.state_normalizer(model.canonical(to_reference_state(state))),
                           model.action_normalizer(targets), normalize_context(context),
                           model.terrain_encoder(terrain)), -1)
            dz = model.depth_dynamics(torch.cat((z, (depth-model.depth_mean)/model.depth_std), -1))
        return following, depth+dz.float()*model.depth_delta_std, obs_v

    def shared(state, targets, context, origins, depth):
        s_wm, z, obs_v = rollout.step_inputs(state, targets, origins, frames, context, goal)
        return model(s_wm, z), model.predict_depth(z, depth), obs_v.detach()

    params = (*args, z_depth, *model.parameters())
    expected = separate(*args, z_depth)
    expected_grad = torch.autograd.grad(expected[0].square().mean()+expected[1].square().mean(), params)
    seen = []
    hook = model.terrain_encoder.register_forward_hook(lambda *unused: seen.append(1))
    try:
        actual = shared(*args, z_depth)
    finally:
        hook.remove()
    assert len(seen) == (2 if bf16 else 1)
    if compiled:
        actual = torch.compile(shared, fullgraph=True, dynamic=False,
                               options={'triton.cudagraphs': False})(*args, z_depth)
    actual_grad = torch.autograd.grad(actual[0].square().mean()+actual[1].square().mean(), params)
    assert not actual[2].requires_grad
    # BF16 的独立 GEMM 梯度与合并反传允许低精度舍入差异。
    atol, rtol = (3e-3, 3e-2) if bf16 else (3e-5, 3e-4)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


def test_command_reward_and_critic_condition_on_episode_task(reward_config):
    rollout, batch, ref_seq = latent_case(reward_config, horizon=3)
    ref = {name: value[0] for name, value in ref_seq.items()}
    relative = (batch['relative_body_target_pos'], batch['relative_body_target_quat'])
    mode = batch['command_from_reference']
    with torch.no_grad():
        z = rollout.actor.encode_depth(batch['depth'].float())
        output = rollout.command_step(batch['state'], batch['action'], batch['history'], z,
            batch['default_dof_pos'], batch['context'], batch['com_offsets'], batch['command'],
            batch['env_origin'], batch['frame'], ref, mode, relative)
        s_next, a, _, obs_v, r, prob_done, _ = output
        bodies = rollout.task.kinematics(s_next, batch['com_offsets'])
        r_ref, _ = transition_terms(rollout.task, s_next, a, batch['action'], batch['default_dof_pos'], ref, batch['com_offsets'], relative, bodies)
        e_track = tracking_errors(rollout.task, s_next, ref, batch['com_offsets'], bodies, relative)
        prob_ref = termination_probability(rollout.task, e_track)
        r_vel, prob_vel, _ = velocity_feedback(rollout.task, s_next, a, batch['action'], batch['command'], batch['env_origin'], batch['frame'], batch['com_offsets'], bodies)
        g_ref = rollout.goal(rollout.task.kinematics(batch['state'], batch['com_offsets']), ref)
    torch.testing.assert_close(r, torch.where(mode, r_ref, r_vel))
    torch.testing.assert_close(prob_done, torch.where(mode, prob_ref, prob_vel))
    assert obs_v.shape == (2, 204)
    torch.testing.assert_close(obs_v[:, -71:-68], batch['command'])
    torch.testing.assert_close(obs_v[:, -68], mode.float())
    torch.testing.assert_close(obs_v[:, -67:], torch.where(mode[:, None], g_ref, 0.))
    assert rollout.value_max[1] >= rollout.task.max_step_reward


def test_command_imagination_starts_respect_reference_end_without_restricting_random_tasks(reward_config):
    rollout, _, _ = latent_case(reward_config, horizon=3)
    rollout.task.max_episode_steps = 100
    replay = SimpleNamespace(size=1, fields={
        'frame': torch.zeros(1, 4, dtype=torch.long),
        'branch': torch.ones(1, 4, dtype=torch.long),
        'observation_valid': torch.ones(1, 4, dtype=torch.bool),
        'episode_step': torch.zeros(1, 4, dtype=torch.long),
        'command_from_reference': torch.tensor([[True, True, True, False]]),
        'reference_active': torch.tensor([[True, True, False, False]]),
        'goal_frame': torch.tensor([[0, 3, 0, 4]]),
        'goal_end': torch.full((1, 4), 4),
    })

    masks = []

    def sample(batch_size, allowed, **kwargs):
        assert 'reference_active' in kwargs['fields']
        assert 'relative_body_target_pos' in kwargs['fields']
        masks.append(allowed)
        return {'state': torch.zeros(batch_size, 71)}

    replay.sample_starts = sample
    runner = Trainer.__new__(Trainer)
    runner.replay, runner.rollout, runner.actor, runner.task, runner.device = replay, rollout, rollout.actor, rollout.task, "cpu"
    runner.task.start_mask = TensorTask.start_mask.__get__(runner.task)
    runner.sample_policy(4, 1)
    assert torch.stack(masks).any(0).tolist() == [[True, False, False, True]]


@pytest.mark.parametrize('horizon,backend', [(3, 'aot_eager'), (32, 'count')])
def test_step_compilation_preserves_full_rollout_values_gradients_and_rng(reward_config, horizon, backend):
    rollout, batch, ref = latent_case(reward_config, horizon)
    with torch.no_grad():
        z_depth = rollout.actor.encode_depth(batch['depth'].float())
    z_depth.requires_grad_()
    eager_step = rollout.command_step
    graphs = []

    def count(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled_step = torch.compile(eager_step, backend=count if backend == 'count' else backend,
                                  fullgraph=True, dynamic=False)
    actor = rollout.actor
    with frozen_parameters(rollout.model, actor.decoder, actor.reference_encoder):
        params = tuple(actor.command_encoder.parameters())
        inputs = (batch['state'], batch['history'], z_depth, *params)
        torch.manual_seed(89)
        expected = rollout.imagine_command(batch, ref, z_depth)
        rng = torch.get_rng_state()
        rollout.command_step = compiled_step
        torch.manual_seed(89)
        actual = rollout.imagine_command(batch, ref, z_depth)
        assert torch.equal(torch.get_rng_state(), rng)
        for value, target in zip(actual, expected):
            torch.testing.assert_close(value, target, atol=2e-6, rtol=2e-5)

        def objective(output):
            obs_v, r, prob_done = output
            return imagined_objective.__wrapped__(r, prob_done, obs_v[-1, :, 0], .99).sum()

        expected_grad = torch.autograd.grad(objective(expected), inputs, allow_unused=True, retain_graph=True)
        actual_grad = torch.autograd.grad(objective(actual), inputs, allow_unused=True, retain_graph=True)
        # 视觉在 Actor 边界停止梯度，但物理状态、本体历史和指令网络仍受策略目标训练。
        assert expected_grad[2] is None
        assert actual_grad[2] is None or torch.count_nonzero(actual_grad[2]) == 0
        for value, target in zip(actual_grad, expected_grad):
            if target is not None:
                assert torch.isfinite(value).all()
                torch.testing.assert_close(value, target, atol=5e-6, rtol=5e-5)
        assert actual_grad[0].abs().sum() > 0 and actual_grad[1].abs().sum() > 0
        assert sum(g.abs().sum() for g in actual_grad[3:]) > 0
        # 只用末步奖励，确认梯度能穿过全部控制步回到起点，而非只训练早期奖励。
        expected_tail = torch.autograd.grad(expected[1][-1].sum(), inputs[:2])
        actual_tail = torch.autograd.grad(actual[1][-1].sum(), inputs[:2])
        for value, target in zip(actual_tail, expected_tail):
            torch.testing.assert_close(value, target, atol=5e-6, rtol=5e-5)
        assert actual_tail[0].abs().sum() > 0
        compiled_graphs = len(graphs)
        rollout.imagine_command(batch, ref, z_depth)
    if backend == 'count':
        # 起点和递归输出可以有不同梯度/layout；图数不随32步增长，下一轮复用。
        assert 1 <= compiled_graphs <= 3
        assert len(graphs) == compiled_graphs


def test_command_update_changes_only_command_encoder(reward_config, monkeypatch):
    rollout, batch, _ = latent_case(reward_config, horizon=3)
    actor = rollout.actor
    critics = nn.ModuleList([nn.Linear(200, 1), nn.Linear(204, 1)])
    actor_opts = [[torch.optim.SGD(params, lr=.03)] for params in
                  ([p for module in actor.training_modules(0) for p in module.parameters()], [p for module in actor.training_modules(1) for p in module.parameters()])]
    critic_opts = [[torch.optim.SGD(critic.parameters(), lr=.01)] for critic in critics]
    learner = ImaginedLearner(rollout.actor, rollout.model, rollout, critics, actor_opts, critic_opts, critic_epochs=1, critic_minibatches=1, microbatch=2)
    monkeypatch.setattr(learning, 'critic_loss', learning.critic_loss.__wrapped__)
    monkeypatch.setattr(learning, 'imagined_objective', learning.imagined_objective.__wrapped__)
    monkeypatch.setattr(learning, 'lambda_value_targets', learning.lambda_value_targets.__wrapped__)
    before = {name: value.clone() for name, value in actor.state_dict().items()}
    metrics = learner.update_branch(batch, 1)
    changed = []
    for name, value in actor.state_dict().items():
        if name.startswith('command_encoder.'):
            changed.append(not torch.equal(value, before[name]))
        else:
            torch.testing.assert_close(value, before[name], atol=0., rtol=0.)
    assert any(changed) and metrics['command_actor_grad_norm'] > 0
    assert all(p.grad is None for p in actor.depth_encoder.parameters())
    assert all(p.grad is None for p in rollout.model.parameters())


def test_cuda_step_inductor_preserves_full_horizon_forward_backward_twice(reward_config):
    """GPU 工程检查；复用单步编译执行完整32步及两次反传，不评价训练收敛。"""
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for the actual Inductor rollout')
    rollout, batch, ref = latent_case(reward_config, horizon=32)
    actor, model, task = rollout.actor, rollout.model, rollout.task
    actor.cuda()
    model.cuda()
    task.kinematics.cuda()
    task.device = 'cuda'
    task.action_scales = task.action_scales.cuda()
    task.joint_limits = task.joint_limits.cuda()
    task.gravity = task.gravity.cuda()
    rollout.task.default_joint_pos = rollout.task.default_joint_pos.cuda()
    rollout.reference_commands = rollout.reference_commands.cuda()
    # CPU 与 GPU 编译后随机数生成不同；此处隔离数值/梯度，噪声等价由 CPU 测试覆盖。
    groups = {name: replace(cfg, enable_noise=False)
              for name, cfg in observation_groups().items()}
    rollout.observations = PolicyObservations(ObservationManagerCfg(groups=groups))
    batch = {name: value.detach().cuda().requires_grad_(value.requires_grad)
             for name, value in batch.items()}
    ref = {name: value.cuda() for name, value in ref.items()}
    eager_step = rollout.command_step
    # 使用正式编译选项，覆盖 PyTorch 2.7 的 inplace buffer 调度规避。
    compiled_step = ImaginedRollout.command_step.__get__(rollout)

    def objective(output):
        obs_v, r, prob_done = output
        return imagined_objective.__wrapped__(r, prob_done, obs_v[-1, :, 0], .99).sum()

    with frozen_parameters(model, actor.decoder, actor.reference_encoder):
        for repeat in range(2):
            # 改变起点，确保第二次使用新数据而不是编译时捕获的值。
            with torch.no_grad():
                batch['state'][:, 7].add_(.01*repeat)
                z_depth = actor.encode_depth(batch['depth'].float())
            z_depth.requires_grad_()
            params = tuple(actor.command_encoder.parameters())
            inputs = (batch['state'], batch['history'], z_depth, *params)
            rollout.command_step = eager_step
            expected = rollout.imagine_command(batch, ref, z_depth)
            expected_grad = torch.autograd.grad(objective(expected), inputs, allow_unused=True)
            rollout.command_step = compiled_step
            actual = rollout.imagine_command(batch, ref, z_depth)
            actual_grad = torch.autograd.grad(objective(actual), inputs, allow_unused=True)
            for value, target in zip(actual, expected):
                torch.testing.assert_close(value, target, atol=3e-4, rtol=5e-4)
            assert expected_grad[2] is None
            assert actual_grad[2] is None or torch.count_nonzero(actual_grad[2]) == 0
            for value, target in zip(actual_grad, expected_grad):
                if target is not None:
                    assert torch.isfinite(value).all()
                    torch.testing.assert_close(value, target, atol=5e-4, rtol=2e-3)
            assert actual_grad[0].abs().sum() > 0
            assert actual_grad[1].abs().sum() > 0
            assert sum(value.abs().sum() for value in actual_grad[3:]) > 0
            assert all(p.grad is None for p in actor.depth_encoder.parameters())
            assert all(p.grad is None for p in model.parameters())
