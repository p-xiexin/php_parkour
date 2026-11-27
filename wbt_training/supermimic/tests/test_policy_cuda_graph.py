"""正式 CUDA Graph 更新的数值、状态、流衔接与随机性对照。"""
import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from holosoma.config_types.observation import ObservationManagerCfg

from wbt_training.supermimic.tests.helpers import configure_task, reference_parameter_groups
from wbt_training.supermimic.training import learner as learning
from wbt_training.supermimic.training.imagination import ImaginedRollout
from wbt_training.supermimic.training.learner import ImaginedLearner
from wbt_training.supermimic.utils.optimizer import mlp_optimizers
from wbt_training.supermimic.policy.model import Policy
from wbt_training.supermimic.env.observations import PolicyObservations, observation_groups
from wbt_training.supermimic.world_model.model import WorldModel
from wbt_training.supermimic.tests import policy_update_reference as reference
from wbt_training.supermimic.tests.test_dual_learning import reward_config
from wbt_training.supermimic.tests.test_latent_rollout import SimpleBodies


class StaticBodies(SimpleBodies):
    """与原 tiny fixture 相同的几何；常量提前上传供图捕获使用。"""

    def __init__(self):
        super().__init__()
        self.register_buffer('offset', torch.tensor([[0., 0., 0.], [0., .1, -.74], [0., -.1, -.74]]))

    def forward(self, state, com):
        return (state[:, None, :3]+self.offset[None],
                state[:, None, 3:7].expand(-1, 3, -1),
                state[:, None, 7:10].expand(-1, 3, -1),
                state[:, None, 10:13].expand(-1, 3, -1))


def make_case(device, reward_config, *, noise=False, seed=197, compiled=False, bf16=False):
    """小批量保留真实 Policy、动力学、双分支 rollout 和 Adam/Muon。"""
    torch.manual_seed(seed)
    device = torch.device(device)
    actor = Policy(history_length=2, depth_dim=4, latent_dim=4,
                   encoder_hidden=(16, 16), decoder_hidden=(24, 16, 8)).to(device)
    model = WorldModel(hidden=(24, 16), depth_dim=4, depth_hidden=(12, 8)).to(device).eval()
    model.use_bf16 = bf16
    with torch.no_grad():
        actor.decoder[-1].weight.mul_(10.)

    def terrain(state, origins, frames):
        height = (origins[:, 2]-state[:, 2])[:, None, None, None].expand(-1, 1, 15, 23)
        return torch.cat((height, torch.ones_like(height)), 1)

    task = SimpleNamespace(kinematics=StaticBodies().to(device), world_geometry=terrain,
        device=device, anchor_id=0, dt=.02, action_clip=10.,
        action_scales=torch.full((1, 29), .25, device=device),
        joint_limits=torch.tensor([[-2., 2.]], device=device).expand(29, -1), max_step_reward=.2)
    p_ref = torch.tensor([0., 0., .78], device=device)
    q_ref = torch.tensor([0., 0., 0., 1.], device=device)

    def references(frames, origins, horizon, ends=None):
        frame = frames[None]+torch.arange(horizon+1, device=device)[:, None]
        if ends is not None:
            frame = torch.minimum(frame, ends[None])
        b = len(frames)
        return dict(frame=frame,
            joint_pos=(.1+frame[..., None]*.001).expand(-1, -1, 29),
            joint_vel=torch.zeros(horizon+1, b, 29, device=device),
            ref_pos_w=p_ref.expand(horizon+1, b, -1),
            ref_quat_w=q_ref.expand(horizon+1, b, -1),
            env_origin=origins[None].expand(horizon+1, -1, -1),
            body_pos_w=(p_ref[None]+task.kinematics.offset).expand(horizon+1, b, -1, -1),
            body_quat_w=q_ref.expand(horizon+1, b, 3, -1),
            body_lin_vel_w=torch.zeros(horizon+1, b, 3, 3, device=device),
            body_ang_vel_w=torch.zeros(horizon+1, b, 3, 3, device=device))

    task.reference_sequence = references
    task.aligned_reference = lambda reference, bodies: bodies[:2]
    task.body_ids, task.tracking_ee_indices = [0, 1, 2], [1, 2]
    task.gravity = torch.tensor([[0., 0., -1.]], device=device)
    task.termination_thresholds = (.5, .8, .5)
    task.reward_cfg = {name: SimpleNamespace(weight=1., params={'sigma': .5}) for name in
        ('motion_global_ref_position_error_exp', 'motion_global_ref_orientation_error_exp',
         'motion_relative_body_position_error_exp', 'motion_relative_body_orientation_error_exp',
         'motion_global_body_lin_vel', 'motion_global_body_ang_vel')}
    task.reward_cfg.update(action_rate_l2=SimpleNamespace(weight=-.1, params={}),
                           limits_dof_pos=SimpleNamespace(weight=-.1, params={}))
    groups = {name: replace(group, enable_noise=noise) for name, group in observation_groups().items()}
    observations = PolicyObservations(ObservationManagerCfg(groups=groups))
    commands = torch.zeros(64, 3, device=device)
    commands[:, 0] = .3
    rollout = ImaginedRollout(actor, model, configure_task(task, commands, reward_config, ['knee'] * 12 + ['shoulder'] * 17, torch.zeros(1, 29, device=device)), observations=observations, horizon=3)
    # 正式编译会内联这些索引；eager 对照先上传，避免捕获内 CPU→GPU 拷贝。
    rollout.task.foot_indices = torch.tensor(rollout.task.foot_indices, device=device)
    rollout.task.upper_body_indices = torch.tensor(rollout.task.upper_body_indices, device=device)
    # 数值测试隔离 CUDA Graph 本身；正式单步编译由实际规模 benchmark 覆盖。
    if not compiled:
        rollout.reference_step = ImaginedRollout.reference_step.__wrapped__.__get__(rollout)
        rollout.command_step = ImaginedRollout.command_step.__wrapped__.__get__(rollout)
    critics = nn.ModuleList([nn.Sequential(nn.Linear(d, 16), nn.GELU(), nn.Linear(16, 8),
                                          nn.GELU(), nn.Linear(8, 1)) for d in (200, 204)]).to(device)
    actor_opts = [mlp_optimizers(reference_parameter_groups(modules), lr=0.0002, device=device) for modules in
                  ([actor.reference_encoder, actor.decoder], [actor.depth_encoder, actor.command_encoder])]
    critic_opts = [mlp_optimizers(reference_parameter_groups([critic]), lr=0.0002, device=device) for critic in critics]
    learner = ImaginedLearner(rollout.actor, rollout.model, rollout, critics, actor_opts, critic_opts, critic_epochs=2, critic_minibatches=2, microbatch=2)
    b = 4
    state = torch.randn(b, 71, device=device)*.01
    state[:, 2], state[:, 3:7] = .78, q_ref
    batch = dict(state=state, action=torch.randn(b, 29, device=device)*.01,
        history=torch.randn(b, 2, 93, device=device)*.03,
        default_dof_pos=torch.zeros(b, 29, device=device),
        context=torch.cat((torch.full((b, 1), .75, device=device), torch.zeros(b, 32, device=device)), -1),
        com_offsets=torch.zeros(b, 3, 3, device=device), env_origin=torch.zeros(b, 3, device=device),
        frame=torch.zeros(b, dtype=torch.long, device=device),
        goal_frame=torch.arange(b, device=device), goal_end=torch.full((b,), 63, device=device),
        command=torch.tensor([[.3, 0., 0.]], device=device).expand(b, -1).clone(),
        command_from_reference=torch.tensor([True, False, True, False], device=device),
        depth=torch.rand(b, 1, 58, 87, device=device)-.5,
        relative_body_target_pos=torch.zeros(b, 3, 3, device=device),
        relative_body_target_quat=q_ref.expand(b, 3, 4).clone())
    batches = tuple({name: value.clone() for name, value in batch.items()} for _ in range(2))
    real = dict(history=batch['history'].clone(), command=batch['command'].clone(),
                depth=batch['depth'].clone(), goal=torch.randn(b, 67, device=device)*.1,
                reference_valid=torch.tensor([True, False, True, True], device=device))
    return learner, batches, real


@pytest.fixture
def eager_math(monkeypatch):
    for name in ('imagined_objective', 'lambda_value_targets', 'critic_loss', 'latent_alignment_loss'):
        fn = getattr(learning, name)
        monkeypatch.setattr(learning, name, getattr(fn, '__wrapped__', fn))
    # 测试版本与正式版本必须调用同一公式，避免单独触发 Inductor 编译。
    for name in ('imagined_objective', 'lambda_value_targets', 'critic_loss', 'latent_alignment_loss'):
        monkeypatch.setattr(reference, name, getattr(learning, name))


def optimizers(learner):
    return [optimizer for groups in (learner.actor_optimizers, learner.critic_optimizers)
            for group in groups for optimizer in group]


def assert_tree_close(actual, expected, *, rtol=3e-5, atol=3e-7):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_tree_close(actual[key], expected[key], rtol=rtol, atol=atol)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for value, target in zip(actual, expected, strict=True):
            assert_tree_close(value, target, rtol=rtol, atol=atol)
    else:
        assert actual == expected


def assert_learning_equal(actual, expected):
    for model, target in ((actual.rollout.actor, expected.rollout.actor),
                          (actual.rollout.model, expected.rollout.model),
                          (actual.critics, expected.critics)):
        assert_tree_close(model.state_dict(), target.state_dict())
        for p, q in zip(model.parameters(), target.parameters(), strict=True):
            assert (p.grad is None) == (q.grad is None)
            if q.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=4e-5, atol=5e-7)
    for optimizer, target in zip(optimizers(actual), optimizers(expected), strict=True):
        assert_tree_close(optimizer.state_dict(), target.state_dict())


def mutate_inputs(batches, real, iteration):
    for branch, batch in enumerate(batches):
        batch['state'][:, 0].add_(.01*(branch+1))
        batch['history'].add_(.002)
        batch['goal_frame'].add_(1)
        batch['command'][:, 0].add_(.01)
    real['goal'].add_(.003)
    real['depth'].add_(.01)
    real['reference_valid'].copy_(torch.tensor(
        [False, False, False, False] if iteration % 3 == 2 else [True, iteration % 2 == 0, True, False],
        device=real['reference_valid'].device))


def test_graph_safe_math_matches_production_updates_and_zero_mask(reward_config, eager_math):
    baseline, batches, real = make_case('cpu', reward_config)
    candidate, other_batches, other_real = make_case('cpu', reward_config)
    model_before = copy.deepcopy(candidate.rollout.model.state_dict())
    for iteration in range(4):
        mutate_inputs(batches, real, iteration)
        mutate_inputs(other_batches, other_real, iteration)
        torch.manual_seed(500+iteration)
        expected = reference.update(baseline, batches, real)
        torch.manual_seed(500+iteration)
        actual = candidate.update(other_batches, other_real)
        assert actual.keys() == expected.keys()
        for key in expected:
            assert float(actual[key]) == pytest.approx(expected[key], rel=3e-5, abs=5e-7)
        assert_learning_equal(candidate, baseline)
    assert_tree_close(candidate.rollout.model.state_dict(), model_before, rtol=0, atol=0)
    assert all(p.grad is None for p in candidate.rollout.model.parameters())
    # 单独执行速度分支，确认共享控制器仅传输入梯度而不更新自身参数。
    frozen = (candidate.rollout.actor.decoder, candidate.rollout.actor.reference_encoder,
              candidate.rollout.model)
    before = [copy.deepcopy(module.state_dict()) for module in frozen]
    candidate.update_branch(other_batches[1], 1, other_real, use_alignment=True)
    for module, state in zip(frozen, before, strict=True):
        assert_tree_close(module.state_dict(), state, rtol=0, atol=0)
        assert all(p.grad is None for p in module.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA Graph requires CUDA')
@pytest.mark.parametrize('initial_valid', [True, False])
def test_cuda_replay_preserves_update_state_input_changes_and_zero_mask(reward_config, eager_math, initial_valid):
    baseline, batches, real = make_case('cuda', reward_config)
    candidate, other_batches, other_real = make_case('cuda', reward_config)
    captured = candidate.captured
    if not initial_valid:
        real['reference_valid'].zero_()
        other_real['reference_valid'].zero_()
    # prepare 不应隐式训练：先有真实优化器动量，再验证捕获前后完全不变。
    for learner, inputs, consistency in ((baseline, batches, real), (candidate, other_batches, other_real)):
        torch.manual_seed(800)
        if learner is candidate:
            with torch.cuda.stream(captured.stream):
                candidate._update(inputs, consistency, use_alignment=initial_valid)
            torch.cuda.current_stream().wait_stream(captured.stream)
        else:
            reference.update(learner, inputs, consistency)
    before = copy.deepcopy(candidate.rollout.actor.state_dict())
    before_optimizers = [copy.deepcopy(o.state_dict()) for o in optimizers(candidate)]
    rng = torch.cuda.get_rng_state()
    captured.prepare(other_batches, other_real, use_alignment=bool(other_real['reference_valid'].any()))
    torch.testing.assert_close(torch.cuda.get_rng_state(), rng, rtol=0, atol=0)
    assert_tree_close(candidate.rollout.actor.state_dict(), before, rtol=0, atol=0)
    for optimizer, expected in zip(optimizers(candidate), before_optimizers, strict=True):
        assert_tree_close(optimizer.state_dict(), expected, rtol=0, atol=0)

    cnn_before_zero = None
    for iteration in range(5):
        mutate_inputs(batches, real, iteration)
        mutate_inputs(other_batches, other_real, iteration)
        if iteration == 1:
            # 图外模型更新须原位生效，不能读取捕获时的旧权重/统计量。
            with torch.no_grad():
                for learner in (baseline, candidate):
                    learner.rollout.model.dynamics[-1].bias.add_(.015)
                    learner.rollout.model.state_normalizer._mean.add_(.002)
                    learner.rollout.model.state_normalizer._std.mul_(1.01)
        if not other_real['reference_valid'].any():
            cnn_before_zero = copy.deepcopy(candidate.rollout.actor.depth_encoder.state_dict())
            cnn_states = {id(p): copy.deepcopy(optimizer.state[p]) for optimizer in candidate.actor_optimizers[1]
                          for p in candidate.rollout.actor.depth_encoder.parameters() if p in optimizer.state}
        torch.manual_seed(900+iteration)
        expected = reference.update(baseline, batches, real)
        torch.manual_seed(900+iteration)
        actual = candidate.update(other_batches, other_real)
        torch.cuda.synchronize()
        for key in expected:
            assert float(actual[key]) == pytest.approx(expected[key], rel=4e-5, abs=5e-7)
        assert_learning_equal(candidate, baseline)
        if not other_real['reference_valid'].any():
            assert_tree_close(candidate.rollout.actor.depth_encoder.state_dict(), cnn_before_zero, rtol=0, atol=0)
            assert all(p.grad is None for p in candidate.rollout.actor.depth_encoder.parameters())
            for optimizer in candidate.actor_optimizers[1]:
                for p in candidate.rollout.actor.depth_encoder.parameters():
                    if p in optimizer.state:
                        assert_tree_close(optimizer.state[p], cnn_states[id(p)], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA Graph requires CUDA')
def test_cuda_replay_keeps_observation_noise_live(reward_config, eager_math):
    learner, batches, real = make_case('cuda', reward_config, noise=True)
    for optimizer in optimizers(learner):
        for group in optimizer.param_groups:
            if isinstance(group['lr'], torch.Tensor):
                group['lr'].zero_()
            else:
                group['lr'] = 0.
    captured = learner.captured
    captured.prepare(batches, real, use_alignment=bool(real['reference_valid'].any()))
    weights = copy.deepcopy(learner.rollout.actor.state_dict())
    losses, states = [], []
    for _ in range(4):
        states.append(torch.cuda.get_rng_state().clone())
        losses.append(learner.update(batches, real)['reference_actor_loss'])
    assert len(set(losses)) > 1, 'Observation noise must not be frozen at capture'
    assert all(not torch.equal(a, b) for a, b in zip(states, states[1:]))
    assert_tree_close(learner.rollout.actor.state_dict(), weights, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA Graph requires CUDA')
@pytest.mark.parametrize('noise,bf16', [(False, False), (True, True)])
def test_cuda_compiled_policy_update_capture(reward_config, noise, bf16):
    learner, batches, real = make_case('cuda', reward_config, compiled=True, noise=noise, bf16=bf16)
    # 直接进入正式接口：首次预执行、捕获、replay 均由 learner 管理同一侧流。
    for _ in range(2):
        metrics = learner.update(batches, real)
        assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert len(learner.captured.graphs) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA Graph requires CUDA')
def test_cuda_update_orders_default_stream_world_updates_and_consumers(reward_config, eager_math):
    baseline, batches, real = make_case('cuda', reward_config)
    candidate, other_batches, other_real = make_case('cuda', reward_config)
    candidate.captured.prepare(other_batches, other_real, use_alignment=bool(other_real['reference_valid'].any()))
    world_opts = [torch.optim.SGD([learner.rollout.model.dynamics[-1].bias], lr=.02)
                  for learner in (baseline, candidate)]
    for iteration in range(3):
        # 仿真采集/WM 优化在调用方默认流；禁止靠 metrics.item() 间接等待来掩盖竞态。
        def update_world(learner, optimizer):
            p = learner.rollout.model.dynamics[-1].bias
            p.grad = torch.full_like(p, .3+iteration*.1)
            optimizer.step()
            learner.rollout.model.update_normalization(
                batches[0]['state'], batches[0]['default_dof_pos'])
        update_world(baseline, world_opts[0])
        torch.manual_seed(1200+iteration)
        expected = reference.update(baseline, batches, real)
        torch.manual_seed(1200+iteration)
        torch.cuda._sleep(2_000_000)
        update_world(candidate, world_opts[1])
        # 显式布尔值免去 any().item()，确保跨流依赖由捕获类本身维护。
        actual = candidate.captured.update(other_batches, other_real, use_alignment=True)
        observed = {key: value.clone() for key, value in actual.items()}
        params_after = [p.clone() for p in candidate.rollout.actor.parameters()]
        torch.cuda.synchronize()
        for key, value in observed.items():
            assert float(value) == pytest.approx(expected[key], rel=4e-5, abs=5e-7)
        assert_learning_equal(candidate, baseline)
        for observed_parameter, parameter in zip(params_after, candidate.rollout.actor.parameters(), strict=True):
            torch.testing.assert_close(observed_parameter, parameter, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA Graph requires CUDA')
def test_cuda_checkpoint_rebuilds_capture_without_serializing_graph(tmp_path, reward_config, eager_math):
    candidate, batches, real = make_case('cuda', reward_config)
    candidate.update(batches, real)
    path = tmp_path/'learning-state.pt'
    torch.save(dict(actor=candidate.rollout.actor.state_dict(), model=candidate.rollout.model.state_dict(),
                    critics=candidate.critics.state_dict(),
                    optimizers=[optimizer.state_dict() for optimizer in optimizers(candidate)]), path)
    restored, other_batches, other_real = make_case('cuda', reward_config)
    payload = torch.load(path, weights_only=True)
    for key, module in (('actor', restored.rollout.actor), ('model', restored.rollout.model),
                        ('critics', restored.critics)):
        module.load_state_dict(payload[key])
    for optimizer, state in zip(optimizers(restored), payload['optimizers'], strict=True):
        optimizer.load_state_dict(state)
    assert not restored.captured.graphs
    torch.manual_seed(1300)
    expected = candidate.update(batches, real)
    torch.manual_seed(1300)
    actual = restored.update(other_batches, other_real)
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], rel=4e-5, abs=5e-7)
    assert_learning_equal(restored, candidate)
