"""真实训练模块的视觉更新、参数归属与轻量恢复接线。"""
import copy
from types import SimpleNamespace

import torch
from torch import nn
from omegaconf import OmegaConf
from holosoma.agents.modules.logging_utils import LoggingHelper

from wbt_training.supermimic.tests.helpers import reference_parameter_groups
from wbt_training.supermimic.training import learner as learning
from wbt_training.supermimic.utils.checkpoint import load_training, save_training
from wbt_training.supermimic.env.environment import physical_state, TransitionCapture
from wbt_training.supermimic.env.task import TensorTask
from wbt_training.supermimic.env import task as task_module
from wbt_training.supermimic.training import imagination as imagination_module
from wbt_training.supermimic.training.imagination import ImaginedRollout
from wbt_training.supermimic.training.learner import ImaginedLearner
from wbt_training.supermimic.utils.optimizer import mlp_optimizers
from wbt_training.supermimic.training.replay import ReplayBuffer
from wbt_training.supermimic.training.schedule import TrainingSchedule
from wbt_training.supermimic.training.trainer import Trainer
from wbt_training.supermimic.world_model.wm_loss import WorldModelLoss
from wbt_training.supermimic.tests.test_dual_learning import reward_config
from wbt_training.supermimic.tests.test_latent_rollout import latent_case


class FakeCapture:
    """代替物理后端；深度随环境观测刷新，Trainer 只读取与写回放。"""
    def __init__(self, runner):
        self.runner = runner
        self.depth_images = []
        self.env, self.task = runner.env, runner.task
        self.history = torch.zeros(4, runner.actor.history_length, runner.actor.proprio_dim)
        self.previous_episode = torch.full((4,), -1, dtype=torch.long)
        self.command = torch.tensor([[0., 0., 0.], [0., 0., 0.], [.3, 0., 0.], [.1, .1, 0.]])
        self.command[2] = runner.rollout.reference_commands[0]
        self.motion_command = SimpleNamespace(motion_end_reset=torch.zeros(4, dtype=torch.bool))
        self.command_from_reference = torch.tensor([True, True, True, False])
        self.goal_frame = torch.zeros(4, dtype=torch.long)
        self.goal_end = torch.full((4,), 63)
        self.birth_frame = torch.zeros(4, dtype=torch.long)
        self.birth_step = torch.zeros(4, dtype=torch.long)

    def inputs(self, observations):
        self.task.command = self.command
        return TransitionCapture.inputs(self, observations)

    def observations(self):
        runner = self.runner
        s = physical_state(runner.env)
        prop = runner.rollout.observations.proprio(s, self.previous, torch.zeros(4, 29),
                                                   s[:, 3:7], noisy=False)
        ref = runner.task.reference_sequence(self.goal_frame, torch.zeros(4, 3), 0)
        ref = {key: value[0] for key, value in ref.items()}
        goal = runner.rollout.observations.goal(ref, s[:, :3], s[:, 3:7], noisy=False)
        grid = torch.linspace(-.45, .45, 58*87).reshape(1, 58, 87)
        image = grid+s[:, :1, None]*.02+(len(self.depth_images)+1)*.002
        image = image+torch.randn_like(image)*.01
        self.depth_images.append(image[self.task.reference_count:, None].clone())
        return dict(dual_proprio=prop, dual_goal=goal, depth_camera={'depth_cam': image})

    def step(self, action):
        runner, env = self.runner, self.runner.env
        s = physical_state(env)
        tr = {name: torch.zeros_like(storage[0]) for name, storage in runner.replay.fields.items()
              if name != 'parameter_id'}
        n = env.num_envs
        step = env.episode_length_buf.clone()
        # 指令槽的 PHP 帧固定，但动作目标按实际控制步推进。
        frame = torch.where(torch.arange(n) < runner.reference_count, step, 0)
        s_next = s.clone()
        s_next[:, 42:] = .1*action
        s_next[:, 13:42] += .02*s_next[:, 42:]
        s_next[:, 0] += .001
        s_next[:, 7] = .05
        tr.update(state=s, next_state=s_next, action=self.previous.clone(), target_q=action*.25,
            frame=frame, episode_step=step, branch=torch.tensor([0, 0, 1, 1]),
            goal_frame=self.goal_frame.clone(), goal_end=self.goal_end.clone(), command=self.command.clone(),
            command_from_reference=self.command_from_reference.clone(),
            reference_active=self.birth_frame+step-self.birth_step <= self.goal_end,
            observation_valid=torch.ones(n, dtype=torch.bool),
            continuous=step > 0)
        env.simulator.robot_root_states.copy_(s_next[:, :13])
        env.simulator.dof_pos.copy_(s_next[:, 13:42])
        env.simulator.dof_vel.copy_(s_next[:, 42:])
        p_w, quat_wb = runner.task.kinematics(s_next, runner.com_offsets)[:2]
        env.simulator._robot.data.body_pos_w.copy_(p_w)
        env.simulator._robot.data.body_quat_w.copy_(quat_wb[..., [3, 0, 1, 2]])
        env.episode_length_buf.add_(1)
        self.goal_frame = torch.minimum(self.birth_frame+env.episode_length_buf-self.birth_step,
                                        self.goal_end)
        self.command[2] = runner.rollout.reference_commands[self.goal_frame[2]]
        self.previous = action.clone()
        env.action_manager.action.copy_(action)
        tr.update(proprio=self.proprio, history_reset=self.history_reset, depth=self.depth)
        return tr, (self.observations(), torch.ones(n)*.1, torch.zeros(n, dtype=torch.bool),
                    dict(episode={}, to_log={}))


def make_runner(tmp_path, reward_config, monkeypatch):
    rollout, _, _ = latent_case(reward_config, horizon=3)
    task, actor, model = rollout.task, rollout.actor, rollout.model
    task.max_episode_steps = 1000
    task.valid_imagination_start = lambda frame, horizon: torch.ones_like(frame, dtype=torch.bool)
    task.termination_thresholds = (.5, .8, .5)
    task.reference_queries = []
    task.start_mask = TensorTask.start_mask.__get__(task)
    task.alignment_targets = TensorTask.alignment_targets.__get__(task)

    def reference_sequence(frames, origins, horizon, ends=None):
        task.reference_queries.append(frames.detach().clone())
        B = len(frames)
        frame = frames[None]+torch.arange(horizon+1)[:, None]
        return dict(frame=frame,
            joint_pos=(.1+frame[..., None]*.001).expand(-1, -1, 29), joint_vel=torch.zeros(horizon+1, B, 29),
            ref_pos_w=torch.tensor([0., 0., .78]).expand(horizon+1, B, -1),
            ref_quat_w=torch.tensor([0., 0., 0., 1.]).expand(horizon+1, B, -1),
            env_origin=origins[None].expand(horizon+1, -1, -1))

    task.reference_sequence = reference_sequence
    task.aligned_reference = lambda reference, bodies: bodies[:2]
    task.transition_terms = lambda state, action, *args: (
        .1-(state[:, 13:42]-.1).square().mean(-1)-.001*action.square().mean(-1), None)
    task.tracking_errors = lambda state, *args, **kwargs: state[:, 13:16].abs()
    task.termination_probability = lambda error: torch.sigmoid(error.amax(-1)-7.)
    monkeypatch.setattr(imagination_module, 'transition_terms', lambda task, *a, **k: task.transition_terms(*a, **k))
    monkeypatch.setattr(imagination_module, 'tracking_errors', lambda task, *a, **k: task.tracking_errors(*a, **k))
    monkeypatch.setattr(imagination_module, 'termination_probability', lambda task, *a, **k: task.termination_probability(*a, **k))
    monkeypatch.setattr(task_module, 'tracking_errors', lambda task, *a, **k: task.tracking_errors(*a, **k))
    rollout.reference_step = ImaginedRollout.reference_step.__wrapped__.__get__(rollout)
    for name in ('imagined_objective', 'lambda_value_targets', 'critic_loss', 'latent_alignment_loss'):
        fn = getattr(learning, name)
        monkeypatch.setattr(learning, name, getattr(fn, '__wrapped__', fn))

    runner = object.__new__(Trainer)
    runner.cfg = OmegaConf.create(dict(teacher='all', env=dict(task=dict(reference_fraction=.5)),
        train=dict(world_batches=2, model_batch=2, depth_batch=2, world_horizon=3,
                   policy_batch=4, alignment_batch=8, wm_only_iterations=1), exploration_std=.1))
    runner.device, runner.output = 'cpu', tmp_path
    runner.reference_count = task.reference_count = 2
    runner.actor, runner.model, runner.task, runner.rollout = actor, model, task, rollout
    runner.policy_observations = rollout.observations
    runner.critic = nn.ModuleList([nn.Linear(200, 1), nn.Linear(204, 1)])
    runner.actor_optimizers = [mlp_optimizers(reference_parameter_groups(modules), lr=0.001, device='cpu') for modules in
                             ([actor.reference_encoder, actor.decoder], [actor.depth_encoder, actor.command_encoder])]
    runner.critic_optimizers = [mlp_optimizers(reference_parameter_groups([critic]), lr=0.001, device='cpu') for critic in runner.critic]
    modules = [model]
    runner.world_parameters = [p for module in modules for p in module.parameters()]
    runner.world_optimizers = mlp_optimizers(reference_parameter_groups(modules), lr=0.001, device='cpu')
    runner.learner = ImaginedLearner(rollout.actor, rollout.model, rollout, runner.critic, runner.actor_optimizers, runner.critic_optimizers, critic_epochs=1, critic_minibatches=1, microbatch=2)
    runner.world_loss = WorldModelLoss(model, task.world_geometry, actor.depth_encoder)
    runner.world_loss._compiled_loss = runner.world_loss.loss_terms
    runner.world_loss._compiled_depth_loss = runner.world_loss.depth_loss_terms
    runner.replay = ReplayBuffer(24, 4, state_dim=71, action_dim=29, body_count=3, link_count=3, device='cpu', depth_shape=(1, 58, 87), depth_start=2, proprio_dim=93)
    runner.parameter_ids = runner.replay.add_parameters(env_origin=torch.zeros(4, 3),
        default_dof_pos=torch.zeros(4, 29), context=torch.tensor([.75]+[0.]*32).expand(4, -1),
        com_offsets=torch.zeros(4, 3, 3))
    runner.com_offsets = torch.zeros(4, 3, 3)
    s = torch.zeros(4, 71)
    s[:, 2], s[:, 6] = .78, 1.
    s[:, 0] = torch.arange(4)*.01
    p_w, quat_wb = task.kinematics(s, runner.com_offsets)[:2]
    simulator = SimpleNamespace(robot_root_states=s[:, :13].clone(), dof_pos=s[:, 13:42].clone(),
        dof_vel=s[:, 42:].clone(), body_ids=torch.arange(3),
        scene=SimpleNamespace(env_origins=torch.zeros(4, 3)),
        _robot=SimpleNamespace(data=SimpleNamespace(body_pos_w=p_w.clone(),
            body_quat_w=quat_wb[..., [3, 0, 1, 2]].clone())))
    runner.env = SimpleNamespace(num_envs=4, simulator=simulator, dt=.02, device='cpu',
        default_dof_pos=torch.zeros(4, 29), action_manager=SimpleNamespace(action=torch.zeros(4, 29)),
        dr_episode_count=torch.zeros(4, dtype=torch.long), episode_length_buf=torch.zeros(4, dtype=torch.long))
    runner.capture = FakeCapture(runner)
    runner.capture.previous = torch.zeros(4, 29)
    runner.obs = runner.capture.observations()
    runner.counters = dict(iteration=0, real_env_steps=0, world_updates=0, policy_updates=0,
                           training_wall_seconds=0., teacher='all', seed=73)
    runner.timer = SimpleNamespace(reset=lambda: None, start=lambda name: None, stop=lambda name: None,
                                   compute=lambda: {})
    runner.logging_helper = LoggingHelper(SimpleNamespace(add_scalar=lambda *args, **kwargs: None),
                                          tmp_path, 4, 0, 2, device='cpu')
    runner.schedule = TrainingSchedule(.4)
    runner.sampler = SimpleNamespace(state_dict=lambda: {'test': 1},
                                    load_state_dict=lambda state: None)
    runner.env_config = SimpleNamespace(to_serializable_dict=lambda: {'test': 'latent integration'})
    return runner


def changed(before, module):
    return any(not torch.equal(before[name], value) for name, value in module.state_dict().items())


def test_trainer_real_collection_world_and_dual_policy_updates(tmp_path, reward_config, monkeypatch):
    runner = make_runner(tmp_path, reward_config, monkeypatch)
    groups = [runner.world_optimizers, *runner.actor_optimizers, *runner.critic_optimizers]
    ids = [[id(p) for optimizer in group for g in optimizer.param_groups for p in g['params']]
           for group in groups]
    assert all(len(group) == len(set(group)) for group in ids)
    assert len(set(sum(ids, []))) == sum(map(len, ids))
    visual_ids = {id(p) for p in runner.actor.depth_encoder.parameters()}
    assert visual_ids <= set(ids[2])
    assert not hasattr(runner.actor, 'depth_decoder')
    runner.collect(8)
    assert runner.replay.size == 8 and len(runner.capture.depth_images) == 9
    assert runner.counters['real_env_steps'] == 32
    batch = runner.replay.sample_sequences(4, 3, fields=('state', 'frame', 'episode_step', 'depth', 'next_depth'), mode='prefix')
    t = batch['episode_step']
    assert not batch['frame'].any()
    e = ((batch['state'][..., 0]-t*.001)/.01).round().long()-2
    for field, images, offset in (('depth', runner.capture.depth_images, 0),
                                  ('next_depth', runner.capture.depth_images, 1)):
        target = torch.stack(images)[t+offset, e]
        span = target.flatten(2).amax(-1)-target.flatten(2).amin(-1)
        error = (batch[field]-target).abs().flatten(2).amax(-1)
        assert batch[field].dtype == torch.float32
        assert torch.all(error <= span/510+2e-7)
    policy_before = copy.deepcopy(runner.actor.state_dict())
    model_before = copy.deepcopy(runner.model.state_dict())
    warmup = runner.train_step(0)
    assert runner.counters['world_updates'] == 2 and runner.counters['policy_updates'] == 0
    assert changed(model_before, runner.model)
    for name, value in runner.actor.state_dict().items():
        torch.testing.assert_close(value, policy_before[name], atol=0, rtol=0)
    assert 'world_depth_loss' in warmup
    assert not any('reconstruction' in key for key in warmup)
    metrics = runner.train_step(1)
    assert runner.counters['world_updates'] == 4 and runner.counters['policy_updates'] == 1
    assert runner.counters['real_env_steps'] == 52 and runner.counters['iteration'] == 2
    assert len(runner.capture.depth_images) == 14  # 初始观测 + 13 次 step 刷新；想象没有曝光。
    assert {'reference_actor_loss', 'command_actor_loss', 'world_depth_loss',
            'command_latent_alignment_loss', 'reference_valid_fraction'} <= metrics.keys()
    assert metrics['command_latent_alignment_loss'] > 0
    assert metrics['reference_valid_fraction'] > 0
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert any(not torch.equal(value, policy_before[name]) for name, value in runner.actor.state_dict().items()
               if name.startswith('command_encoder.'))
    assert any(not torch.equal(value, policy_before[name]) for name, value in runner.actor.state_dict().items()
               if name.startswith('depth_encoder.'))
    assert all(len(optimizer.state) for group in groups for optimizer in group)


def test_world_update_without_visual_successors_keeps_physical_training(tmp_path, reward_config, monkeypatch):
    runner = make_runner(tmp_path, reward_config, monkeypatch)
    runner.collect(8)
    # 指令槽没有同步观测，参考槽仍有完整物理窗口。
    runner.replay.fields['observation_valid'][:, runner.reference_count:] = False
    append = runner.replay.append

    def append_invalid_visual(transition, parameter_ids):
        transition['observation_valid'][runner.reference_count:] = False
        append(transition, parameter_ids)

    monkeypatch.setattr(runner.replay, 'append', append_invalid_visual)
    policy_before = copy.deepcopy(runner.actor.state_dict())
    model_before = copy.deepcopy(runner.model.state_dict())
    metrics = runner.train_step(0)
    assert runner.counters['world_updates'] == 2
    assert torch.isfinite(torch.tensor(metrics['world_loss']))
    assert torch.isnan(torch.tensor(metrics['world_depth_loss']))
    assert changed(model_before, runner.model)
    for name, value in runner.actor.state_dict().items():
        torch.testing.assert_close(value, policy_before[name], rtol=0, atol=0)


def test_latent_training_checkpoint_restores_current_learning_state(tmp_path, reward_config, monkeypatch):
    runner = make_runner(tmp_path, reward_config, monkeypatch)
    runner.collect(8)
    runner.train_step(0)
    runner.train_step(1)
    saved = runner.state_dict()
    assert 'replay' not in saved and 'mimic_teacher' not in saved
    assert 'visual_prediction' not in saved['policy_config']
    assert not any(name.startswith('depth_decoder.') for name in saved['actor'])
    save_training(tmp_path/'last.pt', saved)
    restored = make_runner(tmp_path, reward_config, monkeypatch)
    restored.load_state_dict(load_training(tmp_path/'last.pt'))
    for name in ('model', 'actor', 'critic'):
        for key, value in getattr(runner, name).state_dict().items():
            torch.testing.assert_close(getattr(restored, name).state_dict()[key], value, atol=0, rtol=0)
    assert restored.counters == runner.counters
    assert restored.schedule.state_dict() == runner.schedule.state_dict()
    assert restored.replay.size == 0
    for source_groups, target_groups in (
        ([runner.world_optimizers], [restored.world_optimizers]),
        (runner.actor_optimizers, restored.actor_optimizers),
        (runner.critic_optimizers, restored.critic_optimizers),
    ):
        for original, target in zip(sum(source_groups, []), sum(target_groups, []), strict=True):
            for before, after in zip(original.state.values(), target.state.values(), strict=True):
                assert before.keys() == after.keys()
                for key in before:
                    torch.testing.assert_close(after[key], before[key], atol=0, rtol=0)


def test_online_reference_preparation_uses_real_state_advancing_goal_and_validity(tmp_path, reward_config, monkeypatch):
    runner = make_runner(tmp_path, reward_config, monkeypatch)
    runner.collect(8)
    fields = runner.replay.fields
    # 这批真实状态涵盖：有效、随机指令、参考已结束、三类跟踪失败、阈值边界、末帧。
    fields['command_from_reference'][1, 2] = False
    fields['reference_active'][2, 2] = False
    fields['state'][3, 2, 13] = .51
    fields['state'][4, 2, 14] = .81
    fields['state'][5, 2, 15] = .51
    fields['state'][6, 2, 13:16] = torch.tensor(runner.task.termination_thresholds)
    fields['goal_end'][7, 2] = fields['goal_frame'][7, 2]
    # 当前观测仍有效时，终止步不能删除动作一致性样本。
    fields['terminated'][0, 2] = True
    fields['observation_valid'][0, 3] = False
    assert not fields['frame'][:8, 2].any()
    torch.testing.assert_close(fields['goal_frame'][:8, 2], torch.arange(8))
    sample_starts = runner.replay.sample_starts
    prepared = {}

    def fixed_real_examples(batch_size, allowed, *, fields=None, **kwargs):
        if fields is None or 'goal_end' in fields:
            return sample_starts(batch_size, allowed, fields=fields, **kwargs)
        assert batch_size == 8
        assert allowed[:8, 2].all()
        assert not allowed[0, 3] and not allowed[:, :2].any()
        t, e = torch.arange(8), torch.full((8,), 2)
        examples = runner.replay._gather(t, e, 'cpu', fields)
        h = torch.stack(((t-1).clamp_min(0), t), -1)
        examples['history'] = runner.replay.fields['proprio'][h, e[:, None]]
        prepared['rng'] = torch.get_rng_state().clone()
        return examples

    def check_update(seeds, examples):
        assert len(seeds) == 2
        assert torch.equal(torch.get_rng_state(), prepared['rng'])
        torch.testing.assert_close(runner.task.reference_queries[-1], examples['goal_frame'])
        torch.testing.assert_close(examples['goal'][:, :29],
            (.1+torch.arange(8)[:, None]*.001).expand(-1, 29))
        torch.testing.assert_close(examples['goal'][:, -3:],
            torch.tensor([0., 0., .78])-examples['state'][:, :3])
        torch.testing.assert_close(examples['reference_valid'],
            torch.tensor([True, False, False, False, False, False, True, True]))
        assert not examples['goal'].requires_grad
        assert 'teacher_action' not in examples and 'teacher_valid' not in examples
        prepared['checked'] = True
        return {}

    monkeypatch.setattr(runner.replay, 'sample_starts', fixed_real_examples)
    monkeypatch.setattr(runner.learner, 'update', check_update)
    runner.train_step(1)
    assert prepared['checked']
