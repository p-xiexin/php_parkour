"""Direct PHP LoggingHelper statistics, filtered W&B output and GPU telemetry."""
import copy
import json
import random
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from holosoma.agents.modules.logging_utils import LoggingHelper
from omegaconf import OmegaConf

from wbt_training.supermimic.utils import logger


class FakeSummary(dict):
    def __init__(self, run):
        super().__init__()
        self.run = run

    def update(self, values):
        self.run.call('summary', values)
        super().update(values)


class FakeRun:
    def __init__(self, failure=None):
        self.failure = failure
        self.calls = []
        self.summary = FakeSummary(self)

    def call(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if self.failure == name:
            raise RuntimeError('test telemetry failure')

    @property
    def url(self):
        self.call('url')
        return 'https://wandb.ai/test/project/runs/example'

    def define_metric(self, *args, **kwargs):
        return self.call('define_metric', *args, **kwargs)

    def log(self, *args, **kwargs):
        return self.call('log', *args, **kwargs)

    def update_summary(self, values):
        self.summary.update(values)

    def save(self, *args, **kwargs):
        return self.call('save', *args, **kwargs)

    def finish(self, *args, **kwargs):
        return self.call('finish', *args, **kwargs)


def record(iteration, phase='joint'):
    return dict(iteration=iteration, phase=phase, environment_steps=(iteration+1)*48,
                world_loss=iteration+1., private_text='local-only', unlisted_numeric=123.)


def helper(writer, path, num_steps=24):
    return LoggingHelper(writer=writer, log_dir=path, num_envs=2,
        num_steps_per_env=num_steps, num_learning_iterations=32000, device='cpu')


def config(path, mode='online', run_id=None):
    return OmegaConf.create({'output': str(path), 'teacher': 'low-step',
        'train': {'iterations': 32000}, 'paths': ['local-motion-file'], 'log': {'wandb': {
            'project': 'php-supermimic', 'entity': 'test-user', 'mode': mode,
            'name': 'low-step', 'run_id': run_id}}})


def runtime():
    return {'policy_mlp_dtype': 'float32', 'critic_mlp_dtype': 'float32',
        'world_mlp_dtype': 'bfloat16', 'float32_matmul_precision': 'high', 'num_envs': 4096}


def test_exact_six_groups_have_43_curves_and_only_two_axes(tmp_path):
    expected = {
        'Train/mean_reward': 'Train/mean_reward',
        'Train/mean_episode_length': 'Train/mean_episode_length_seconds',
        **{f'Episode/rew_{name}': f'Reward/rew_{name}' for name in (
            'motion_relative_body_position_error_exp', 'motion_relative_body_orientation_error_exp',
            'motion_global_body_lin_vel', 'motion_global_body_ang_vel',
            'motion_global_ref_position_error_exp', 'motion_global_ref_orientation_error_exp',
            'action_rate_l2', 'limits_dof_pos')},
        **{f'Env/motion/error_{name}': f'Tracking/error_{name}_{unit}' for name, unit in (
            ('ref_pos', 'm'), ('ref_rot', 'rad'), ('ref_lin_vel', 'm_per_s'), ('ref_ang_vel', 'rad_per_s'),
            ('body_pos', 'm'), ('body_rot', 'rad'), ('body_lin_vel', 'm_per_s'), ('body_ang_vel', 'rad_per_s'),
            ('joint_pos', 'rad'), ('joint_vel', 'rad_per_s'))},
        **{f'Loss/{branch}_{name}': f'Loss/{branch}_{name}'
           for branch in ('reference', 'command') for name in ('actor_loss', 'critic_loss')},
        'Loss/command_latent_alignment_loss': 'Loss/command_latent_alignment_loss',
        'Loss/reference_valid_fraction': 'Loss/reference_valid_fraction',
        **{f'WorldModel/{name}': f'WorldModel/{name}' for name in (
            'loss', 'depth_latent_loss',
            'root_position_rmse_m', 'root_orientation_rmse_rad', 'joint_position_rmse_rad',
            'root_linear_velocity_rmse_m_per_s', 'root_angular_velocity_rmse_rad_per_s',
            'joint_velocity_rmse_rad_per_s')},
        **{f'WorldModel/{branch}_{name}': f'WorldModel/{branch}_{name}'
           for branch in ('reference', 'command')
           for name in ('imagined_trajectory_reward_mean', 'analytic_termination_probability')},
        'Perf/total_fps': 'Runtime/total_fps',
        'Perf/collection_time': 'Runtime/collection_time_seconds',
        'Perf/learning_time': 'Runtime/learning_time_seconds',
    }
    assert logger._SCALARS == expected
    assert logger._GPU_SCALARS == ('Runtime/gpu_utilization_percent', 'Runtime/gpu_memory_used_gib')
    names = [*expected.values(), *logger._GPU_SCALARS]
    assert len(set(names)) == 43
    assert Counter(key.split('/')[0] for key in names) == {
        'Train': 2, 'Reward': 8, 'Tracking': 10, 'Loss': 6, 'WorldModel': 12, 'Runtime': 5}
    run = FakeRun()
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='low-step', control_dt=.02, run=run):
        definitions = [('define_metric', ('*',), {'hidden': True, 'summary': 'none', 'overwrite': True})]
        definitions += [('define_metric', (axis,), {'hidden': True, 'summary': 'none', 'overwrite': True})
                        for axis in ('iteration', 'environment_steps')]
        definitions += [('define_metric', (name,), {'step_metric': 'iteration', 'hidden': False,
                        'summary': 'last', 'overwrite': True}) for name in names]
        assert run.calls == definitions


def test_native_php_statistics_match_baseline_last100_weighted_rewards_and_tracking(tmp_path, monkeypatch):
    monkeypatch.setattr(logger.wandb, 'run', None)
    monkeypatch.setattr(logger.wandb, 'log', Mock(side_effect=AssertionError('global W&B must stay unused')))
    native = {}
    baseline_writer = SimpleNamespace(add_scalar=lambda tag, value, global_step: native.__setitem__(tag, float(value)))
    baseline = helper(baseline_writer, tmp_path)
    run = FakeRun()
    all_returns = []
    all_lengths = []
    cumulative = torch.zeros(2)
    lengths = torch.zeros(2)
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='low-step', control_dt=.02, run=run) as writer:
        adapted = helper(writer, tmp_path)
        for iteration in range(6):
            native.clear()
            episode_values = []
            step_means = []
            for step in range(24):
                t = iteration*24+step
                reward = torch.tensor([t+.25, 2*t+.5])
                done = torch.tensor([t%3 == 2, t%2 == 1])
                cumulative += reward
                lengths += 1
                all_returns.extend(cumulative[done].tolist())
                all_lengths.extend(lengths[done].tolist())
                cumulative[done], lengths[done] = 0, 0
                ended_values = torch.tensor([t+1., t+11.])[done]
                episode_values.extend(ended_values.tolist())
                if ended_values.numel():
                    step_means.append(float(ended_values.mean()))
                infos = {'episode': {key.removeprefix('Episode/'): ended_values.clone()+j
                         for j, key in enumerate(k for k in logger._SCALARS if k.startswith('Episode/'))},
                    'to_log': {key.removeprefix('Env/'): torch.tensor([t+j, t+j+10.])
                         for j, key in enumerate(k for k in logger._SCALARS if k.startswith('Env/'))},
                    'raw_episode': {'ignored': torch.tensor([999.])}}
                baseline.update_episode_stats(reward, done, copy.deepcopy(infos))
                adapted.update_episode_stats(reward, done, copy.deepcopy(infos))
            losses = {'actor_loss': -iteration-.5, 'critic_loss': iteration+2., 'surrogate': 999., 'KL': 888.}
            extra = {'WorldModel': {key.split('/', 1)[1]: j+.125
                     for j, key in enumerate(k for k in logger._SCALARS if k.startswith('WorldModel/'))},
                     'Unwanted': {'ppo_entropy': 7.}}
            for item in (baseline, adapted):
                item.collection_time, item.learn_time = .2, .3
                item.post_epoch_logging(iteration, losses, extra)
            expected = {target: native[source]*(.02 if source == 'Train/mean_episode_length' else 1.)
                        for source, target in logger._SCALARS.items() if source in native}
            assert writer.scalars == pytest.approx(expected)
            assert native['Train/mean_reward'] == pytest.approx(np.mean(all_returns[-100:]))
            assert native['Train/mean_episode_length'] == pytest.approx(np.mean(all_lengths[-100:]))
            first_reward = next(key for key in logger._SCALARS if key.startswith('Episode/'))
            assert native[first_reward] == pytest.approx(np.mean(episode_values))
            assert np.mean(episode_values) != pytest.approx(np.mean(step_means))
            assert list(adapted.rewbuffer) == list(baseline.rewbuffer)
            assert list(adapted.lenbuffer) == list(baseline.lenbuffer)
            assert torch.equal(adapted.cur_reward_sum, baseline.cur_reward_sum)
            assert torch.equal(adapted.cur_episode_length, baseline.cur_episode_length)
            writer.log(record(iteration))
            event = [args[0] for name, args, _ in run.calls if name == 'log'][-1]
            assert event == {'iteration': iteration, 'environment_steps': (iteration+1)*48, **expected}
            assert writer.scalars == {}
        assert len(adapted.rewbuffer) == 100 and len(all_returns) == 120
    calls = [call for call in run.calls if call[0] == 'log']
    assert len(calls) == 6 and [call[2] for call in calls] == [{'step': i, 'commit': True} for i in range(6)]
    assert run.summary == {'teacher': 'low-step', 'training_iteration': 6, 'training_phase': 'joint'}
    assert not any(call[0] == 'finish' for call in run.calls)


def test_dual_php_helper_logs_separate_objectives_without_combined_curves(tmp_path, monkeypatch):
    monkeypatch.setattr(logger.wandb, 'run', None)
    run = FakeRun()
    losses = {'reference_actor_loss': -.4, 'reference_critic_loss': .5,
              'command_actor_loss': -.1, 'command_critic_loss': .3,
              'command_latent_alignment_loss': .07, 'reference_valid_fraction': .5}
    imagined = {'reference_imagined_trajectory_reward_mean': 4.,
                'command_imagined_trajectory_reward_mean': 1.2,
                'reference_analytic_termination_probability': .03,
                'command_analytic_termination_probability': .08}
    combined = {'Loss/actor_loss', 'Loss/critic_loss',
                'WorldModel/imagined_trajectory_reward_mean',
                'WorldModel/analytic_termination_probability'}
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='all', control_dt=.02,
                             run=run) as writer:
        native = helper(writer, tmp_path, num_steps=1)
        native.update_episode_stats(torch.tensor([2., 4.]), torch.ones(2, dtype=torch.bool),
            {'episode': {'rew_action_rate_l2': torch.tensor([-.1, -.2])},
             'to_log': {'motion/error_ref_pos': torch.tensor([.1, .2])}})
        native.collection_time, native.learn_time = .1, .2
        native.post_epoch_logging(0, losses | {'actor_loss': -999., 'critic_loss': 999.},
            {'WorldModel': imagined | {'loss': .01, 'imagined_trajectory_reward_mean': 999.,
                                     'analytic_termination_probability': 999.}})
        writer.log(record(0))
        writer.log(record(1))
    events = [args[0] for name, args, _ in run.calls if name == 'log']
    expected = {**{f'Loss/{key}': value for key, value in losses.items()},
                **{f'WorldModel/{key}': value for key, value in imagined.items()}}
    assert {key: events[0][key] for key in expected} == expected
    assert events[0]['Train/mean_reward'] == 3.
    assert events[0]['Train/mean_episode_length_seconds'] == .02
    assert events[0]['Reward/rew_action_rate_l2'] == pytest.approx(-.15)
    assert events[0]['Tracking/error_ref_pos_m'] == pytest.approx(.15)
    assert events[0]['WorldModel/loss'] == .01
    assert not combined.intersection(events[0])
    assert events[1] == {'iteration': 1, 'environment_steps': 96}
    defined = {args[0] for name, args, _ in run.calls if name == 'define_metric'}
    assert not combined.intersection(defined)
    assert set(expected) <= defined
    assert len(defined - {'*', 'iteration', 'environment_steps'}) == 43
    assert {'WorldModel/depth_latent_loss', 'Loss/command_latent_alignment_loss',
            'Loss/reference_valid_fraction'} <= defined
    assert not {'WorldModel/depth_reconstruction_loss', 'Loss/command_action_consistency_loss'} & defined


def test_no_completed_episode_keeps_means_absent_and_old_scalars_are_not_carried(tmp_path, monkeypatch):
    monkeypatch.setattr(logger.wandb, 'run', None)
    run = FakeRun()
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='locomotion', control_dt=.02, run=run) as writer:
        native = helper(writer, tmp_path, num_steps=1)
        for i in range(2):
            native.update_episode_stats(torch.ones(2), torch.zeros(2, dtype=torch.bool),
                {'episode': {}, 'to_log': {}})
            native.collection_time, native.learn_time = .1, .2
            native.post_epoch_logging(i, {'actor_loss': -1.} if i == 0 else {}, {})
            writer.log(record(i))
    events = [args[0] for name, args, _ in run.calls if name == 'log']
    assert all(not any(key.startswith('Train/') for key in event) for event in events)
    assert 'Loss/actor_loss' in events[0] and 'Loss/actor_loss' not in events[1]
    assert not any(key.startswith(('Loss/surrogate', 'RawEpisode/', 'Env/', 'Perf/')) for event in events for key in event)


def test_resume_only_appends_local_records(tmp_path):
    path = tmp_path/'metrics.jsonl'
    path.write_text('{"old": true}\n')
    with logger.MetricLogger(path, teacher='low-step', control_dt=.02) as writer:
        writer.log(record(0))
    initial = path.read_text()
    assert '"old"' not in initial
    with logger.MetricLogger(path, teacher='low-step', control_dt=.02, resume=True) as writer:
        writer.log(record(1))
    assert path.read_text() == initial+json.dumps(record(1))+'\n'


def test_actual_php_helper_and_writer_do_not_change_training_rng(tmp_path, monkeypatch):
    monkeypatch.setattr(logger.wandb, 'run', None)
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='low-step', control_dt=.02, run=FakeRun()) as writer:
        native = helper(writer, tmp_path, num_steps=1)
        native.update_episode_stats(torch.ones(2), torch.ones(2, dtype=torch.bool),
            {'episode': {'rew_action_rate_l2': torch.tensor([-.1, -.2])},
             'to_log': {'motion/error_ref_pos': torch.tensor([.1, .2])}})
        native.collection_time, native.learn_time = .1, .2
        native.post_epoch_logging(0, {'actor_loss': -.4, 'critic_loss': .5}, {})
        writer.log(record(0))
    after = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    assert before[0] == after[0]
    assert before[1][0] == after[1][0] and np.array_equal(before[1][1], after[1][1])
    assert before[1][2:] == after[1][2:]
    assert torch.equal(before[2], after[2])


def nvml_mock(monkeypatch):
    module = SimpleNamespace(NVMLError=logger.pynvml.NVMLError,
        nvmlInit=Mock(), nvmlShutdown=Mock(), nvmlDeviceGetHandleByUUID=Mock(return_value='handle'),
        nvmlDeviceGetUtilizationRates=Mock(return_value=SimpleNamespace(gpu=73)),
        nvmlDeviceGetMemoryInfo=Mock(return_value=SimpleNamespace(used=3*2**30)),
        nvmlDeviceGetPowerUsage=Mock(side_effect=AssertionError('power was not requested')))
    monkeypatch.setattr(logger, 'pynvml', module)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', Mock(return_value=SimpleNamespace(uuid='resolved-uuid')))
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock(side_effect=AssertionError('telemetry must not synchronize CUDA')))
    return module


def test_gpu_uuid_units_and_ten_second_sampling_without_repeated_stale_values(tmp_path, monkeypatch):
    nvml = nvml_mock(monkeypatch)
    clock = [100.]
    monkeypatch.setattr(logger.time, 'monotonic', lambda: clock[0])
    run = FakeRun()
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='low-step', control_dt=.02,
                            run=run, gpu_device='cuda:1') as writer:
        for i, now in enumerate((100., 109.9, 110.)):
            clock[0] = now
            writer.log(record(i))
    torch.cuda.get_device_properties.assert_called_once_with('cuda:1')
    nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with('GPU-resolved-uuid')
    assert nvml.nvmlDeviceGetUtilizationRates.call_count == nvml.nvmlDeviceGetMemoryInfo.call_count == 2
    nvml.nvmlDeviceGetPowerUsage.assert_not_called()
    nvml.nvmlShutdown.assert_called_once()
    torch.cuda.synchronize.assert_not_called()
    events = [args[0] for name, args, _ in run.calls if name == 'log']
    for i in (0, 2):
        assert events[i]['Runtime/gpu_utilization_percent'] == 73
        assert events[i]['Runtime/gpu_memory_used_gib'] == 3
    assert all(key not in events[1] for key in logger._GPU_SCALARS)


@pytest.mark.parametrize('gpu_device', [None, 'cpu'])
def test_cpu_logger_does_not_initialize_nvml(tmp_path, monkeypatch, gpu_device):
    nvml = nvml_mock(monkeypatch)
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='low-step', control_dt=.02,
                            gpu_device=gpu_device) as writer:
        writer.log(record(0))
    nvml.nvmlInit.assert_not_called()
    torch.cuda.get_device_properties.assert_not_called()


@pytest.mark.parametrize('failure', ['nvmlInit', 'nvmlDeviceGetHandleByUUID', 'nvmlDeviceGetMemoryInfo'])
def test_nvml_error_stops_only_gpu_telemetry_without_fake_zero(tmp_path, monkeypatch, caplog, failure):
    nvml = nvml_mock(monkeypatch)
    getattr(nvml, failure).side_effect = logger.pynvml.NVMLError(999)
    run = FakeRun()
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='low-step', control_dt=.02,
                            run=run, gpu_device='cuda:0') as writer:
        for i in range(2):
            writer.add_scalar('Loss/actor_loss', -.1, i)
            writer.log(record(i))
    assert getattr(nvml, failure).call_count == 1
    assert len([entry for entry in caplog.records if 'GPU telemetry' in entry.message]) == 1
    events = [args[0] for name, args, _ in run.calls if name == 'log']
    assert len(events) == 2
    assert all(event['Loss/actor_loss'] == -.1 for event in events)
    assert all(key not in event for event in events for key in logger._GPU_SCALARS)
    assert nvml.nvmlShutdown.call_count == (0 if failure == 'nvmlInit' else 1)


def test_sdk_initialization_error_propagates(tmp_path, monkeypatch):
    error = RuntimeError('test telemetry failure')
    initialize = Mock(side_effect=error)
    monkeypatch.setattr(logger.wandb, 'init', initialize)
    with pytest.raises(RuntimeError) as caught:
        logger.OptionalWandbRun.create(tmp_path, {'mode': 'online'})
    assert caught.value is error
    initialize.assert_called_once_with(mode='online')


@pytest.mark.parametrize('failure', ['log', 'save', 'define_metric', 'url', 'summary'])
def test_sdk_error_propagates_and_same_run_can_continue(tmp_path, monkeypatch, failure):
    backend = FakeRun(failure)
    initialize = Mock(return_value=backend)
    monkeypatch.setattr(logger.wandb, 'init', initialize)
    run = logger.OptionalWandbRun.create(tmp_path, {'mode': 'online'})
    invoke = {
        'url': lambda: run.url,
        'summary': lambda: run.update_summary({'test': 1}),
        'log': lambda: run.log({'test': 1}, step=0),
        'save': lambda: run.save('training-config.yaml'),
        'define_metric': lambda: run.define_metric('Loss/actor_loss'),
    }[failure]
    with pytest.raises(RuntimeError, match='test telemetry failure'):
        invoke()
    assert run._run is backend
    assert len(backend.calls) == 1
    backend.failure = None
    invoke()
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='low-step', control_dt=.02, run=run) as writer:
        writer.log(record(0))
        writer.log(record(1))
    assert run._run is backend
    initialize.assert_called_once()
    events = [args[0] for name, args, _ in backend.calls if name == 'log']
    assert [event['iteration'] for event in events if 'iteration' in event] == [0, 1]
    assert len((tmp_path/'metrics.jsonl').read_text().splitlines()) == 2
    run.finish()


def test_finish_error_propagates_without_clearing_run_reference(tmp_path, monkeypatch):
    backend = FakeRun('finish')
    monkeypatch.setattr(logger.wandb, 'init', lambda **kwargs: backend)
    run = logger.OptionalWandbRun.create(tmp_path, {'mode': 'online'})
    with pytest.raises(RuntimeError, match='test telemetry failure'):
        run.finish(exit_code=1)
    assert run._run is backend
    assert backend.calls == [('finish', (), {'exit_code': 1})]


def test_optional_run_finish_and_summary_update(tmp_path, monkeypatch):
    backend = FakeRun()
    monkeypatch.setattr(logger.wandb, 'init', lambda **kwargs: backend)
    run = logger.OptionalWandbRun.create(tmp_path, {'mode': 'online'})
    assert run.status['stage'] == 'active'
    assert run.url == backend.url
    run.update_summary({'teacher': 'low-step'})
    assert backend.summary == {'teacher': 'low-step'}
    run.finish(exit_code=1)
    assert run._run is None
    status = json.loads((tmp_path/'reports/wandb-status.json').read_text())
    assert status['stage'] == 'closed' and not status['enabled']
    assert backend.calls[-1] == ('finish', (), {'exit_code': 1})


@pytest.mark.parametrize('run_id', [None, 'explicit-run-id'])
def test_creation_keeps_numeric_config_and_disables_sdk_system_collection(tmp_path, monkeypatch, run_id):
    backend, calls = FakeRun(), []
    monkeypatch.setattr(logger.wandb, 'init', lambda **kwargs: calls.append(kwargs) or backend)
    cfg = config(tmp_path, run_id=run_id)
    php_config = tmp_path/'resolved-config.yaml'
    php_config.write_text('PHP environment configuration\n')
    run, complete = logger.create_training_run(cfg, runtime())
    call = calls[0]
    assert call['id'] == run_id and call['resume'] == ('allow' if run_id else None)
    assert call['reinit'] == 'create_new'
    assert call['project'] == 'php-supermimic' and call['entity'] == 'test-user'
    assert call['name'] == 'low-step' and call['tags'] == ['php', 'low-step', 'supermimic']
    assert call['job_type'] == 'train' and call['save_code'] is False and call['allow_val_change'] is True
    assert call['config'] == {'train': {'iterations': 32000}, 'num_envs': 4096,
        'policy_mlp_fp32': True, 'critic_mlp_fp32': True, 'world_mlp_bf16': True,
        'float32_matmul_precision_high': True}
    settings, defaults = call['settings'], logger.wandb.Settings()
    for name in ('init_timeout', 'x_file_stream_retry_max', 'x_file_stream_timeout_seconds',
                 'x_file_transfer_retry_max', 'x_file_transfer_timeout_seconds',
                 'x_graphql_retry_max', 'x_graphql_timeout_seconds'):
        assert getattr(settings, name) == getattr(defaults, name)
    for name, value in {
        'disable_git': True, 'disable_code': True, 'console': 'wrap',
        'x_disable_stats': True, 'x_disable_meta': True}.items():
        assert getattr(settings, name) == value
    saved = tmp_path/'training-config.yaml'
    assert OmegaConf.to_container(OmegaConf.load(saved)) == OmegaConf.to_container(cfg)
    assert php_config.read_text() == 'PHP environment configuration\n'
    assert backend.calls == [('save', (str(saved),), {'base_path': str(tmp_path), 'policy': 'now'})]
    assert complete == OmegaConf.to_container(cfg) | {'runtime': runtime(), 'algorithm': 'supermimic'}
    run.finish()


def test_disabled_mode_never_initializes_sdk_or_mutates_global_run(tmp_path, monkeypatch):
    initialize = Mock(side_effect=AssertionError('disabled logger must not initialize W&B'))
    monkeypatch.setattr(logger.wandb, 'init', initialize)
    initial = logger.wandb.run
    run, _ = logger.create_training_run(config(tmp_path, mode='disabled'), runtime())
    assert run.status['stage'] == 'disabled' and not run.status['enabled']
    assert run.url is None and logger.wandb.run is initial
    with logger.MetricLogger(tmp_path/'metrics.jsonl', teacher='low-step', control_dt=.02, run=run) as writer:
        writer.log(record(0))
    run.finish()
    initialize.assert_not_called()


def test_local_io_failures_are_not_swallowed_as_telemetry(tmp_path, monkeypatch):
    monkeypatch.setattr(logger.wandb, 'init', lambda **kwargs: FakeRun())
    (tmp_path/'reports').write_text('not a directory')
    with pytest.raises(FileExistsError):
        logger.OptionalWandbRun.create(tmp_path, {'mode': 'online'})
