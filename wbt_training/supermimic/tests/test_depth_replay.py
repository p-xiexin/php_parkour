"""真实深度按时间复用，视觉目标不得跨采集边界。"""

import pytest
import torch

from wbt_training.supermimic.training.replay import ReplayBuffer


FIELDS = ('state', 'next_state', 'frame', 'parameter_id', 'depth', 'next_depth')


def replay_with_depth(ticks=8, *, capacity=8):
    replay = ReplayBuffer(capacity, 4, state_dim=71, action_dim=29, body_count=2, link_count=3, depth_shape=(1, 2, 3), depth_start=2, proprio_dim=93)
    ids = replay.add_parameters(**{
        name: torch.zeros(4, *value.shape[1:]) for name, value in replay.parameters.items()
    })
    for t in range(ticks):
        row = {name: torch.zeros_like(value[0]) for name, value in replay.fields.items()
               if name != 'parameter_id'}
        row['state'][:, 0] = t
        row['next_state'][:, 0] = t + 1
        row['frame'].fill_(t)
        row['episode_step'].fill_(t)
        row['branch'][2:] = 1
        for name in ('continuous', 'observation_valid'):
            row[name].fill_(True)
        row['depth'] = (100*t + torch.arange(2, 4)).float()[:, None, None, None].expand(-1, 1, 2, 3)
        row['command'] = torch.stack((torch.full((4,), float(t)), torch.arange(4).float(),
                                      t*torch.arange(4).float()), -1)
        row['reference_active'][2:] = t % 2 == 0
        replay.append(row, ids)
    return replay


@pytest.mark.parametrize('ticks', [4, 8, 13])
def test_depth_and_next_depth_follow_physical_states_through_ring_wrap(ticks):
    replay = replay_with_depth(ticks)
    batch = replay.sample_sequences(1024, 2, fields=FIELDS, mode='prefix')
    env_ids = batch['parameter_id']
    assert set(env_ids.flatten().tolist()) == {2, 3}
    torch.testing.assert_close(batch['depth'][..., 0, 0, 0],
                               (100*batch['state'][..., 0] + env_ids).float())
    torch.testing.assert_close(batch['next_depth'][..., 0, 0, 0],
                               (100*batch['next_state'][..., 0] + env_ids).float())
    positions = batch['frame'][:, :1] + torch.arange(2)
    torch.testing.assert_close(batch['mask'], (positions < ticks-1).float())
    # 最新槽位只提供后继观测，不能作为尚无后继图像的训练转移。
    assert batch['frame'].max() == ticks - 2
    assert batch['frame'].min() == max(0, ticks - replay.capacity)


@pytest.mark.parametrize('event', ['terminated', 'truncated', 'continuous',
                                 'history_reset', 'observation_valid'])
def test_visual_windows_exclude_terminal_and_discontinuous_successor_images(event):
    replay = replay_with_depth()
    if event in ('terminated', 'truncated'):
        replay.fields[event][3] = True
    elif event in ('continuous', 'observation_valid'):
        replay.fields[event][4] = False
    else:
        replay.fields[event][4] = True
    batch = replay.sample_sequences(512, 3, fields=FIELDS, mode='prefix')
    blocked = {3, 4} if event == 'observation_valid' else {3}
    expected = set(range(7))-blocked
    assert set(batch['frame'][:, 0].tolist()) == expected
    positions = batch['frame'][:, :1]+torch.arange(3)
    valid = (positions < 7) & ~torch.isin(positions, torch.tensor(sorted(blocked)))
    torch.testing.assert_close(batch['mask'], valid.float().cumprod(1))


def test_physical_sampler_still_keeps_terminal_transition_without_visual_target():
    replay = replay_with_depth()
    replay.fields['terminated'][3] = True
    replay.fields['continuous'][4] = False
    batch = replay.sample_sequences(512, 4, fields=('frame', 'terminated', 'parameter_id'))
    assert set(batch['frame'][:, 0].tolist()) == {0, 4}
    assert set(batch['parameter_id'][:, 0].tolist()) == {0, 1, 2, 3}
    assert batch['terminated'][batch['frame'][:, 0] == 0, -1].all()


def test_visual_start_uses_current_cached_image_even_on_latest_slot():
    replay = replay_with_depth(13)
    allowed = torch.zeros_like(replay.fields['continuous'])
    allowed[replay.order()[-1]] = True
    batch = replay.sample_starts(64, allowed, fields=('frame', 'parameter_id', 'depth'))
    assert batch['frame'].eq(12).all()
    assert set(batch['parameter_id'].tolist()) == {2, 3}
    torch.testing.assert_close(batch['depth'][:, 0, 0, 0], (1200 + batch['parameter_id']).float())


def test_visual_sampler_remains_uniform_over_environments_then_windows():
    replay = replay_with_depth()
    replay.fields['continuous'][:5, 2] = False
    torch.manual_seed(301)
    batch = replay.sample_sequences(10000, 2, fields=FIELDS, mode='prefix')
    env_ids = batch['parameter_id'][:, 0]
    assert abs((env_ids == 2).float().mean().item() - .5) < .025
    assert set(batch['frame'][env_ids == 2, 0].tolist()) == {4, 5, 6}
    assert set(batch['frame'][env_ids == 3, 0].tolist()) == set(range(7))


def test_depth_storage_is_one_frame_per_command_environment_and_tick():
    replay = replay_with_depth(0)
    assert replay.depth.shape == (8, 2, 1, 2, 3)
    assert replay.depth.dtype == torch.uint8
    assert replay.depth_range.dtype == torch.float32
    assert replay.depth_range.shape == (8, 2, 2)
    assert 'depth' not in replay.fields and 'next_depth' not in replay.fields
    assert 'actor_obs' not in replay.fields and 'critic_obs' not in replay.fields
    nbytes = sum(value.numel()*value.element_size()
                 for value in (*replay.fields.values(), *replay.parameters.values()))
    assert replay.bytes == nbytes + 8*2*1*2*3 + 8*2*2*4


def test_visual_training_requires_an_observed_successor():
    assert replay_with_depth(0).sample_sequences(4, 3, fields=FIELDS, mode='prefix') is None
    assert replay_with_depth(1).sample_sequences(4, 3, fields=FIELDS, mode='prefix') is None
    replay = replay_with_depth(3)
    batch = replay.sample_sequences(4, 3, fields=FIELDS, mode='prefix')
    assert batch['mask'][:, 0].eq(1).all()
    assert batch['mask'][:, -1].eq(0).all()
    # 物理转移含 next_state，不需要再等一帧图像。
    assert replay.sample_sequences(4, 3, fields=('state',))['state'].shape == (4, 3, 71)


def test_short_episodes_supply_valid_prefixes_without_full_visual_windows():
    replay = replay_with_depth()
    replay.fields['terminated'][2::3, 2:] = True
    replay.fields['history_reset'][3::3, 2:] = True
    replay.fields['continuous'][3::3, 2:] = False
    allowed = torch.zeros_like(replay.fields['continuous'])
    allowed[0, 2:] = True
    batch = replay.sample_sequences(64, 8, valid_starts=allowed, fields=FIELDS, mode='prefix')
    assert batch['frame'][:, 0].eq(0).all()
    # 终止步的后继图像属于新回合；之后即使恢复连续也不能重新打开掩码。
    expected = torch.tensor([1., 1., 0., 0., 0., 0., 0., 0.]).expand(64, -1)
    torch.testing.assert_close(batch['mask'], expected)


@pytest.mark.parametrize('event', ['terminated', 'truncated', 'continuous',
                                 'history_reset', 'observation_valid'])
def test_no_valid_visual_edges_returns_none_without_sampling(event):
    replay = replay_with_depth()
    replay.fields[event][:, 2:] = event in ('terminated', 'truncated', 'history_reset')
    assert replay.sample_sequences(32, 8, fields=FIELDS, mode='prefix') is None
    # 视觉数据不可用不妨碍参考环境的物理训练。
    batch = replay.sample_sequences(32, 8, fields=('branch',))
    assert batch['mask'].eq(1).all()


@pytest.mark.parametrize('ticks', [2, 8, 13])
def test_visual_suffix_never_reads_unwritten_or_overwritten_successor(ticks):
    replay = replay_with_depth(ticks)
    # 未写入区域设为 NaN；即使 mask=0，也不允许拿未写入槽充当真实图像。
    replay.depth_range[replay.size:] = float('nan')
    allowed = torch.zeros_like(replay.fields['continuous'])
    allowed[replay.order()[-2], 2:] = True
    batch = replay.sample_sequences(32, 8, valid_starts=allowed, fields=FIELDS, mode='prefix')
    expected = torch.tensor([1., 0., 0., 0., 0., 0., 0., 0.]).expand(32, -1)
    torch.testing.assert_close(batch['mask'], expected)
    assert torch.isfinite(batch['depth']).all() and torch.isfinite(batch['next_depth']).all()
    assert batch['frame'].eq(ticks-2).all()
    torch.testing.assert_close(batch['next_depth'][..., 0, 0, 0],
                               (100*(ticks-1)+batch['parameter_id']).float())


def test_per_image_affine_quantization_preserves_noise_tails_and_error_bound():
    replay = ReplayBuffer(3, 34, state_dim=71, action_dim=29, body_count=2, link_count=3, depth_shape=(1, 58, 87), depth_start=2, proprio_dim=93)
    ids = replay.add_parameters(**{
        name: torch.zeros(34, *value.shape[1:]) for name, value in replay.parameters.items()
    })
    row = {name: torch.zeros_like(value[0]) for name, value in replay.fields.items()
           if name != 'parameter_id'}
    torch.manual_seed(83)
    clean = torch.rand(32, 1, 58, 87)-.5
    # PHP normalized depth: range [-.5,.5], plus pixel and per-camera Gaussian noise.
    depth = clean + torch.randn_like(clean)*(.03/2.7) + torch.randn(32, 1, 1, 1)*(.03/2.7)
    depth[:, 0, 0, 0] = -.63
    depth[:, 0, 0, 1] = .71
    row['depth'] = depth
    replay.append(row, ids)
    batch = replay._gather(torch.zeros(32, dtype=torch.long), torch.arange(2, 34), 'cpu',
                           fields=('depth',))
    restored = batch['depth']
    lo, span = replay.depth_range[0].unbind(-1)
    error = (restored-depth).abs().flatten(1)
    roundoff = 6*torch.finfo(torch.float32).eps*(lo.abs()+span+1)
    assert (error.amax(1) <= span/510 + roundoff).all()
    assert restored.dtype == torch.float32
    torch.testing.assert_close(batch['depth'][:, 0, 0, 0], torch.full((32,), -.63), atol=1e-7, rtol=0)
    torch.testing.assert_close(batch['depth'][:, 0, 0, 1], torch.full((32,), .71), atol=1e-7, rtol=0)


@pytest.mark.parametrize('value', [-2., -.514, 0., .501, 3.])
def test_constant_image_roundtrip_is_exact(value):
    replay = replay_with_depth(1)
    row = {name: tensor[0].clone() for name, tensor in replay.fields.items() if name != 'parameter_id'}
    row['depth'] = torch.full((2, 1, 2, 3), value)
    replay.append(row, torch.arange(4))
    batch = replay._gather(torch.ones(2, dtype=torch.long), torch.arange(2, 4), 'cpu',
                           fields=('depth',))
    torch.testing.assert_close(batch['depth'], row['depth'], atol=0, rtol=0)
    assert replay.depth[1].eq(0).all()
    assert replay.depth_range[1, :, 1].eq(0).all()


def test_full_dual_replay_memory_budget_without_allocating_storage():
    replay = ReplayBuffer(1000, 4096, state_dim=71, action_dim=29, body_count=14, link_count=40, device='meta', depth_shape=(1, 58, 87), depth_start=2048, proprio_dim=93)
    image_bytes = 1000*2048*58*87
    range_bytes = 1000*2048*2*4
    assert image_bytes == 10_334_208_000
    assert range_bytes == 16_384_000
    assert replay.bytes < 16*1024**3
    assert 'actor_obs' not in replay.fields and 'critic_obs' not in replay.fields


def test_reference_activity_is_sampled_with_the_exact_state_depth_and_command():
    replay = replay_with_depth(13)
    allowed = replay.fields['reference_active'] & replay.fields['observation_valid']
    batch = replay.sample_starts(512, allowed,
        fields=('frame', 'parameter_id', 'reference_active', 'depth', 'command'))
    assert batch['reference_active'].all()
    assert set(batch['frame'].tolist()) == {6, 8, 10, 12}
    assert set(batch['parameter_id'].tolist()) == {2, 3}
    torch.testing.assert_close(batch['depth'][:, 0, 0, 0],
                               (100*batch['frame']+batch['parameter_id']).float())
    torch.testing.assert_close(batch['command'], torch.stack((batch['frame'], batch['parameter_id'],
                              batch['frame']*batch['parameter_id']), -1).float())


def test_current_reference_sample_is_usable_without_a_future_observation():
    replay = replay_with_depth(1)
    replay.fields['terminated'][0] = True  # 终止步的当前观测仍可用于对齐。
    batch = replay.sample_starts(32, replay.fields['reference_active'],
        fields=('reference_active', 'depth', 'terminated'))
    assert batch['reference_active'].all()
    assert batch['terminated'].all()
