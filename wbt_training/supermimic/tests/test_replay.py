"""固定回放契约：边界、采样分布、参数组与恢复。"""
from types import SimpleNamespace

import pytest
import torch

from wbt_training.supermimic.env.task import TensorTask
from wbt_training.supermimic.training.replay import ReplayBuffer
from wbt_training.supermimic.world_model.wm_loss import WorldModelLoss

@pytest.mark.parametrize("masked", [False, True])
def test_world_batch_preserves_physical_targets_and_sampling_mask(masked):
    frames = torch.tensor([[3, 4, 5], [10, 11, 12]])
    origins = torch.randn(2, 3, 3)
    raw = {
        "state": torch.randn(2, 3, 71),
        "context": torch.randn(2, 3, 33),
        "env_origin": origins,
        "frame": frames,
        "next_state": torch.randn(2, 3, 71),
        "target_q": torch.randn(2, 3, 29),
        "mask": torch.ones(2, 3),
    }
    if masked:
        raw["mask"] = torch.tensor([[1., 1., 0.], [1., 0., 0.]])
    original = {name: value.clone() for name, value in raw.items()}

    prepared = WorldModelLoss(None, None, depth_encoder=None).prepare_batch(raw)
    fields = {
        "target_states": "next_state",
        "applied_targets": "target_q",
        "context": "context",
        "origins": "env_origin",
        "frames": "frame",
        "mask": "mask",
    }
    assert set(prepared) == set(fields) | {"initial_state"}
    for name, source in fields.items():
        torch.testing.assert_close(prepared[name], original[source], atol=0, rtol=0)
    torch.testing.assert_close(prepared["initial_state"], original["state"][:, 0], atol=0, rtol=0)
    assert raw.keys() == original.keys()
    for name, value in raw.items():
        torch.testing.assert_close(value, original[name], atol=0, rtol=0)


def empty_replay(num_envs=6):
    return ReplayBuffer(8, num_envs, state_dim=71, action_dim=29, body_count=14, link_count=32, proprio_dim=93, depth_start=0)


def parameters(replay, value=0.):
    n = replay.num_envs
    result = dict(env_origin=torch.zeros(n,3), default_dof_pos=torch.zeros(n,29),
                  context=torch.full((n,33),value), com_offsets=torch.zeros(n,32,3))
    return result


def transition(replay, tick):
    data = {name: torch.zeros_like(value[0]) for name,value in replay.fields.items() if name != 'parameter_id'}
    data['state'][:,0] = tick; data['next_state'][:,0] = tick+1
    data['state'][:,6] = data['next_state'][:,6] = 1
    data['frame'].fill_(tick); data['episode_step'].fill_(tick)
    for name in ('continuous','observation_valid'):data[name].fill_(True)
    data['continuous'].fill_(tick>0)
    data['depth'] = torch.zeros(replay.num_envs-replay.depth_start, *replay.depth.shape[2:])
    return data


def filled_replay(ticks=12):
    replay = empty_replay()
    ids = replay.add_parameters(**parameters(replay))
    for tick in range(ticks):replay.append(transition(replay,tick),ids)
    return replay


@pytest.mark.parametrize('ticks',[0,1,7])
def test_insufficient_storage(ticks):
    replay=filled_replay(ticks)
    with pytest.raises(ValueError,match='Not enough'):replay.sample_sequences(8, 8)


@pytest.mark.parametrize('ticks',[8,12,25])
def test_ring_and_uniform_sequence_sampling(ticks):
    replay=filled_replay(ticks)
    slots=replay.order()
    torch.testing.assert_close(replay.fields['frame'][slots,0],torch.arange(ticks-8,ticks))
    torch.manual_seed(3)
    batch=replay.sample_sequences(2000, 4)
    assert 'train_start' not in batch and 'validation_start' not in batch
    assert batch['mask'].eq(1).all()
    assert set(batch['frame'][:,0].tolist())==set(range(ticks-8,ticks-3))
    torch.testing.assert_close(batch['frame'][:,1:]-batch['frame'][:,:-1],torch.ones(2000,3,dtype=torch.long))


@pytest.mark.parametrize('event',['failure','timeout','reference','push','gap'])
def test_complete_windows_do_not_cross_boundaries_and_keep_terminal_step(event):
    replay=filled_replay(8)
    replay.fields['continuous'][4]=False
    if event=='failure':replay.fields['terminated'][3]=True
    if event=='timeout':replay.fields['truncated'][3]=True
    batch=replay.sample_sequences(512, 4)
    assert batch['mask'].eq(1).all()
    assert set(batch['frame'][:,0].tolist()) == {0,4}
    initial = batch['frame'][:,0]==0
    if event=='failure':assert batch['terminated'][initial,-1].all()
    if event=='timeout':assert batch['truncated'][initial,-1].all()
    # Starting after a boundary remains legal.
    allowed=torch.zeros_like(replay.fields['continuous']);allowed[4]=True
    starts=replay.sample_starts(16,allowed)
    assert starts['frame'].eq(4).all()


def test_all_clip_layout_regions_and_environments_are_sampled_without_partitions():
    replay=filled_replay(8)
    replay.fields['continuous'][4]=False  # A clip/layout change separates two legal regions.
    replay.fields['frame'][4:]+=200
    batch=replay.sample_sequences(4096, 4, fields=('frame', 'parameter_id'))
    pairs=set(zip(batch['frame'][:,0].tolist(),batch['parameter_id'][:,0].tolist()))
    assert pairs=={(frame,env) for frame in (0,204) for env in range(replay.num_envs)}
    assert batch['mask'].eq(1).all()
    assert 'train_start' not in replay.fields and 'validation_start' not in replay.fields


def test_environment_then_window_sampling_is_uniform_despite_different_window_counts():
    replay=filled_replay(8)
    replay.fields['continuous'][:,1]=False
    replay.fields['continuous'][5:,1]=True  # One valid window: 4..7.
    replay.fields['continuous'][3,2]=False  # Two valid windows: 3..6, 4..7.
    replay.fields['continuous'][:,3]=False  # No valid windows for this environment.
    torch.manual_seed(113)
    batch=replay.sample_sequences(20000, 4, fields=('frame', 'parameter_id'))
    envs=batch['parameter_id'][:,0]
    frequencies=torch.bincount(envs,minlength=6).float()/len(envs)
    torch.testing.assert_close(frequencies,torch.tensor([.2,.2,.2,0.,.2,.2]),rtol=0,atol=.015)
    for env,starts in ((0,range(5)),(1,[4]),(2,[3,4]),(4,range(5)),(5,range(5))):
        frames=batch['frame'][envs==env,0]
        assert set(frames.tolist())==set(starts)
        proportions=torch.bincount(frames,minlength=5)[list(starts)].float()/len(frames)
        torch.testing.assert_close(proportions,torch.full_like(proportions,1/len(starts)),rtol=0,atol=.03)


def test_starts_respect_caller_mask_and_written_slots():
    replay=filled_replay(3)
    allowed=torch.ones(8,6,dtype=torch.bool);allowed[1]=False
    sampled=replay.sample_starts(512,allowed)
    assert set(sampled['frame'].tolist())=={0,2}
    assert sampled['state'].shape==(512,71)


def test_sample_sequences_never_crosses_a_discontinuity():
    replay=filled_replay(8)
    replay.fields['continuous'][4]=False
    batch=replay.sample_sequences(32, 4, device='cpu')
    assert batch['mask'].eq(1).all()
    assert 'validation_start' not in batch
    assert set(batch['frame'][:,0].tolist())=={0,4}


def test_selected_fields_preserve_samples_masks_and_random_state():
    replay = filled_replay(12)
    replay.fields['terminated'][5] = True
    allowed = torch.ones_like(replay.fields['continuous'])
    for method, args in (
        (replay.sample_sequences, (32, 4)),
        (replay.sample_starts, (32, allowed)),
    ):
        kwargs = {'valid_starts': allowed} if method == replay.sample_sequences else {}
        torch.manual_seed(41)
        full = method(*args, **kwargs)
        rng = torch.get_rng_state()
        torch.manual_seed(41)
        selected = method(*args, fields=('state', 'frame', 'context'), **kwargs)
        assert 'actor_obs' not in selected and 'critic_obs' not in selected
        assert torch.equal(torch.get_rng_state(), rng)
        for name, value in selected.items():
            torch.testing.assert_close(value, full[name], rtol=0, atol=0)


@pytest.mark.parametrize('horizon', [0, 1, 7, 32])
def test_prefix_clip_mask_matches_per_step_rule(horizon):
    ends = torch.zeros(97, dtype=torch.bool)
    ends[[6, 23, 50, 96]] = True
    counts = torch.cat((torch.zeros(1, dtype=torch.long), ends.long().cumsum(0)))
    task = SimpleNamespace(motion_ends=ends, motion_end_counts=counts,
                           motion_end_counts_cpu=counts)
    frames = torch.arange(110)
    expected = torch.ones_like(frames, dtype=torch.bool)
    for step in range(horizon + 1):
        following = frames + step
        expected &= following < len(ends)
        expected &= ~ends[following.clamp_max(len(ends) - 1)]
    actual = TensorTask.valid_imagination_start(task, frames, horizon)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_thousand_tick_replay_memory_without_allocating_storage():
    replay = ReplayBuffer(1000, 4096, state_dim=71, action_dim=29, body_count=14, link_count=40, device='meta', proprio_dim=93, depth_start=0)
    assert replay.bytes == 1000*4096*(394*4 + 6*8 + 7 + 58*87 + 2*4)
    replay.add_parameters(**{name: torch.empty(4096, *value.shape[1:], device='meta')
                             for name, value in replay.parameters.items()})
    assert replay.bytes == 1000*4096*(394*4 + 6*8 + 7 + 58*87 + 2*4) + 4096*(3+29+33+40*3)*4


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is required for cross-device replay')
def test_cpu_storage_matches_cuda_sampling_rng_and_synchronous_append():
    cpu = filled_replay(12)
    cuda = ReplayBuffer(8, 6, state_dim=71, action_dim=29, body_count=14, link_count=32, device='cuda', proprio_dim=93, depth_start=0)
    ids_cuda = cuda.add_parameters(**parameters(cuda))
    for tick in range(12):
        cuda.append(transition(cuda, tick), ids_cuda)
    for name in cpu.fields:
        assert cpu.fields[name].device.type == 'cpu'
    for kind in ('sequence', 'start'):
        def sample(replay):
            allowed = torch.ones_like(replay.fields['continuous'])
            if kind == 'sequence':
                return replay.sample_sequences(32, 4, valid_starts=allowed, device='cuda')
            return replay.sample_starts(32, allowed, device='cuda')
        torch.cuda.manual_seed(314)
        expected = sample(cuda)
        rng = torch.cuda.get_rng_state()
        torch.cuda.manual_seed(314)
        actual = sample(cpu)
        assert torch.equal(torch.cuda.get_rng_state(), rng)
        for name in expected:
            assert actual[name].device.type == 'cuda'
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    data = {name: value.to('cuda') for name, value in transition(cpu, 12).items()}
    ids = cpu.add_parameters(**{name: value.to('cuda') for name, value in parameters(cpu, 9.).items()})
    cpu.append(data, ids)
    latest = cpu.order()[-1]
    assert cpu.fields['frame'][latest].eq(12).all()
    assert cpu.parameters['context'][cpu.fields['parameter_id'][latest]].eq(9).all()


@pytest.mark.parametrize("ticks", [4, 12])
def test_dual_history_is_causal_and_pads_after_reset_or_ring_start(ticks):
    replay = ReplayBuffer(8, 2, state_dim=71, action_dim=29, body_count=14, link_count=32, proprio_dim=93, depth_start=0)
    ids = replay.add_parameters(**parameters(replay))
    for tick in range(ticks):
        row = transition(replay, tick)
        row["proprio"][:] = torch.tensor([tick, tick + 100.])[:, None]
        row["branch"][:] = torch.tensor([0, 1])
        # Environment 1 resets at the penultimate recorded tick.
        if tick == ticks - 2:
            row["continuous"][1] = False
            row["history_reset"][1] = True
        replay.append(row, ids)
    allowed = torch.zeros(8, 2, dtype=torch.bool)
    allowed[replay.order()[-1], 1] = True
    batch = replay.sample_starts(7, allowed, history_length=10)
    expected = torch.tensor([ticks - 2 + 100.] * 9 + [ticks - 1 + 100.])
    torch.testing.assert_close(batch["history"][..., 0], expected.expand(7, -1))
    assert batch["branch"].eq(1).all()
    assert "history" not in replay.fields
    # Reference slot has no reset and must not wrap from oldest to newest.
    allowed.zero_(); allowed[replay.order()[-1], 0] = True
    batch = replay.sample_starts(1, allowed, history_length=10)
    first = max(0, ticks - 8)
    expected = torch.arange(ticks - 10, ticks).clamp_min(first).float()
    torch.testing.assert_close(batch["history"][0, :, 0], expected)


def test_push_breaks_world_model_sequences_without_erasing_policy_history():
    replay = ReplayBuffer(8, 2, state_dim=71, action_dim=29, body_count=14, link_count=32, proprio_dim=93, depth_start=0)
    ids = replay.add_parameters(**parameters(replay))
    for tick in range(8):
        row = transition(replay, tick)
        row["proprio"].fill_(tick)
        row["history_reset"].fill_(tick == 0)
        # Pushes change the physics between transitions, while retaining sensor history.
        if tick == 4:
            row["continuous"].zero_()
        replay.append(row, ids)
    allowed = torch.zeros(8, 2, dtype=torch.bool)
    allowed[7] = True
    batch = replay.sample_starts(5, allowed, history_length=10)
    expected = torch.tensor([0., 0., 0., 1., 2., 3., 4., 5., 6., 7.])
    torch.testing.assert_close(batch["history"][..., 0], expected.expand(5, -1))
    sequences = replay.sample_sequences(128, 4)
    assert set(sequences["frame"][:, 0].tolist()) == {0, 4}


def test_dual_replay_reads_cached_depth_and_keeps_command_metadata():
    replay = ReplayBuffer(8, 2, state_dim=71, action_dim=29, body_count=14, link_count=32, depth_shape=(1, 2, 3), depth_start=1, proprio_dim=93)
    ids = replay.add_parameters(**parameters(replay))
    for tick in range(8):
        row = transition(replay, tick)
        row["history_reset"].fill_(tick in (0, 4))
        row["command"][:, 0] = tick * .1
        row["goal_frame"][:] = 100 + tick
        row["goal_end"][:] = 150
        row["command_from_reference"][:] = True
        row["depth"] = torch.full((1, 1, 2, 3), float(tick))
        replay.append(row, ids)
    sampled = replay.sample_starts(30, torch.ones(8, 2, dtype=torch.bool),
        history_length=10, fields=('state', 'frame', 'command', 'goal_frame', 'goal_end', 'depth'))
    torch.testing.assert_close(sampled['depth'][:, 0, 0, 0], sampled['frame'].float())
    assert 'camera_history' not in sampled and 'camera_history_reset' not in sampled
    torch.testing.assert_close(sampled["command"][:, 0], sampled["frame"] * .1)
    assert (sampled["goal_frame"] == sampled["frame"] + 100).all()
    assert sampled["goal_end"].eq(150).all()
