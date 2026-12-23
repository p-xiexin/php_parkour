"""G1 sampling contracts with the LoNG replay and a synthetic motion loader."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict

from supermimic.g1.sampler import world_model_batch
from supermimic.models.mimic.data_sampler import (
    FEATURES, SamplingData, insert_transition, policy_batch, sample_starts, sample_windows,
)
from thirdparty.supermimic import CapturedUpdate, PolicyBatch, WorldModelBatch
from thirdparty.supermimic.replay_buffer import Feature, ReplayBuffer


def _replay(n=1, capacity=5, window=3, horizon=2, batch=32, max_episode_length=20, iterations=2):
    cfg = SimpleNamespace(
        replay_capacity=capacity, iterations=iterations, wm_only_iterations=1,
        world_model=SimpleNamespace(batch_size=batch, horizon=window),
        policy=SimpleNamespace(batch_size=batch, horizon=horizon, action_delay_prob=.5),
    )
    # Two source clips in the same terrain, then a scene change at frame 15.
    ends = torch.zeros(24, dtype=torch.bool)
    ends[[9, 23]] = True
    scenes = (torch.arange(24) >= 15).long()
    joints = torch.arange(24.)[:, None].expand(-1, 29)
    bodies = torch.arange(24.)[:, None, None] + 100 * torch.arange(14.)[None, :, None]
    xyz = bodies.expand(-1, -1, 3)
    motion = SimpleNamespace(
        motion_ends=ends, get_joint_pos=joints.__getitem__, get_joint_vel=(-joints).__getitem__,
        get_body_pos_w=xyz.__getitem__, get_body_quat_w=bodies.expand(-1, -1, 4).__getitem__,
        get_body_lin_vel_w=xyz.__getitem__, get_body_ang_vel_w=(-xyz).__getitem__,
    )
    command = SimpleNamespace(motion=motion, tracked_body_indexes=torch.arange(13, -1, -1))
    origins = torch.arange(n).float()[:, None].expand(-1, 3)
    env = SimpleNamespace(
        device=origins.device, num_envs=n, max_episode_length=max_episode_length,
        default_dof_pos=origins[:, :1].expand(-1, 29),
        command_manager=SimpleNamespace(get_state=lambda name: command),
        simulator=SimpleNamespace(scene=SimpleNamespace(env_origins=origins)),
    )
    physics = origins[:, :1].expand(-1, 33), torch.zeros(n, 30, 3)
    with patch("supermimic.models.mimic.data_sampler.physical_parameters", return_value=physics):
        data = SamplingData(cfg, env, scenes, tree=None)
    return ReplayBuffer(capacity, n, FEATURES), data


def _step(t, n=1, **overrides):
    frame = torch.full((n,), t)
    state = frame[:, None].float().expand(n, 71)
    action = state[:, :29]
    return TensorDict({
        "state": state, "control": action + 10, "next_state": state + 100,
        "physics_end": torch.zeros(n, dtype=torch.bool),
        "reference_frame": frame, "previous_action": action + 20,
        "aligned_pos_w": state[:, None, :3].expand(-1, 14, 3),
        "aligned_quat_w": state[:, None, :4].expand(-1, 14, 4),
        "episode_step": frame,
        **overrides,
    }, batch_size=[n])


@pytest.mark.parametrize("event", ["terminated", "truncated"])
def test_replay_chooses_window_and_history_boundaries_per_call(event):
    flags = {name: Feature((), torch.bool) for name in ("terminated", "truncated", "cut")}
    replay = ReplayBuffer(3, 1, {**flags, "time": Feature((), torch.long)})
    for t in range(3):
        row = {name: torch.tensor([False]) for name in flags}
        row[event] = torch.tensor([t == 0])
        row["cut"] = torch.tensor([t == 1])
        replay.insert(TensorDict({**row, "time": torch.tensor([t])}, batch_size=[1]))

    def latest(storage, candidates, batch_size):
        return torch.full((batch_size,), len(candidates[0]) - 1)

    # A boundary may end a window. History starts on the following frame.
    assert replay.sample_sequences(1, 2)["time"][:, 0].tolist() == [1, 2]
    assert replay.sample_sequences(1, 2, boundary="cut")["time"][:, 0].tolist() == [0, 1]
    _, history, _ = replay.sample_starts(1, 3, sampler=latest)
    assert history["time"][:, 0].tolist() == [1, 1, 2]
    _, history, _ = replay.sample_starts(1, 3, boundary="cut", sampler=latest)
    assert history["time"][:, 0].tolist() == [2, 2, 2]


def test_wrap_samples_uniform_windows_and_independent_valid_policy_starts():
    replay, data = _replay(n=4, batch=128)
    assert sample_windows(replay, data, 1) is None and sample_starts(replay, data) is None
    for t in range(7):
        insert_transition(replay, data, _step(t, 4, physics_end=torch.tensor([True, False, t == 3, t == 4])))

    # Retained frames 2..6 give five equally likely (time, env) pairs.
    candidates = torch.tensor([[2, 1], [2, 3], [3, 1], [4, 1], [4, 2]])
    for _ in range(2):
        with torch.random.fork_rng(devices=[]):
            starts, envs = candidates[torch.randint(5, (128,))].unbind(1)
        window = world_model_batch(sample_windows(replay, data, 1)[0], data)
        assert isinstance(window, WorldModelBatch)
        assert window.controls.shape == (3, 128, 29) and window.targets.shape == (3, 128, 71)
        torch.testing.assert_close(window.context[0].physics_norm[:, 0], envs.float())
        torch.testing.assert_close(window.initial_state[:, 0], starts.float())
        time = starts.float() + torch.arange(3)[:, None]
        torch.testing.assert_close(window.controls[..., 0], time + 10)
        torch.testing.assert_close(window.targets[..., 0], time + 100)
        assert window.context[-1] is window.context[0] and window.context[0].reference is None
        assert window.context[0].delay_action is None

    # Policy draws weight each valid pair equally, independent of the physics window counts.
    with torch.random.fork_rng(devices=[]):
        candidates = torch.cartesian_prod(torch.arange(2, 7), torch.arange(4))
        pairs = candidates[torch.randint(len(candidates), (128,))]
        delay = torch.rand(128, 1) < .5
        rng = torch.get_rng_state()
    starts = policy_batch(sample_starts(replay, data), data)
    torch.testing.assert_close(starts.initial_state[:, 0], pairs[:, 0].float())
    torch.testing.assert_close(starts.context[0].physics_norm[:, 0], pairs[:, 1].float())
    torch.testing.assert_close(starts.context[0].delay_action, delay)
    assert all(ctx.delay_action is starts.context[0].delay_action for ctx in starts.context)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph replay")
def test_cuda_graph_resamples_delays_for_each_policy_update():
    with torch.device("cuda"):
        _, data = _replay(batch=256)
        starts = _step(1, 256, env_id=torch.zeros(256, dtype=torch.long))

    def draw(batch):
        return {"delay": policy_batch(batch, data).context[0].delay_action}

    captured = CapturedUpdate(draw)
    for _ in range(4):
        captured(starts)
    first = captured(starts)["delay"].clone()
    second = captured(starts)["delay"]
    assert not torch.equal(first, second)


def test_push_breaks_physics_but_the_newest_state_is_a_policy_start():
    replay, data = _replay(n=2, capacity=2, window=2)
    insert_transition(replay, data, _step(1, 2, physics_end=torch.ones(2, dtype=torch.bool)))
    insert_transition(replay, data, _step(2, 2))
    assert sample_windows(replay, data, 1) is None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        sampled = sample_starts(replay, data)
    frames, envs = sampled["reference_frame"], sampled["env_id"]
    assert frames.unique().tolist() == [1, 2]
    starts = policy_batch(sampled, data)
    assert isinstance(starts, PolicyBatch) and len(starts.context) == 3
    assert (starts.initial_state == frames[:, None]).all()
    assert (starts.initial_memory == frames[:, None] + 20).all()
    for t, context in enumerate(starts.context):
        ref = context.reference
        assert (context.default_joint_pos == envs[:, None]).all()
        assert (ref.joint_pos == frames[:, None] + t).all()
        assert (ref.body_pos_w[:, 0] == (1300 + frames + t + envs)[:, None]).all()
        assert (ref.body_lin_vel_w[:, 0] == (1300 + frames + t)[:, None]).all()
        if t == 0:
            assert (context.aligned_reference[0] == frames[:, None, None]).all()
        else:
            assert context.aligned_reference is None

    insert_transition(replay, data, _step(3, 2))
    assert (world_model_batch(sample_windows(replay, data, 1)[0], data).initial_state == 2).all()


@pytest.mark.parametrize("frame, episode_step", [(7, 1), (13, 1), (2, 18), (21, 1)])
def test_bootstrap_cannot_reach_clip_end_new_scene_or_timeout(frame, episode_step):
    replay, data = _replay(capacity=1, window=1)
    insert_transition(replay, data, _step(frame, episode_step=torch.tensor([episode_step])))
    assert sample_starts(replay, data) is None
    assert (world_model_batch(sample_windows(replay, data, 1)[0], data).targets == frame + 100).all()


@pytest.mark.parametrize("horizon, max_episode_length, reason", [(8, 8, "timeout"), (9, 20, "reference clip")])
def test_impossible_starts_only_block_policy_training(horizon, max_episode_length, reason):
    # Frames 0..8 are the longest uninterrupted span, including the bootstrap.
    with pytest.raises(ValueError, match=reason):
        _replay(horizon=horizon, max_episode_length=max_episode_length)

    replay, data = _replay(horizon=horizon, max_episode_length=max_episode_length, iterations=1)
    for t in range(data.window):
        insert_transition(replay, data, _step(t))
    assert sample_windows(replay, data, 1) is not None
    assert sample_starts(replay, data) is None


def test_last_nonterminal_frame_can_bootstrap_just_before_timeout():
    replay, data = _replay(horizon=8, max_episode_length=9)
    insert_transition(replay, data, _step(0))
    assert (sample_starts(replay, data)["reference_frame"] == 0).all()


@pytest.mark.parametrize("episode_step", [0, 9])
def test_episode_or_clip_end_cuts_windows_and_allows_new_policy_starts(episode_step):
    replay, data = _replay(capacity=2, window=2)
    insert_transition(replay, data, _step(8, physics_end=torch.tensor([True])))
    assert sample_starts(replay, data) is None
    insert_transition(replay, data, _step(10, episode_step=torch.tensor([episode_step])))
    assert sample_windows(replay, data, 1) is None
    assert (sample_starts(replay, data)["reference_frame"] == 10).all()


def test_external_reset_and_collection_gap_cut_open_windows_explicitly():
    replay, data = _replay(n=2, capacity=2, window=2)
    insert_transition(replay, data, _step(1, 2))
    replay.truncate(torch.tensor([True, False]))
    insert_transition(replay, data, _step(2, 2, episode_step=torch.tensor([0, 2])))
    assert (sample_windows(replay, data, 1)["env_id"] == 1).all()
    replay.truncate()
    insert_transition(replay, data, _step(4, 2))
    assert sample_windows(replay, data, 1) is None
    # Overwriting the slot releases its previous gap.
    insert_transition(replay, data, _step(5, 2))
    insert_transition(replay, data, _step(6, 2))
    assert (sample_windows(replay, data, 1)["state"] == 5).all()


@pytest.mark.parametrize("key, value", [
    ("control", torch.zeros(1, 1)),
    ("reference_frame", torch.tensor([1], dtype=torch.int32)),
])
def test_first_insert_rejects_broadcast_or_implicit_cast(key, value):
    replay, data = _replay()
    with pytest.raises(ValueError, match=key):
        insert_transition(replay, data, _step(1, **{key: value}))
    assert replay.step == 0


def test_one_draw_preserves_update_time_and_batch_order():
    replay, data = _replay(n=2, window=3, batch=7)
    for t in range(5):
        insert_transition(replay, data, _step(t, 2))
    with torch.random.fork_rng(devices=[]):
        expected = torch.randint(6, (3, 7))
    windows = sample_windows(replay, data, 3)
    for rows, raw in zip(expected, windows.unbind(0), strict=True):
        batch = world_model_batch(raw, data)
        frames = rows // 2 + torch.arange(3)[:, None]
        torch.testing.assert_close(batch.initial_state[:, 0], frames[0].float())
        torch.testing.assert_close(batch.controls[..., 0], frames.float() + 10)
        torch.testing.assert_close(batch.targets[..., 0], frames.float() + 100)
        torch.testing.assert_close(batch.context[0].physics_norm[:, 0], (rows % 2).float())
