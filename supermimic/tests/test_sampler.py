"""G1 sampling contracts with the LoNG replay and a synthetic motion loader."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from supermimic.g1.sampler import (
    FEATURES, SamplingData, insert_transition, policy_batch, sample_starts, sample_windows, world_model_batch,
)
from thirdparty.supermimic import PolicyBatch, WorldModelBatch
from thirdparty.supermimic.replay_buffer import ReplayBuffer


def _replay(n=1, capacity=5, window=3, horizon=2, batch=32):
    cfg = SimpleNamespace(
        replay_capacity=capacity,
        world_model=SimpleNamespace(batch_size=batch, horizon=window),
        policy=SimpleNamespace(batch_size=batch, horizon=horizon),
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
        device="cpu", num_envs=n, max_episode_length=20, default_dof_pos=origins[:, :1].expand(-1, 29),
        command_manager=SimpleNamespace(get_state=lambda name: command),
        simulator=SimpleNamespace(scene=SimpleNamespace(env_origins=origins)),
    )
    data = SamplingData(cfg, env, scenes, physics_norm=origins[:, :1].expand(-1, 33), com_b=torch.zeros(30, 3))
    return ReplayBuffer(capacity, n, FEATURES), data


def _step(t, n=1, **overrides):
    frame = torch.full((n,), t)
    state = frame[:, None].float().expand(n, 71)
    action = state[:, :29]
    return TensorDict({
        "state": state, "control": action + 10, "next_state": state + 100,
        "terminated": torch.zeros(n, dtype=torch.bool), "truncated": torch.zeros(n, dtype=torch.bool),
        "reference_frame": frame, "previous_action": action + 20,
        "aligned_pos_w": state[:, None, :3].expand(-1, 14, 3),
        "aligned_quat_w": state[:, None, :4].expand(-1, 14, 4),
        "episode_step": frame, "observation_valid": frame >= 0,
        **overrides,
    }, batch_size=[n])


def test_wrap_samples_uniform_windows_and_independent_valid_policy_starts():
    replay, data = _replay(n=4, batch=128)
    assert sample_windows(replay, data, 1) is None and sample_starts(replay, data) is None
    for t in range(7):
        insert_transition(replay, data, _step(
            t, 4, terminated=torch.tensor([True, False, t == 3, t == 4]),
            observation_valid=torch.tensor([t in (1, 3, 6), t == 5, False, t == 6]),
        ))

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

    # Policy draws weight each valid pair equally, independent of the physics window counts.
    with torch.random.fork_rng(devices=[]):
        pairs = torch.tensor([[3, 0], [5, 1], [6, 0], [6, 3]])[torch.randint(4, (128,))]
        rng = torch.get_rng_state()
    starts = policy_batch(sample_starts(replay, data), data)
    torch.testing.assert_close(starts.initial_state[:, 0], pairs[:, 0].float())
    torch.testing.assert_close(starts.context[0].physics_norm[:, 0], pairs[:, 1].float())
    assert torch.equal(torch.get_rng_state(), rng)


def test_push_breaks_physics_but_the_newest_state_is_a_policy_start():
    replay, data = _replay(n=2, capacity=2, window=2)
    insert_transition(replay, data, _step(1, 2, truncated=torch.ones(2, dtype=torch.bool),
                                          observation_valid=torch.zeros(2, dtype=torch.bool)))
    assert sample_starts(replay, data) is None
    insert_transition(replay, data, _step(2, 2, observation_valid=torch.tensor([False, True])))
    assert sample_windows(replay, data, 1) is None
    starts = policy_batch(sample_starts(replay, data), data)
    assert isinstance(starts, PolicyBatch) and len(starts.context) == 3
    assert (starts.initial_state == 2).all() and (starts.initial_memory == 22).all()
    for t, context in enumerate(starts.context):
        ref = context.reference
        assert (context.default_joint_pos == 1).all() and context.com_b.shape == (32, 30, 3)
        assert (ref.joint_pos == 2 + t).all()
        assert (ref.body_pos_w[:, 0] == 1300 + 2 + t + 1).all()
        assert (ref.body_lin_vel_w[:, 0] == 1300 + 2 + t).all()
        if t == 0:
            assert (context.aligned_reference[0] == 2).all()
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


@pytest.mark.parametrize("frame, episode_step", [(10, 2), (15, 2), (4, 0), (4, 3)])
def test_adjacent_frames_cannot_bridge_clips_scenes_resets_or_skipped_steps(frame, episode_step):
    replay, data = _replay(capacity=2, window=2)
    insert_transition(replay, data, _step(frame - 1, episode_step=torch.tensor([1])))
    insert_transition(replay, data, _step(frame, episode_step=torch.tensor([episode_step])))
    assert sample_windows(replay, data, 1) is None


def test_rejected_broadcast_does_not_overwrite_and_skipped_frame_truncates_window():
    replay, data = _replay(capacity=2, window=2)
    insert_transition(replay, data, _step(1))
    insert_transition(replay, data, _step(2))
    with pytest.raises(ValueError, match="control"):
        insert_transition(replay, data, _step(3, control=torch.zeros(1, 1)))
    assert (world_model_batch(sample_windows(replay, data, 1)[0], data).initial_state == 1).all()
    insert_transition(replay, data, _step(4, episode_step=torch.tensor([3])))
    assert sample_windows(replay, data, 1) is None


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
