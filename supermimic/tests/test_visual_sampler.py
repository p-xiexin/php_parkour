"""SuperVisualMimic frame sampling and causal warm starts without a simulator."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict

from supermimic.g1.sampler import append_frame, world_model_batch
from supermimic.models.visual import data_sampler as sampler
from supermimic.models.visual.observation import SensorHistory, VisualInputs
from thirdparty.supermimic.replay_buffer import ReplayBuffer


def _replay(n=1, capacity=10, window=8, horizon=3, batch=128):
    cfg = SimpleNamespace(
        replay_capacity=capacity, world_model=SimpleNamespace(batch_size=batch, horizon=window),
        policy=SimpleNamespace(batch_size=batch, horizon=horizon),
    )
    frames = torch.arange(32)
    scenes = frames // 16
    last = scenes * 16 + 15
    joints = frames.float()[:, None].expand(-1, 29)
    xyz = joints[:, None, :3].expand(-1, 14, -1)
    motion = SimpleNamespace(
        motion_ends=frames == last, get_joint_pos=joints.__getitem__, get_joint_vel=joints.__getitem__,
        get_body_pos_w=xyz.__getitem__, get_body_quat_w=joints[:, None, :4].expand(-1, 14, -1).__getitem__,
        get_body_lin_vel_w=xyz.__getitem__, get_body_ang_vel_w=xyz.__getitem__,
    )
    command = SimpleNamespace(motion=motion, tracked_body_indexes=torch.arange(14), last_frame=last)
    origins = torch.arange(n).float()[:, None].expand(-1, 3)
    env = SimpleNamespace(
        device="cpu", num_envs=n,
        command_manager=SimpleNamespace(get_state=lambda name: command),
        simulator=SimpleNamespace(scene=SimpleNamespace(env_origins=origins)),
    )
    physics = origins[:, :1].expand(-1, 33)
    with patch.object(sampler, "physical_parameters", return_value=physics):
        data = sampler.SamplingData(cfg, env, scenes)
    assert data.last_frame is command.last_frame
    return ReplayBuffer(capacity, n, sampler.FEATURES), data


def _step(t, n=1, **overrides):
    frame = torch.full((n,), t)
    stamp = frame[:, None].float()
    return TensorDict({
        "state": stamp.expand(-1, 71), "control": (stamp + 10).expand(-1, 29),
        "previous_action": (stamp + 20).expand(-1, 29), "reference_frame": frame,
        "actor_obs": (stamp + 100).expand(-1, 93),
        "physics_end": torch.zeros(n, dtype=torch.bool), "history_end": torch.zeros(n, dtype=torch.bool),
        **overrides,
    }, batch_size=[n])


def test_visual_dynamics_sample_environment_then_time_and_use_seven_transitions():
    replay, data = _replay(n=3, batch=2048)
    assert sampler.sample_windows(replay, data, 1) is None and sampler.sample_starts(replay, data) is None
    for t in range(14):
        # After wrap, frames 4..13 remain. A boundary at the final frame is allowed.
        ends = torch.tensor([t in (5, 13), t == 13, t == 9])
        append_frame(replay, data, _step(t, 3, physics_end=ends))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        windows = sampler.sample_windows(replay, data, 3)
    # Env 0 has one start (6), env 1 has three (4,5,6), env 2 has none.
    pairs = windows["env_id"] * 3 + windows["reference_frame"] - 4
    freq = pairs.flatten().bincount().float() / pairs.numel()
    torch.testing.assert_close(freq, torch.tensor([0., 0., .5, 1 / 6, 1 / 6, 1 / 6]), atol=.025, rtol=0)
    assert windows.batch_size == (3,)
    for window in windows.unbind(0):
        batch = world_model_batch(window, data)
        ticks = torch.arange(7)[:, None] + window["reference_frame"]
        assert len(batch.context) == 7
        torch.testing.assert_close(batch.context[0].physics_norm[:, 0], window["env_id"].float())
        torch.testing.assert_close(batch.initial_state[:, 0], ticks[0].float())
        torch.testing.assert_close(batch.controls[..., 0], ticks.float() + 10)
        torch.testing.assert_close(batch.targets[..., 0], ticks.float() + 1)


def test_visual_history_crosses_pushes_but_stops_at_resets_and_collection_gaps():
    replay, data = _replay(n=2, window=4)
    for t in range(6):
        # Reset after frame 1, then push after frame 3 without losing the sensor stream.
        step = _step(t, 2, physics_end=torch.full((2,), t in (1, 3)), history_end=torch.full((2,), t == 1))
        append_frame(replay, data, step)
    assert sampler.sample_windows(replay, data, 1) is None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        starts = sampler.sample_starts(replay, data)
    assert starts["reference_frame"].unique().tolist() == list(range(6))
    starts = starts[starts["reference_frame"] == 5][:4]
    expected = torch.tensor([2.] * 7 + [3., 4.]).expand(4, -1)
    torch.testing.assert_close(starts["past_states"][..., 0], expected)
    torch.testing.assert_close(starts["past_proprio"][..., 0], expected + 100)
    assert starts["padding"].sum() == 4 * 6

    vision = VisualInputs.__new__(VisualInputs)
    vision.noise, vision.share, vision.max_lag = torch.ones(93), .5, 4
    memory = vision.warm_start(starts)
    torch.testing.assert_close(memory.proprio[:, :7], memory.proprio[:, 6:7].expand(-1, 7, -1))
    torch.testing.assert_close(memory.states[..., 0], torch.tensor([[2., 2., 3., 4.]]).expand(2, -1))
    assert (memory.proprio - starts["past_proprio"]).abs().max() <= 1.

    replay.truncate()
    append_frame(replay, data, _step(6, 2))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        starts = sampler.sample_starts(replay, data)
    starts = starts[starts["reference_frame"] == 6]
    assert len(starts) and starts["padding"].all() and (starts["past_states"] == 6).all()


def test_terminal_starts_hold_each_clips_last_frame_without_drawing_action_delay():
    replay, data = _replay(n=3, horizon=32)
    done = torch.ones(3, dtype=torch.bool)
    append_frame(replay, data, _step(
        0, 3, reference_frame=torch.tensor([14, 15, 31]), episode_step=torch.full((3,), 499),
        physics_end=done, history_end=done,
    ))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        starts = sampler.sample_starts(replay, data)
        split = len(starts) // 2
        history = SensorHistory(starts["past_proprio"], starts["past_states"][split:, -4:], torch.zeros(split, 7))
        rng = torch.get_rng_state()
        batch = sampler.policy_batch(starts, data, history)
        assert torch.equal(torch.get_rng_state(), rng)
    frames = starts["reference_frame"]
    assert frames.unique().tolist() == [14, 15, 31]
    assert starts["padding"].all() and len(batch.context) == 33
    previous, memory = batch.initial_memory
    torch.testing.assert_close(previous, starts["previous_action"])
    assert memory is history
    for t, context in enumerate(batch.context):
        expected = (frames + t).minimum(data.last_frame[frames])
        torch.testing.assert_close(context.reference_frame, expected)
        torch.testing.assert_close(context.reference.joint_pos[:, 0], expected.float())
        torch.testing.assert_close(context.reference.body_pos_w[:, 0, 0], expected.float() + starts["env_id"])


def test_replay_must_fit_sensor_history_and_one_transition():
    with pytest.raises(ValueError, match="sensor history"):
        _replay(capacity=9)
    with pytest.raises(ValueError, match="two recorded frames"):
        _replay(window=1)
    replay, data = _replay()
    with pytest.raises(ValueError, match="actor_obs"):
        append_frame(replay, data, _step(0, actor_obs=torch.zeros(1, 1)))
    assert replay.step == 0
