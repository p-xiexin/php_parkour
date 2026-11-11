from types import SimpleNamespace as NS

import pytest
import torch

from wbt_training.supermimic.checkpoint import restore_attributes, tensor_attributes
from wbt_training.supermimic.environment import ReturnQualitySampler


def fixture(*, lengths=(7, 5), num_envs=3, gamma=.5, **overrides):
    ends = torch.tensor(lengths).cumsum(0)
    starts = torch.cat((torch.zeros(1, dtype=torch.long), ends[:-1]))
    markers = torch.zeros(int(ends[-1]),dtype=torch.bool)
    markers[ends-1] = True
    command = NS(motion=NS(motion_start_idx=starts, motion_end_idx=ends,motion_ends=markers))
    env = NS(device="cpu", num_envs=num_envs, dt=.25, is_evaluating=False,
             command_manager=NS(get_state=lambda name: command),
             reward_manager=NS(_term_cfgs=[NS(weight=4.), NS(weight=-.5)]))
    config = dict(mode="return_quality", uniform_fraction=.5, hard_fraction=.4,
                  history_fraction=.1, bin_seconds=1., hardness=25.,
                  return_ema=.2, history_ema=.001)
    config.update(overrides)
    return ReturnQualitySampler(env, config, gamma)


def record(sampler, *, frame, step, reward, terminated=False, truncated=False, clip_end=False):
    def vector(value, dtype):
        return torch.full((sampler.env.num_envs,), value, dtype=dtype) if not isinstance(value, list) else torch.tensor(value, dtype=dtype)
    sampler.record(vector(frame, torch.long), vector(step, torch.long), vector(reward, torch.float32),
                   vector(terminated, torch.bool), vector(truncated, torch.bool), vector(clip_end, torch.bool))


def test_reference_mixture_and_history_update_match_exact_formula(monkeypatch):
    sampler = fixture()
    sampler.returns[:] = torch.tensor([0., 1., 2.])
    old_history = sampler.history.clone()
    hard = torch.softmax(-25*sampler.returns/sampler.maximum_return, 0)
    updated = old_history*.999+hard*.001
    expected = .5/3+.4*hard+.1*updated/updated.sum()
    observed = []
    def sample(probability, count, replacement):
        observed.append(probability.clone())
        return torch.arange(count) % 3
    monkeypatch.setattr(torch, "multinomial", sample)
    sampler.sample_global_time_steps(6)
    torch.testing.assert_close(observed[0], expected)
    torch.testing.assert_close(sampler.history, updated)
    torch.testing.assert_close(sampler.sampling_probabilities.sum(), torch.tensor(1.))


def test_bins_exclude_each_clip_marker_and_sampling_never_crosses_motion():
    sampler = fixture(lengths=(7, 5, 2), num_envs=1)
    assert sampler.frame.tolist() == [0, 4, 7, 12]
    assert sampler.width.tolist() == [4, 2, 4, 1]
    assert sampler.clip.tolist() == [0, 0, 1, 2]
    frames = sampler.sample_global_time_steps(2000)
    assert set(frames.tolist()) <= set([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 12])
    assert not any(marker in frames for marker in (6, 11, 13))


def test_combined_archive_uses_internal_markers_not_file_boundaries():
    original = fixture(lengths=(7,5,2),num_envs=1)
    motion = original.env.command_manager.get_state("motion_command").motion
    motion.motion_start_idx = torch.tensor([0])
    motion.motion_end_idx = torch.tensor([14])
    sampler = ReturnQualitySampler(original.env,original.config,original.gamma)
    assert sampler.starts.tolist() == [0,7,12]
    assert sampler.frame.tolist() == [0,4,7,12]
    record(sampler,frame=8,step=1,reward=0.,clip_end=True)
    assert sampler.start_bin.item() == 2


def test_quality_poor_but_not_failed_episodes_receive_more_sampling_priority():
    sampler = fixture(return_ema=1.)
    # Same length and natural completion; quality alone differs. With gamma .5,
    # reward 1 versus .1 yields bootstrapped values 2 versus .2.
    record(sampler, frame=[0, 4, 7], step=1, reward=[1., .1, 1.], clip_end=True)
    torch.testing.assert_close(sampler.returns, torch.tensor([2., .2, 2.]))
    probability = sampler.sampling_probabilities
    assert probability[1] > probability[0]
    assert probability[1] > probability[2]
    assert not sampler.active.any()


@pytest.mark.parametrize("end_kind", ["failure", "timeout", "clip"])
def test_bootstrap_distinguishes_failure_from_timeout_and_natural_clip(end_kind):
    sampler = fixture(num_envs=1, return_ema=1.)
    record(sampler, frame=0, step=1, reward=2.)
    kwargs = {"terminated": end_kind == "failure", "truncated": end_kind == "timeout", "clip_end": end_kind == "clip"}
    record(sampler, frame=1, step=2, reward=4., **kwargs)
    # Observed discounted return = 2+.5*4=4. A nonfailure cutoff bootstraps
    # average per-step reward3 * discount.25 / (1-gamma).5 =1.5.
    assert sampler.returns[0] == (4. if end_kind == "failure" else 5.5)
    assert sampler.returns[1:].eq(0).all()


def test_same_frozen_frame_preserves_episode_return_until_actual_end():
    sampler = fixture(num_envs=1, return_ema=1.)
    record(sampler, frame=1, step=1, reward=2.)
    record(sampler, frame=1, step=2, reward=4.)
    record(sampler, frame=1, step=3, reward=6., terminated=True)
    assert sampler.steps.item() == 3
    assert sampler.returns[0] == 2+.5*4+.25*6


def test_real_episode_restart_drops_previous_partial_return_even_with_same_frame():
    sampler = fixture(num_envs=1, return_ema=1.)
    record(sampler, frame=1, step=7, reward=100.)
    record(sampler, frame=1, step=1, reward=2., terminated=True)
    assert sampler.returns[0] == 2.


def test_evaluation_never_changes_episode_or_history_statistics():
    sampler = fixture()
    record(sampler, frame=0, step=1, reward=2.)
    before = tensor_attributes(sampler)
    sampler.env.is_evaluating = True
    record(sampler, frame=1, step=2, reward=100., terminated=True)
    sampler.sample_global_time_steps(64)
    after = tensor_attributes(sampler)
    for name, value in before.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(after[name], value, rtol=0, atol=0)
        else:
            assert after[name] == value


def test_zero_count_is_noop_and_negative_count_rejected_without_history_change():
    sampler = fixture()
    sampler.returns[0] = -10
    history = sampler.history.clone()
    assert sampler.sample_global_time_steps(0).shape == (0,)
    torch.testing.assert_close(sampler.history, history, rtol=0, atol=0)
    with pytest.raises(ValueError):
        sampler.sample_global_time_steps(-1)
    torch.testing.assert_close(sampler.history, history, rtol=0, atol=0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_rewards_fail_before_polluting_statistics(value):
    sampler = fixture(num_envs=1)
    before = tensor_attributes(sampler)
    with pytest.raises(FloatingPointError):
        record(sampler, frame=0, step=1, reward=value, terminated=True)
    after = tensor_attributes(sampler)
    for name, previous in before.items():
        if isinstance(previous, torch.Tensor):
            torch.testing.assert_close(after[name], previous, rtol=0, atol=0)


def test_invalid_checkpoint_statistics_fail_before_updating_history():
    sampler = fixture()
    sampler.returns[0] = torch.nan
    history = sampler.history.clone()
    with pytest.raises(FloatingPointError):
        sampler.sample_global_time_steps(4)
    torch.testing.assert_close(sampler.history, history, rtol=0, atol=0)


def test_checkpoint_tensor_attributes_restore_exact_partial_episode_and_sampling_state():
    original = fixture()
    record(original, frame=[0, 4, 7], step=1, reward=[1., .1, 1.])
    record(original, frame=[1, 5, 8], step=2, reward=[2., .2, 2.], terminated=[True, False, False])
    original.sample_global_time_steps(16)
    saved = tensor_attributes(original)
    restored = fixture()
    restore_attributes(restored, saved, "cpu")
    for name, expected in saved.items():
        actual = getattr(restored, name)
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            assert actual == expected
    record(original, frame=[2, 5, 9], step=3, reward=[2., .3, 2.], truncated=True)
    record(restored, frame=[2, 5, 9], step=3, reward=[2., .3, 2.], truncated=True)
    torch.testing.assert_close(restored.returns, original.returns, rtol=0, atol=0)


@pytest.mark.parametrize("config", [
    {"uniform_fraction": float("nan")},
    {"hard_fraction": float("inf")},
    {"hardness": float("nan")},
    {"history_ema": float("nan")},
    {"uniform_fraction": .6},
    {"hardness": 0.},
    {"bin_seconds": 0.},
])
def test_invalid_sampling_configuration_rejected_before_training(config):
    with pytest.raises(ValueError):
        fixture(**config)
