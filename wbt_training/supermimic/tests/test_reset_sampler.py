"""Official window returns, visit-count updates and PHP frame sampling."""

import random

import numpy as np
import pytest
import torch

from wbt_training.supermimic.tests.test_environment import return_sampler_fixture


def record(sampler, *, frames=0, rewards=1., terminated=False, clip_end=False, timed_out=False):
    values = []
    for value, dtype in ((frames, torch.long), (rewards, torch.float32),
                         (terminated, torch.bool), (clip_end, torch.bool), (timed_out, torch.bool)):
        value = torch.as_tensor(value, dtype=dtype)
        values.append(value.expand(sampler.env.num_envs))
    return sampler.record(*values)


def test_unmeasured_bins_start_at_maximum_value_and_use_php_global_bins():
    sampler = return_sampler_fixture()
    assert sampler.frame_count == 12 and sampler.bin_count == 4
    assert sampler.v_max == 2.
    assert sampler.value.eq(2.).all() and not sampler.count.any() and not sampler.effort.any()
    assert sampler.effort.dtype == torch.float64
    torch.testing.assert_close(sampler.sampling_probabilities, torch.full((4,), .25))
    frames = torch.tensor([0, 2, 3, 5, 6, 8, 9, 11])
    assert sampler._bins(frames).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    # Internal marker 6 and the next clip's frame 7 share the same global bin.
    assert sampler._bins(torch.tensor([6, 7])).tolist() == [2, 2]


def test_distribution_updates_only_after_twenty_collected_steps():
    sampler = return_sampler_fixture(num_envs=1)
    for _ in range(19):
        assert record(sampler) is None
    assert not sampler.count.any() and not sampler.effort.any()
    assert sampler._step == 19
    probabilities = record(sampler)
    assert sampler._step == 0
    assert probabilities is sampler.sampling_probabilities
    torch.testing.assert_close(sampler.value, torch.full((4,), 2.), rtol=0, atol=0)
    torch.testing.assert_close(sampler.count, torch.tensor([1., 0., 0., 0.]))
    torch.testing.assert_close(sampler.effort, torch.full((4,), .0625, dtype=torch.float64))
    before = sampler.state_dict()
    for _ in range(5):
        sampler.sample_global_time_steps(8)
        sampler.get_stats()
        sampler.update_bin_failed_count()
        sampler.update_current_bin_failed_count(torch.tensor([0]))
    for name, value in before.items():
        torch.testing.assert_close(getattr(sampler, name), value, rtol=0, atol=0)


@pytest.mark.parametrize("end_kind,expected_second", [
    ("failure", 2.), ("timeout", 5.), ("clip", 4.5),
])
def test_returns_cut_mid_window_and_bootstrap_from_correct_bin(end_kind, expected_second):
    sampler = return_sampler_fixture(num_envs=1, horizon=4)
    sampler.value[:] = torch.tensor([2., 4., 6., 8.])
    sampler._frames[:] = torch.tensor([[0, 5, 7, 8]])
    sampler._rewards[:] = torch.tensor([[1., 2., 100., 200.]])
    field = {"failure": "_terminated", "timeout": "_timed_out", "clip": "_clip_end"}[end_kind]
    getattr(sampler, field)[0, 1] = True
    # The next episode's high rewards must not leak across the step ending at frame 5.
    # At window end, frame 8 bootstraps from frame 9's value 8, not global mean 5.
    torch.testing.assert_close(
        sampler._returns(), torch.tensor([[1 + .5 * expected_second, expected_second, 202., 204.]]),
        rtol=0, atol=0,
    )


def test_last_frame_bootstrap_clamps_index_and_failure_has_priority_inside_sampler():
    sampler = return_sampler_fixture(num_envs=3, horizon=1)
    sampler.value[:] = torch.tensor([2., 4., 6., 8.])
    sampler._frames.fill_(11)
    sampler._rewards.fill_(3.)
    sampler._terminated[0] = True
    sampler._clip_end[:2] = True
    sampler._timed_out[:] = True
    # The caller supplies official timeout/failure precedence. Once supplied,
    # termination bootstraps zero, clip end the mean, plain timeout the next bin.
    torch.testing.assert_close(sampler._returns().flatten(), torch.tensor([3., 5.5, 7.]))


def test_each_environment_episode_bin_contributes_one_mean_sample():
    sampler = return_sampler_fixture(num_envs=2, horizon=4)
    sampler._frames[:] = torch.tensor([[0, 1, 1, 2], [0, 3, 3, 4]])
    sampler._rewards[:] = torch.tensor([[1., 2., 4., 8.], [10., 20., 40., 80.]])
    sampler._terminated[:] = torch.tensor([[False, True, False, True], [False, False, False, True]])
    # env0's two episodes contribute bin0 means 2 and 8. env1 contributes
    # bin0 mean 40 and bin1 mean (60+80+80)/3, regardless of visit counts.
    sampler._update()
    torch.testing.assert_close(sampler.count, torch.tensor([3., 1., 0., 0.]))
    torch.testing.assert_close(sampler.value, torch.tensor([50/3, 220/3, 2., 2.]))


def test_memory_cap_weights_old_samples_instead_of_fixed_ema():
    sampler = return_sampler_fixture(num_envs=3, horizon=1, memory=256)
    sampler.count[:] = torch.tensor([1000., 1., 500., 0.])
    sampler.value[:] = torch.tensor([7., 5., 3., 2.])
    # Two independent samples at bin0, one at bin1; failure eliminates bootstrap.
    record(sampler, frames=[0, 1, 3], rewards=[10., 20., 9.], terminated=True)
    torch.testing.assert_close(sampler.count, torch.tensor([258., 2., 256., 0.]))
    torch.testing.assert_close(sampler.value, torch.tensor([7 + (30 - 2 * 7)/258, 7., 3., 2.]))


def test_focus_squared_effort_and_keep_distribution_match_exact_formula():
    sampler = return_sampler_fixture()
    effort = torch.zeros(4, dtype=torch.float64)
    for values in ([0., 1., 2., 3.], [3., 0., 2., 1.], [3., 0., 2., 1.]):
        sampler.value[:] = torch.tensor(values)
        focus = torch.softmax(-25. * sampler.value / sampler.v_max, 0)
        effort += focus.double().square()
        expected = .5/4 + .4*focus + .1*(effort/effort.sum()).float()
        actual = sampler._distribution()
        torch.testing.assert_close(sampler.effort, effort, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual.sum(), torch.tensor(1.))


def test_global_frame_sampling_matches_php_formula_and_random_stream():
    sampler = return_sampler_fixture(num_envs=1)
    sampler.probabilities[:] = torch.tensor([.1, .2, .3, .4])
    rng = torch.get_rng_state()
    bins = torch.multinomial(sampler.probabilities, 800, replacement=True)
    expected = (((bins + torch.rand(800))/4)*12).long().clamp_(0, 11)
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(rng)
    actual = sampler.sample_global_time_steps(800)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert actual.min() == 0 and actual.max() == 11
    # PHP MotionCommand.reset handles sampled clip markers, not this distribution.
    assert (actual == 6).any() and (actual == 11).any()


def test_record_copies_pre_step_inputs_before_environment_mutates_them():
    sampler = return_sampler_fixture(num_envs=1)
    frame, reward = torch.tensor([5]), torch.tensor([2.])
    done = torch.tensor([False])
    sampler.record(frame, reward, done, done, done)
    frame.fill_(9); reward.fill_(100.); done.fill_(True)
    assert sampler._frames[0, 0] == 5 and sampler._rewards[0, 0] == 2.
    assert not sampler._dones().any()


def test_resume_preserves_statistics_and_discards_partial_window_without_rng_draws():
    sampler = return_sampler_fixture(num_envs=1, horizon=2)
    record(sampler, frames=0, rewards=1., terminated=True)
    record(sampler, frames=7, rewards=3., clip_end=True)
    record(sampler, frames=4, rewards=100.)
    saved = sampler.state_dict()
    assert set(saved) == {"value", "count", "effort", "probabilities"}
    restored = return_sampler_fixture(num_envs=1, horizon=2)
    record(restored, rewards=50.)
    py_rng, np_rng, rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    restored.load_state_dict(saved)
    for name, value in saved.items():
        torch.testing.assert_close(getattr(restored, name), value, rtol=0, atol=0)
        assert getattr(restored, name).data_ptr() != value.data_ptr()
    assert restored._step == 0
    for name in ("_frames", "_rewards", "_terminated", "_clip_end", "_timed_out"):
        assert not getattr(restored, name).any()
    assert random.getstate() == py_rng and torch.equal(torch.get_rng_state(), rng)
    after_np = np.random.get_state()
    assert after_np[0] == np_rng[0] and after_np[2:] == np_rng[2:]
    np.testing.assert_array_equal(after_np[1], np_rng[1])
    sampler.value.add_(10.)
    torch.testing.assert_close(restored.value, saved["value"], rtol=0, atol=0)


def test_evaluation_and_php_global_reset_do_not_change_learned_sampling():
    sampler = return_sampler_fixture(num_envs=1, horizon=2)
    record(sampler, terminated=True)
    record(sampler, rewards=3., clip_end=True)
    before = sampler.state_dict()
    sampler.env.is_evaluating = True
    assert record(sampler, rewards=100.) is None
    sampler.sample_global_time_steps(5)
    sampler.get_stats()
    sampler.init_buffers()
    for name, value in before.items():
        torch.testing.assert_close(getattr(sampler, name), value, rtol=0, atol=0)
    assert sampler._step == 0 and not sampler.metrics


def test_command_rewards_do_not_change_reference_sampling_distribution():
    full = return_sampler_fixture(num_envs=4, horizon=2)
    reference = return_sampler_fixture(num_envs=2, horizon=2)
    full.reference_envs = torch.tensor([True, True, False, False])
    frames = torch.tensor([0, 4, 7, 9])
    rewards = torch.tensor([.2, .3, -1e5, 1e5])
    for _ in range(2):
        record(full, frames=frames, rewards=rewards)
        record(reference, frames=frames[:2], rewards=rewards[:2])
    for key in ("value", "count", "effort", "probabilities"):
        torch.testing.assert_close(getattr(full, key), getattr(reference, key))


def test_command_resets_use_original_full_axis_uniform_sampling_and_rng():
    sampler = return_sampler_fixture()
    sampler.probabilities[:] = torch.tensor([1., 0., 0., 0.])
    sampler.uniform_reset = True
    rng = torch.get_rng_state()
    expected = torch.randint(sampler.frame_count, (2000,))
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(rng)
    actual = sampler.sample_global_time_steps(2000)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert actual.unique().tolist() == list(range(sampler.frame_count))
    torch.testing.assert_close(sampler.probabilities, torch.tensor([1., 0., 0., 0.]))
    sampler.uniform_reset = False
    assert sampler.sample_global_time_steps(100).max() < 3
