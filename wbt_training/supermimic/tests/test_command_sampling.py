"""指令想象按任务抽样，避免回合长度改变跟踪／速度目标的批量占比。"""
from types import SimpleNamespace

import pytest
import torch
from wbt_training.supermimic.env.task import TensorTask

from wbt_training.supermimic.training.trainer import Trainer
from wbt_training.supermimic.training.replay import ReplayBuffer
from wbt_training.supermimic.tests.test_replay import parameters, transition


def fixture():
    replay = ReplayBuffer(8, 4, state_dim=71, action_dim=29, body_count=14, link_count=32, depth_shape=(1, 2, 3), proprio_dim=93, depth_start=0)
    ids = replay.add_parameters(**parameters(replay))
    for tick in range(8):
        data = transition(replay, tick)
        data['branch'].fill_(1)
        data['goal_frame'].fill_(tick)
        data['goal_end'].fill_(100)
        data['reference_active'].fill_(True)
        data['depth'] = torch.zeros(4, 1, 2, 3)
        replay.append(data, ids)
    rollout = object.__new__(Trainer)
    rollout.replay, rollout.device = replay, "cpu"
    rollout.rollout = SimpleNamespace(horizon=3)
    rollout.horizon = 3
    rollout.actor = SimpleNamespace(history_length=1)
    rollout.task = SimpleNamespace(device='cpu', max_episode_steps=100)
    rollout.task.start_mask = TensorTask.start_mask.__get__(rollout.task)
    return rollout, replay


@pytest.mark.parametrize('batch_size', [1, 8, 9, 128])
def test_unequal_pools_still_contribute_half_the_command_batch(batch_size):
    rollout, replay = fixture()
    # 一个跟踪起点、31 个随机速度起点，批量比例不随回放占比变化。
    replay.fields['command_from_reference'][0, 0] = True
    batch = rollout.sample_policy( batch_size, 1)
    assert len(batch['state']) == batch_size
    assert batch['command_from_reference'].sum() == (batch_size+1)//2


@pytest.mark.parametrize('paired', [False, True])
def test_missing_task_pool_uses_all_available_valid_starts(paired):
    rollout, replay = fixture()
    replay.fields['command_from_reference'].fill_(paired)
    batch = rollout.sample_policy( 9, 1)
    assert len(batch['state']) == 9
    assert batch['command_from_reference'].eq(paired).all()


def test_task_balancing_preserves_reference_and_observation_boundaries():
    rollout, replay = fixture()
    replay.fields['command_from_reference'][:, 0] = True
    replay.fields['reference_active'][1:, 0] = False
    replay.fields['reference_active'][1, 0] = True
    replay.fields['goal_end'][1, 0] = 2  # 尚未到片尾，但已没有完整想象窗口。
    replay.fields['reference_active'][2, 0] = True
    replay.fields['observation_valid'][2, 0] = False
    replay.fields['reference_active'][:, 1:] = False  # 不限制随机速度任务。
    replay.fields['goal_end'][:, 1:] = 0
    batch = rollout.sample_policy( 64, 1)
    paired = batch['command_from_reference']
    assert paired.sum() == 32
    assert batch['frame'][paired].eq(0).all()
    assert (~batch['reference_active'][~paired]).all()


def test_unavailable_paired_windows_fall_back_to_random_task():
    rollout, replay = fixture()
    replay.fields['command_from_reference'][:, 0] = True
    replay.fields['reference_active'][:, 0] = False
    batch = rollout.sample_policy( 8, 1)
    assert len(batch['state']) == 8
    assert not batch['command_from_reference'].any()
