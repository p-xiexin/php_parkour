"""当前格式的原子保存、部署权重与 RNG 往返。"""
import random
from types import SimpleNamespace

import numpy as np
import torch

from wbt_training.supermimic.policy.model import Policy
from wbt_training.supermimic.utils.checkpoint import command_checkpoint, load_training, save_training
from wbt_training.supermimic.utils.rng import restore_rng, rng_state


def test_rng_roundtrip_restores_all_cpu_generators():
    state = rng_state()
    expected = random.random(), np.random.rand(), torch.rand(4)
    restore_rng(state)
    actual = random.random(), np.random.rand(), torch.rand(4)
    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)


def test_training_io_moves_as_one_file_without_replay(tmp_path):
    path = tmp_path / 'last.pt'
    state = {'actor': {'weight': torch.randn(3, 4)}, 'counters': {'iteration': 1000}}
    save_training(path, state)
    loaded = load_training(path)
    assert loaded['counters'] == state['counters']
    torch.testing.assert_close(loaded['actor']['weight'], state['actor']['weight'])
    assert list(tmp_path.iterdir()) == [path]


def test_command_export_loads_through_the_model_constructor(tmp_path):
    actor = Policy(history_length=2, encoder_hidden=(16,), decoder_hidden=(24,)).eval()
    config = SimpleNamespace(to_serializable_dict=lambda: {'robot': {'name': 'g1'}})
    depth = dict(camera_hz=50, control_hz=50, latency_frame=(3, 4), buffer_len=6)
    command_checkpoint(tmp_path/'command.pt', actor, config, depth, 32000)
    saved = load_training(tmp_path/'command.pt')
    restored = Policy(**saved['policy_config']).eval()
    restored.load_state_dict(saved['policy'])
    history, command, image = torch.randn(2, 2, 93), torch.randn(2, 3), torch.randn(2, 1, 58, 87)
    torch.testing.assert_close(restored.command(history, command, image), actor.command(history, command, image))
    assert saved['depth_config'] == depth and saved['iteration'] == 32000
