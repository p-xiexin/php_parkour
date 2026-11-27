"""Collection scheduling and fixed official optimizer learning rates."""
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from wbt_training.supermimic.tests.helpers import reference_parameter_groups


@pytest.mark.parametrize("utd", [.4, .3, 1.])
def test_schedule_preserves_collection_ratio_and_fixed_official_learning_rates(utd):
    with initialize_config_dir(version_base='1.3', config_dir=str(Path(__file__).resolve().parents[1]/'configs')):
        cfg = compose(config_name='train')
    cfg.schedule.utd = utd
    optimizer_groups = []
    for name in ('world', 'actor', 'critic'):
        model = torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.Linear(3,3),torch.nn.Linear(3,1))
        optimizers = instantiate(cfg.optimizer[name], parameter_groups=reference_parameter_groups([model]), device='cpu', _convert_='all')
        assert len(optimizers) == 2  # Adam and hidden-matrix Muon share the fixed base LR.
        assert cfg.optimizer[name].lr == .0002
        optimizer_groups.extend(group for optimizer in optimizers for group in optimizer.param_groups)
    schedule = instantiate(cfg.schedule)
    assert set(vars(schedule)) == {'utd', 'collection_remainder'}
    remainder = 0.
    before = torch.get_rng_state()
    for it in range(32000):
        remainder += 1/utd
        steps = int(remainder)
        remainder -= steps
        assert schedule.step(it) == steps
        assert schedule.collection_remainder == remainder
    assert schedule.step(250000) in (int(1/utd), int(1/utd)+1)
    assert torch.equal(torch.get_rng_state(), before)
    for group in optimizer_groups:
        assert float(group['lr']) == pytest.approx(.0002)


def test_schedule_resume_preserves_fractional_collection_phase():
    with initialize_config_dir(version_base='1.3', config_dir=str(Path(__file__).resolve().parents[1]/'configs')):
        cfg = compose(config_name='train')
    schedule = instantiate(cfg.schedule)
    for it in range(3):
        schedule.step(it)
    saved = schedule.state_dict()
    assert saved == {'collection_remainder': .5}
    restored = instantiate(cfg.schedule)
    restored.load_state_dict(saved)
    for it in range(3, 101):
        assert restored.step(it) == schedule.step(it)
        assert restored.state_dict() == schedule.state_dict()
