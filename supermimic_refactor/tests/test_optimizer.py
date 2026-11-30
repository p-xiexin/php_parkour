from copy import deepcopy
from unittest.mock import patch

import torch

from supermimic_refactor.optimizer import Muon


def test_muon_allocates_momentum_only_once_and_reuses_restored_buffer():
    parameter = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(3, 2))
    optimizer = Muon([parameter])
    parameter.grad = torch.full_like(parameter, .25)
    with patch("torch.zeros_like", wraps=torch.zeros_like) as allocate:
        optimizer.step()
        optimizer.step()
    assert allocate.call_count == 1

    restored = torch.nn.Parameter(parameter.detach().clone())
    restored_optimizer = Muon([restored])
    restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    parameter.grad = restored.grad = torch.tensor([[1., 2.], [0., -1.], [3., 2.]])
    with patch("torch.zeros_like", wraps=torch.zeros_like) as allocate:
        optimizer.step()
        restored_optimizer.step()
    assert allocate.call_count == 0
    torch.testing.assert_close(parameter, restored, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), restored_optimizer.state_dict(), rtol=0, atol=0)
