import pytest
import torch

from wbt_training.supermimic.acceleration import require_finite


def test_cpu_finite_guard_rejects_bad_updates():
    require_finite(torch.tensor(True), "finite")
    with pytest.raises(FloatingPointError, match="bad update"):
        require_finite(torch.tensor(False), "bad update")
