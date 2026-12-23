"""Default SuperMimic objectives for supervised dynamics and policy training."""

import torch

from .model import WorldModelBatch


def dynamics_loss(prediction: torch.Tensor, batch: WorldModelBatch) -> torch.Tensor:
    """Sum squared errors over time and features and average over real windows."""
    if prediction.shape != batch.targets.shape:
        raise ValueError(
            f"Expected predictions shaped like {batch.targets.shape}, got {prediction.shape}"
        )
    # State supervision with analytic feedback (SuperMimic, Sec. 3.2, Eq. (1)).
    return (
        prediction.float() - batch.targets.float()
    ).square().sum() / prediction.size(1)


def policy_loss(J: torch.Tensor, auxiliary: torch.Tensor | None = None) -> torch.Tensor:
    """Maximize the mean imagined return without auxiliary supervision."""
    # Differentiable policy objective (SuperMimic, Sec. 3.3, Eq. (2)).
    return -J.mean()
