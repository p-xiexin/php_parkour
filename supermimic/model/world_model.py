"""G1 terrain encoder and one-step dynamics network."""

import torch
from torch import Tensor, nn

from .. import NUM_JOINTS


CANONICAL_STATE_DIM = 10 + 2 * NUM_JOINTS
CONTEXT_DIM = 4 + NUM_JOINTS
TERRAIN_DIM = 32


class WorldModel(nn.Module):
    """Height and validity (2 × 15 × 23) → CNN → terrain features (32)
    State (68) + PD targets (29) + context (33) + terrain (32)
        → 162 → 2048 → 2048 → 2048 → velocity increments (35)
    """

    def __init__(self) -> None:
        super().__init__()
        self.terrain_encoder = nn.Sequential(
            nn.Conv2d(2, 8, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(), nn.Linear(16 * 4 * 6, 64), nn.ELU(),
            nn.Linear(64, TERRAIN_DIM), nn.ELU(),
        )

        input_dim = CANONICAL_STATE_DIM + NUM_JOINTS + CONTEXT_DIM + TERRAIN_DIM
        self.dynamics = nn.Sequential(
            nn.Linear(input_dim, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, 6 + NUM_JOINTS),
        )

    def forward(self, state_norm: Tensor, applied_targets_norm: Tensor,
                terrain: Tensor, context_norm: Tensor) -> Tensor:
        """Predict body-frame Δv, Δω and joint Δqd over one control period."""
        # Collapse only the batch axes for Conv2d, then restore the original layout.
        z = self.terrain_encoder(terrain.reshape(-1, *terrain.shape[-3:]))
        z = z.reshape(*terrain.shape[:-3], TERRAIN_DIM)
        features = torch.cat((state_norm, applied_targets_norm, context_norm, z), -1)
        return self.dynamics(features)
