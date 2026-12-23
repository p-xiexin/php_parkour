"""Single-frame G1 teacher, critic and terrain-conditioned dynamics."""

import torch
from torch import Tensor, nn

from ... import NUM_JOINTS, NUM_TRACKED_BODIES
from .. import CANONICAL_STATE_DIM, CONTEXT_DIM


# Proprioception and previous action, terrain scan, tracking reference.
ACTOR_OBS_DIM = 93 + 17 * 17 + 67
CRITIC_OBS_DIM = ACTOR_OBS_DIM + NUM_TRACKED_BODIES * 9  # Position and 6D rotation per tracked body.
TERRAIN_DIM = 32


def _mlp(input_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, 512), nn.ELU(),
        nn.Linear(512, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(),
        nn.Linear(128, output_dim),
    )


class Actor(nn.Module):
    """Observation (449) → ELU MLP → raw joint action (29)."""

    def __init__(self) -> None:
        super().__init__()
        self.network = _mlp(ACTOR_OBS_DIM, NUM_JOINTS)
        # Start close to the default joint pose.
        with torch.no_grad():
            self.network[-1].weight.mul_(.01)
            self.network[-1].bias.zero_()

    def forward(self, obs_pi: Tensor) -> Tensor:
        return self.network(obs_pi)


class Critic(nn.Module):
    """Privileged observation (575) → ELU MLP → state value (1)."""

    def __init__(self) -> None:
        super().__init__()
        self.network = _mlp(CRITIC_OBS_DIM, 1)

    def forward(self, obs_v: Tensor) -> Tensor:
        return self.network(obs_v)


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
