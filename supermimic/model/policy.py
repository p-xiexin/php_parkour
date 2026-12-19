"""Single-frame G1 teacher networks."""

import torch
from torch import Tensor, nn

from .. import NUM_JOINTS, NUM_TRACKED_BODIES


# Proprioception and previous action, terrain scan, tracking reference.
ACTOR_OBS_DIM = 93 + 17 * 17 + 67
CRITIC_OBS_DIM = ACTOR_OBS_DIM + NUM_TRACKED_BODIES * 9  # Position and 6D rotation per tracked body.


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
        # Start close to the default joint pose before applying exploration noise.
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
