"""Depth-conditioned G1 actor and privileged critic."""

import torch
from torch import Tensor, nn

from ... import NUM_JOINTS
from .vit import EMBED_DIM, NUM_HEADS, DepthViT


class Actor(nn.Module):
    """Proprioceptive history (10 × 93) + direction (15) → one policy query
    Depth → DepthViT → cross attention → visual context (64)
    History + direction + visual context → joint actions (29)
    """

    def __init__(self) -> None:
        super().__init__()
        # The actor and world model use separate encoder parameters.
        self.vision = DepthViT()
        input_dim = 10 * (6 + 3 * NUM_JOINTS) + 15
        self.policy_query = nn.Linear(input_dim, EMBED_DIM)
        self.cross_attention = nn.MultiheadAttention(EMBED_DIM, NUM_HEADS, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(input_dim + EMBED_DIM, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, NUM_JOINTS),
        )

    def forward(self, history_norm: Tensor, depth: Tensor, direction: Tensor) -> Tensor:
        """Use oldest-to-newest proprioception and the current one-hot direction."""
        obs = torch.cat((history_norm.flatten(1), direction), -1)
        query = self.policy_query(obs)[:, None]
        patches = self.vision(depth)
        context, _ = self.cross_attention(query, patches, patches, need_weights=False)
        return self.decoder(torch.cat((obs, context[:, 0]), -1))


class Critic(nn.Module):
    """Map an assembled privileged observation to one state value."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs_v: Tensor) -> Tensor:
        return self.network(obs_v)
