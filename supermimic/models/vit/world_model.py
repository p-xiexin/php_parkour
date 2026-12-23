"""G1 velocity prediction from body queries and depth patches."""

import torch
from torch import Tensor, nn

from ... import NUM_JOINTS, NUM_TRACKED_BODIES
from .. import CANONICAL_STATE_DIM, CONTEXT_DIM
from .vit import EMBED_DIM, NUM_HEADS, DepthViT


class WorldModel(nn.Module):
    """FK (14 × 15) → Linear   → Q (14 × 64)     ┐
    Depth image  → DepthViT → K, V (150 × 64) ┴→ cross attention (14 × 64)

    State (68) + PD targets (29) + physics (33) + interactions (896)
        → 1026 → 2048 → 2048 → 2048 → velocity increments (35)
    """

    def __init__(self) -> None:
        super().__init__()
        self.vision = DepthViT()
        self.body_embedding = nn.Linear(15, EMBED_DIM)
        self.cross_attention = nn.MultiheadAttention(EMBED_DIM, NUM_HEADS, batch_first=True)

        input_dim = CANONICAL_STATE_DIM + NUM_JOINTS + CONTEXT_DIM + NUM_TRACKED_BODIES * EMBED_DIM
        self.dynamics = nn.Sequential(
            nn.Linear(input_dim, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, 2048), nn.LayerNorm(2048), nn.GELU(),
            nn.Linear(2048, 6 + NUM_JOINTS),
        )

    def forward(self, state_norm: Tensor, targets_norm: Tensor, context_norm: Tensor,
                bodies: Tensor, depth: Tensor) -> Tensor:
        """Predict [dv_b, domega_b, dqd] for one control step.

        Each body carries position, 6D rotation, linear and angular velocity
        in the pelvis heading frame, in the same tracking order at every step.
        """
        # Each body attends independently to the full depth image.
        patches = self.vision(depth)
        query = self.body_embedding(bodies)
        interaction, _ = self.cross_attention(query, patches, patches, need_weights=False)

        # Flatten in tracking order so dynamics can distinguish left and right links.
        x = torch.cat((state_norm, targets_norm, context_norm, interaction.flatten(1)), -1)
        return self.dynamics(x)
